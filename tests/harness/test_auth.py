"""Tests for harness.auth -- M7 acceptance.

Acceptance criteria:
- test_load_credentials_reads_file: Load credentials from a valid JSON file
- test_load_credentials_missing_file_raises: FileNotFoundError for missing file
- test_load_credentials_malformed_raises: ValueError for malformed JSON
- test_refresh_when_not_expired_returns_same: No HTTP call when token is fresh
- test_refresh_when_expired_calls_endpoint: Refresh via token endpoint when expired
- test_save_credentials_file_permissions: File written with 0600 perms
- test_generate_pkce: Verifier/challenge have correct properties
- test_decode_jwt_claims: Extracts payload from a real JWT structure
- test_login_stores_credentials: Full OAuth flow with mocked HTTP + browser
"""

from __future__ import annotations

import base64
import json
import logging
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from threading import Event as RealEvent
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from harness import auth
from harness.auth import (
    _ORIGINATOR,
    _REDIRECT_PORT,
    _REDIRECT_URI,
    CodexCredentials,
    _decode_jwt_claims,
    _extract_account_id,
    _generate_pkce,
    _save_credentials,
    load_codex_credentials,
    login,
    refresh_if_expired,
)

_FAKE_REQUEST = httpx.Request("POST", "https://auth.openai.com/oauth/token")


def _make_auth_file(tmp_path, **overrides):
    """Write a valid auth.json to tmp_path and return its Path."""
    data = {
        "access_token": "test_access",
        "refresh_token": "test_refresh",
        "expires_at": int(time.time()) + 3600,
        "account_id": "acct_123",
    }
    data.update(overrides)
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps(data))
    return auth_file


def _make_jwt(claims: dict) -> str:
    """Build a minimal JWT (header.payload.signature) with given claims."""
    header = base64.urlsafe_b64encode(b'{"alg":"none"}').rstrip(b"=").decode()
    payload = (
        base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    )
    return f"{header}.{payload}.fake_sig"


# ---------------------------------------------------------------------------
# Shared test doubles for login() tests
# ---------------------------------------------------------------------------


def _make_fake_event(threshold: int = 1):
    """Create a FakeEvent class that reports set after `threshold` is_set() checks."""

    class _FakeEvent(RealEvent):
        def __init__(self):
            super().__init__()
            self._check_count = 0

        def is_set(self):
            self._check_count += 1
            return self._check_count > threshold

    return _FakeEvent


def _make_fake_server(
    captured_urls: list[str], callback_path: str = "/auth/callback?code=c&state={state}"
):
    """Create a FakeServer class that simulates a single OAuth callback.

    `callback_path` may contain ``{state}`` which is replaced with the
    state parameter extracted from the authorize URL in *captured_urls*.
    """

    class _FakeServer:
        timeout = 300

        def __init__(self, addr, handler_cls):
            self.handler_cls = handler_cls

        def handle_request(self):
            state = ""
            if captured_urls:
                qs = parse_qs(urlparse(captured_urls[0]).query)
                state = qs.get("state", [""])[0]
            handler = MagicMock()
            handler.path = callback_path.format(state=state)
            self.handler_cls.do_GET(handler)

        def server_close(self):
            pass

    return _FakeServer


def _make_browser_mock(captured_urls: list[str]) -> MagicMock:
    """Return a mock webbrowser whose open() appends URLs to *captured_urls*."""
    mock_wb = MagicMock()
    mock_wb.open.side_effect = lambda url: captured_urls.append(url)
    return mock_wb


class TestLoadCredentials:
    def test_load_credentials_reads_file(self, tmp_path):
        auth_file = _make_auth_file(tmp_path)
        creds = load_codex_credentials(auth_file)

        assert isinstance(creds, CodexCredentials)
        assert creds.access_token == "test_access"
        assert creds.refresh_token == "test_refresh"
        assert creds.account_id == "acct_123"

    def test_load_credentials_missing_file_raises(self, tmp_path):
        missing = tmp_path / "nope.json"
        with pytest.raises(FileNotFoundError, match="Auth file not found"):
            load_codex_credentials(missing)

    def test_load_credentials_malformed_raises(self, tmp_path):
        auth_file = tmp_path / "auth.json"
        auth_file.write_text('{"access_token": "x"}')  # missing keys
        with pytest.raises(ValueError, match="Malformed auth file"):
            load_codex_credentials(auth_file)


class TestRefreshIfExpired:
    def test_refresh_when_not_expired_returns_same(self, tmp_path):
        """No HTTP call when the token is still valid."""
        creds = CodexCredentials(
            access_token="still_good",
            refresh_token="r",
            expires_at=int(time.time()) + 3600,
            account_id="acct",
        )
        result = refresh_if_expired(creds, auth_file=tmp_path / "auth.json")
        assert result is creds

    def test_refresh_when_expired_calls_endpoint(self, tmp_path):
        """Expired token triggers HTTP refresh and persists new creds."""
        auth_file = tmp_path / "auth.json"
        new_jwt = _make_jwt({"chatgpt_account_id": "acct_new"})
        mock_response = httpx.Response(
            200,
            json={
                "access_token": new_jwt,
                "refresh_token": "new_refresh",
                "expires_in": 28800,
            },
            request=_FAKE_REQUEST,
        )
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = mock_response

        expired_creds = CodexCredentials(
            access_token="old",
            refresh_token="old_refresh",
            expires_at=0,
            account_id="acct_old",
        )
        result = refresh_if_expired(
            expired_creds,
            auth_file=auth_file,
            _http_client=mock_client,
        )

        assert result.access_token == new_jwt
        assert result.refresh_token == "new_refresh"
        assert result.account_id == "acct_new"
        assert result.expires_at > int(time.time())

        mock_client.post.assert_called_once()

        # Verify credentials were persisted.
        assert auth_file.is_file()
        saved = json.loads(auth_file.read_text())
        assert saved["access_token"] == new_jwt

    def test_refresh_preserves_refresh_token_if_not_returned(self, tmp_path):
        """If the token endpoint omits refresh_token, keep the old one."""
        auth_file = tmp_path / "auth.json"
        new_jwt = _make_jwt({"chatgpt_account_id": "acct"})
        mock_response = httpx.Response(
            200,
            json={"access_token": new_jwt, "expires_in": 3600},
            request=_FAKE_REQUEST,
        )
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = mock_response

        expired_creds = CodexCredentials(
            access_token="old",
            refresh_token="keep_me",
            expires_at=0,
            account_id="acct",
        )
        result = refresh_if_expired(
            expired_creds,
            auth_file=auth_file,
            _http_client=mock_client,
        )
        assert result.refresh_token == "keep_me"

    def test_refresh_http_failure_raises_auth_refresh_error(self, tmp_path):
        """Codex F4 regression: HTTP failures during token refresh must
        surface as AuthRefreshError so the turn loop can classify them as
        ``oauth_refresh_failed`` instead of bucketing into a generic
        llm_invoke_failed string."""
        from harness.auth import AuthRefreshError

        auth_file = tmp_path / "auth.json"
        mock_response = httpx.Response(
            400,
            json={"error": "invalid_grant"},
            request=_FAKE_REQUEST,
        )
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = mock_response

        expired_creds = CodexCredentials(
            access_token="old",
            refresh_token="dead",
            expires_at=0,
            account_id="acct",
        )
        with pytest.raises(AuthRefreshError, match="OAuth token refresh failed"):
            refresh_if_expired(
                expired_creds,
                auth_file=auth_file,
                _http_client=mock_client,
            )

    def test_refresh_malformed_response_raises_auth_refresh_error(self, tmp_path):
        """Codex F4 regression: malformed token responses (missing fields,
        non-JSON) also classify as AuthRefreshError, not bare KeyError."""
        from harness.auth import AuthRefreshError

        auth_file = tmp_path / "auth.json"
        # 200 OK but missing access_token field.
        mock_response = httpx.Response(
            200, json={"expires_in": 3600}, request=_FAKE_REQUEST
        )
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = mock_response

        expired_creds = CodexCredentials(
            access_token="old",
            refresh_token="r",
            expires_at=0,
            account_id="acct",
        )
        with pytest.raises(AuthRefreshError, match="malformed"):
            refresh_if_expired(
                expired_creds,
                auth_file=auth_file,
                _http_client=mock_client,
            )


class TestSaveCredentials:
    def test_save_credentials_file_permissions(self, tmp_path):
        auth_file = tmp_path / "auth.json"
        creds = CodexCredentials(
            access_token="a", refresh_token="r", expires_at=0, account_id="x"
        )
        _save_credentials(creds, auth_file)
        mode = os.stat(auth_file).st_mode
        assert mode & 0o777 == stat.S_IRUSR | stat.S_IWUSR  # 0600


class TestPKCE:
    def test_generate_pkce(self):
        verifier, challenge = _generate_pkce()
        assert len(verifier) >= 43
        assert "=" not in challenge
        assert len(challenge) == 43  # SHA-256 -> 32 bytes -> 43 base64url chars

    def test_pkce_deterministic_challenge(self):
        """Same verifier always produces the same challenge."""
        import hashlib

        verifier, challenge = _generate_pkce()
        digest = hashlib.sha256(verifier.encode("ascii")).digest()
        expected = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
        assert challenge == expected


class TestDecodeJWT:
    def test_decode_jwt_claims(self):
        claims = {"chatgpt_account_id": "acct_42", "sub": "user_1"}
        token = _make_jwt(claims)
        decoded = _decode_jwt_claims(token)
        assert decoded["chatgpt_account_id"] == "acct_42"
        assert decoded["sub"] == "user_1"

    def test_decode_jwt_invalid_format(self):
        with pytest.raises(ValueError, match="Invalid JWT"):
            _decode_jwt_claims("not-a-jwt")

    def test_decode_jwt_padding_edge_case(self):
        """JWT payloads that need padding should decode correctly."""
        claims = {"x": "a"}
        token = _make_jwt(claims)
        decoded = _decode_jwt_claims(token)
        assert decoded["x"] == "a"


class TestLogin:
    def test_login_logs_authorization_url_when_browser_returns_false(
        self, tmp_path, caplog
    ):
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = httpx.Response(
            200,
            json={
                "access_token": _make_jwt({"chatgpt_account_id": "acct_fallback"}),
                "refresh_token": "fallback_refresh",
                "expires_in": 3600,
            },
            request=_FAKE_REQUEST,
        )
        captured_urls: list[str] = []

        def fail_browser_launch(url: str) -> bool:
            captured_urls.append(url)
            return False

        browser = MagicMock(spec=auth.webbrowser)
        browser.open.side_effect = fail_browser_launch
        auth_file = tmp_path / "auth.json"

        with (
            caplog.at_level(logging.INFO, logger="harness.auth"),
            patch("harness.auth._AUTH_FILE", auth_file),
            patch("harness.auth.webbrowser", browser),
            patch("harness.auth.HTTPServer", _make_fake_server(captured_urls)),
            patch("harness.auth.Event", _make_fake_event()),
        ):
            login(_http_client=mock_client)

        assert captured_urls[0] in caplog.text
        assert "Visit this URL to authorize:" in caplog.text
        assert json.loads(auth_file.read_text())["refresh_token"] == "fallback_refresh"

    def test_login_stores_credentials(self, tmp_path):
        """Full login flow with mocked HTTP server and token exchange."""
        new_jwt = _make_jwt({"chatgpt_account_id": "acct_login"})
        mock_response = httpx.Response(
            200,
            json={
                "access_token": new_jwt,
                "refresh_token": "login_refresh",
                "expires_in": 28800,
            },
            request=_FAKE_REQUEST,
        )
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = mock_response
        auth_file = tmp_path / "auth.json"

        captured_urls: list[str] = []

        with (
            patch("harness.auth._AUTH_FILE", auth_file),
            patch("harness.auth.webbrowser", _make_browser_mock(captured_urls)),
            patch(
                "harness.auth.HTTPServer",
                _make_fake_server(
                    captured_urls, "/auth/callback?code=test_auth_code&state={state}"
                ),
            ),
            patch("harness.auth.Event", _make_fake_event()),
        ):
            creds = login(_http_client=mock_client, _open_browser=True)

        assert creds.access_token == new_jwt
        assert creds.refresh_token == "login_refresh"
        assert creds.account_id == "acct_login"
        assert auth_file.is_file()
        mock_client.post.assert_called_once()

    def test_login_state_validated(self, tmp_path):
        """Wrong state in callback → RuntimeError, no token exchange."""
        mock_client = MagicMock(spec=httpx.Client)
        auth_file = tmp_path / "auth.json"

        with (
            patch("harness.auth._AUTH_FILE", auth_file),
            patch("harness.auth.webbrowser"),
            patch(
                "harness.auth.HTTPServer",
                _make_fake_server(
                    [], "/auth/callback?code=stolen_code&state=WRONG_STATE"
                ),
            ),
            patch("harness.auth.Event", _make_fake_event()),
            pytest.raises(RuntimeError, match="state_mismatch"),
        ):
            login(_http_client=mock_client, _open_browser=False)

        # Token exchange must NOT have been attempted.
        mock_client.post.assert_not_called()

    def test_login_includes_codex_params(self, tmp_path):
        """Authorize URL contains id_token_add_organizations, codex_cli_simplified_flow, originator."""
        new_jwt = _make_jwt({"chatgpt_account_id": "acct_params"})
        mock_response = httpx.Response(
            200,
            json={
                "access_token": new_jwt,
                "refresh_token": "r",
                "expires_in": 3600,
            },
            request=_FAKE_REQUEST,
        )
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = mock_response
        auth_file = tmp_path / "auth.json"

        captured_urls: list[str] = []

        with (
            patch("harness.auth._AUTH_FILE", auth_file),
            patch("harness.auth.webbrowser", _make_browser_mock(captured_urls)),
            patch("harness.auth.HTTPServer", _make_fake_server(captured_urls)),
            patch("harness.auth.Event", _make_fake_event()),
        ):
            login(_http_client=mock_client, _open_browser=True)

        assert captured_urls
        qs = parse_qs(urlparse(captured_urls[0]).query)
        assert qs["id_token_add_organizations"] == ["true"]
        assert qs["codex_cli_simplified_flow"] == ["true"]
        assert qs["originator"] == [_ORIGINATOR]
        assert "state" in qs

    def test_login_missing_account_id_allows_empty(self, tmp_path):
        """JWT without chatgpt_account_id succeeds with empty account_id."""
        jwt_no_acct = _make_jwt({"sub": "user_1"})
        mock_response = httpx.Response(
            200,
            json={
                "access_token": jwt_no_acct,
                "refresh_token": "r",
                "expires_in": 3600,
            },
            request=_FAKE_REQUEST,
        )
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = mock_response
        auth_file = tmp_path / "auth.json"

        captured_urls: list[str] = []

        with (
            patch("harness.auth._AUTH_FILE", auth_file),
            patch("harness.auth.webbrowser", _make_browser_mock(captured_urls)),
            patch("harness.auth.HTTPServer", _make_fake_server(captured_urls)),
            patch("harness.auth.Event", _make_fake_event()),
        ):
            creds = login(_http_client=mock_client, _open_browser=True)

        assert creds.account_id == ""

    def test_login_ignores_non_callback_requests(self, tmp_path):
        """Non-/auth/callback requests (e.g. favicon.ico) are ignored, login succeeds."""
        new_jwt = _make_jwt({"chatgpt_account_id": "acct_fav"})
        mock_response = httpx.Response(
            200,
            json={
                "access_token": new_jwt,
                "refresh_token": "fav_refresh",
                "expires_in": 3600,
            },
            request=_FAKE_REQUEST,
        )
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = mock_response
        auth_file = tmp_path / "auth.json"

        captured_urls: list[str] = []

        # Custom server: first request is /favicon.ico (stray), second is real callback.
        class _TwoStepServer:
            timeout = 300

            def __init__(self, addr, handler_cls):
                self.handler_cls = handler_cls
                self._call_count = 0

            def handle_request(self):
                self._call_count += 1
                handler = MagicMock()
                if self._call_count == 1:
                    handler.path = "/favicon.ico"
                    self.handler_cls.do_GET(handler)
                    handler.send_response.assert_called_with(404)
                else:
                    state = ""
                    if captured_urls:
                        qs = parse_qs(urlparse(captured_urls[0]).query)
                        state = qs.get("state", [""])[0]
                    handler.path = f"/auth/callback?code=fav_code&state={state}"
                    self.handler_cls.do_GET(handler)

            def server_close(self):
                pass

        with (
            patch("harness.auth._AUTH_FILE", auth_file),
            patch("harness.auth.webbrowser", _make_browser_mock(captured_urls)),
            patch("harness.auth.HTTPServer", _TwoStepServer),
            patch("harness.auth.Event", _make_fake_event(threshold=2)),
        ):
            creds = login(_http_client=mock_client, _open_browser=True)

        assert creds.access_token == new_jwt
        assert creds.account_id == "acct_fav"

    def test_login_keyboard_interrupt_accepts_manual_callback_url(self, tmp_path):
        """Ctrl-C during callback wait can recover using a pasted callback URL."""
        new_jwt = _make_jwt({"chatgpt_account_id": "acct_manual"})
        mock_response = httpx.Response(
            200,
            json={
                "access_token": new_jwt,
                "refresh_token": "manual_refresh",
                "expires_in": 3600,
            },
            request=_FAKE_REQUEST,
        )
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = mock_response
        auth_file = tmp_path / "auth.json"

        class _InterruptServer:
            timeout = 1

            def __init__(self, addr, handler_cls):
                pass

            def handle_request(self):
                raise KeyboardInterrupt

            def server_close(self):
                pass

        with (
            patch("harness.auth._AUTH_FILE", auth_file),
            patch("harness.auth.HTTPServer", _InterruptServer),
            patch(
                "harness.auth._generate_pkce", return_value=("verifier", "challenge")
            ),
            patch("harness.auth.secrets.token_urlsafe", return_value="state_manual"),
        ):
            creds = login(
                _http_client=mock_client,
                _open_browser=False,
                _manual_callback_url="/auth/callback?code=manual_code&state=state_manual",
            )

        assert creds.access_token == new_jwt
        assert creds.refresh_token == "manual_refresh"
        assert creds.account_id == "acct_manual"
        assert auth_file.is_file()
        payload = mock_client.post.call_args.kwargs["data"]
        assert payload["code"] == "manual_code"


class TestAuthCLI:
    @pytest.mark.parametrize("no_browser", [False, True])
    def test_cli_login_saves_credentials_and_logs_url(
        self, tmp_path, caplog, no_browser
    ):
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = httpx.Response(
            200,
            json={
                "access_token": _make_jwt({"chatgpt_account_id": "acct_cli"}),
                "refresh_token": "cli_refresh",
                "expires_in": 3600,
            },
            request=_FAKE_REQUEST,
        )
        browser = MagicMock(spec=auth.webbrowser)
        auth_file = tmp_path / "auth.json"
        argv = ["harness.auth", "login"]
        if no_browser:
            argv.append("--no-browser")

        with (
            caplog.at_level(logging.INFO, logger="harness.auth"),
            patch.object(sys, "argv", argv),
            patch("harness.auth._AUTH_FILE", auth_file),
            patch("harness.auth.httpx.Client", return_value=mock_client),
            patch("harness.auth.webbrowser", browser),
            patch("harness.auth.secrets.token_urlsafe", return_value="cli_state"),
            patch(
                "harness.auth.HTTPServer",
                _make_fake_server([], "/auth/callback?code=cli_code&state=cli_state"),
            ),
            patch("harness.auth.Event", _make_fake_event()),
        ):
            auth._main()

        assert json.loads(auth_file.read_text())["account_id"] == "acct_cli"
        assert "Visit this URL to authorize:" in caplog.text
        assert "https://auth.openai.com/oauth/authorize?" in caplog.text
        payload = mock_client.post.call_args.kwargs["data"]
        assert payload["code"] == "cli_code"
        assert payload["redirect_uri"] == _REDIRECT_URI
        if no_browser:
            browser.open.assert_not_called()
        else:
            browser.open.assert_called_once()
            assert browser.open.call_args.args[0] in caplog.text

    def test_module_help_describes_login(self):
        result = subprocess.run(
            [sys.executable, "-m", "harness.auth", "--help"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "login" in result.stdout

    def test_login_help_describes_headless_flag(self, capsys):
        with (
            patch.object(sys, "argv", ["harness.auth", "login", "--help"]),
            patch("harness.auth.login") as mocked_login,
            pytest.raises(SystemExit) as exit_info,
        ):
            auth._main()
        assert exit_info.value.code == 0
        assert "--no-browser" in capsys.readouterr().out
        mocked_login.assert_not_called()

    @pytest.mark.parametrize("args", [[], ["unknown"], ["login", "--unknown"]])
    def test_invalid_arguments_fail_without_login(self, args, capsys):
        with (
            patch.object(sys, "argv", ["harness.auth", *args]),
            patch("harness.auth.login") as mocked_login,
            pytest.raises(SystemExit) as exit_info,
        ):
            auth._main()
        assert exit_info.value.code == 2
        assert "usage:" in capsys.readouterr().err
        mocked_login.assert_not_called()


class TestConstants:
    def test_redirect_uri_matches_codex(self):
        """Redirect URI uses port 1455 and /auth/callback path (Codex CLI ref)."""
        assert _REDIRECT_PORT == 1455
        assert _REDIRECT_URI == "http://localhost:1455/auth/callback"

    def test_originator_constant(self):
        """Originator constant matches Codex CLI."""
        assert _ORIGINATOR == "harness_py"


class TestRefreshEncoding:
    def test_refresh_encoding(self, tmp_path):
        """Refresh uses json= (not data=), matching Codex CLI auth.rs."""
        auth_file = tmp_path / "auth.json"
        new_jwt = _make_jwt({"chatgpt_account_id": "acct"})
        mock_response = httpx.Response(
            200,
            json={
                "access_token": new_jwt,
                "refresh_token": "new_r",
                "expires_in": 3600,
            },
            request=_FAKE_REQUEST,
        )
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = mock_response

        expired_creds = CodexCredentials(
            access_token="old",
            refresh_token="old_r",
            expires_at=0,
            account_id="acct",
        )
        refresh_if_expired(expired_creds, auth_file=auth_file, _http_client=mock_client)

        call_kwargs = mock_client.post.call_args
        # Must use json= (keyword), not data=.
        assert "json" in call_kwargs.kwargs
        assert "data" not in call_kwargs.kwargs
        payload = call_kwargs.kwargs["json"]
        assert payload["grant_type"] == "refresh_token"
        assert "scope" not in payload  # Codex CLI sends no scope on refresh
        # Must include Content-Type header.
        assert call_kwargs.kwargs["headers"]["Content-Type"] == "application/json"


def test_extract_account_id_reads_namespaced_access_token_claim() -> None:
    # Real ChatGPT tokens nest chatgpt_account_id under the OpenAI auth
    # namespace, not at the JWT top level. Regression: this previously
    # resolved to "" and the chatgpt-account-id header was dropped.
    result = _extract_account_id(
        {},
        _make_jwt(
            {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-nested"}}
        ),
    )
    assert result == "acct-nested"


def test_extract_account_id_reads_namespaced_token_endpoint_claim() -> None:
    result = _extract_account_id(
        {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-direct"}},
        _make_jwt({}),
    )
    assert result == "acct-direct"
