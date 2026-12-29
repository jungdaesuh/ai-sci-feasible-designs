"""OAuth PKCE flow and token management for ChatGPT subscription.

Implements the full Codex Responses API auth:
- login(): Interactive browser-based OAuth PKCE flow
- load_codex_credentials(): Read stored tokens from ~/.harness/auth.json
- refresh_if_expired(): Auto-refresh when access_token expires

Token storage: ~/.harness/auth.json (mode 0600).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import secrets
import stat
import sys
import tempfile
import time
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Event
from typing import Final
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

log = logging.getLogger(__name__)

_AUTH_DIR: Final = Path.home() / ".harness"
_AUTH_FILE: Final = _AUTH_DIR / "auth.json"
_CLIENT_ID: Final = "app_EMoamEEZ73f0CkXaXp7hrann"
_AUTH_URL: Final = "https://auth.openai.com/oauth/authorize"
_TOKEN_URL: Final = "https://auth.openai.com/oauth/token"
_REDIRECT_PORT: Final = 1455
_CALLBACK_PATH: Final = "/auth/callback"
_REDIRECT_URI: Final = f"http://localhost:{_REDIRECT_PORT}{_CALLBACK_PATH}"
_ORIGINATOR: Final = "harness_py"
_SCOPE: Final = "openid profile email offline_access"
_TOKEN_EXCHANGE_TIMEOUT: Final = 30.0
_CALLBACK_WAIT_TIMEOUT: Final = 300
_LOGIN_TOTAL_DEADLINE: Final = 600  # 10 minutes max for the full login flow


@dataclass(frozen=True)
class CodexCredentials:
    """Stored OAuth credentials for the Codex Responses API."""

    access_token: str
    refresh_token: str
    expires_at: int
    account_id: str


class AuthRefreshError(Exception):
    """Raised when refreshing the OAuth access token fails.

    Stable taxonomy class so callers (turn loop, decision client) can
    classify the failure as ``error_type="oauth_refresh_failed"`` instead
    of bucketing it into a generic ``llm_invoke_failed`` string.
    """


_OPENAI_AUTH_NAMESPACE = "https://api.openai.com/auth"


def _account_id_from_claims(claims: dict) -> str:
    """Read chatgpt_account_id from a claims mapping.

    Real ChatGPT tokens carry the id at the JWT top level on some flows and
    nested under the OpenAI auth namespace on others, so check both.
    """
    direct = str(claims.get("chatgpt_account_id", "")).strip()
    if direct:
        return direct
    namespaced = claims.get(_OPENAI_AUTH_NAMESPACE)
    if isinstance(namespaced, dict):
        return str(namespaced.get("chatgpt_account_id", "")).strip()
    return ""


def _extract_account_id(
    token_data: dict,
    access_token: str,
    *,
    fallback: str = "",
) -> str:
    """Extract account id from token payloads, falling back when absent."""
    account_id = _account_id_from_claims(_decode_jwt_claims(access_token))
    if account_id:
        return account_id

    account_id = _account_id_from_claims(token_data)
    if account_id:
        return account_id

    id_token = token_data.get("id_token")
    if isinstance(id_token, str) and id_token:
        account_id = _account_id_from_claims(_decode_jwt_claims(id_token))
        if account_id:
            return account_id

    return fallback


def _parse_callback_payload(
    callback_value: str,
    *,
    expected_state: str,
) -> tuple[str | None, str | None]:
    """Parse callback URL/path and extract authorization code or OAuth error."""
    raw = callback_value.strip()
    if not raw:
        return None, None

    parsed = urlparse(raw)
    if not parsed.scheme:
        normalized = raw if raw.startswith("/") else f"/{raw}"
        parsed = urlparse(f"http://localhost{normalized}")

    query = parse_qs(parsed.query)
    cb_state = query.get("state", [None])[0]
    if cb_state != expected_state:
        return None, "state_mismatch"

    error = query.get("error", [None])[0]
    if isinstance(error, str) and error:
        return None, error

    code = query.get("code", [None])[0]
    if isinstance(code, str) and code:
        return code, None

    return None, "missing_authorization_code"


def _resolve_manual_callback(
    *,
    expected_state: str,
    manual_callback_url: str | None,
) -> tuple[str | None, str | None]:
    """Resolve callback code via provided URL or interactive stdin prompt."""
    if manual_callback_url is not None:
        return _parse_callback_payload(
            manual_callback_url,
            expected_state=expected_state,
        )

    if not sys.stdin.isatty():
        return None, None

    try:
        callback_value = input(
            "Paste redirected callback URL (or press Enter to abort): "
        ).strip()
    except EOFError:
        return None, None

    return _parse_callback_payload(
        callback_value,
        expected_state=expected_state,
    )


def _generate_pkce() -> tuple[str, str]:
    """Generate PKCE code_verifier and S256 code_challenge."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _decode_jwt_claims(token: str) -> dict:
    """Decode the payload segment of a JWT without signature verification.

    Used only to extract the chatgpt_account_id claim from the access token
    issued by the OpenAI auth server (we trust the token source).
    """
    parts = token.split(".")
    if len(parts) < 2:
        raise ValueError("Invalid JWT: expected at least 2 dot-separated parts")
    payload_b64 = parts[1]
    # Restore padding
    padding = 4 - len(payload_b64) % 4
    if padding != 4:
        payload_b64 += "=" * padding
    payload_bytes = base64.urlsafe_b64decode(payload_b64)
    return json.loads(payload_bytes)


def _save_credentials(creds: CodexCredentials, auth_file: Path | None = None) -> None:
    """Persist credentials to auth_file with 0600 permissions."""
    if auth_file is None:
        auth_file = _AUTH_FILE
    auth_file.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(auth_file.parent, stat.S_IRWXU)  # 0700 — owner only
    data = {
        "access_token": creds.access_token,
        "refresh_token": creds.refresh_token,
        "expires_at": creds.expires_at,
        "account_id": creds.account_id,
    }
    descriptor, tmp = tempfile.mkstemp(dir=auth_file.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, auth_file)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load_codex_credentials(auth_file: Path = _AUTH_FILE) -> CodexCredentials:
    """Load credentials from the auth JSON file.

    Raises FileNotFoundError if the file does not exist.
    Raises ValueError if the file is malformed.
    """
    if not auth_file.is_file():
        raise FileNotFoundError(
            f"Auth file not found: {auth_file}. Run 'python -m harness.auth login'."
        )
    raw = json.loads(auth_file.read_text())
    try:
        credentials = CodexCredentials(
            access_token=raw["access_token"],
            refresh_token=raw["refresh_token"],
            expires_at=raw["expires_at"],
            account_id=raw["account_id"],
        )
    except KeyError as exc:
        raise ValueError(f"Malformed auth file, missing key: {exc}") from exc
    if (
        type(credentials.expires_at) is not int
        or not isinstance(credentials.account_id, str)
        or not all(
            isinstance(token, str) and token.strip()
            for token in (credentials.access_token, credentials.refresh_token)
        )
    ):
        raise ValueError("Malformed auth file, invalid credential fields")
    return credentials


def refresh_if_expired(
    creds: CodexCredentials,
    *,
    auth_file: Path = _AUTH_FILE,
    _http_client: httpx.Client | None = None,
) -> CodexCredentials:
    """Return credentials, refreshing the access token if expired.

    If the token is still valid (expires_at > now + 60s buffer), returns as-is.
    Otherwise exchanges the refresh_token for a new access_token, persists
    the updated credentials, and returns them.
    """
    if creds.expires_at > int(time.time()) + 60:
        return creds

    log.info("Access token expired, refreshing...")
    client = _http_client or httpx.Client()
    try:
        try:
            resp = client.post(
                _TOKEN_URL,
                headers={"Content-Type": "application/json"},
                json={
                    "grant_type": "refresh_token",
                    "client_id": _CLIENT_ID,
                    "refresh_token": creds.refresh_token,
                },
                timeout=_TOKEN_EXCHANGE_TIMEOUT,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise AuthRefreshError(f"OAuth token refresh failed: {exc}") from exc
    finally:
        if _http_client is None:
            client.close()

    try:
        token_data = resp.json()
        new_access = token_data["access_token"]
    except (json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
        raise AuthRefreshError(
            f"OAuth token refresh response malformed: {exc}"
        ) from exc
    new_refresh = token_data.get("refresh_token", creds.refresh_token)
    expires_in = token_data.get("expires_in", 28800)

    account_id = _extract_account_id(
        token_data,
        new_access,
        fallback=creds.account_id,
    )

    new_creds = CodexCredentials(
        access_token=new_access,
        refresh_token=new_refresh,
        expires_at=int(time.time()) + expires_in,
        account_id=account_id,
    )
    _save_credentials(new_creds, auth_file)
    log.info("Token refreshed, expires in %ds", expires_in)
    return new_creds


def ensure_fresh_token(
    creds: CodexCredentials,
    *,
    skew: int = 60,
    auth_file: Path = _AUTH_FILE,
    _http_client: httpx.Client | None = None,
) -> CodexCredentials:
    """Refresh ``creds`` if its access_token expires within ``skew`` seconds.

    Single canonical pre-call refresh. The turn-loop wrapper calls this
    before each LLM invocation; long multi-turn cycles can cross expiry,
    so checking once at session start is not enough.

    The existing ``refresh_if_expired`` uses a hardcoded 60s buffer; this
    wrapper allows tuning and is the call site multi-turn code targets.
    """
    if creds.expires_at > int(time.time()) + skew:
        return creds
    return refresh_if_expired(creds, auth_file=auth_file, _http_client=_http_client)


def login(
    *,
    _http_client: httpx.Client | None = None,
    _open_browser: bool = True,
    _manual_callback_url: str | None = None,
) -> CodexCredentials:
    """Run interactive OAuth PKCE flow and store credentials.

    Opens the user's browser to the OpenAI authorization page. A local
    HTTP server captures the callback with the authorization code, then
    exchanges it for tokens.
    """
    code_verifier, code_challenge = _generate_pkce()
    oauth_state = secrets.token_urlsafe(32)

    auth_params = urlencode(
        {
            "client_id": _CLIENT_ID,
            "redirect_uri": _REDIRECT_URI,
            "response_type": "code",
            "scope": _SCOPE,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "state": oauth_state,
            "id_token_add_organizations": "true",
            "codex_cli_simplified_flow": "true",
            "originator": _ORIGINATOR,
        }
    )
    auth_url = f"{_AUTH_URL}?{auth_params}"

    # Shared state for the callback handler.
    received_code: list[str] = []
    received_error: list[str] = []
    done = Event()

    class _CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)

            # Ignore non-callback requests (favicon.ico, DevTools, etc.).
            if parsed.path != _CALLBACK_PATH:
                self.send_response(404)
                self.end_headers()
                return

            query = parse_qs(parsed.query)

            # Validate state BEFORE extracting code (Codex ref: server.rs:256).
            cb_state = query.get("state", [None])[0]
            if cb_state != oauth_state:
                received_error.append("state_mismatch")
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"State mismatch - possible CSRF.")
                done.set()
                return

            if "code" in query:
                received_code.append(query["code"][0])
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"Authorization successful. You may close this tab.")
            else:
                error = query.get("error", ["unknown"])[0]
                received_error.append(error)
                self.send_response(400)
                self.end_headers()
                self.wfile.write(f"Authorization failed: {error}".encode())
            done.set()

        def log_message(self, format: str, *args: object) -> None:
            pass  # Suppress HTTP server logs

    server = HTTPServer(("127.0.0.1", _REDIRECT_PORT), _CallbackHandler)
    server.timeout = _CALLBACK_WAIT_TIMEOUT

    log.info("Visit this URL to authorize:\n%s", auth_url)
    if _open_browser:
        log.info("Opening browser for OAuth login...")
        webbrowser.open(auth_url)

    # Wait for a single callback request, bounded by total deadline.
    deadline = time.monotonic() + _LOGIN_TOTAL_DEADLINE
    try:
        while not done.is_set():
            server.handle_request()
            if time.monotonic() > deadline:
                manual_code, manual_error = _resolve_manual_callback(
                    expected_state=oauth_state,
                    manual_callback_url=_manual_callback_url,
                )
                if manual_code:
                    received_code.append(manual_code)
                    break
                if manual_error:
                    received_error.append(manual_error)
                    break
                raise TimeoutError(
                    f"OAuth login timed out after {_LOGIN_TOTAL_DEADLINE}s. "
                    "No callback received."
                )
    except KeyboardInterrupt:
        manual_code, manual_error = _resolve_manual_callback(
            expected_state=oauth_state,
            manual_callback_url=_manual_callback_url,
        )
        if manual_code:
            received_code.append(manual_code)
        elif manual_error:
            received_error.append(manual_error)
        else:
            raise
    finally:
        server.server_close()

    if received_error:
        raise RuntimeError(f"OAuth authorization failed: {received_error[0]}")
    if not received_code:
        raise RuntimeError("OAuth callback received no authorization code")

    authorization_code = received_code[0]

    # Exchange code for tokens.
    client = _http_client or httpx.Client()
    try:
        resp = client.post(
            _TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "client_id": _CLIENT_ID,
                "code": authorization_code,
                "redirect_uri": _REDIRECT_URI,
                "code_verifier": code_verifier,
            },
            timeout=_TOKEN_EXCHANGE_TIMEOUT,
        )
        resp.raise_for_status()
    finally:
        if _http_client is None:
            client.close()

    token_data = resp.json()
    access_token = token_data["access_token"]
    refresh_token = token_data["refresh_token"]
    expires_in = token_data.get("expires_in", 28800)

    account_id = _extract_account_id(token_data, access_token)
    if not account_id:
        log.warning(
            "chatgpt_account_id not found in token claims; "
            "continuing without chatgpt-account-id header"
        )

    creds = CodexCredentials(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_at=int(time.time()) + expires_in,
        account_id=account_id,
    )
    _save_credentials(creds)
    log.info("Login successful. Credentials stored at %s", _AUTH_FILE)
    return creds


def _main() -> None:
    """Run the login CLI, optionally leaving browser launch to the user."""
    parser = argparse.ArgumentParser(prog="python -m harness.auth")
    commands = parser.add_subparsers(dest="command", required=True)
    login_parser = commands.add_parser("login", help="Authorize the harness")
    login_parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Print the authorization URL without opening a browser",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    login(_open_browser=not args.no_browser)


if __name__ == "__main__":
    _main()
