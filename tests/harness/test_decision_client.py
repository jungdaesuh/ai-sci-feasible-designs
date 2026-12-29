"""Tests for harness.decision_client -- M3 + M7 acceptance.

M3 acceptance (FileClient):
- test_file_client_invoke_returns_script_text
- test_file_client_invoke_missing_file_raises
- test_file_client_invoke_empty_script
- test_file_client_invoke_ignores_messages

M7 acceptance (OpenAICodexClient, response parsing):
- test_codex_client_invoke_returns_text (mocked HTTP)
- test_codex_client_auth_refresh_on_401 (mocked)
- test_codex_client_rate_limit_retry (mocked)
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from harness.decision_client import (
    CodexStreamError,
    FileClient,
    OpenAICodexClient,
    RateLimitedDecisionClient,
    SakanaFuguClient,
    ToolCallResponse,
    TransientAPIError,
    _collect_sse_text,
    _with_read_timeout,
)
from harness.tools import ToolContext
from harness.turn_loop import CycleSession, run_cycle
from harness.types import (
    LlmLogMode,
    ReasoningEffort,
)

_FAKE_CODEX_REQ = httpx.Request("POST", "https://test.example.com/codex")
_FAKE_TOKEN_REQ = httpx.Request("POST", "https://auth.openai.com/oauth/token")


class _ChunkedByteStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = tuple(chunks)

    def __iter__(self) -> Iterator[bytes]:
        yield from self._chunks


class _ReadTimeoutStream(httpx.SyncByteStream):
    def __iter__(self) -> Iterator[bytes]:
        yield b"data: "
        raise httpx.ReadTimeout("Read timed out")


@pytest.mark.parametrize(
    "terminal",
    [
        None,
        {"type": "response.failed"},
        {"type": "response.incomplete"},
        {"type": "error", "error": {"message": "provider failed"}},
        {"type": "response.completed", "response": {"status": "incomplete"}},
        {"type": "response.done", "response": {"status": "failed"}},
    ],
)
def test_codex_rejects_partial_tool_call_without_successful_terminal(
    tmp_path, monkeypatch, terminal
):
    monkeypatch.setattr("harness.decision_client.STREAM_MAX_RETRIES", 0)
    partial = '```tool_call\n{"name":"done","args":{}}\n```'
    events = [{"type": "response.output_text.delta", "delta": partial}]
    if terminal is not None:
        events.append(terminal)
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    if terminal is not None:
        body += "data: [DONE]\n\n"
    response = httpx.Response(200, content=body, request=_FAKE_CODEX_REQ)
    mock_http = MagicMock(spec=httpx.Client)
    _wire_streaming_http(mock_http, response)
    client = OpenAICodexClient(
        auth_file=_make_auth_file(tmp_path), _http_client=mock_http
    )

    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    ctx = ToolContext(
        run_dir=tmp_path, staging_dir=staging_dir, db_path=tmp_path / "unused.sqlite"
    )
    original_messages = [{"role": "user", "content": "continue"}]
    session = CycleSession(messages=list(original_messages), ctx=ctx)
    with pytest.raises(CodexStreamError):
        run_cycle(session, client.invoke, max_turns=1)
    assert not ctx.done, "partial done tool call must never execute"
    assert session.messages == original_messages
    assert session.turn_count == 0
    assert response.is_closed


@pytest.mark.parametrize("terminal", ["response.completed", "response.done"])
def test_codex_accepts_responses_terminal_without_proxy_done(terminal):
    events = [
        {"type": "response.output_text.delta", "delta": "complete reply"},
        {"type": terminal, "response": {"status": "completed"}},
    ]
    response = httpx.Response(
        200,
        content="".join(f"data: {json.dumps(event)}\n\n" for event in events),
    )
    assert _collect_sse_text(response) == ("complete reply", None)


def test_codex_retries_failed_response_without_returning_partial_text(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("harness.decision_client.time.sleep", lambda _: None)
    events = [
        {"type": "response.output_text.delta", "delta": "partial unsafe reply"},
        {"type": "response.failed"},
    ]
    failed = httpx.Response(
        200,
        content="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        request=_FAKE_CODEX_REQ,
    )
    succeeded = _codex_stream_response("complete replacement")
    mock_http = MagicMock(spec=httpx.Client)
    _wire_streaming_http(mock_http, [failed, succeeded])
    client = OpenAICodexClient(
        auth_file=_make_auth_file(tmp_path), _http_client=mock_http
    )
    assert client.invoke([{"role": "user", "content": "continue"}]) == (
        "complete replacement"
    )
    assert failed.is_closed and succeeded.is_closed


def _make_jwt(claims: dict) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"none"}').rstrip(b"=").decode()
    payload = (
        base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    )
    return f"{header}.{payload}.fake_sig"


def _make_auth_file(tmp_path: Path) -> Path:
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                "access_token": _make_jwt({"chatgpt_account_id": "acct_test"}),
                "refresh_token": "test_refresh",
                "expires_at": int(time.time()) + 3600,
                "account_id": "acct_test",
            }
        )
    )
    return auth_file


def _make_auth_file_no_account_id(tmp_path: Path) -> Path:
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                "access_token": _make_jwt({"sub": "user_1"}),
                "refresh_token": "test_refresh",
                "expires_at": int(time.time()) + 3600,
                "account_id": "",
            }
        )
    )
    return auth_file


def _codex_stream_response_from_deltas(
    deltas: list[str], status_code: int = 200
) -> httpx.Response:
    events = [
        f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': delta})}"
        for delta in deltas
    ]
    body = "\n\n".join(events + ["data: [DONE]"]) + "\n"
    return httpx.Response(
        status_code=status_code,
        content=body,
        headers={"content-type": "text/event-stream"},
        request=_FAKE_CODEX_REQ,
    )


def _codex_stream_response(text: str, status_code: int = 200) -> httpx.Response:
    return _codex_stream_response_from_deltas([text], status_code=status_code)


def _codex_manual_stream_response(text: str, status_code: int = 200) -> httpx.Response:
    event = json.dumps({"type": "response.output_text.delta", "delta": text})
    return httpx.Response(
        status_code=status_code,
        stream=_ChunkedByteStream(
            [
                f"data: {event}\n\n".encode(),
                b"data: [DONE]\n\n",
            ]
        ),
        headers={"content-type": "text/event-stream"},
        request=_FAKE_CODEX_REQ,
    )


def _sakana_response(content: str) -> httpx.Response:
    """A minimal successful Sakana chat-completions body carrying ``content``."""
    return httpx.Response(
        status_code=200,
        json={"choices": [{"message": {"content": content}}]},
        request=httpx.Request("POST", "https://test.example.com/chat"),
    )


def _fake_build_request(method: str, url: str, **kwargs) -> httpx.Request:
    """Stub for httpx.Client.build_request used across all mock clients."""
    return httpx.Request(
        method, url, headers=kwargs.get("headers"), json=kwargs.get("json")
    )


def _wire_streaming_http(
    mock_http: MagicMock,
    responses: httpx.Response | list[httpx.Response],
) -> None:
    mock_http.build_request.side_effect = _fake_build_request
    if isinstance(responses, list):
        mock_http.send.side_effect = responses
    else:
        mock_http.send.return_value = responses


def _make_codex_client(
    tmp_path: Path,
    mock_http: httpx.Client | None = None,
    *,
    llm_log_mode: LlmLogMode = "none",
    run_dir: Path | None = None,
    activity_trace: bool = False,
    reasoning_effort: ReasoningEffort | None = None,
) -> OpenAICodexClient:
    """Build a test client with a given auth file and optional mock HTTP client."""
    auth_file = _make_auth_file(tmp_path)
    http = mock_http if mock_http is not None else MagicMock(spec=httpx.Client)
    return OpenAICodexClient(
        model="test-model",
        endpoint="https://test.example.com/codex",
        auth_file=auth_file,
        llm_log_mode=llm_log_mode,
        run_dir=run_dir,
        activity_trace=activity_trace,
        reasoning_effort=reasoning_effort,
        _http_client=http,
    )


def _invoke(client: OpenAICodexClient, content: str = "test") -> str:
    return client.invoke([{"role": "user", "content": content}])


# --- FileClient tests (M3) ---


class TestFileClient:
    def test_file_client_invoke_missing_file_raises(self, tmp_path):
        """FileClient raises FileNotFoundError when the script file is missing."""
        missing = tmp_path / "nonexistent.py"
        client = FileClient(missing)

        with pytest.raises(FileNotFoundError):
            client.invoke([{"role": "user", "content": "test obs"}])

    def test_file_client_invoke_empty_script(self, tmp_path):
        """FileClient.invoke returns empty string for an empty file."""
        script = tmp_path / "empty.py"
        script.write_text("")

        client = FileClient(script)
        result = client.invoke([{"role": "user", "content": "test obs"}])

        assert result == ""

    def test_file_client_invoke_ignores_messages(self, tmp_path):
        """FileClient.invoke always returns the same script regardless of messages."""
        script = tmp_path / "fixed.py"
        contents = '```tool_call\n{"name":"done","args":{}}\n```'
        script.write_text(contents)

        client = FileClient(script)
        r1 = client.invoke([{"role": "user", "content": "obs A"}])
        r2 = client.invoke([{"role": "user", "content": "obs B"}])

        assert r1 == r2 == contents

    def test_file_client_invoke_with_tools_reads_scripted_tool_call(self, tmp_path):
        script = tmp_path / "tool.json"
        script.write_text(
            json.dumps(
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "submit_plan",
                                "arguments": '{"lineages":[]}',
                            },
                        }
                    ],
                    "usage": {"total_tokens": 12},
                }
            ),
            encoding="utf-8",
        )

        response = FileClient(script).invoke_with_tools(
            [{"role": "user", "content": "irrelevant"}],
            tools=[],
        )

        assert response.tool_calls[0].id == "call_1"
        assert response.tool_calls[0].name == "submit_plan"
        assert response.total_tokens == 12


class TestProviderClientRunDirGuard:
    """Both live provider clients fail closed when asked to log without a run_dir.

    The guard moved into the shared ``_ProviderHttpClient`` base, so a
    de-duplication that dropped one of the two former copies would otherwise
    ship green -- nothing else in the suite constructs these clients with
    ``llm_log_mode='files'`` or ``activity_trace=True`` and no ``run_dir``.
    """

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"llm_log_mode": "files"},
            {"activity_trace": True},
        ],
        ids=["llm_log_mode=files", "activity_trace=True"],
    )
    def test_sakana_requires_run_dir(self, kwargs):
        with pytest.raises(ValueError, match="run_dir is required"):
            SakanaFuguClient(run_dir=None, **kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"llm_log_mode": "files"},
            {"activity_trace": True},
        ],
        ids=["llm_log_mode=files", "activity_trace=True"],
    )
    def test_codex_requires_run_dir(self, tmp_path, kwargs):
        with pytest.raises(ValueError, match="run_dir is required"):
            OpenAICodexClient(
                auth_file=_make_auth_file(tmp_path), run_dir=None, **kwargs
            )


class TestSakanaFuguClient:
    def test_invoke_with_tools_posts_chat_completion_and_parses_response(
        self,
        monkeypatch,
    ):
        monkeypatch.setenv("SAKANA_API_KEY", "test-key")
        mock_http = MagicMock(spec=httpx.Client)
        mock_http.post.return_value = httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "planning",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_plan",
                                        "arguments": '{"lineages":[]}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"total_tokens": 77},
            },
            request=httpx.Request("POST", "https://test.example.com/chat"),
        )
        client = SakanaFuguClient(
            model="fugu-test",
            endpoint="https://test.example.com/chat",
            _http_client=mock_http,
        )

        response = client.invoke_with_tools(
            [{"role": "user", "content": "select lineages"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "submit_plan",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            instructions="system instructions",
            tool_choice="auto",
        )

        assert response.content == "planning"
        assert response.tool_calls[0].name == "submit_plan"
        assert response.total_tokens == 77
        request_payload = mock_http.post.call_args.kwargs["json"]
        assert request_payload["model"] == "fugu-test"
        assert request_payload["tool_choice"] == "auto"
        assert request_payload["messages"][0]["role"] == "system"
        assert mock_http.post.call_args.kwargs["headers"]["Authorization"] == (
            "Bearer test-key"
        )

    def test_missing_sakana_key_is_loud(self, monkeypatch):
        monkeypatch.delenv("SAKANA_API_KEY", raising=False)
        client = SakanaFuguClient(_http_client=MagicMock(spec=httpx.Client))

        with pytest.raises(ValueError, match="SAKANA_API_KEY"):
            client.invoke([{"role": "user", "content": "hello"}])

    def test_sakana_files_logging_writes_request_response_and_trace(
        self,
        monkeypatch,
        tmp_path,
    ):
        monkeypatch.setenv("SAKANA_API_KEY", "test-key")
        run_dir = tmp_path / "run"
        mock_http = MagicMock(spec=httpx.Client)
        mock_http.post.return_value = httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "planning",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "write_candidate",
                                        "arguments": '{"filename":"c.json"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"total_tokens": 88},
            },
            request=httpx.Request("POST", "https://test.example.com/chat"),
        )
        client = SakanaFuguClient(
            model="fugu-test",
            endpoint="https://test.example.com/chat",
            llm_log_mode="files",
            run_dir=run_dir,
            activity_trace=True,
            _http_client=mock_http,
        )

        response = client.invoke_with_tools(
            [{"role": "user", "content": "select"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "write_candidate",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            log_label="leaf_0_cycle_0001",
        )

        assert response.total_tokens == 88
        request_paths = sorted((run_dir / "llm").glob("*_request.json"))
        response_paths = sorted((run_dir / "llm").glob("*_response.json"))
        assert len(request_paths) == 1
        assert len(response_paths) == 1
        request_payload = json.loads(request_paths[0].read_text(encoding="utf-8"))
        response_payload = json.loads(response_paths[0].read_text(encoding="utf-8"))
        assert request_payload["label"] == "leaf_0_cycle_0001"
        assert "Authorization" not in json.dumps(request_payload)
        assert response_payload["total_tokens"] == 88
        assert response_payload["tool_calls"][0]["function"]["name"] == (
            "write_candidate"
        )
        trace = (run_dir / "activity_trace.md").read_text(encoding="utf-8")
        assert "LLM invoke artifacts written for leaf_0_cycle_0001" in trace

    def test_sakana_artifact_stems_number_each_invoke_and_sanitize_labels(
        self,
        monkeypatch,
        tmp_path,
    ):
        """Each Sakana call gets the next stem number and a .json response."""
        monkeypatch.setenv("SAKANA_API_KEY", "test-key")
        run_dir = tmp_path / "run"
        mock_http = MagicMock(spec=httpx.Client)
        mock_http.post.side_effect = [
            _sakana_response("first reply"),
            _sakana_response("second reply"),
        ]
        client = SakanaFuguClient(
            model="fugu-test",
            endpoint="https://test.example.com/chat",
            llm_log_mode="files",
            run_dir=run_dir,
            _http_client=mock_http,
        )

        client.invoke([{"role": "user", "content": "one"}], log_label="leaf_0/cycle:0")
        client.invoke([{"role": "user", "content": "two"}], log_label="leaf_0/cycle:1")

        assert sorted(p.name for p in (run_dir / "llm").iterdir()) == [
            "invoke_0001_leaf_0_cycle_0_request.json",
            "invoke_0001_leaf_0_cycle_0_response.json",
            "invoke_0002_leaf_0_cycle_1_request.json",
            "invoke_0002_leaf_0_cycle_1_response.json",
        ]
        second = json.loads(
            (run_dir / "llm" / "invoke_0002_leaf_0_cycle_1_response.json").read_text(
                encoding="utf-8"
            )
        )
        assert second["label"] == "leaf_0/cycle:1"
        assert second["response"]["choices"][0]["message"]["content"] == "second reply"


class TestReadTimeoutConfig:
    """Read-timeout ceiling is a per-client default that callers can override."""

    def test_with_read_timeout_overrides_read_only(self):
        base = httpx.Timeout(connect=30.0, read=300.0, write=10.0, pool=5.0)
        out = _with_read_timeout(base, 1234.0)
        assert out.read == 1234.0
        assert out.connect == 30.0
        assert out.write == 10.0
        assert out.pool == 5.0

    def test_sakana_default_and_override(self):
        mock_http = MagicMock(spec=httpx.Client)
        assert SakanaFuguClient(_http_client=mock_http).read_timeout_sec == 1800.0
        assert (
            SakanaFuguClient(
                read_timeout_sec=900.0, _http_client=mock_http
            ).read_timeout_sec
            == 900.0
        )

    def test_codex_default_and_override(self):
        mock_http = MagicMock(spec=httpx.Client)
        assert OpenAICodexClient(_http_client=mock_http).read_timeout_sec == 300.0
        assert (
            OpenAICodexClient(
                read_timeout_sec=900.0, _http_client=mock_http
            ).read_timeout_sec
            == 900.0
        )

    def test_context_windows_drive_compaction_budgets(self):
        """Fugu's provider-verified 1M window derives the 900k budget; the
        Codex window is uncited so it keeps the 200k fail-safe."""
        from harness.turn_loop import compact_token_budget

        mock_http = MagicMock(spec=httpx.Client)
        fugu = SakanaFuguClient(_http_client=mock_http)
        assert fugu.context_window_tokens == 1_000_000
        assert (
            compact_token_budget(
                context_window_tokens=fugu.context_window_tokens,
                explicit_token_limit=None,
                headroom_frac=0.10,
            )
            == 900_000
        )

        codex = OpenAICodexClient(_http_client=mock_http)
        assert codex.context_window_tokens is None
        assert (
            compact_token_budget(
                context_window_tokens=codex.context_window_tokens,
                explicit_token_limit=None,
                headroom_frac=0.10,
            )
            == 200_000
        )

    def test_sakana_override_reaches_http_post(self, monkeypatch):
        monkeypatch.setenv("SAKANA_API_KEY", "test-key")
        mock_http = MagicMock(spec=httpx.Client)
        mock_http.post.return_value = httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"total_tokens": 1},
            },
            request=httpx.Request("POST", "https://test.example.com/chat"),
        )
        client = SakanaFuguClient(
            endpoint="https://test.example.com/chat",
            read_timeout_sec=912.0,
            _http_client=mock_http,
        )
        client.invoke([{"role": "user", "content": "hi"}])
        assert mock_http.post.call_args.kwargs["timeout"].read == 912.0


class _CountingDecisionClient:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def invoke(
        self,
        messages: list[dict],
        *,
        instructions: str | None = None,
        log_label: str | None = None,
    ) -> str:
        del messages, instructions, log_label
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        return "ok"

    def invoke_with_tools(
        self,
        messages: list[dict],
        *,
        tools: list[dict[str, object]],
        instructions: str | None = None,
        tool_choice: str | dict[str, object] | None = None,
        log_label: str | None = None,
    ) -> ToolCallResponse:
        del messages, tools, instructions, tool_choice, log_label
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        return ToolCallResponse(content="ok", tool_calls=(), total_tokens=1)


class TestRateLimitedDecisionClient:
    def test_rejects_nonpositive_concurrency(self) -> None:
        inner = _CountingDecisionClient()
        with pytest.raises(ValueError, match="max_concurrent"):
            RateLimitedDecisionClient(inner, max_concurrent=0)

    @pytest.mark.parametrize("value", (1.5, float("nan"), True))
    def test_rejects_noninteger_concurrency(self, value) -> None:
        inner = _CountingDecisionClient()
        with pytest.raises(ValueError, match="max_concurrent"):
            RateLimitedDecisionClient(inner, max_concurrent=value)

    def test_caps_concurrent_invoke_calls(self) -> None:
        inner = _CountingDecisionClient()
        client = RateLimitedDecisionClient(inner, max_concurrent=2)

        def invoke_once(index: int) -> str:
            return client.invoke([{"role": "user", "content": str(index)}])

        with ThreadPoolExecutor(max_workers=6) as executor:
            results = tuple(executor.map(invoke_once, range(6)))

        assert results == ("ok", "ok", "ok", "ok", "ok", "ok")
        assert inner.max_active <= 2

    def test_plain_and_native_calls_share_concurrency_budget(self) -> None:
        inner = _CountingDecisionClient()
        client = RateLimitedDecisionClient(inner, max_concurrent=2)

        def invoke_once(index: int) -> str:
            messages = [{"role": "user", "content": str(index)}]
            if index % 2 == 0:
                return client.invoke(messages)
            return client.invoke_with_tools(messages, tools=[]).content

        with ThreadPoolExecutor(max_workers=6) as executor:
            results = tuple(executor.map(invoke_once, range(6)))

        assert results == ("ok", "ok", "ok", "ok", "ok", "ok")
        assert inner.max_active <= 2


# --- Response parsing tests (M7) ---


class TestCollectSseText:
    def test_collects_delta_chunks_in_order(self):
        deltas = ["```python\n", "x = 1", "\n```"]
        resp = _codex_stream_response_from_deltas(deltas)

        result = _collect_sse_text(resp)

        assert result == ("".join(deltas), None)

    def test_invalid_data_line_raises(self):
        resp = httpx.Response(
            200,
            content="data: {not-json}\n\ndata: [DONE]\n",
            headers={"content-type": "text/event-stream"},
            request=_FAKE_CODEX_REQ,
        )

        with pytest.raises(json.JSONDecodeError):
            _collect_sse_text(resp)


# --- OpenAICodexClient tests (M7) ---


class TestOpenAICodexClient:
    def test_codex_client_none_mode_does_not_log_or_write(self, tmp_path, caplog):
        run_dir = tmp_path / "run"
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, _codex_stream_response("x = 1\n"))
        client = _make_codex_client(
            tmp_path,
            mock_http,
            llm_log_mode="none",
            run_dir=run_dir,
        )
        caplog.set_level(logging.INFO, logger="harness.decision_client")

        result = _invoke(client, "test observation")

        assert result == "x = 1\n"
        assert not (run_dir / "llm").exists()
        assert "Codex invoke start" not in caplog.text
        assert "Codex invoke done" not in caplog.text

    def test_codex_client_verbose_logs_start_and_done(self, tmp_path, caplog):
        run_dir = tmp_path / "run"
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, _codex_stream_response("x = 1\n"))
        client = _make_codex_client(
            tmp_path,
            mock_http,
            llm_log_mode="verbose",
            run_dir=run_dir,
        )
        caplog.set_level(logging.INFO, logger="harness.decision_client")

        result = _invoke(client, "test observation")

        assert result == "x = 1\n"
        assert (
            "Codex invoke start model=test-model mode=verbose messages=1" in caplog.text
        )
        assert "Codex invoke done model=test-model" in caplog.text
        assert "total_tokens=None" in caplog.text
        assert not (run_dir / "llm").exists()

    @pytest.mark.parametrize("terminal", ["response.completed", "response.done"])
    @pytest.mark.parametrize(
        "usage,expected_tokens",
        [
            ({"total_tokens": 77}, 77),
            ({"total_tokens": 0}, 0),
            (None, None),
            ({}, None),
            ({"total_tokens": None}, None),
            ({"total_tokens": True}, None),
            ({"total_tokens": -1}, None),
            ({"total_tokens": 1.5}, None),
            ({"total_tokens": "77"}, None),
            ("invalid usage", None),
            ([], None),
        ],
    )
    def test_codex_logs_terminal_usage_without_changing_text_or_retrying(
        self, tmp_path, caplog, terminal, usage, expected_tokens
    ):
        text = "successful reply\n"
        events = [
            {"type": "response.output_text.delta", "delta": text},
            {
                "type": terminal,
                "response": {"status": "completed", "usage": usage},
            },
        ]
        response = httpx.Response(
            200,
            content="".join(f"data: {json.dumps(event)}\n\n" for event in events),
            request=_FAKE_CODEX_REQ,
        )
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, response)
        run_dir = tmp_path / "run"
        client = _make_codex_client(
            tmp_path, mock_http, llm_log_mode="files", run_dir=run_dir
        )
        caplog.set_level(logging.INFO, logger="harness.decision_client")

        assert client.invoke([{"role": "user", "content": "test"}]) == text

        assert f"total_tokens={expected_tokens}" in caplog.text
        assert (next((run_dir / "llm").glob("*_response.txt"))).read_text() == text
        assert mock_http.send.call_count == 1
        assert response.is_closed

    def test_codex_client_auth_refresh_on_401(self, tmp_path):
        """401 triggers token refresh and retry."""
        from unittest.mock import patch

        new_jwt = _make_jwt({"chatgpt_account_id": "acct_refreshed"})

        # Auth refresh uses a separate httpx.Client in auth.py.
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(
            mock_http,
            [
                httpx.Response(
                    401, json={"error": "unauthorized"}, request=_FAKE_CODEX_REQ
                ),
                _codex_stream_response("x = 42\n"),
            ],
        )

        refresh_http = MagicMock(spec=httpx.Client)
        refresh_http.post.return_value = httpx.Response(
            200,
            json={
                "access_token": new_jwt,
                "refresh_token": "new_r",
                "expires_in": 3600,
            },
            request=_FAKE_TOKEN_REQ,
        )

        client = _make_codex_client(tmp_path, mock_http)

        with patch("harness.auth.httpx.Client", return_value=refresh_http):
            result = _invoke(client)

        assert result == "x = 42\n"
        assert mock_http.send.call_count == 2
        first, retry = mock_http.build_request.call_args_list
        assert first.kwargs["headers"]["Authorization"] != f"Bearer {new_jwt}"
        assert retry.kwargs["headers"]["Authorization"] == f"Bearer {new_jwt}"

    def test_codex_client_rate_limit_retry(self, tmp_path):
        """429 triggers sleep and retry."""
        from unittest.mock import patch

        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(
            mock_http,
            [
                httpx.Response(
                    429, json={"error": "rate_limited"}, request=_FAKE_CODEX_REQ
                ),
                _codex_stream_response("y = 1\n"),
            ],
        )
        client = _make_codex_client(tmp_path, mock_http)

        with patch("harness.decision_client.time.sleep") as mock_sleep:
            result = _invoke(client)

        assert result == "y = 1\n"
        assert mock_http.send.call_count == 2
        mock_sleep.assert_called_once()

    def test_codex_client_persistent_401_raises(self, tmp_path):
        """401 after refresh still 401 → non-retryable CodexAuthError."""
        from unittest.mock import patch

        from harness.decision_client import CodexAuthError

        new_jwt = _make_jwt({"chatgpt_account_id": "acct"})
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(
            mock_http,
            [
                httpx.Response(
                    401, json={"error": "unauthorized"}, request=_FAKE_CODEX_REQ
                ),
                httpx.Response(
                    401, json={"error": "unauthorized"}, request=_FAKE_CODEX_REQ
                ),
            ],
        )

        refresh_http = MagicMock(spec=httpx.Client)
        refresh_http.post.return_value = httpx.Response(
            200,
            json={"access_token": new_jwt, "refresh_token": "r", "expires_in": 3600},
            request=_FAKE_TOKEN_REQ,
        )

        client = _make_codex_client(tmp_path, mock_http)

        with (
            patch("harness.auth.httpx.Client", return_value=refresh_http),
            pytest.raises(CodexAuthError, match="rejecting after refresh"),
        ):
            _invoke(client)

    def test_codex_auth_error_is_not_retryable(self):
        """Codex parity: ``RefreshTokenFailed`` is in the non-retryable branch
        of ``is_retryable()`` (protocol/src/error.rs:170). Governor outage
        backoff must NOT activate on auth failures."""
        from harness.decision_client import CodexAuthError, TransientAPIError

        err = CodexAuthError("auth rejected after refresh")
        assert not isinstance(err, TransientAPIError)
        assert err.is_retryable() is False

    def test_codex_client_persistent_429_raises(self, tmp_path):
        """429 after one sleep+retry still 429 → CodexStreamError."""
        from unittest.mock import patch

        from harness.decision_client import CodexStreamError

        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(
            mock_http,
            [
                httpx.Response(
                    429, json={"error": "rate_limited"}, request=_FAKE_CODEX_REQ
                ),
                httpx.Response(
                    429, json={"error": "rate_limited"}, request=_FAKE_CODEX_REQ
                ),
            ],
        )
        client = _make_codex_client(tmp_path, mock_http)

        with (
            patch("harness.decision_client.time.sleep"),
            pytest.raises(CodexStreamError, match="rate-limited"),
        ):
            _invoke(client)

    def test_codex_client_sends_store_false(self, tmp_path):
        """Request body includes store: false."""
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, _codex_stream_response("x = 1\n"))
        client = _make_codex_client(tmp_path, mock_http)
        _invoke(client)

        call_kwargs = mock_http.build_request.call_args
        payload = call_kwargs.kwargs["json"]
        assert payload["store"] is False

    def test_codex_client_omits_reasoning_effort_by_default(self, tmp_path):
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, _codex_stream_response("x = 1\n"))
        client = _make_codex_client(tmp_path, mock_http)
        _invoke(client)

        payload = mock_http.build_request.call_args.kwargs["json"]
        assert "reasoning" not in payload

    def test_codex_client_sends_reasoning_effort(self, tmp_path):
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, _codex_stream_response("x = 1\n"))
        client = _make_codex_client(
            tmp_path,
            mock_http,
            reasoning_effort="xhigh",
        )
        _invoke(client)

        payload = mock_http.build_request.call_args.kwargs["json"]
        assert payload["reasoning"] == {"effort": "xhigh"}

    def test_codex_client_omits_account_header_when_missing(self, tmp_path):
        """chatgpt-account-id header is omitted when account_id is empty."""
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, _codex_stream_response("x = 1\n"))
        auth_file = _make_auth_file_no_account_id(tmp_path)
        client = OpenAICodexClient(
            model="test-model",
            endpoint="https://test.example.com/codex",
            auth_file=auth_file,
            _http_client=mock_http,
        )
        _invoke(client)

        call_kwargs = mock_http.build_request.call_args
        headers = call_kwargs.kwargs["headers"]
        assert "chatgpt-account-id" not in headers

    def test_codex_client_invoke_returns_text(self, tmp_path):
        """invoke() returns the assistant text content from the SSE stream."""
        text = 'I will call done.\n```tool_call\n{"name":"done","args":{}}\n```'
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, _codex_stream_response(text))
        client = _make_codex_client(tmp_path, mock_http)

        result = client.invoke([{"role": "user", "content": "begin cycle"}])

        assert result == text

    def test_codex_client_invoke_files_writes_request_and_response(self, tmp_path):
        text = (
            "I will search.\n"
            '```tool_call\n{"name":"search_archive","args":{"query":"compact"}}\n```'
        )
        run_dir = tmp_path / "run"
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, _codex_stream_response(text))
        client = _make_codex_client(
            tmp_path,
            mock_http,
            llm_log_mode="files",
            run_dir=run_dir,
            activity_trace=True,
        )

        result = client.invoke(
            [
                {"role": "system", "content": "system rules"},
                {"role": "user", "content": "## Previous run lessons\nL01. marker"},
            ],
            log_label="leaf_0/cycle:0000",
        )

        assert result == text
        request_paths = sorted((run_dir / "llm").glob("*_request.json"))
        response_paths = sorted((run_dir / "llm").glob("*_response.txt"))
        assert len(request_paths) == 1
        assert len(response_paths) == 1
        request = json.loads(request_paths[0].read_text(encoding="utf-8"))
        assert request["label"] == "leaf_0/cycle:0000"
        assert request["input"] == [
            {"role": "user", "content": "## Previous run lessons\nL01. marker"}
        ]
        assert "system rules" in request["instructions"]
        assert response_paths[0].read_text(encoding="utf-8") == text

        trace = (run_dir / "activity_trace.md").read_text(encoding="utf-8")
        assert "LLM invoke artifacts written for leaf_0/cycle:0000" in trace

    def test_codex_artifact_stems_number_each_invoke_and_sanitize_labels(
        self, tmp_path
    ):
        """Each Codex call gets the next stem number and a .txt response."""
        run_dir = tmp_path / "run"
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(
            mock_http,
            [
                _codex_stream_response("first reply"),
                _codex_stream_response("second reply"),
            ],
        )
        client = _make_codex_client(
            tmp_path,
            mock_http,
            llm_log_mode="files",
            run_dir=run_dir,
        )

        client.invoke([{"role": "user", "content": "one"}], log_label="leaf_0/cycle:0")
        client.invoke([{"role": "user", "content": "two"}], log_label="leaf_0/cycle:1")

        assert sorted(p.name for p in (run_dir / "llm").iterdir()) == [
            "invoke_0001_leaf_0_cycle_0_request.json",
            "invoke_0001_leaf_0_cycle_0_response.txt",
            "invoke_0002_leaf_0_cycle_1_request.json",
            "invoke_0002_leaf_0_cycle_1_response.txt",
        ]
        llm_dir = run_dir / "llm"
        assert (llm_dir / "invoke_0002_leaf_0_cycle_1_response.txt").read_text(
            encoding="utf-8"
        ) == "second reply"
        second_request = json.loads(
            (llm_dir / "invoke_0002_leaf_0_cycle_1_request.json").read_text(
                encoding="utf-8"
            )
        )
        assert second_request["label"] == "leaf_0/cycle:1"
        assert second_request["input"] == [{"role": "user", "content": "two"}]

    def test_codex_client_sets_per_request_stream_timeout(self, tmp_path):
        """httpx 0.28 sets per-request timeout via build_request, not send()."""
        text = '```tool_call\n{"name":"done","args":{}}\n```'
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, _codex_stream_response(text))
        client = _make_codex_client(tmp_path, mock_http)

        client.invoke([{"role": "user", "content": "begin cycle"}])

        timeout = mock_http.build_request.call_args.kwargs["timeout"]
        assert timeout.as_dict() == {
            "connect": 30.0,
            "read": 300.0,
            "write": 10.0,
            "pool": 5.0,
        }

    def test_codex_client_closes_manual_streaming_response(self, tmp_path):
        """client.send(..., stream=True) responses are closed after success."""
        text = '```tool_call\n{"name":"done","args":{}}\n```'
        response = _codex_manual_stream_response(text)
        assert response.is_closed is False
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, response)
        client = _make_codex_client(tmp_path, mock_http)

        result = client.invoke([{"role": "user", "content": "begin cycle"}])

        assert result == text
        assert response.is_closed is True

    def test_codex_client_folds_structured_system_text(self, tmp_path):
        text = '```tool_call\n{"name":"done","args":{}}\n```'
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, _codex_stream_response(text))
        client = _make_codex_client(tmp_path, mock_http)

        client.invoke(
            [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "system rules"}],
                },
                {"role": "user", "content": "begin cycle"},
            ]
        )

        payload = mock_http.build_request.call_args.kwargs["json"]
        assert "system rules" in payload["instructions"]
        assert payload["input"] == [{"role": "user", "content": "begin cycle"}]


class TestConnectionRetry:
    """ConnectError / ReadTimeout / stream-error retry with Codex parity.

    Constants under test (decision_client.py):
      * REQUEST_MAX_RETRIES = 4  → 5 total connect tries
      * STREAM_MAX_RETRIES  = 5  → 6 total stream-consume tries
      * Backoff: 200ms * 2^(n-1) * jitter(0.9..1.1)
    """

    def test_connect_error_retries_then_succeeds(self, tmp_path):
        """ConnectError on first attempt, success on second.

        With the new connect-retry layer, exactly one sleep happens between
        the failed first send and the successful second send.
        """
        from unittest.mock import patch

        mock_http = MagicMock(spec=httpx.Client)
        mock_http.build_request.side_effect = _fake_build_request
        mock_http.send.side_effect = [
            httpx.ConnectError("Connection refused"),
            _codex_stream_response("z = 99\n"),
        ]
        client = _make_codex_client(tmp_path, mock_http)

        with patch("harness.decision_client.time.sleep") as mock_sleep:
            result = _invoke(client)

        assert result == "z = 99\n"
        assert mock_http.send.call_count == 2
        assert mock_http.build_request.call_count == 2
        assert mock_sleep.call_count == 1
        # Backoff sample: ~200ms * jitter(0.9, 1.1) ∈ [0.18, 0.22] s
        delay = mock_sleep.call_args.args[0]
        assert 0.15 <= delay <= 0.25

    def test_connect_error_exhausted_raises_codex_connect_error(self, tmp_path):
        """All 5 request attempts fail → CodexConnectError (IS-A TransientAPIError)."""
        from unittest.mock import patch

        from harness.decision_client import (
            REQUEST_MAX_RETRIES,
            CodexConnectError,
        )

        mock_http = MagicMock(spec=httpx.Client)
        mock_http.build_request.side_effect = _fake_build_request
        mock_http.send.side_effect = httpx.ConnectError("Connection refused")
        client = _make_codex_client(tmp_path, mock_http)

        with (
            patch("harness.decision_client.time.sleep"),
            pytest.raises(
                CodexConnectError,
                match=(
                    f"Request transport failed after {REQUEST_MAX_RETRIES + 1} attempts"
                ),
            ) as excinfo,
        ):
            _invoke(client)

        assert isinstance(excinfo.value, TransientAPIError)
        assert excinfo.value.is_retryable() is True
        assert mock_http.send.call_count == REQUEST_MAX_RETRIES + 1
        assert mock_http.build_request.call_count == REQUEST_MAX_RETRIES + 1

    def test_dns_failure_classified_separately(self, tmp_path):
        """gai_strerror text → CodexDNSError, distinct from CodexConnectError
        so the outage-backoff layer can correlate with local network state."""
        from unittest.mock import patch

        from harness.decision_client import CodexDNSError

        mock_http = MagicMock(spec=httpx.Client)
        mock_http.build_request.side_effect = _fake_build_request
        mock_http.send.side_effect = httpx.ConnectError(
            "[Errno 8] nodename nor servname provided, or not known"
        )
        client = _make_codex_client(tmp_path, mock_http)

        with (
            patch("harness.decision_client.time.sleep"),
            pytest.raises(CodexDNSError),
        ):
            _invoke(client)

    def test_read_timeout_retried_at_stream_layer(self, tmp_path):
        """ReadTimeout during stream consume is retryable via STREAM_MAX_RETRIES.

        The first request reaches HTTP 200, then ``iter_lines`` times out
        waiting for the next SSE chunk. That is a stream-level retry, not a
        request-send retry.
        """
        from unittest.mock import patch

        timeout_response = httpx.Response(
            200,
            stream=_ReadTimeoutStream(),
            headers={"content-type": "text/event-stream"},
            request=_FAKE_CODEX_REQ,
        )
        mock_http = MagicMock(spec=httpx.Client)
        mock_http.build_request.side_effect = _fake_build_request
        mock_http.send.side_effect = [
            timeout_response,
            _codex_stream_response("a = 1\n"),
        ]
        client = _make_codex_client(tmp_path, mock_http)

        with patch("harness.decision_client.time.sleep"):
            result = _invoke(client)

        assert result == "a = 1\n"
        assert timeout_response.is_closed is True

    def test_write_timeout_retried_at_request_layer(self, tmp_path):
        """WriteTimeout before a response is a retryable request transport error."""
        from unittest.mock import patch

        mock_http = MagicMock(spec=httpx.Client)
        mock_http.build_request.side_effect = _fake_build_request
        mock_http.send.side_effect = [
            httpx.WriteTimeout("Write timed out"),
            _codex_stream_response("w = 4\n"),
        ]
        client = _make_codex_client(tmp_path, mock_http)

        with patch("harness.decision_client.time.sleep") as mock_sleep:
            result = _invoke(client)

        assert result == "w = 4\n"
        assert mock_http.send.call_count == 2
        assert mock_http.build_request.call_count == 2
        assert mock_sleep.call_count == 1

    def test_stream_remote_protocol_error_retried(self, tmp_path):
        """Mid-stream peer-closed (RemoteProtocolError) retries via STREAM_MAX_RETRIES.

        This is the cycle-58 live failure mode: HTTP 200, then Codex peer-closed
        the SSE stream. The OLD harness propagated it as ``llm_invoke_failed``;
        the new layer retries inside ``_call_with_retry``.
        """
        from unittest.mock import patch

        mock_http = MagicMock(spec=httpx.Client)
        mock_http.build_request.side_effect = _fake_build_request
        mock_http.send.side_effect = [
            httpx.RemoteProtocolError(
                "peer closed connection without sending complete message body"
            ),
            _codex_stream_response("b = 2\n"),
        ]
        client = _make_codex_client(tmp_path, mock_http)

        with patch("harness.decision_client.time.sleep"):
            result = _invoke(client)

        assert result == "b = 2\n"

    def test_empty_stream_retried(self, tmp_path):
        """``_require_sse_text`` raising on empty content triggers stream-retry."""
        from unittest.mock import patch

        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(
            mock_http,
            [
                _codex_stream_response(""),  # SSE with empty delta
                _codex_stream_response("c = 3\n"),
            ],
        )
        client = _make_codex_client(tmp_path, mock_http)

        with patch("harness.decision_client.time.sleep"):
            result = _invoke(client)

        assert result == "c = 3\n"

    def test_empty_stream_retry_closes_failed_and_success_responses(self, tmp_path):
        """Every manual streaming response is closed across retry attempts."""
        from unittest.mock import patch

        first = _codex_manual_stream_response("")
        second = _codex_manual_stream_response("c = 3\n")
        mock_http = MagicMock(spec=httpx.Client)
        _wire_streaming_http(mock_http, [first, second])
        client = _make_codex_client(tmp_path, mock_http)

        with patch("harness.decision_client.time.sleep"):
            result = _invoke(client)

        assert result == "c = 3\n"
        assert first.is_closed is True
        assert second.is_closed is True

    def test_stream_exhausted_raises_codex_stream_error(self, tmp_path):
        """All STREAM_MAX_RETRIES+1 stream consumes fail → CodexStreamError."""
        from unittest.mock import patch

        from harness.decision_client import (
            STREAM_MAX_RETRIES,
            CodexStreamError,
        )

        mock_http = MagicMock(spec=httpx.Client)
        mock_http.build_request.side_effect = _fake_build_request
        mock_http.send.side_effect = httpx.RemoteProtocolError(
            "peer closed connection without sending complete message body"
        )
        client = _make_codex_client(tmp_path, mock_http)

        with (
            patch("harness.decision_client.time.sleep"),
            pytest.raises(CodexStreamError, match="Stream failed after") as excinfo,
        ):
            _invoke(client)

        assert isinstance(excinfo.value, TransientAPIError)
        assert excinfo.value.is_retryable() is True
        assert mock_http.send.call_count == STREAM_MAX_RETRIES + 1

    def test_no_dead_latency_on_final_attempt(self, tmp_path):
        """Final failed attempt does NOT sleep before raising.

        REQUEST_MAX_RETRIES + 1 = 5 attempts → exactly 4 sleeps (between
        each attempt; never after the last failure).
        """
        from unittest.mock import patch

        from harness.decision_client import REQUEST_MAX_RETRIES

        mock_http = MagicMock(spec=httpx.Client)
        mock_http.build_request.side_effect = _fake_build_request
        mock_http.send.side_effect = httpx.ConnectError("Connection refused")
        client = _make_codex_client(tmp_path, mock_http)

        with (
            patch("harness.decision_client.time.sleep") as mock_sleep,
            pytest.raises(TransientAPIError),
        ):
            _invoke(client)

        assert mock_sleep.call_count == REQUEST_MAX_RETRIES
        # Delays must be exponential and bounded by jitter (0.9..1.1).
        delays = [call.args[0] for call in mock_sleep.call_args_list]
        for n, delay in enumerate(delays, start=1):
            expected = 0.200 * (2 ** (n - 1))
            assert 0.9 * expected <= delay <= 1.1 * expected, (n, delay, expected)

    def test_connect_error_during_401_retry_raises_transient(self, tmp_path):
        """ConnectError during 401-refresh retry raises CodexConnectError."""
        from unittest.mock import patch

        from harness.decision_client import REQUEST_MAX_RETRIES, CodexConnectError

        new_jwt = _make_jwt({"chatgpt_account_id": "acct_refreshed"})
        mock_http = MagicMock(spec=httpx.Client)
        mock_http.build_request.side_effect = _fake_build_request
        # First send returns 401. The 401-refresh path triggers another send,
        # which then exhausts the full REQUEST_MAX_RETRIES+1 connect budget.
        mock_http.send.side_effect = [
            httpx.Response(
                401, json={"error": "unauthorized"}, request=_FAKE_CODEX_REQ
            ),
        ] + [httpx.ConnectError("Connection refused")] * (REQUEST_MAX_RETRIES + 1)

        refresh_http = MagicMock(spec=httpx.Client)
        refresh_http.post.return_value = httpx.Response(
            200,
            json={
                "access_token": new_jwt,
                "refresh_token": "new_r",
                "expires_in": 3600,
            },
            request=_FAKE_TOKEN_REQ,
        )
        client = _make_codex_client(tmp_path, mock_http)

        with (
            patch("harness.auth.httpx.Client", return_value=refresh_http),
            patch("harness.decision_client.time.sleep"),
            pytest.raises(
                CodexConnectError, match="Request transport failed"
            ) as excinfo,
        ):
            _invoke(client)
        assert isinstance(excinfo.value, TransientAPIError)

    def test_connect_error_during_429_retry_raises_transient(self, tmp_path):
        """ConnectError during 429 retry raises CodexConnectError."""
        from unittest.mock import patch

        from harness.decision_client import REQUEST_MAX_RETRIES, CodexConnectError

        mock_http = MagicMock(spec=httpx.Client)
        mock_http.build_request.side_effect = _fake_build_request
        mock_http.send.side_effect = [
            httpx.Response(
                429, json={"error": "rate_limited"}, request=_FAKE_CODEX_REQ
            ),
        ] + [httpx.ConnectError("Connection refused")] * (REQUEST_MAX_RETRIES + 1)
        client = _make_codex_client(tmp_path, mock_http)

        with (
            patch("harness.decision_client.time.sleep"),
            pytest.raises(
                CodexConnectError, match="Request transport failed"
            ) as excinfo,
        ):
            _invoke(client)
        assert isinstance(excinfo.value, TransientAPIError)
