"""DecisionClient Protocol + concrete implementations.

The multi-turn loop uses :py:meth:`DecisionClient.invoke` (and
:py:meth:`ToolCallingDecisionClient.invoke_with_tools` for native tool
calls). :class:`FileClient` remains the deterministic file-backed client
for governor ``--decision-client=file`` and analysis scripts.

OAuth-proxy compatibility: the ChatGPT subscription proxy at
``https://chatgpt.com/backend-api/codex/responses`` does not implement the
public Responses ``tools=`` parameter, so the multi-turn loop carries the
ReAct ``tool_call`` / ``tool_result`` blocks inside the message text. This
client therefore concatenates messages into the single ``input`` field the
proxy accepts and streams the response back via SSE.

Internal deps: harness.types, harness.auth
External deps: pathlib, httpx, re, time, logging
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Protocol, runtime_checkable

import httpx

from harness.activity_trace import append_activity
from harness.auth import (
    _AUTH_FILE,
    AuthRefreshError,
    CodexCredentials,
    ensure_fresh_token,
    load_codex_credentials,
)
from harness.types import (
    LlmLogMode,
    ReasoningEffort,
)

log = logging.getLogger(__name__)

_CODEX_ENDPOINT: Final = "https://chatgpt.com/backend-api/codex/responses"
DEFAULT_CODEX_MODEL: Final = "gpt-5.5"
P1_BROKER_MODEL: Final = "gpt-6.2-sol"
P1_BROKER_REASONING_EFFORT: Final = "high"
_CREDENTIAL_LOCK = threading.Lock()

# Retry budgets — Codex CLI parity (model-provider-info/src/lib.rs:26-28).
# Both counts are "retries AFTER the initial attempt"; total tries = N + 1.
REQUEST_MAX_RETRIES: Final = 4
STREAM_MAX_RETRIES: Final = 5

# httpx Timeout layout — Codex parity (stream_idle_timeout_ms = 300_000).
# ``read`` is the per-stream-event idle ceiling; if Codex sends HTTP 200 and
# then stops streaming events, ``iter_lines`` raises ReadTimeout after 300s
# and we fall into the stream-retry branch instead of hanging forever.
_CLIENT_TIMEOUT: Final = httpx.Timeout(connect=30.0, read=300.0, write=10.0, pool=5.0)

# Fugu (esp. fugu-ultra) runs extended server-side agent coordination and
# returns it in a single NON-streaming response, so the whole answer must
# arrive within one ``read`` window. The 300s Codex ceiling cuts ultra off
# mid-coordination (-> ReadTimeout -> wasted retry), so Sakana gets a longer
# read. Sakana-scoped: the Codex client keeps its 300s parity value.
_SAKANA_TIMEOUT: Final = httpx.Timeout(connect=30.0, read=1800.0, write=30.0, pool=5.0)


def _with_read_timeout(
    base: httpx.Timeout, read_timeout_sec: float | None
) -> httpx.Timeout:
    """``base`` unchanged, or a copy with its ``read`` ceiling overridden.

    Lets a caller tune the read window per run (e.g. fugu-ultra's extended
    coordination) without editing module constants; ``None`` keeps the
    client's default ceiling.
    """
    if read_timeout_sec is None:
        return base
    return httpx.Timeout(
        connect=base.connect,
        read=read_timeout_sec,
        write=base.write,
        pool=base.pool,
    )


# Codex util::backoff: 200ms * 2^(attempt-1) * jitter(0.9..1.1).
_BACKOFF_INITIAL_MS: Final = 200
_BACKOFF_FACTOR: Final = 2.0
_RATE_LIMIT_SLEEP: Final = 5.0
_DEFAULT_INSTRUCTIONS: Final = (
    "You are an autonomous research assistant. Respond using the tool "
    "protocol declared in the user message; do not invent new tools."
)
_SAKANA_ENDPOINT: Final = "https://api.sakana.ai/v1/chat/completions"
DEFAULT_FUGU_MODEL: Final = "fugu-ultra"


def _close_response(resp: httpx.Response | None) -> None:
    if resp is None:
        return
    resp.close()


def _backoff_delay(attempt: int) -> float:
    """Codex CLI's util::backoff (codex-rs/core/src/util.rs:88).

    Yields 0.2s, 0.4s, 0.8s, 1.6s, 3.2s, ... seconds for attempt = 1, 2, ...
    """
    exp = _BACKOFF_FACTOR ** max(attempt - 1, 0)
    base_ms = _BACKOFF_INITIAL_MS * exp
    jitter = random.uniform(0.9, 1.1)
    return (base_ms * jitter) / 1000.0


class TransientAPIError(Exception):
    """Retryable infrastructure/protocol failure (network/stream/5xx).

    Governor catches this and applies outage-level backoff (no script
    failure penalty). Subclasses refine the cause for telemetry.
    """

    def is_retryable(self) -> bool:
        return True


class CodexConnectError(TransientAPIError):
    """TCP refused / connect-timeout / DNS — request never reached server."""


class CodexDNSError(CodexConnectError):
    """gai_strerror: hostname could not be resolved (host-side network)."""


class CodexStreamError(TransientAPIError):
    """SSE stream failed mid-read (peer-closed, empty content, idle timeout)."""


class _UnsuccessfulStreamError(CodexStreamError):
    """A streamed response has no successful terminal state; retry consumption."""


class CodexAuthError(Exception):
    """OAuth still rejecting after a forced refresh — non-retryable.

    Codex protocol parity: ``CodexErr::RefreshTokenFailed`` lives in the
    NOT-retryable branch of ``is_retryable()`` (protocol/src/error.rs:170).
    """

    def is_retryable(self) -> bool:
        return False


def _classify_connect_error(exc: Exception) -> type[CodexConnectError]:
    """DNS failures look different from TCP refused/timeout — split them
    so the outage-backoff layer can log a distinct error_type and the
    operator can correlate with local network state."""
    msg = str(exc).lower()
    if (
        "nodename nor servname provided" in msg
        or "name or service not known" in msg
        or "temporary failure in name resolution" in msg
    ):
        return CodexDNSError
    return CodexConnectError


_INVOKE_LOG_LABEL_SAFE_RE: Final = re.compile(r"[^A-Za-z0-9_.-]+")


@runtime_checkable
class DecisionClient(Protocol):
    """Abstract interface for LLM round-trips."""

    def invoke(
        self,
        messages: list[dict],
        *,
        instructions: str | None = None,
        log_label: str | None = None,
    ) -> str: ...


class FileClient:
    """Deterministic dev/test client backed by a script on disk.

    ``invoke`` returns the file's contents verbatim — useful for
    deterministic turn-loop tests that need a scripted assistant
    response without hitting the network.
    """

    __slots__ = ("_script_path",)

    def __init__(self, script_path: Path) -> None:
        self._script_path = script_path

    @property
    def script_path(self) -> Path:
        return self._script_path

    @property
    def context_window_tokens(self) -> int | None:
        return None

    def invoke(
        self,
        messages: list[dict],
        *,
        instructions: str | None = None,
        log_label: str | None = None,
    ) -> str:
        del messages, instructions, log_label
        return self._script_path.read_text()

    def invoke_with_tools(
        self,
        messages: list[dict],
        *,
        tools: list[dict[str, object]],
        instructions: str | None = None,
        tool_choice: str | dict[str, object] | None = None,
        log_label: str | None = None,
    ) -> ToolCallResponse:
        """Return scripted OpenAI-compatible tool calls for conductor tests."""
        del messages, tools, instructions, tool_choice, log_label
        source = self._script_path.read_text()
        try:
            payload = json.loads(source)
        except json.JSONDecodeError:
            return ToolCallResponse(content=source, tool_calls=(), total_tokens=None)
        if not isinstance(payload, dict):
            raise TypeError("tool script must be a JSON object")
        content_raw = payload.get("content", "")
        content = content_raw if isinstance(content_raw, str) else ""
        total_tokens = _parse_total_tokens(payload.get("usage"))
        return ToolCallResponse(
            content=content,
            tool_calls=_parse_tool_calls(payload.get("tool_calls")),
            total_tokens=total_tokens,
        )


@dataclass(frozen=True)
class ToolCallMessage:
    """One OpenAI-compatible assistant tool call."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolCallResponse:
    """Structured response from a tool-capable chat completion."""

    content: str
    tool_calls: tuple[ToolCallMessage, ...]
    total_tokens: int | None


@runtime_checkable
class ToolCallingDecisionClient(DecisionClient, Protocol):
    """Decision client extension for native chat-completion tool calls."""

    def invoke_with_tools(
        self,
        messages: list[dict],
        *,
        tools: list[dict[str, object]],
        instructions: str | None = None,
        tool_choice: str | dict[str, object] | None = None,
        log_label: str | None = None,
    ) -> ToolCallResponse: ...


class RateLimitedDecisionClient:
    """Limit concurrent calls to an underlying :class:`DecisionClient`.

    The limit is enforced at both synchronous invocation boundaries, so async
    guide calls running in worker threads, synchronous distillation calls, and
    native tool-calling turns share the same budget.
    """

    __slots__ = ("_inner", "_max_concurrent", "_semaphore")

    def __init__(self, inner: DecisionClient, *, max_concurrent: int) -> None:
        if (
            isinstance(max_concurrent, bool)
            or not isinstance(max_concurrent, int)
            or max_concurrent <= 0
        ):
            raise ValueError(
                f"max_concurrent must be a positive integer; got {max_concurrent!r}"
            )
        self._inner = inner
        self._max_concurrent = max_concurrent
        self._semaphore = threading.BoundedSemaphore(max_concurrent)

    @property
    def inner(self) -> DecisionClient:
        return self._inner

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def context_window_tokens(self) -> int | None:
        return getattr(self._inner, "context_window_tokens", None)

    def invoke(
        self,
        messages: list[dict],
        *,
        instructions: str | None = None,
        log_label: str | None = None,
    ) -> str:
        self._semaphore.acquire()
        try:
            return self._inner.invoke(
                messages,
                instructions=instructions,
                log_label=log_label,
            )
        finally:
            self._semaphore.release()

    def invoke_with_tools(
        self,
        messages: list[dict],
        *,
        tools: list[dict[str, object]],
        instructions: str | None = None,
        tool_choice: str | dict[str, object] | None = None,
        log_label: str | None = None,
    ) -> ToolCallResponse:
        inner = self._inner
        if not isinstance(inner, ToolCallingDecisionClient):
            raise TypeError(
                "underlying decision client does not support native tool calls"
            )
        self._semaphore.acquire()
        try:
            return inner.invoke_with_tools(
                messages,
                tools=tools,
                instructions=instructions,
                tool_choice=tool_choice,
                log_label=log_label,
            )
        finally:
            self._semaphore.release()

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if callable(close):
            close()


def unwrap_decision_client(client: DecisionClient) -> DecisionClient:
    """Return the provider behind any rate-limiting wrappers."""
    while isinstance(client, RateLimitedDecisionClient):
        client = client.inner
    return client


def _dict_field(payload: dict[str, object], key: str) -> dict[str, object]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise TypeError(f"{key} must be an object")
    return value


def _list_field(payload: dict[str, object], key: str) -> list[object]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise TypeError(f"{key} must be a list")
    return value


def _safe_invoke_log_label(label: str) -> str:
    safe = _INVOKE_LOG_LABEL_SAFE_RE.sub("_", label).strip("._")
    return safe or "invoke"


class _ProviderHttpClient:
    """Transport and artifact plumbing shared by the live provider clients.

    Owns the model identity, the persistent ``httpx.Client`` and the
    ``httpx.Timeout`` applied to its requests (only the read leg is
    caller-overridable, via ``read_timeout_sec``), and the ``<run_dir>/llm``
    artifact sink: the stem counter, the activity-trace gate, and the run dir
    that ``llm_log_mode='files'`` / ``activity_trace`` require. Subclasses own
    endpoint, auth, and wire shape.

    Deliberately NOT a complete ``DecisionClient``: ``invoke`` and
    ``context_window_tokens`` stay on the subclasses, the latter because a
    window must be a documented per-provider figure and never a guess (Sakana
    1M cited, Codex ``None`` -> 200k fail-safe). A third provider added here
    must declare its own; ``governor._decision_context_window_tokens`` gates on
    a concrete-class allowlist and would otherwise silently hand it the
    fail-safe budget.

    ``_next_invoke_artifact_paths`` reserves the numbered ``invoke_NNNN_*``
    pair written by the live ``invoke`` / ``invoke_with_tools`` paths.

    Design note: HARNESS_RELIABILITY_PATCH_PLAN.md P1 called for a composed
    ``LlmArtifactLogger`` rather than a base class. Inheritance was chosen
    instead because both subclasses drive ``_http_client`` directly
    (``post`` / ``build_request`` / ``send``), so a wrapper owning it would be
    a pass-through layer; the artifact half alone did not justify a second
    collaborator. Revisit if a provider ever needs the sink without the
    transport.
    """

    __slots__ = (
        "_model",
        "_http_client",
        "_timeout",
        "_llm_log_mode",
        "_run_dir",
        "_activity_trace",
        "_invoke_log_counter",
    )

    def __init__(
        self,
        *,
        model: str,
        http_client: httpx.Client | None,
        base_timeout: httpx.Timeout,
        read_timeout_sec: float | None,
        llm_log_mode: LlmLogMode,
        run_dir: Path | None,
        activity_trace: bool,
    ) -> None:
        if (llm_log_mode == "files" or activity_trace) and run_dir is None:
            raise ValueError(
                "run_dir is required when llm_log_mode='files' or activity_trace=True"
            )
        self._model = model
        self._timeout: httpx.Timeout = _with_read_timeout(
            base_timeout, read_timeout_sec
        )
        self._llm_log_mode = llm_log_mode
        self._run_dir = run_dir
        self._activity_trace = activity_trace
        self._invoke_log_counter = 0
        self._http_client: httpx.Client = (
            http_client if http_client is not None else httpx.Client()
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def read_timeout_sec(self) -> float | None:
        return self._timeout.read

    def close(self) -> None:
        self._http_client.close()

    def __del__(self) -> None:
        try:
            self._http_client.close()
        except Exception:
            pass

    def _require_run_dir(self) -> Path:
        if self._run_dir is None:
            raise ValueError("run_dir is required for file artifacts")
        return self._run_dir

    def _trace_activity(self, title: str, lines: tuple[str, ...] = ()) -> None:
        if self._activity_trace:
            append_activity(self._require_run_dir(), title, lines)

    def _llm_dir(self) -> Path:
        llm_dir = self._require_run_dir() / "llm"
        llm_dir.mkdir(parents=True, exist_ok=True)
        return llm_dir

    def _next_invoke_artifact_paths(
        self, label: str, *, response_suffix: str
    ) -> tuple[Path, Path]:
        """Reserve the ``(request, response)`` paths for the next invocation.

        Advances the per-client counter and creates ``<run_dir>/llm``. The
        response path is only reserved: the caller writes it once the provider
        replies, which is why its suffix varies by provider (Sakana stores a
        decoded JSON envelope, Codex the raw streamed text).
        """
        self._invoke_log_counter += 1
        safe_label = _safe_invoke_log_label(label)
        stem = f"invoke_{self._invoke_log_counter:04d}_{safe_label}"
        llm_dir = self._llm_dir()
        return (
            llm_dir / f"{stem}_request.json",
            llm_dir / f"{stem}_response{response_suffix}",
        )


class SakanaFuguClient(_ProviderHttpClient):
    """OpenAI-compatible Sakana chat-completions client for Fugu models.

    Endpoint: ``https://api.sakana.ai/v1/chat/completions``.
    Auth: ``SAKANA_API_KEY`` bearer token.
    Error handling: transport errors and 5xx/429 retry with the same bounded
    exponential backoff used by the Codex client; other HTTP errors are loud.
    """

    __slots__ = (
        "_api_key_env",
        "_endpoint",
    )

    def __init__(
        self,
        model: str = DEFAULT_FUGU_MODEL,
        *,
        endpoint: str = _SAKANA_ENDPOINT,
        api_key_env: str = "SAKANA_API_KEY",
        llm_log_mode: LlmLogMode = "none",
        run_dir: Path | None = None,
        activity_trace: bool = False,
        read_timeout_sec: float | None = None,
        _http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            model=model,
            http_client=_http_client,
            base_timeout=_SAKANA_TIMEOUT,
            read_timeout_sec=read_timeout_sec,
            llm_log_mode=llm_log_mode,
            run_dir=run_dir,
            activity_trace=activity_trace,
        )
        self._endpoint = endpoint
        self._api_key_env = api_key_env

    @property
    def context_window_tokens(self) -> int | None:
        # Provider-verified: the Sakana Fugu beta announcement (2026-05-12,
        # sakana.ai/fugu-beta) states BOTH variants ship "with 1M context
        # windows and 128k max output tokens". With the default 10% headroom
        # this derives the operator-specified 900k compaction budget
        # (HARNESS_RELIABILITY_PATCH_PLAN P4).
        return 1_000_000

    def invoke(
        self,
        messages: list[dict],
        *,
        instructions: str | None = None,
        log_label: str | None = None,
    ) -> str:
        response = self.invoke_with_tools(
            messages,
            tools=[],
            instructions=instructions,
            tool_choice=None,
            log_label=log_label,
        )
        return response.content

    def invoke_with_tools(
        self,
        messages: list[dict],
        *,
        tools: list[dict[str, object]],
        instructions: str | None = None,
        tool_choice: str | dict[str, object] | None = None,
        log_label: str | None = None,
    ) -> ToolCallResponse:
        label = log_label or "invoke"
        t0 = time.monotonic()
        payload = self._chat_completion(
            messages=messages,
            instructions=instructions,
            tools=tools,
            tool_choice=tool_choice,
            log_label=label,
        )
        choices = _list_field(payload, "choices")
        if not choices:
            raise ValueError("Sakana returned no choices")
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise TypeError("Sakana choice must be an object")
        message = _dict_field(first_choice, "message")
        content_raw = message.get("content", "")
        content = content_raw if isinstance(content_raw, str) else ""
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        total_tokens = _parse_total_tokens(payload.get("usage"))
        latency_ms = int((time.monotonic() - t0) * 1000)
        if self._llm_log_mode != "none":
            log.info(
                "Sakana %s done model=%s latency_ms=%d tool_calls=%d total_tokens=%s",
                label,
                self._model,
                latency_ms,
                len(tool_calls),
                total_tokens,
            )
        self._trace_activity(
            f"Ran live Sakana {label}",
            (
                f"model={self._model}",
                f"tool_calls={len(tool_calls)}",
                f"total_tokens={total_tokens}",
                f"latency_ms={latency_ms}",
            ),
        )
        return ToolCallResponse(
            content=content,
            tool_calls=tool_calls,
            total_tokens=total_tokens,
        )

    def _chat_completion(
        self,
        *,
        messages: list[dict],
        instructions: str | None,
        tools: list[dict[str, object]],
        tool_choice: str | dict[str, object] | None,
        log_label: str,
    ) -> dict[str, object]:
        api_key = os.environ.get(self._api_key_env)
        if not api_key:
            raise ValueError(f"{self._api_key_env} is required for SakanaFuguClient")
        chat_messages = _chat_messages_with_instructions(messages, instructions)
        payload: dict[str, object] = {
            "model": self._model,
            "messages": chat_messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        artifact_paths = (
            self._write_chat_request_artifact(
                label=log_label,
                request_payload=payload,
            )
            if self._llm_log_mode == "files"
            else None
        )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        last_err: Exception | None = None
        for attempt in range(REQUEST_MAX_RETRIES + 1):
            try:
                response = self._http_client.post(
                    self._endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self._timeout,
                )
                if response.status_code == 429 or 500 <= response.status_code < 600:
                    if attempt < REQUEST_MAX_RETRIES:
                        delay = _backoff_delay(attempt + 1)
                        log.warning(
                            "Sakana %d (attempt %d/%d). Retrying in %.2fs...",
                            response.status_code,
                            attempt + 1,
                            REQUEST_MAX_RETRIES + 1,
                            delay,
                        )
                        time.sleep(delay)
                        continue
                    raise CodexStreamError(
                        f"Sakana {response.status_code} after "
                        f"{REQUEST_MAX_RETRIES + 1} attempts"
                    )
                response.raise_for_status()
                decoded: object = response.json()
                if not isinstance(decoded, dict):
                    raise TypeError("Sakana response must be a JSON object")
                if artifact_paths is not None:
                    artifact_paths[1].write_text(
                        json.dumps(
                            {
                                "label": log_label,
                                "model": self._model,
                                "response": decoded,
                                "total_tokens": _parse_total_tokens(
                                    decoded.get("usage")
                                ),
                                "tool_calls": _tool_calls_payload(decoded),
                            },
                            indent=2,
                            sort_keys=True,
                        ),
                        encoding="utf-8",
                    )
                    self._trace_activity(
                        f"LLM invoke artifacts written for {log_label}",
                        (
                            f"request={artifact_paths[0]}",
                            f"response={artifact_paths[1]}",
                        ),
                    )
                return decoded
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_err = exc
                if attempt < REQUEST_MAX_RETRIES:
                    delay = _backoff_delay(attempt + 1)
                    log.warning(
                        "Sakana transport error (attempt %d/%d): %s. "
                        "Retrying in %.2fs...",
                        attempt + 1,
                        REQUEST_MAX_RETRIES + 1,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                err_cls = _classify_connect_error(exc)
                raise err_cls(
                    f"Sakana transport failed after "
                    f"{REQUEST_MAX_RETRIES + 1} attempts: {exc}"
                ) from exc
        raise CodexConnectError(
            f"Sakana retry loop exhausted: {last_err}"
        ) from last_err

    def _write_chat_request_artifact(
        self,
        *,
        label: str,
        request_payload: dict[str, object],
    ) -> tuple[Path, Path]:
        request_path, response_path = self._next_invoke_artifact_paths(
            label, response_suffix=".json"
        )
        request_path.write_text(
            json.dumps(
                {
                    "label": label,
                    "model": self._model,
                    "request": request_payload,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return request_path, response_path


def _collect_sse_text(resp: httpx.Response) -> tuple[str, int | None]:
    """Collect successful text and an optional provider-reported token total."""
    collected: list[str] = []
    completed = False
    total_tokens: int | None = None
    for line in resp.iter_lines():
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            completed = True
            break
        event = json.loads(payload)
        event_type = event.get("type")
        if event_type in ("error", "response.failed", "response.incomplete"):
            raise _UnsuccessfulStreamError(f"Codex stream ended with {event_type}")
        if event_type in ("response.completed", "response.done"):
            response = event.get("response", {})
            status = response.get("status") if isinstance(response, dict) else None
            if status not in (None, "completed"):
                raise _UnsuccessfulStreamError(
                    f"Codex terminal response status: {status}"
                )
            usage = response.get("usage") if isinstance(response, dict) else None
            total = usage.get("total_tokens") if isinstance(usage, dict) else None
            if type(total) is int and total >= 0:
                total_tokens = total
            completed = True
            break
        if event_type == "response.output_text.delta":
            delta = event["delta"]
            if not isinstance(delta, str):
                raise TypeError("Codex SSE delta must be a string")
            collected.append(delta)
    if not completed:
        raise _UnsuccessfulStreamError(
            "Codex stream ended without a successful terminal event"
        )
    return "".join(collected), total_tokens


def _require_sse_text(resp: httpx.Response) -> tuple[str, int | None]:
    content, total_tokens = _collect_sse_text(resp)
    if not content:
        raise ValueError("Codex returned empty streaming response")
    return content, total_tokens


class OpenAICodexClient(_ProviderHttpClient):
    """Codex Responses API client over the ChatGPT subscription OAuth.

    Endpoint: ``https://chatgpt.com/backend-api/codex/responses``
    Auth: PKCE OAuth tokens at ``~/.harness/auth.json``.
    Error handling: 401/403 → refresh + retry once; 429 → sleep + retry once.
    Connection: reuses one persistent ``httpx.Client`` across calls.
    """

    __slots__ = (
        "_auth_file",
        "_broker_socket",
        "_credential_loader",
        "_endpoint",
        "_last_total_tokens",
        "_reasoning_effort",
    )

    def __init__(
        self,
        model: str | None = None,
        *,
        endpoint: str = _CODEX_ENDPOINT,
        auth_file: Path | None = None,
        llm_log_mode: LlmLogMode = "none",
        run_dir: Path | None = None,
        activity_trace: bool = False,
        reasoning_effort: ReasoningEffort | None = None,
        read_timeout_sec: float | None = None,
        _http_client: httpx.Client | None = None,
        _credential_loader: Callable[[Path], CodexCredentials] | None = None,
    ) -> None:
        self._broker_socket = os.environ.get("P1_BROKER_SOCKET") or None
        self._last_total_tokens: int | None = None
        if self._broker_socket:
            if (
                endpoint != _CODEX_ENDPOINT
                or auth_file is not None
                or _credential_loader is not None
            ):
                raise ValueError("broker mode forbids endpoint and auth overrides")
            if _http_client is not None:
                raise ValueError("broker mode owns its UNIX socket transport")
            if model not in (None, P1_BROKER_MODEL):
                raise ValueError(f"broker requires model {P1_BROKER_MODEL}")
            if reasoning_effort not in (None, P1_BROKER_REASONING_EFFORT):
                raise ValueError(
                    f"broker requires reasoning effort {P1_BROKER_REASONING_EFFORT}"
                )
            model = P1_BROKER_MODEL
            reasoning_effort = P1_BROKER_REASONING_EFFORT
            _http_client = httpx.Client(
                transport=httpx.HTTPTransport(uds=self._broker_socket),
                trust_env=False,
            )
        super().__init__(
            model=DEFAULT_CODEX_MODEL if model is None else model,
            http_client=_http_client,
            base_timeout=_CLIENT_TIMEOUT,
            read_timeout_sec=read_timeout_sec,
            llm_log_mode=llm_log_mode,
            run_dir=run_dir,
            activity_trace=activity_trace,
        )
        self._endpoint = endpoint
        self._auth_file: Path = auth_file if auth_file is not None else _AUTH_FILE
        self._credential_loader = _credential_loader
        self._reasoning_effort: ReasoningEffort | None = reasoning_effort

    @property
    def broker_socket(self) -> str | None:
        """The credential-free transport selected by P1_BROKER_SOCKET."""
        return self._broker_socket

    @property
    def last_total_tokens(self) -> int | None:
        """Provider-reported tokens for the last successful invoke, if supplied."""
        return self._last_total_tokens

    def broker_preflight(self) -> None:
        """Check host broker authentication without reading container credentials."""
        if self._broker_socket is None:
            raise ValueError("broker preflight requires P1_BROKER_SOCKET")
        response = self._http_client.post(
            "http://broker/preflight", json={}, timeout=self._timeout
        )
        self._check_broker_auth(response)
        response.raise_for_status()
        payload = response.json()
        if payload != {
            "model": self._model,
            "reasoning_effort": self._reasoning_effort,
        }:
            raise ValueError("unexpected broker identity")

    @staticmethod
    def _check_broker_auth(response: httpx.Response) -> None:
        if response.status_code in (401, 403):
            if response.json().get("error_type") == "oauth_refresh_failed":
                raise AuthRefreshError("model broker host token refresh failed")
            raise CodexAuthError("model broker host authentication failed")

    @property
    def reasoning_effort(self) -> ReasoningEffort | None:
        return self._reasoning_effort

    @property
    def context_window_tokens(self) -> int | None:
        # Deliberately None: the gpt-5.5 window behind the ChatGPT OAuth
        # proxy has no citable official figure in-hand, so this client keeps
        # the conservative 200k fallback (the historically tuned budget).
        # Fill in only with a documented number — never guess a window.
        return None

    # ------------------------------------------------------------------
    # Multi-turn primary entrypoint
    # ------------------------------------------------------------------

    def invoke(
        self,
        messages: list[dict],
        *,
        instructions: str | None = None,
        log_label: str | None = None,
    ) -> str:
        """Send one round-trip and return the assistant's text.

        ``messages`` follows the ``[{"role": ..., "content": ...}]`` shape
        the turn loop assembles; system messages are pulled out and folded
        into ``instructions``. The OAuth proxy expects only ``user`` /
        ``assistant`` / ``tool`` roles in ``input``.
        """
        self._last_total_tokens = None
        if not self._broker_socket:
            creds = self._fresh_credentials()

        system_text, input_messages = _split_system_messages(messages)
        effective_instructions = "\n\n".join(
            block for block in (instructions, system_text) if block
        )
        if not effective_instructions:
            effective_instructions = _DEFAULT_INSTRUCTIONS

        label = log_label or "invoke"
        if self._llm_log_mode != "none":
            log.info(
                "Codex %s start model=%s mode=%s messages=%d",
                label,
                self._model,
                self._llm_log_mode,
                len(input_messages),
            )
        self._trace_activity(
            f"Ran live Codex {label}",
            (f"model={self._model}", f"messages={len(input_messages)}"),
        )
        invoke_artifacts = (
            self._write_invoke_request_artifact(
                label=label,
                instructions=effective_instructions,
                input_messages=input_messages,
            )
            if self._llm_log_mode == "files"
            else None
        )

        t0 = time.monotonic()
        if self._broker_socket:
            try:
                response = self._http_client.post(
                    "http://broker/invoke",
                    json={
                        "messages": input_messages,
                        "instructions": effective_instructions,
                        "log_label": label,
                    },
                    timeout=self._timeout,
                )
            except httpx.TransportError as exc:
                raise CodexConnectError("model broker transport unavailable") from exc
            self._check_broker_auth(response)
            if response.status_code >= 500:
                raise CodexStreamError("model broker invocation failed")
            response.raise_for_status()
            payload = response.json()
            if (
                not isinstance(payload, dict)
                or payload.get("model") != self._model
                or payload.get("reasoning_effort") != self._reasoning_effort
            ):
                raise ValueError("unexpected broker identity")
            content = payload.get("content")
            if not isinstance(content, str):
                raise ValueError("broker response content must be text")
            total_tokens = _parse_total_tokens(payload.get("usage"))
        else:
            content, total_tokens = self._call_with_retry(
                instructions=effective_instructions,
                input_messages=input_messages,
                creds=creds,
            )
        self._last_total_tokens = total_tokens
        if invoke_artifacts is not None:
            invoke_artifacts[1].write_text(content, encoding="utf-8")
            self._trace_activity(
                f"LLM invoke artifacts written for {label}",
                (
                    f"request={invoke_artifacts[0]}",
                    f"response={invoke_artifacts[1]}",
                ),
            )
        latency_ms = int((time.monotonic() - t0) * 1000)
        if self._llm_log_mode != "none":
            log.info(
                "Codex %s done model=%s latency_ms=%d chars=%d total_tokens=%s",
                label,
                self._model,
                latency_ms,
                len(content),
                total_tokens,
            )
        return content

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _fresh_credentials(
        self, rejected: CodexCredentials | None = None
    ) -> CodexCredentials:
        """Serialize load, refresh and publication across this process's clients.

        A concurrent call may have replaced a rejected token while we waited.
        Never force a second exchange with a stale refresh token.
        """
        loader = self._credential_loader or load_codex_credentials
        with _CREDENTIAL_LOCK:
            current = loader(self._auth_file)
            if rejected is not None and current.access_token == rejected.access_token:
                current = replace(current, expires_at=0)
            return ensure_fresh_token(current, auth_file=self._auth_file)

    def _build_request(
        self,
        *,
        instructions: str,
        input_messages: list[dict],
        creds: CodexCredentials,
    ) -> httpx.Request:
        headers = {
            "Authorization": f"Bearer {creds.access_token}",
            "Content-Type": "application/json",
        }
        if creds.account_id:
            headers["chatgpt-account-id"] = creds.account_id

        payload: dict[str, object] = {
            "model": self._model,
            "instructions": instructions,
            "input": input_messages,
            "stream": True,
            "store": False,
        }
        if self._reasoning_effort is not None:
            payload["reasoning"] = {"effort": self._reasoning_effort}

        return self._http_client.build_request(
            "POST",
            self._endpoint,
            headers=headers,
            json=payload,
            timeout=self._timeout,
        )

    def _send_streaming(self, req: httpx.Request) -> httpx.Response:
        return self._http_client.send(req, stream=True)

    def _send_with_request_retry(
        self, build_request: Callable[[], httpx.Request]
    ) -> httpx.Response:
        """Send one HTTP request with REQUEST_MAX_RETRIES transport retries.

        Codex parity: ``run_with_retry`` rebuilds the request for every retry
        and retries timeout/network failures with exponential+jitter backoff
        (codex-rs/codex-client/src/retry.rs).
        Stream-side failures (peer-closed mid-stream, idle timeout, 5xx) are
        the caller's job — :meth:`_call_with_retry` retries the entire
        request+stream-consume cycle independently.
        """
        last_err: Exception | None = None
        for attempt in range(REQUEST_MAX_RETRIES + 1):  # total tries = N+1
            req = build_request()
            try:
                return self._send_streaming(req)
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_err = exc
                if attempt < REQUEST_MAX_RETRIES:
                    delay = _backoff_delay(attempt + 1)
                    log.warning(
                        "Request transport error (attempt %d/%d): %s. "
                        "Retrying in %.2fs...",
                        attempt + 1,
                        REQUEST_MAX_RETRIES + 1,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
        err_cls = _classify_connect_error(last_err) if last_err else CodexConnectError
        raise err_cls(
            f"Request transport failed after {REQUEST_MAX_RETRIES + 1} attempts: "
            f"{last_err}"
        ) from last_err

    def _call_with_retry(
        self,
        *,
        instructions: str,
        input_messages: list[dict],
        creds: CodexCredentials,
    ) -> tuple[str, int | None]:
        """Run one Codex round-trip end-to-end with STREAM_MAX_RETRIES retries.

        One iteration = build request + send + consume SSE stream. Mid-stream
        failures (peer-closed, idle timeout, empty content, retryable 5xx)
        re-enter the loop. Request transport failures are handled one layer
        down by :meth:`_send_with_request_retry` so DNS/TCP/write/pool issues
        get their own retry budget without burning the stream budget.

        Returns assistant text and an optional token total. Raises
        :class:`CodexStreamError`, :class:`CodexConnectError`,
        :class:`CodexDNSError`, or :class:`CodexAuthError` on terminal failure.
        """
        last_err: Exception | None = None
        for attempt in range(STREAM_MAX_RETRIES + 1):
            resp: httpx.Response | None = None

            def build_request() -> httpx.Request:
                return self._build_request(
                    instructions=instructions,
                    input_messages=input_messages,
                    creds=creds,
                )

            try:
                resp = self._send_with_request_retry(build_request)
                # Auth + rate-limit are response-status corrections that
                # need a fresh request, not a retry. Handle them inline
                # and continue to stream-consume.
                if resp.status_code in (401, 403):
                    _close_response(resp)
                    log.warning(
                        "Codex auth %d — forcing token refresh and retrying once",
                        resp.status_code,
                    )
                    creds = self._fresh_credentials(rejected=creds)
                    resp = self._send_with_request_retry(build_request)
                    if resp.status_code in (401, 403):
                        raise CodexAuthError(
                            f"Codex auth still rejecting after refresh: "
                            f"{resp.status_code}"
                        )

                if resp.status_code == 429:
                    _close_response(resp)
                    log.warning(
                        "Codex rate-limited (429), sleeping %.0fs then retrying",
                        _RATE_LIMIT_SLEEP,
                    )
                    time.sleep(_RATE_LIMIT_SLEEP)
                    resp = self._send_with_request_retry(build_request)
                    if resp.status_code == 429:
                        raise CodexStreamError(
                            "Codex rate-limited (429) after one sleep+retry"
                        )

                resp.raise_for_status()
                return _require_sse_text(resp)

            except (
                _UnsuccessfulStreamError,
                httpx.RemoteProtocolError,
                httpx.ReadError,
                httpx.ReadTimeout,
            ) as exc:
                # Mid-stream failure — retryable.
                last_err = exc
                if attempt < STREAM_MAX_RETRIES:
                    delay = _backoff_delay(attempt + 1)
                    log.warning(
                        "Stream error (attempt %d/%d): %s. Retrying in %.2fs...",
                        attempt + 1,
                        STREAM_MAX_RETRIES + 1,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise CodexStreamError(
                    f"Stream failed after {STREAM_MAX_RETRIES + 1} attempts: {exc}"
                ) from exc
            except httpx.HTTPStatusError as exc:
                last_err = exc
                # 5xx is retryable; 4xx (other than 401/403/429 handled above)
                # is a client/payload error and not retryable.
                if 500 <= exc.response.status_code < 600:
                    if attempt < STREAM_MAX_RETRIES:
                        delay = _backoff_delay(attempt + 1)
                        log.warning(
                            "Codex %d (attempt %d/%d). Retrying in %.2fs...",
                            exc.response.status_code,
                            attempt + 1,
                            STREAM_MAX_RETRIES + 1,
                            delay,
                        )
                        time.sleep(delay)
                        continue
                    raise CodexStreamError(
                        f"Codex {exc.response.status_code} after "
                        f"{STREAM_MAX_RETRIES + 1} attempts"
                    ) from exc
                raise
            except ValueError as exc:
                # ``_require_sse_text`` raises ValueError for empty content;
                # treat as retryable transient (matches Codex's reconnect
                # behaviour for empty streams).
                if "empty streaming response" not in str(exc):
                    raise
                last_err = exc
                if attempt < STREAM_MAX_RETRIES:
                    delay = _backoff_delay(attempt + 1)
                    log.warning(
                        "Empty stream (attempt %d/%d). Retrying in %.2fs...",
                        attempt + 1,
                        STREAM_MAX_RETRIES + 1,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise CodexStreamError(
                    f"Empty stream after {STREAM_MAX_RETRIES + 1} attempts"
                ) from exc
            finally:
                _close_response(resp)

        # Should be unreachable — exhausted retries always raise above.
        raise CodexStreamError(f"Stream retry loop exhausted: {last_err}") from last_err

    def _write_invoke_request_artifact(
        self,
        *,
        label: str,
        instructions: str,
        input_messages: list[dict],
    ) -> tuple[Path, Path]:
        request_path, response_path = self._next_invoke_artifact_paths(
            label, response_suffix=".txt"
        )
        payload: dict[str, object] = {
            "label": label,
            "model": self._model,
            "reasoning_effort": self._reasoning_effort,
            "instructions": instructions,
            "input": input_messages,
        }
        request_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return request_path, response_path


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text", "")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _chat_messages_with_instructions(
    messages: list[dict],
    instructions: str | None,
) -> list[dict[str, object]]:
    system_text, rest = _split_system_messages(messages)
    effective_system = "\n\n".join(
        block for block in (instructions, system_text) if block
    )
    chat_messages: list[dict[str, object]] = []
    if effective_system:
        chat_messages.append({"role": "system", "content": effective_system})
    for message in rest:
        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str):
            raise TypeError("message role must be a string")
        chat_message: dict[str, object] = {"role": role}
        if content is not None:
            chat_message["content"] = content
        tool_call_id = message.get("tool_call_id")
        if isinstance(tool_call_id, str):
            chat_message["tool_call_id"] = tool_call_id
        name = message.get("name")
        if isinstance(name, str):
            chat_message["name"] = name
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            chat_message["tool_calls"] = tool_calls
        chat_messages.append(chat_message)
    return chat_messages


def _parse_tool_calls(value: object) -> tuple[ToolCallMessage, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise TypeError("tool_calls must be a list")
    parsed: list[ToolCallMessage] = []
    for raw_call in value:
        if not isinstance(raw_call, dict):
            raise TypeError("tool call must be an object")
        call_id = raw_call.get("id")
        function_payload = raw_call.get("function")
        if not isinstance(call_id, str):
            raise TypeError("tool call id must be a string")
        if not isinstance(function_payload, dict):
            raise TypeError("tool call function must be an object")
        name = function_payload.get("name")
        arguments = function_payload.get("arguments", "{}")
        if not isinstance(name, str):
            raise TypeError("tool call function.name must be a string")
        if not isinstance(arguments, str):
            raise TypeError("tool call function.arguments must be a string")
        parsed.append(ToolCallMessage(id=call_id, name=name, arguments=arguments))
    return tuple(parsed)


def _parse_total_tokens(value: object) -> int | None:
    if not isinstance(value, dict):
        return None
    total = value.get("total_tokens")
    if total is None:
        return None
    if isinstance(total, bool) or not isinstance(total, int):
        raise TypeError("usage.total_tokens must be an integer")
    return total


def _tool_calls_payload(response_payload: dict[str, object]) -> object:
    choices = response_payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return []
    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return []
    message = first_choice.get("message")
    if not isinstance(message, dict):
        return []
    tool_calls = message.get("tool_calls")
    return tool_calls if isinstance(tool_calls, list) else []


def _split_system_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """Pull system messages out of the message list.

    The OAuth proxy ``input`` field accepts ``user``/``assistant`` roles.
    System text rides in ``instructions``. Tool results are passed in as
    ``user`` messages whose content is the ReAct ``tool_result[<id>]``
    fenced block — the proxy returns 400 for role=``tool``. The ReAct fence
    in the content already encodes the message semantically, so the role
    is purely a transport detail.
    """
    system_chunks: list[str] = []
    rest: list[dict] = []
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            content = _content_text(msg.get("content", ""))
            if content:
                system_chunks.append(content)
        else:
            rest.append(msg)
    return "\n\n".join(system_chunks), rest


__all__ = [
    "DEFAULT_CODEX_MODEL",
    "CodexAuthError",
    "CodexConnectError",
    "CodexDNSError",
    "CodexStreamError",
    "DecisionClient",
    "DEFAULT_FUGU_MODEL",
    "FileClient",
    "OpenAICodexClient",
    "RateLimitedDecisionClient",
    "REQUEST_MAX_RETRIES",
    "SakanaFuguClient",
    "STREAM_MAX_RETRIES",
    "ToolCallMessage",
    "ToolCallResponse",
    "ToolCallingDecisionClient",
    "TransientAPIError",
    "unwrap_decision_client",
]
