"""Multi-turn ReAct cycle orchestrator (codex pattern).

The :func:`run_cycle` entry point loops:
    1. Send conversation history to the LLM.
    2. Parse fenced ``tool_call`` blocks from the response.
    3. Dispatch each tool, append its result.
    4. Repeat until ``done``/``stop_run`` fires, the model emits no tool
       calls, or a hard cap (turns or tokens) is reached.

OAuth-proxy compatibility: the LLM is invoked as a single text prompt
each turn. The full message history is serialized; the proxy doesn't
have a multi-turn API. ReAct protocol carries tool_call/tool_result as
fenced text blocks inside the conversation.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from harness.auth import AuthRefreshError
from harness.compaction import compact, summarization_prompt
from harness.decision_client import CodexAuthError, TransientAPIError
from harness.tools import (
    PAYLOAD_KEY_PROPOSAL_TAG_REJECTED,
    TOOL_NAMES,
    ToolCall,
    ToolContext,
    ToolResult,
    dispatch,
    is_terminal,
    is_write_tool,
)

log = logging.getLogger(__name__)


MAX_TURNS: int = 25
AUTO_COMPACT_TOKEN_LIMIT: int = 200_000
DEFAULT_COMPACT_HEADROOM_FRAC: float = 0.10
TOKENS_PER_CHAR_FALLBACK: float = 0.25  # 1 token ≈ 4 chars


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


@dataclass
class CycleSession:
    """All mutable state for one cycle's multi-turn conversation."""

    messages: list[dict] = field(default_factory=list)
    turn_count: int = 0
    token_usage: int = 0
    reported_token_usage: int | None = None
    text_only_nudge_used: bool = False
    ctx: ToolContext | None = None  # set by caller before run_cycle
    checkpoint_prefix: str | None = None


@dataclass(frozen=True)
class LlmTurnResponse:
    """One LLM round-trip with optional provider-reported token usage."""

    content: str
    total_tokens: int | None = None


@dataclass(frozen=True)
class CycleResult:
    """What the governor receives when a cycle ends."""

    candidates: list[Path]
    notes: str | None
    done_reason: str | None
    stop_run: bool
    stop_reason: str | None
    turn_count: int
    token_usage: int
    error: str | None = None


def compact_token_budget(
    *,
    context_window_tokens: int | None,
    explicit_token_limit: int | None,
    headroom_frac: float,
) -> int:
    """Resolve the compaction threshold for one decision client.

    Precedence: explicit absolute limit, else provider-verified context
    window times ``1 - headroom_frac``, else the conservative historical
    fallback. Unknown provider windows are never guessed.
    """
    if explicit_token_limit is not None:
        if explicit_token_limit <= 0:
            raise ValueError(
                f"explicit_token_limit must be positive; got {explicit_token_limit}"
            )
        return int(explicit_token_limit)
    if not 0.0 <= headroom_frac < 1.0:
        raise ValueError(f"headroom_frac must be in [0, 1); got {headroom_frac}")
    if context_window_tokens is None:
        return AUTO_COMPACT_TOKEN_LIMIT
    if context_window_tokens <= 0:
        raise ValueError(
            f"context_window_tokens must be positive; got {context_window_tokens}"
        )
    return max(1, int(context_window_tokens * (1.0 - headroom_frac)))


# ---------------------------------------------------------------------------
# ReAct text protocol — parse / serialize
# ---------------------------------------------------------------------------


_TOOL_CALL_FENCE = re.compile(
    r"```tool_call\s*\n(.*?)\n```",
    re.DOTALL,
)
_TOOL_RESULT_FENCE = re.compile(
    r"```tool_result(?:\[[^\]\n]*\])?\s*\n.*?\n```",
    re.DOTALL,
)
_STATE_HEADER = "## State"


def parse_tool_calls(
    response_text: str, *, turn: int
) -> list[ToolCall | _MalformedCall]:
    """Extract harness-owned tool calls or reject protocol-owned results.

    IDs are assigned by the harness as ``c-<turn>-<idx>``. The agent never
    emits ``id`` or ``tool_result``. Malformed/protocol-invalid blocks are
    returned as :class:`_MalformedCall` so the dispatcher can echo a
    structured error back to the agent.
    """
    if _TOOL_RESULT_FENCE.search(response_text):
        return [
            _MalformedCall(
                id=f"c-{turn}-0",
                error=(
                    "assistant must not emit tool_result blocks; only the "
                    "harness emits tool_result"
                ),
            )
        ]

    out: list[ToolCall | _MalformedCall] = []
    for idx, match in enumerate(_TOOL_CALL_FENCE.finditer(response_text)):
        body = match.group(1).strip()
        call_id = f"c-{turn}-{idx}"
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            out.append(_MalformedCall(id=call_id, error=f"invalid JSON: {exc}"))
            continue
        if not isinstance(payload, dict):
            out.append(
                _MalformedCall(id=call_id, error="tool_call must be a JSON object")
            )
            continue
        name = payload.get("name")
        args = payload.get("args", {})
        if not isinstance(name, str) or name not in TOOL_NAMES:
            out.append(
                _MalformedCall(
                    id=call_id,
                    error=f"unknown or missing tool name: {name!r}",
                )
            )
            continue
        if not isinstance(args, dict):
            out.append(
                _MalformedCall(
                    id=call_id,
                    error="args must be a JSON object",
                )
            )
            continue
        out.append(ToolCall(id=call_id, name=name, args=args))
    return out


def render_tool_result(result: ToolResult) -> str:
    """Format a :class:`ToolResult` as a fenced ``tool_result[id]`` block."""
    body = json.dumps(
        {"ok": result.ok, "payload": result.payload},
        default=str,
    )
    return f"```tool_result[{result.id}]\n{body}\n```"


@dataclass(frozen=True)
class _MalformedCall:
    id: str
    error: str


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------


def estimate_tokens(messages: Sequence[dict]) -> int:
    """Rough token count: ``sum(len(content)) // 4``.

    The OAuth proxy SSE stream does not return usage in deltas, and
    tiktoken is not in the dependency set. This char/4 estimate is
    accurate enough to trigger compaction at the right order of
    magnitude. Replace with tiktoken when it lands as a dep.
    """
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total += len(part.get("text", ""))
    return int(total * TOKENS_PER_CHAR_FALLBACK)


# ---------------------------------------------------------------------------
# State refresh
# ---------------------------------------------------------------------------


def _is_state_message(msg: dict) -> bool:
    content = msg.get("content", "")
    return isinstance(content, str) and content.startswith(_STATE_HEADER)


def _replace_state_message(messages: list[dict], content: str) -> None:
    messages[:] = [msg for msg in messages if not _is_state_message(msg)]
    messages.append({"role": "user", "content": content})


def _append_budget_line(
    content: str,
    *,
    turn: int,
    max_turns: int,
    est_tokens: int,
    token_budget: int,
) -> str:
    """Append the per-turn budget meter to a state message.

    ``turn`` is 1-indexed (the turn about to be attempted). The turn/token
    budget is owned by :func:`run_cycle`, not by ``refresh_state`` (which
    only knows sandbox state), so the meter is stitched on here.
    """
    return (
        f"{content}\n- Budget: turn {turn}/{max_turns} · "
        f"~{est_tokens} tokens of {token_budget}"
    )


# ---------------------------------------------------------------------------
# run_cycle
# ---------------------------------------------------------------------------


def run_cycle(
    session: CycleSession,
    llm_invoke: Callable[[list[dict]], str | LlmTurnResponse],
    *,
    summarize: Callable[[Sequence[dict]], str] | None = None,
    refresh_state: Callable[[], str] | None = None,
    max_turns: int = MAX_TURNS,
    token_budget: int = AUTO_COMPACT_TOKEN_LIMIT,
) -> CycleResult:
    """Drive the multi-turn loop until the agent ends the cycle or a cap fires.

    Args:
        session: Mutable state. Must already have ``messages`` seeded with
            the system prompt + initial user message, and ``ctx`` populated.
        llm_invoke: Callable that takes a message list and returns the
            assistant's response text (one HTTP round-trip).
        summarize: Optional callable for compaction's summarizer LLM call.
            If ``None``, compaction is disabled.
        max_turns: Hard cap on dispatch iterations.
        token_budget: Token threshold above which compaction triggers.
        refresh_state: Optional callback that re-renders the current
            ``## State`` user message before every LLM round-trip.

    Returns:
        :class:`CycleResult` with candidates emitted, notes content,
        terminal reasons, and counts.
    """
    if session.ctx is None:
        raise ValueError("session.ctx must be set before run_cycle()")
    ctx = session.ctx

    consecutive_compaction_failures = 0

    def operator_stopped() -> bool:
        if not (ctx.run_dir / "STOP").exists():
            return False
        ctx.done = True
        ctx.done_reason = ctx.done_reason or "operator STOP"
        return True

    def refresh_state_and_budget() -> None:
        """Estimate from current history since token_usage may predate compaction."""
        if refresh_state is not None:
            _replace_state_message(
                session.messages,
                _append_budget_line(
                    refresh_state(),
                    turn=session.turn_count + 1,
                    max_turns=max_turns,
                    est_tokens=estimate_tokens(session.messages),
                    token_budget=token_budget,
                ),
            )

    while not ctx.done:
        if operator_stopped():
            return _result(session)
        if session.turn_count >= max_turns:
            log.warning(
                "cycle hit MAX_TURNS=%d with %d candidates emitted",
                max_turns,
                len(ctx.candidates_written),
            )
            return _result(
                session,
                error="max_turns_no_output" if not ctx.candidates_written else None,
            )

        refresh_state_and_budget()

        # Compaction trigger
        if operator_stopped():
            return _result(session)
        session.token_usage = estimate_tokens(session.messages)
        trigger_tokens = max(
            session.token_usage,
            0 if session.reported_token_usage is None else session.reported_token_usage,
        )
        if summarize is not None and trigger_tokens > token_budget:
            new_messages = compact(session.messages, summarize)
            if new_messages is session.messages or len(new_messages) == len(
                session.messages
            ):
                # Summarizer returned unchanged — likely failed
                consecutive_compaction_failures += 1
                if consecutive_compaction_failures >= 2:
                    return _result(session, error="compaction_failed")
            else:
                consecutive_compaction_failures = 0
                session.messages = new_messages
                refresh_state_and_budget()
                session.token_usage = estimate_tokens(session.messages)
                # The provider-reported count described the PRE-compaction
                # history; left in place it would keep the trigger above
                # budget and re-fire compaction every remaining turn. The
                # next round-trip repopulates it with a fresh count.
                session.reported_token_usage = None

        # LLM round-trip
        if operator_stopped():
            return _result(session)
        try:
            response = llm_invoke(session.messages)
        except TransientAPIError:
            # Transient API errors propagate so the governor records them
            # with their own error_type and skips the failure penalty
            # (mirrors the live HTTP retry semantics in decision_client).
            raise
        except CodexAuthError:
            # Codex auth still rejecting AFTER a forced refresh — propagate
            # so the governor catches it with its own (non-retryable) bucket
            # and does NOT activate outage backoff (Codex parity:
            # ``RefreshTokenFailed`` is non-retryable per protocol/src/error.rs).
            raise
        except AuthRefreshError as exc:
            # OAuth refresh transport failure (httpx-level, before Codex
            # responds with 401/403). Distinct from CodexAuthError: this is
            # "we could not even ASK for a refresh"; that one is "we did
            # refresh, Codex still rejects." Both are non-retryable, but
            # this branch checkpoints the partial session for resume.
            log.warning("OAuth refresh failed at turn %d: %s", session.turn_count, exc)
            _checkpoint_session(
                session, ctx, error="oauth_refresh_failed", reason=str(exc)
            )
            return _result(session, error="oauth_refresh_failed")
        except Exception as exc:  # noqa: BLE001 — surface to result
            log.warning("LLM invoke failed at turn %d: %s", session.turn_count, exc)
            return _result(session, error=f"llm_invoke_failed: {exc}")

        if isinstance(response, LlmTurnResponse):
            response_text = response.content
            if response.total_tokens is not None:
                session.reported_token_usage = response.total_tokens
        else:
            response_text = response
        session.messages.append({"role": "assistant", "content": response_text})

        if operator_stopped():
            return _result(session)

        # Parse tool calls
        calls = parse_tool_calls(response_text, turn=session.turn_count)
        if not calls:
            # A tool-less response no longer forfeits the cycle on the first
            # occurrence: one confused turn is cheap to recover from with a
            # nudge. The nudge fires at most once per cycle; a second tool-less
            # response (whether or not it directly follows the first) ends the
            # cycle as before.
            if not session.text_only_nudge_used:
                session.text_only_nudge_used = True
                session.messages.append(
                    {"role": "user", "content": _TEXT_ONLY_NUDGE_MESSAGE}
                )
                session.turn_count += 1
                continue
            ctx.done = True
            ctx.done_reason = ctx.done_reason or "model produced no tool calls"
            break

        # Order: writes may share a response with a terminal only when no
        # read/query/list tools are present. A terminal+read bundle means the
        # reasoning and writes would be based on data the agent has not seen,
        # so the whole response is rejected before dispatch.
        non_terminal = [
            c for c in calls if not (isinstance(c, ToolCall) and is_terminal(c.name))
        ]
        terminal = [c for c in calls if isinstance(c, ToolCall) and is_terminal(c.name)]

        if terminal:
            malformed_calls = [
                call for call in non_terminal if isinstance(call, _MalformedCall)
            ]
            if malformed_calls:
                _dispatch_one(malformed_calls[0], ctx, session.messages)
                session.turn_count += 1
                continue
            read_calls = [
                call
                for call in non_terminal
                if isinstance(call, ToolCall) and not is_write_tool(call.name)
            ]
            if read_calls:
                ctx.tool_failure_count += 1
                session.messages.append(
                    _protocol_error_terminal_with_read(read_calls[0])
                )
                session.turn_count += 1
                continue
            proposal_tag_rejected = False
            for call in non_terminal:
                if operator_stopped():
                    return _result(session)
                result = _dispatch_one(call, ctx, session.messages)
                proposal_tag_rejected |= (
                    not result.ok
                    and isinstance(result.payload, dict)
                    and result.payload.get(PAYLOAD_KEY_PROPOSAL_TAG_REJECTED) is True
                )
            # Honor only the first terminal call. Additional terminals in the
            # same response are a protocol error: silently letting the last
            # ``done.reason`` overwrite the first lets the agent claim
            # contradictory outcomes (live evidence: experiment 37 cycle 10
            # bundled a defeatist ``done`` with an optimistic ``done`` —
            # last-wins recorded the false optimistic reason).
            if operator_stopped():
                return _result(session)
            if terminal[0].name == "done" and proposal_tag_rejected:
                session.messages.append(
                    _error_tool_result(
                        terminal[0],
                        payload_key=PAYLOAD_KEY_PROTOCOL_ERROR,
                        message=_PROTOCOL_ERROR_DONE_AFTER_TAG_REJECTION_MESSAGE,
                    )
                )
            else:
                _dispatch_one(terminal[0], ctx, session.messages)
            for extra in terminal[1:]:
                session.messages.append(_protocol_error_extra_terminal(extra))
        else:
            for call in non_terminal:
                if operator_stopped():
                    return _result(session)
                _dispatch_one(call, ctx, session.messages)

        session.turn_count += 1

    # Natural exit (ctx.done set by agent's done/stop_run). Classify
    # ``empty_output_done`` when no candidates were emitted AND at least
    # one non-terminal tool call failed: this distinguishes a pathological
    # cycle (agent bundled writes that errored, then terminated anyway)
    # from a clean no-improvement cycle. Live evidence: experiment 37
    # cycle 10 — agent emitted run_python with empty cands list; sandbox
    # raised ValueError; agent had already bundled ``done``; previously
    # recorded as error_type=None and indistinguishable from a normal
    # frontier_unchanged cycle in post-run analysis.
    if not ctx.candidates_written and ctx.tool_failure_count > 0:
        return _result(session, error=ERROR_EMPTY_OUTPUT_DONE)
    return _result(session)


# Error-type taxonomy values and structured-payload keys. Promoted to
# module constants so production code and tests refer to the same source
# of truth; copy-edits to the wording can't silently desync the assertions.
ERROR_EMPTY_OUTPUT_DONE = "empty_output_done"
PAYLOAD_KEY_PROTOCOL_ERROR = "protocol_error"
_TEXT_ONLY_NUDGE_MESSAGE = (
    "no tool_call parsed; emit a tool_call, or done(reason) to end the cycle"
)
_PROTOCOL_ERROR_DONE_AFTER_TAG_REJECTION_MESSAGE = (
    "done was not dispatched because a bundled proposal was rejected for its "
    "strategy tags. Correct the proposal and retry within the remaining turn "
    "budget, or use stop_run to stop the run."
)
_PROTOCOL_ERROR_EXTRA_TERMINAL_MESSAGE = (
    "multiple terminal calls (done/stop_run) in one response; only the "
    "first is honored. Emit at most one terminal per response."
)
_PROTOCOL_ERROR_TERMINAL_WITH_READ_MESSAGE = (
    "query_db/read_file/list_files in a response that also contains "
    "done/stop_run is a protocol error; the entire response is rejected "
    "and no tools are dispatched. Investigate in one turn, then emit "
    "writes plus one terminal in the next response."
)


def _error_tool_result(call: ToolCall, *, payload_key: str, message: str) -> dict:
    """Build a structured ``ok=False`` tool_result for a call the harness
    chose to drop (protocol-invalid terminal/read bundle, or extra
    terminal after the first).

    role="user" not "tool": the OAuth proxy (Codex Responses API) rejects
    role="tool" with 400. The ReAct ``tool_result[<id>]`` fence in the
    content already encodes the message semantically.
    """
    result = ToolResult(
        id=call.id,
        name=call.name,
        ok=False,
        payload={payload_key: message},
    )
    return {"role": "user", "content": render_tool_result(result)}


def _protocol_error_extra_terminal(call: ToolCall) -> dict:
    """Second-or-later terminal call in the same response — dropped to
    avoid a silent last-wins overwrite of ``done_reason`` (live evidence:
    experiment 37 cycle 10 bundled defeatist + optimistic ``done``).
    """
    return _error_tool_result(
        call,
        payload_key=PAYLOAD_KEY_PROTOCOL_ERROR,
        message=_PROTOCOL_ERROR_EXTRA_TERMINAL_MESSAGE,
    )


def _protocol_error_terminal_with_read(call: ToolCall) -> dict:
    """Read/query/list bundled with a terminal — reject the whole response."""
    return _error_tool_result(
        call,
        payload_key=PAYLOAD_KEY_PROTOCOL_ERROR,
        message=_PROTOCOL_ERROR_TERMINAL_WITH_READ_MESSAGE,
    )


def _checkpoint_session(
    session: CycleSession,
    ctx: ToolContext,
    *,
    error: str,
    reason: str,
) -> None:
    """Persist the partial multi-turn session for postmortem and retry.

    Captures the current messages, emitted candidates, and failure. A
    parallel leaf prefixes the turn filename with its cycle and lineage.
    """
    try:
        sessions_dir = ctx.run_dir / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        filename = f"turn_{session.turn_count:04d}_partial.json"
        if session.checkpoint_prefix is not None:
            filename = f"{session.checkpoint_prefix}_{filename}"
        checkpoint_path = sessions_dir / filename
        payload = {
            "error": error,
            "reason": reason,
            "turn_count": session.turn_count,
            "token_usage": session.token_usage,
            "candidates_written": [str(p) for p in ctx.candidates_written],
            "messages": session.messages,
        }
        checkpoint_path.write_text(json.dumps(payload, default=str), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 — checkpoint best-effort
        log.warning("session checkpoint failed: %s", exc)


def _dispatch_one(
    call: ToolCall | _MalformedCall, ctx: ToolContext, messages: list[dict]
) -> ToolResult:
    """Append a dispatched result to the history and return its structured value."""
    if isinstance(call, _MalformedCall):
        result = ToolResult(
            id=call.id, name="<malformed>", ok=False, payload={"error": call.error}
        )
        ctx.tool_failure_count += 1
    else:
        result = dispatch(call, ctx)
        if not result.ok and not is_terminal(call.name):
            ctx.tool_failure_count += 1
    # role="user" not "tool": the OAuth proxy (Codex Responses API)
    # rejects role="tool" with 400. The ReAct ``tool_result[<id>]``
    # fence in the content already encodes the message semantically.
    messages.append({"role": "user", "content": render_tool_result(result)})
    return result


def _result(session: CycleSession, *, error: str | None = None) -> CycleResult:
    ctx = session.ctx
    assert ctx is not None
    return CycleResult(
        candidates=list(ctx.candidates_written),
        notes=ctx.notes_content,
        done_reason=ctx.done_reason,
        stop_run=ctx.stop_run,
        stop_reason=ctx.stop_reason,
        turn_count=session.turn_count,
        token_usage=session.token_usage,
        error=error,
    )


__all__ = [
    "MAX_TURNS",
    "AUTO_COMPACT_TOKEN_LIMIT",
    "ERROR_EMPTY_OUTPUT_DONE",
    "PAYLOAD_KEY_PROTOCOL_ERROR",
    "CycleSession",
    "CycleResult",
    "estimate_tokens",
    "parse_tool_calls",
    "render_tool_result",
    "run_cycle",
    "summarization_prompt",
]
