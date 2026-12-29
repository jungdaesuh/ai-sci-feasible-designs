"""Tests for the multi-turn cycle orchestrator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import harness.turn_loop as turn_loop
from harness.promote import compute_strategy_sha
from harness.sandbox import SandboxResult
from harness.strategy_config import StrategyArchiveConfig
from harness.tools import PAYLOAD_KEY_PROPOSAL_TAG_REJECTED, ToolContext
from harness.turn_loop import (
    _TEXT_ONLY_NUDGE_MESSAGE,
    ERROR_EMPTY_OUTPUT_DONE,
    PAYLOAD_KEY_PROTOCOL_ERROR,
    CycleSession,
    LlmTurnResponse,
    compact_token_budget,
    estimate_tokens,
    parse_tool_calls,
    render_tool_result,
    run_cycle,
)
from harness.types import CandidateBundle

_RETRY_DONE = '```tool_call\n{"name": "done", "args": {"reason": "retry clean"}}\n```'


def _ctx(tmp_path: Path) -> ToolContext:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    staging = run_dir / "staging"
    staging.mkdir()
    db = run_dir / "wm.sqlite"
    db.touch()
    return ToolContext(run_dir=run_dir, staging_dir=staging, db_path=db)


def _session(tmp_path: Path) -> CycleSession:
    return CycleSession(
        messages=[
            {"role": "system", "content": "you are an agent"},
            {"role": "user", "content": "begin cycle"},
        ],
        ctx=_ctx(tmp_path),
    )


def _tool_result_payloads(session: CycleSession) -> list[dict]:
    """Parse rendered ``tool_result[<id>]`` fences in session.messages into
    structured dicts so tests can assert payload keys/values without
    fragile substring matching against the rendered text."""
    parsed: list[dict] = []
    for m in session.messages:
        content = m.get("content")
        if not isinstance(content, str):
            continue
        if not content.startswith("```tool_result["):
            continue
        body = content.split("\n", 1)[1].rsplit("\n```", 1)[0]
        parsed.append(json.loads(body))
    return parsed


@pytest.mark.parametrize("prior_candidate", [False, True])
def test_trial_tag_rejection_retries_bundled_done(
    tmp_path, monkeypatch, harness_db, prior_candidate
):
    session = _session(tmp_path)
    ctx = session.ctx
    assert ctx is not None
    ctx.db_path = Path(harness_db.execute("PRAGMA database_list").fetchone()["file"])
    ctx.experiment_id = 1
    ctx.require_strategy_tags = True
    ctx.strategy_archive = StrategyArchiveConfig(enabled=True)
    if prior_candidate:
        prior = ctx.staging_dir / "candidate_0.json"
        prior.write_text("{}")
        ctx.candidates_written.append(prior)
    boundary = {
        "r_cos": [[0.0, 1.0, 0.1]],
        "z_sin": [[0.0, 0.0, 0.0]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
    rationale = "---\nsummary: corrected rationale\nparents: []\n---\nShape.\n"
    family = compute_strategy_sha(rationale)
    bundle = CandidateBundle.of(boundary, {"source_file": "candidate_0.json"})
    outputs = iter(
        [
            SandboxResult([bundle], [], {}, ""),
            SandboxResult(
                [bundle],
                [(f"{family}.md", rationale)],
                {"candidate_0.json": family},
                "",
            ),
        ]
    )
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed", lambda *a, **kw: next(outputs)
    )
    proposal = '```tool_call\n{"name":"run_python","args":{"code":"pass"}}\n```'
    responses = iter([proposal + "\n" + _RETRY_DONE, proposal + "\n" + _RETRY_DONE])

    def invoke(messages):
        if session.turn_count == 1:
            assert not ctx.done
            assert len(ctx.candidates_written) == int(prior_candidate)
            assert any(
                p["payload"].get(PAYLOAD_KEY_PROPOSAL_TAG_REJECTED) is True
                for p in _tool_result_payloads(session)
            )
        return next(responses)

    result = run_cycle(session, invoke)
    assert result.turn_count == 2
    assert result.done_reason == "retry clean"
    assert result.error is None
    assert len(result.candidates) == int(prior_candidate) + 1
    emitted = result.candidates[-1]
    assert emitted.with_suffix(".operator_family").read_text() == family
    assert (ctx.staging_dir / "strategies" / f"{family}.md").read_text() == rationale


@pytest.mark.parametrize("terminal", ["done", "stop_run"])
def test_trial_tag_rejection_preserves_turn_cap_and_stop_run(tmp_path, terminal):
    session = _session(tmp_path)
    ctx = session.ctx
    assert ctx is not None
    ctx.require_strategy_tags = True
    response = (
        '```tool_call\n{"name":"write_candidate","args":{}}\n```\n'
        + "```tool_call\n"
        + json.dumps({"name": terminal, "args": {"reason": "operator choice"}})
        + "\n```"
    )
    result = run_cycle(session, lambda _: response, max_turns=1)
    assert result.turn_count == 1
    if terminal == "done":
        assert not ctx.done
        assert result.done_reason is None
        assert result.error == "max_turns_no_output"
    else:
        assert result.stop_run
        assert result.stop_reason == "operator choice"
        assert (ctx.run_dir / "STOP").exists()


def test_trial_unrelated_proposal_error_still_honors_done(tmp_path):
    session = _session(tmp_path)
    assert session.ctx is not None
    session.ctx.require_strategy_tags = True
    response = '```tool_call\n{"name":"run_python","args":{}}\n```\n' + _RETRY_DONE
    result = run_cycle(session, lambda _: response)
    assert result.done_reason == "retry clean"
    assert result.turn_count == 1
    assert result.error == ERROR_EMPTY_OUTPUT_DONE


def test_existing_stop_prevents_any_model_call(tmp_path):
    session = _session(tmp_path)
    ctx = session.ctx
    assert ctx is not None
    (ctx.run_dir / "STOP").touch()
    result = run_cycle(
        session, lambda _: pytest.fail("STOP must prevent the model call")
    )
    assert result.done_reason == "operator STOP"
    assert result.turn_count == 0


def test_stop_between_tools_preserves_prior_output_without_dispatching_later_calls(
    tmp_path, monkeypatch
):
    session = _session(tmp_path)
    ctx = session.ctx
    assert ctx is not None
    original = turn_loop.dispatch

    def stop_after_first_tool(call, ctx):
        result = original(call, ctx)
        (ctx.run_dir / "STOP").touch()
        return result

    monkeypatch.setattr(turn_loop, "dispatch", stop_after_first_tool)
    response = (
        '```tool_call\n{"name":"write_notes","args":{"content":"saved before STOP"}}\n```\n'
        '```tool_call\n{"name":"write_file","args":{"path":"later.txt","content":"late"}}\n```'
    )
    result = run_cycle(session, lambda _: response)
    assert result.notes == "saved before STOP"
    assert not (ctx.run_dir / "workspace" / "later.txt").exists()
    assert len(_tool_result_payloads(session)) == 1
    assert result.done_reason == "operator STOP"


def test_stop_during_state_refresh_prevents_compaction_and_model_calls(tmp_path):
    session = _session(tmp_path)
    ctx = session.ctx
    assert ctx is not None

    def refresh_and_stop():
        (ctx.run_dir / "STOP").touch()
        return "## State\nstop requested"

    result = run_cycle(
        session,
        lambda _: pytest.fail("STOP must prevent the model call"),
        summarize=lambda _: pytest.fail("STOP must prevent compaction's model call"),
        refresh_state=refresh_and_stop,
        token_budget=1,
    )
    assert result.done_reason == "operator STOP"


# ---------------------------------------------------------------------------
# parse_tool_calls
# ---------------------------------------------------------------------------


class TestParseToolCalls:
    def test_parses_single_call(self):
        text = '```tool_call\n{"name": "done", "args": {"reason": "ok"}}\n```'
        calls = parse_tool_calls(text, turn=0)
        assert len(calls) == 1
        assert calls[0].id == "c-0-0"
        assert calls[0].name == "done"
        assert calls[0].args == {"reason": "ok"}

    def test_parses_multiple_calls(self):
        text = (
            '```tool_call\n{"name": "query_db", "args": {"sql": "SELECT 1"}}\n```\n'
            "some prose\n"
            '```tool_call\n{"name": "done", "args": {}}\n```'
        )
        calls = parse_tool_calls(text, turn=3)
        assert len(calls) == 2
        assert [c.id for c in calls] == ["c-3-0", "c-3-1"]
        assert calls[0].name == "query_db"
        assert calls[1].name == "done"

    def test_no_calls(self):
        text = "I think I will stop here. The data shows..."
        assert parse_tool_calls(text, turn=0) == []

    def test_malformed_json(self):
        text = "```tool_call\n{not valid json\n```"
        calls = parse_tool_calls(text, turn=0)
        assert len(calls) == 1
        assert calls[0].error.startswith("invalid JSON")

    def test_unknown_tool_name(self):
        text = '```tool_call\n{"name": "nonexistent", "args": {}}\n```'
        calls = parse_tool_calls(text, turn=0)
        assert len(calls) == 1
        assert "unknown" in calls[0].error

    def test_args_must_be_object(self):
        text = '```tool_call\n{"name": "done", "args": "hi"}\n```'
        calls = parse_tool_calls(text, turn=0)
        assert len(calls) == 1
        assert "args must be a JSON object" in calls[0].error

    def test_ignores_other_fenced_blocks(self):
        text = (
            '```python\nprint("hi")\n```\n'
            '```tool_call\n{"name": "done", "args": {}}\n```'
        )
        calls = parse_tool_calls(text, turn=0)
        assert len(calls) == 1
        assert calls[0].name == "done"

    def test_id_assigned_by_harness_not_agent(self):
        # Even if agent emits `id`, harness overrides
        text = '```tool_call\n{"id": "agent-id", "name": "done", "args": {}}\n```'
        calls = parse_tool_calls(text, turn=7)
        assert calls[0].id == "c-7-0"

    def test_rejects_assistant_authored_tool_result(self):
        text = (
            "```tool_result[c-3-0]\n"
            '{"ok": true, "payload": {"rows": [[1]]}}\n'
            "```\n"
            '```tool_call\n{"name": "done", "args": {}}\n```'
        )
        calls = parse_tool_calls(text, turn=3)
        assert len(calls) == 1
        assert calls[0].id == "c-3-0"
        assert "must not emit tool_result" in calls[0].error


# ---------------------------------------------------------------------------
# render_tool_result
# ---------------------------------------------------------------------------


class TestRenderToolResult:
    def test_render_ok(self):
        from harness.tools import ToolResult

        r = ToolResult(id="c-0-0", name="query_db", ok=True, payload={"rows": [[1]]})
        text = render_tool_result(r)
        assert text.startswith("```tool_result[c-0-0]\n")
        assert text.endswith("\n```")
        body = json.loads(text.split("\n", 1)[1].rsplit("\n", 1)[0])
        assert body == {"ok": True, "payload": {"rows": [[1]]}}

    def test_render_error(self):
        from harness.tools import ToolResult

        r = ToolResult(id="c-1-0", name="x", ok=False, payload={"error": "bad"})
        text = render_tool_result(r)
        assert "tool_result[c-1-0]" in text
        assert "bad" in text


# ---------------------------------------------------------------------------
# estimate_tokens
# ---------------------------------------------------------------------------


class TestEstimateTokens:
    def test_char_div_4(self):
        msgs = [{"role": "user", "content": "x" * 400}]
        assert estimate_tokens(msgs) == 100

    def test_handles_empty(self):
        assert estimate_tokens([]) == 0

    def test_skips_non_string_content(self):
        msgs = [{"role": "user", "content": None}]
        assert estimate_tokens(msgs) == 0


# ---------------------------------------------------------------------------
# run_cycle
# ---------------------------------------------------------------------------


class TestRunCycle:
    def test_first_text_only_response_does_not_forfeit_cycle(self, tmp_path):
        """One tool-less response is nudged, not silently forfeited: the
        cycle continues and can still be ended by the agent's own tool."""
        session = _session(tmp_path)
        responses = iter(
            [
                "Thinking out loud, no tool call yet.",
                '```tool_call\n{"name": "done", "args": {"reason": "recovered"}}\n```',
            ]
        )
        result = run_cycle(session, lambda _: next(responses))
        assert result.done_reason == "recovered"
        assert session.text_only_nudge_used is True
        assert (
            session.messages.count(
                {"role": "user", "content": _TEXT_ONLY_NUDGE_MESSAGE}
            )
            == 1
        )
        # text-only advanced turn_count (0 -> 1), done advanced (1 -> 2)
        assert result.turn_count == 2

    def test_second_consecutive_text_only_ends_cycle(self, tmp_path):
        """The nudge is spent after one use; a second tool-less response
        ends the cycle through the forfeit path, as before."""
        session = _session(tmp_path)
        responses = iter(
            [
                "First tool-less musing.",
                "Second tool-less musing.",
            ]
        )
        result = run_cycle(session, lambda _: next(responses))
        assert result.done_reason == "model produced no tool calls"
        assert result.candidates == []
        assert result.error is None
        # nudge advanced turn_count to 1; the forfeit path does not increment.
        assert result.turn_count == 1
        assert (
            session.messages.count(
                {"role": "user", "content": _TEXT_ONLY_NUDGE_MESSAGE}
            )
            == 1
        )

    def test_nudge_then_tool_call_recovers(self, tmp_path):
        """After a nudge, a valid tool call ends the cycle via the agent's
        own terminal — not the forfeit path — and the nudge is not re-issued."""
        session = _session(tmp_path)
        responses = iter(
            [
                "Let me reconsider.",
                '```tool_call\n{"name": "list_files", "args": {"glob": "*"}}\n```',
                '```tool_call\n{"name": "done", "args": {"reason": "back on track"}}\n```',
            ]
        )
        result = run_cycle(session, lambda _: next(responses))
        assert result.done_reason == "back on track"
        assert session.text_only_nudge_used is True
        assert (
            session.messages.count(
                {"role": "user", "content": _TEXT_ONLY_NUDGE_MESSAGE}
            )
            == 1
        )

    def test_done_call_ends_cycle(self, tmp_path):
        session = _session(tmp_path)
        responses = iter(
            [
                '```tool_call\n{"name": "done", "args": {"reason": "test done"}}\n```',
            ]
        )
        result = run_cycle(session, lambda _: next(responses))
        assert result.done_reason == "test done"
        assert result.stop_run is False

    def test_refreshes_state_before_invoke(self, tmp_path):
        session = _session(tmp_path)
        session.messages[1] = {"role": "user", "content": "## State\n- old"}
        seen: list[list[str]] = []

        def invoke(messages):
            seen.append(
                [
                    msg["content"]
                    for msg in messages
                    if msg.get("role") == "user" and isinstance(msg.get("content"), str)
                ]
            )
            return '```tool_call\n{"name": "done", "args": {"reason": "ok"}}\n```'

        result = run_cycle(
            session,
            invoke,
            refresh_state=lambda: "## State\n- candidates emitted this cycle so far: 0",
        )

        assert result.done_reason == "ok"
        # The stale "## State\n- old" message is replaced by exactly one
        # refreshed state message (now carrying the appended budget line).
        assert len(seen) == 1
        assert len(seen[0]) == 1
        state_msg = seen[0][0]
        assert state_msg.startswith(
            "## State\n- candidates emitted this cycle so far: 0"
        )
        assert "- Budget: turn 1/25 · " in state_msg
        assert "- old" not in state_msg

    def test_appends_budget_line_to_state(self, tmp_path):
        """run_cycle stitches a turn/token budget meter onto the refreshed
        state message so the agent can see its own remaining budget."""
        session = _session(tmp_path)
        seen: list[str] = []

        def invoke(messages):
            for msg in messages:
                content = msg.get("content")
                if isinstance(content, str) and content.startswith("## State"):
                    seen.append(content)
            return '```tool_call\n{"name": "done", "args": {"reason": "ok"}}\n```'

        run_cycle(
            session,
            invoke,
            refresh_state=lambda: "## State\n- x",
            max_turns=25,
            token_budget=200_000,
        )

        assert seen
        assert "- Budget: turn 1/25 · ~" in seen[0]
        assert "tokens of 200000" in seen[0]

    def test_refresh_recomputes_budget_after_compaction(self, tmp_path):
        session = _session(tmp_path)
        session.messages.extend(
            {"role": "assistant", "content": "x" * 1000} for _ in range(8)
        )
        estimates = []

        def refresh():
            estimates.append(estimate_tokens(session.messages))
            return f"## State\n- refresh {len(estimates)}"

        result = run_cycle(
            session,
            lambda _: _RETRY_DONE,
            refresh_state=refresh,
            summarize=lambda _: "short summary",
            token_budget=1800,
        )

        assert result.done_reason == "retry clean"
        before, after = estimates
        assert before > 1800 > after
        assert [
            msg["content"]
            for msg in session.messages
            if msg["content"].startswith("## State")
        ] == [f"## State\n- refresh 2\n- Budget: turn 1/25 · ~{after} tokens of 1800"]

    def test_stop_run_writes_stop_file(self, tmp_path):
        session = _session(tmp_path)
        responses = iter(
            [
                '```tool_call\n{"name": "stop_run", "args": {"reason": "goal hit"}}\n```',
            ]
        )
        result = run_cycle(session, lambda _: next(responses))
        assert result.stop_run is True
        assert (session.ctx.run_dir / "STOP").exists()

    def test_writes_dispatched_before_done(self, tmp_path):
        """The harness must dispatch write_candidate before done, even if
        done appears first in the agent's response."""
        session = _session(tmp_path)
        boundary_json = json.dumps(
            {
                "r_cos": [[1.0, 1.0, 1.0]],
                "z_sin": [[0.0, 0.0, 0.0]],
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }
        )
        # done before write_candidate
        agent_text = (
            '```tool_call\n{"name": "done", "args": {"reason": "stopping"}}\n```\n'
            "```tool_call\n"
            '{"name": "write_candidate", "args": {"filename": "candidate_0.json", '
            f'"boundary": {boundary_json}}}}}\n```'
        )
        # Note: the f-string above produces "}}" via the dict's "}" + closure "}"
        # Cleaner reconstruction:
        agent_text = (
            "```tool_call\n"
            '{"name": "done", "args": {"reason": "stopping"}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "write_candidate", "args": '
            f'{{"filename": "candidate_0.json", "boundary": {boundary_json}}}}}\n'
            "```"
        )
        result = run_cycle(session, lambda _: agent_text)
        # write_candidate must have run despite appearing after done
        assert len(result.candidates) == 1
        assert result.candidates[0].name == "candidate_0.json"

    def test_multi_turn_conversation(self, tmp_path):
        """Agent takes multiple turns: query, then done."""
        session = _session(tmp_path)
        # Pre-populate db with one row so query returns
        import sqlite3

        conn = sqlite3.connect(session.ctx.db_path)
        conn.execute("CREATE TABLE metrics (id INTEGER, feasibility REAL)")
        conn.execute("INSERT INTO metrics VALUES (1, 0.5)")
        conn.commit()
        conn.close()

        responses = iter(
            [
                '```tool_call\n{"name": "query_db", "args": {"sql": "SELECT id FROM metrics"}}\n```',
                '```tool_call\n{"name": "done", "args": {"reason": "done"}}\n```',
            ]
        )
        result = run_cycle(session, lambda _: next(responses))
        # Two round-trips happened (query, then done), so turn_count == 2
        assert result.turn_count == 2
        assert result.done_reason == "done"

    def test_max_turns_cap(self, tmp_path):
        session = _session(tmp_path)
        # Loop forever - never call done
        looping_response = (
            '```tool_call\n{"name": "list_files", "args": {"glob": "*"}}\n```'
        )
        result = run_cycle(session, lambda _: looping_response, max_turns=3)
        assert result.turn_count == 3
        assert result.error == "max_turns_no_output"  # no candidates emitted

    def test_requires_ctx(self, tmp_path):
        session = CycleSession(messages=[{"role": "user", "content": "hi"}])
        with pytest.raises(ValueError, match="ctx must be set"):
            run_cycle(session, lambda _: "")

    def test_compaction_triggers_above_budget(self, tmp_path):
        session = _session(tmp_path)
        session.messages = [
            {"role": "system", "content": "x" * 1_000_000}
        ]  # ~250k tokens
        # Add enough turn blocks to be compactable
        for t in range(8):
            session.messages.extend(
                [
                    {"role": "assistant", "content": f"turn {t}"},
                    {"role": "tool", "content": f"result {t}"},
                ]
            )
        called = []

        def summarize(slice_):
            called.append(len(list(slice_)))
            return "SUMMARY"

        # Single turn that immediately ends
        responses = iter(['```tool_call\n{"name": "done", "args": {}}\n```'])
        run_cycle(session, lambda _: next(responses), summarize=summarize)
        assert called  # summarizer was invoked

    def test_compaction_budget_uses_explicit_limit_first(self):
        assert (
            compact_token_budget(
                context_window_tokens=1_000_000,
                explicit_token_limit=123_456,
                headroom_frac=0.10,
            )
            == 123_456
        )

    def test_compaction_budget_derives_from_context_window(self):
        assert (
            compact_token_budget(
                context_window_tokens=1_000_000,
                explicit_token_limit=None,
                headroom_frac=0.10,
            )
            == 900_000
        )

    def test_compaction_budget_falls_back_when_window_unknown(self):
        assert (
            compact_token_budget(
                context_window_tokens=None,
                explicit_token_limit=None,
                headroom_frac=0.10,
            )
            == 200_000
        )

    def test_compaction_uses_reported_tokens_when_estimate_is_lower(self, tmp_path):
        session = _session(tmp_path)
        for t in range(8):
            session.messages.extend(
                [
                    {"role": "assistant", "content": f"turn {t}"},
                    {"role": "tool", "content": f"result {t}"},
                ]
            )
        called = []
        responses = iter(
            [
                LlmTurnResponse(
                    '```tool_call\n{"name": "list_files", "args": {"glob": "*"}}\n```',
                    total_tokens=999_999,
                ),
                '```tool_call\n{"name": "done", "args": {}}\n```',
            ]
        )

        def summarize(slice_):
            called.append(len(list(slice_)))
            return "SUMMARY"

        result = run_cycle(
            session,
            lambda _: next(responses),
            summarize=summarize,
            token_budget=200_000,
            max_turns=5,
        )

        assert result.error is None
        # Exactly ONE compaction: the inflated report triggers it, and the
        # successful shrink must clear the stale reported count — otherwise
        # the trigger stays poisoned and compaction re-fires on every
        # remaining turn (an extra summarizer LLM call per turn).
        assert len(called) == 1
        assert session.reported_token_usage is None

    def test_compaction_failure_aborts_after_two(self, tmp_path):
        session = _session(tmp_path)
        session.messages = [{"role": "system", "content": "x" * 1_000_000}]
        for t in range(8):
            session.messages.extend(
                [
                    {"role": "assistant", "content": f"t{t}"},
                    {"role": "tool", "content": f"r{t}"},
                ]
            )

        def boom(_):
            raise RuntimeError("summary LLM down")

        # Looping response so we'd take many turns
        looping = '```tool_call\n{"name": "list_files", "args": {"glob": "*"}}\n```'
        result = run_cycle(session, lambda _: looping, summarize=boom, max_turns=10)
        assert result.error == "compaction_failed"

    def test_terminal_with_reads_rejects_whole_response(self, tmp_path):
        """A terminal bundled with reads rejects the whole response.

        Cycle 3/4 v14 regression: letting writes through after skipped
        reads allowed candidate emission based on assistant-authored fake
        results. No write or terminal dispatch is safe in this shape.
        """
        session = _session(tmp_path)
        boundary_json = json.dumps(
            {
                "r_cos": [[1.0, 1.0, 1.0]],
                "z_sin": [[0.0, 0.0, 0.0]],
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }
        )
        # Bundle: stop_run, write_candidate, query_db, read_file, list_files
        agent_text = (
            "```tool_call\n"
            '{"name": "stop_run", "args": {"reason": "abort"}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "write_candidate", "args": '
            f'{{"filename": "candidate_0.json", "boundary": {boundary_json}}}}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "query_db", "args": {"sql": "SELECT 1"}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "read_file", "args": {"path": "missing.txt"}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "list_files", "args": {"glob": "*"}}\n'
            "```"
        )
        responses = iter(
            [
                agent_text,
                _RETRY_DONE,
            ]
        )
        result = run_cycle(session, lambda _: next(responses))

        assert result.done_reason == "retry clean"
        assert result.stop_run is False
        assert not (session.ctx.run_dir / "STOP").exists()
        assert result.candidates == []
        protocol_errors = [
            p
            for p in _tool_result_payloads(session)
            if not p["ok"] and PAYLOAD_KEY_PROTOCOL_ERROR in p["payload"]
        ]
        assert len(protocol_errors) == 1
        assert (
            "entire response is rejected"
            in protocol_errors[0]["payload"][PAYLOAD_KEY_PROTOCOL_ERROR]
        )
        # Regression: tool_result messages must NOT use role="tool" — the
        # OAuth proxy returns 400 for that role.
        tool_msgs = [
            m
            for m in session.messages
            if isinstance(m.get("content"), str)
            and m["content"].startswith("```tool_result[")
        ]
        for m in tool_msgs:
            assert m["role"] == "user"

    def test_done_preserves_run_python_bulk_write_path(self, tmp_path):
        """The agent's natural workflow bundles a generation script with
        ``done`` in one response (run_python writes candidate_<n>.json into
        staging, then done). ``run_python`` is a write tool — it must NOT
        be skipped before terminals or the agent's emission vanishes."""
        session = _session(tmp_path)
        boundary_json = json.dumps(
            {
                "r_cos": [[1.0, 1.0, 1.0]],
                "z_sin": [[0.0, 0.0, 0.0]],
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }
        )
        # run_python writes a single valid candidate to staging then exits.
        py_code = (
            "import json, pathlib\n"
            f"pathlib.Path('candidate_0.json').write_text({json.dumps(boundary_json)})\n"
        )
        agent_text = (
            "```tool_call\n"
            f'{{"name": "run_python", "args": {{"code": {json.dumps(py_code)}}}}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "done", "args": {"reason": "emitted via run_python"}}\n'
            "```"
        )
        result = run_cycle(session, lambda _: agent_text)
        assert result.done_reason == "emitted via run_python"
        # run_python wrote candidate_0.json — _run_python appended it to
        # ctx.candidates_written, so it must surface in the result.
        assert len(result.candidates) == 1
        assert result.candidates[0].name == "candidate_0.json"

    def test_reads_before_terminal_reject_whole_response(self, tmp_path):
        """Cycle 10 (experiment 37) regression: when reads appear BEFORE a
        terminal in the same response, the whole response is rejected.
        The previous permissive skip still allowed downstream terminal
        handling after data the agent never received."""
        session = _session(tmp_path)
        # Order: query_db, read_file, list_files THEN done in same response.
        agent_text = (
            "```tool_call\n"
            '{"name": "query_db", "args": {"sql": "SELECT 1"}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "read_file", "args": {"path": "missing.txt"}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "list_files", "args": {"glob": "*"}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "done", "args": {"reason": "investigate-then-stop"}}\n'
            "```"
        )
        responses = iter(
            [
                agent_text,
                _RETRY_DONE,
            ]
        )
        result = run_cycle(session, lambda _: next(responses))
        assert result.done_reason == "retry clean"
        protocol_errors = [
            p
            for p in _tool_result_payloads(session)
            if not p["ok"] and PAYLOAD_KEY_PROTOCOL_ERROR in p["payload"]
        ]
        assert len(protocol_errors) == 1

    def test_malformed_call_with_terminal_rejects_whole_response(self, tmp_path):
        session = _session(tmp_path)
        boundary_json = json.dumps(
            {
                "r_cos": [[1.0, 1.0, 1.0]],
                "z_sin": [[0.0, 0.0, 0.0]],
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }
        )
        agent_text = (
            "```tool_call\n"
            '{"name": "query_db", "args": \n'
            "```\n"
            "```tool_call\n"
            '{"name": "write_candidate", "args": '
            f'{{"filename": "candidate_0.json", "boundary": {boundary_json}}}}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "done", "args": {"reason": "invalid read but done"}}\n'
            "```"
        )
        responses = iter(
            [
                agent_text,
                _RETRY_DONE,
            ]
        )
        result = run_cycle(session, lambda _: next(responses))
        assert result.done_reason == "retry clean"
        assert result.candidates == []
        assert {"role": "assistant", "content": agent_text} in session.messages
        malformed_results = [
            p
            for p in _tool_result_payloads(session)
            if not p["ok"] and "invalid JSON" in str(p["payload"])
        ]
        assert len(malformed_results) == 1

    def test_assistant_tool_result_retries_same_cycle(self, tmp_path):
        session = _session(tmp_path)
        responses = iter(
            [
                '```tool_result[c-0-0]\n{"ok": true, "payload": {"rows": [[1]]}}\n```',
                _RETRY_DONE,
            ]
        )
        result = run_cycle(session, lambda _: next(responses))
        assert result.done_reason == "retry clean"
        protocol_results = [
            p
            for p in _tool_result_payloads(session)
            if not p["ok"] and "must not emit tool_result" in str(p["payload"])
        ]
        assert len(protocol_results) == 1

    def test_multiple_terminal_calls_only_first_honored(self, tmp_path):
        """Cycle 10 (experiment 37) regression: agent emitted TWO ``done``
        calls in one response — the first defeatist ("no candidates
        emitted") and the second optimistic ("emitted batch"). Previously
        the second overwrote ``done_reason`` via last-wins. Now: only the
        first terminal is honored; extras come back as protocol_error
        tool_results so the agent learns the rule."""
        session = _session(tmp_path)
        agent_text = (
            "```tool_call\n"
            '{"name": "done", "args": {"reason": "first truthful done"}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "done", "args": {"reason": "second optimistic done"}}\n'
            "```"
        )
        result = run_cycle(session, lambda _: agent_text)
        # First done's reason wins.
        assert result.done_reason == "first truthful done"
        # Second done returned a protocol_error result.
        protocol_errors = [
            p
            for p in _tool_result_payloads(session)
            if not p["ok"] and PAYLOAD_KEY_PROTOCOL_ERROR in p["payload"]
        ]
        assert len(protocol_errors) == 1
        assert (
            "only the first"
            in protocol_errors[0]["payload"][PAYLOAD_KEY_PROTOCOL_ERROR]
        )

    def test_empty_output_with_tool_failures_classified(self, tmp_path):
        """Cycle 10 (experiment 37) regression: agent emitted run_python
        that failed (sandbox error) bundled with done. ``candidates_written``
        was empty AND a non-terminal tool returned ok=False, so the cycle
        is classified ``empty_output_done`` rather than appearing as a
        normal frontier_unchanged cycle in post-run analysis."""
        session = _session(tmp_path)
        # Use a forbidden import to force run_python to fail before any
        # candidate file is written.
        py_code = "import os\nos.environ['X']='y'\n"
        agent_text = (
            "```tool_call\n"
            f'{{"name": "run_python", "args": {{"code": {json.dumps(py_code)}}}}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "done", "args": {"reason": "claimed emission but ran nothing"}}\n'
            "```"
        )
        result = run_cycle(session, lambda _: agent_text)
        assert result.candidates == []
        assert result.error == ERROR_EMPTY_OUTPUT_DONE
        assert result.done_reason == "claimed emission but ran nothing"

    def test_clean_no_op_cycle_is_not_empty_output_done(self, tmp_path):
        """Negative case for fix 3: a cycle that emits 0 candidates with
        NO failed tool calls (agent legitimately decided to do nothing
        this cycle) is NOT classified as empty_output_done. Only cycles
        where tool failures contributed to the zero-output state get the
        new error_type."""
        session = _session(tmp_path)
        agent_text = (
            "```tool_call\n"
            '{"name": "done", "args": {"reason": "nothing worth emitting"}}\n'
            "```"
        )
        result = run_cycle(session, lambda _: agent_text)
        assert result.candidates == []
        assert result.error is None  # NOT empty_output_done
        assert result.done_reason == "nothing worth emitting"

    def test_oauth_refresh_failure_classified_and_checkpointed(self, tmp_path):
        """Codex F4 regression: AuthRefreshError from llm_invoke is mapped
        to error_type='oauth_refresh_failed' (not generic llm_invoke_failed)
        and the partial session is checkpointed for postmortem."""
        from harness.auth import AuthRefreshError

        session = _session(tmp_path)

        def boom(_):
            raise AuthRefreshError("token refresh denied: 400 Bad Request")

        result = run_cycle(session, boom)
        assert result.error == "oauth_refresh_failed"

        sessions_dir = session.ctx.run_dir / "sessions"
        assert sessions_dir.exists()
        checkpoints = list(sessions_dir.glob("turn_*_partial.json"))
        assert len(checkpoints) == 1
        payload = json.loads(checkpoints[0].read_text())
        assert payload["error"] == "oauth_refresh_failed"
        assert "token refresh denied" in payload["reason"]
        assert "messages" in payload
