"""Tests for LLM-driven message-history compaction."""

from __future__ import annotations


from harness.compaction import compact, summarization_prompt


def _msg(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def _block(turn_id: int, n_tools: int = 1) -> list[dict]:
    """One turn-block: assistant message + N tool results."""
    return [
        _msg("assistant", f"turn {turn_id} response"),
        *[_msg("tool", f"turn {turn_id} tool result {i}") for i in range(n_tools)],
    ]


class TestCompact:
    def test_preserves_real_proxy_tool_results_with_assistant_calls(self):
        msgs = [_msg("system", "sys"), _msg("user", "start")]
        for turn_id in range(5):
            msgs.extend(
                [
                    _msg("assistant", f"call {turn_id}"),
                    _msg("user", f"```tool_result[c-{turn_id}]\n{{}}\n```"),
                ]
            )

        summarized = []
        out = compact(
            msgs,
            summarize_fn=lambda older: summarized.extend(older) or "summary",
            preserve_turns=3,
        )

        assert out[2:] == msgs[-6:]
        assert summarized == msgs[1:-6]

    def test_repeated_compaction_replaces_summary_and_preserves_instructions(self):
        instructions = [_msg("system", "sys1"), _msg("system", "sys2")]
        msgs = instructions + _block(0) + _block(1)
        for iteration in range(4):
            summarized = []
            previous_summary = msgs[2] if iteration else None
            msgs = compact(
                msgs,
                summarize_fn=lambda older: summarized.extend(older) or "summary",
                preserve_turns=1,
            )
            assert msgs[:2] == instructions
            assert sum(m["role"] == "system" for m in msgs) == 3
            if previous_summary is not None:
                assert summarized[0] == previous_summary
            assert msgs[-2:] == _block(iteration + 1)
            msgs.extend(_block(iteration + 2))

    def test_genuine_user_message_remains_a_boundary(self):
        msgs = _block(0) + [_msg("user", "new instructions")] + _block(1)
        summarized = []
        out = compact(
            msgs,
            summarize_fn=lambda older: summarized.extend(older) or "summary",
            preserve_turns=2,
        )
        assert summarized == _block(0)
        assert out[1:] == msgs[2:]

    def test_passthrough_below_threshold(self):
        # 3 turns, preserve_turns=5 -> nothing to compact
        msgs = [_msg("system", "sys"), _msg("user", "u")]
        for t in range(3):
            msgs.extend(_block(t))
        out = compact(msgs, summarize_fn=lambda _: "should not be called")
        assert out == msgs

    def test_compacts_when_over_threshold(self):
        msgs = [_msg("system", "sys"), _msg("user", "go")]
        for t in range(10):
            msgs.extend(_block(t, n_tools=2))
        called_with: list[list[dict]] = []

        def summarize(slice_):
            called_with.append(list(slice_))
            return "SUMMARY OF OLD TURNS"

        out = compact(msgs, summarize_fn=summarize, preserve_turns=5)
        # Summarizer was called once with older messages
        assert len(called_with) == 1
        # Output: head (system) + summary + last 5 turns (5 * 3 messages = 15) + initial user
        # Note: user message is itself a turn-start; first 6 turns get compacted
        roles = [m["role"] for m in out]
        assert roles[0] == "system"  # original system
        assert roles[1] == "system"  # summary message
        assert "SUMMARY OF OLD TURNS" in out[1]["content"]
        # Recent assistant turns survive
        assert out[-1]["role"] == "tool"

    def test_summarizer_failure_returns_input(self):
        msgs = [_msg("system", "sys")]
        for t in range(10):
            msgs.extend(_block(t))

        def boom(_slice):
            raise RuntimeError("LLM failed")

        out = compact(msgs, summarize_fn=boom, preserve_turns=5)
        assert out == msgs  # unchanged

    def test_transient_api_error_propagates(self):
        """C3 regression: TransientAPIError must bubble up so the governor
        can record it as a transient API event, not as compaction_failed."""
        import pytest

        from harness.decision_client import TransientAPIError

        msgs = [_msg("system", "sys")]
        for t in range(10):
            msgs.extend(_block(t))

        def transient(_slice):
            raise TransientAPIError("network blip")

        with pytest.raises(TransientAPIError):
            compact(msgs, summarize_fn=transient, preserve_turns=5)

    def test_does_not_mutate_input(self):
        msgs = [_msg("system", "sys"), _msg("assistant", "a"), _msg("tool", "t")]
        original = list(msgs)
        compact(msgs, summarize_fn=lambda _: "x", preserve_turns=1)
        assert msgs == original

    def test_empty_input(self):
        out = compact([], summarize_fn=lambda _: "x")
        assert out == []

    def test_preserves_leading_system_messages(self):
        msgs = [
            _msg("system", "sys1"),
            _msg("system", "sys2"),
        ]
        for t in range(8):
            msgs.extend(_block(t))
        out = compact(msgs, summarize_fn=lambda _: "S", preserve_turns=3)
        # Both system messages preserved verbatim
        assert out[0] == _msg("system", "sys1")
        assert out[1] == _msg("system", "sys2")
        # Then the synthesized summary
        assert out[2]["role"] == "system"
        assert "S" in out[2]["content"]


class TestSummarizationPrompt:
    def test_prompt_text_present(self):
        text = summarization_prompt()
        assert isinstance(text, str)
        assert len(text) > 100
        # Critical preservation requirements
        assert "SQL query" in text
        assert "hypothesis" in text.lower()
        assert "candidate" in text.lower()
