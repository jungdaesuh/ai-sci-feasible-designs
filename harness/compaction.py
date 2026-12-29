"""LLM-driven message-history compaction.

When the running token count exceeds a budget, summarize older messages
into a single synthetic message and keep the recent N turns intact.

A *turn* is one assistant message plus the tool_result messages that
followed it (codex pattern). Preservation works in turn-blocks, not raw
message counts.

Failure mode: if the summarizer LLM call raises, return the input
messages unchanged. Caller decides whether to retry, accept the
over-budget state, or abort the cycle.
"""

from __future__ import annotations

import logging
from typing import Callable, Sequence

from harness.decision_client import TransientAPIError

log = logging.getLogger(__name__)

DEFAULT_PRESERVE_TURNS: int = 5
_HISTORY_PREFIX = (
    "## Compacted history\n\nThe following is a summary of earlier turns "
    "in this same cycle ("
)

_SUMMARIZATION_PROMPT: str = """\
You are summarizing an autonomous agent's investigation transcript so
that the agent can continue the same task in a new session with reduced
context. Produce a tight summary that preserves:

1. Every SQL query the agent ran AND its result (numerical values,
   not just descriptions).
2. Every hypothesis the agent stated AND whether evaluation supported
   or refuted it.
3. Every candidate boundary the agent emitted AND its measured
   feasibility/objective if known.
4. Every tool error encountered AND what the agent did about it.
5. The agent's current best understanding of which strategy directions
   are productive vs dead.

Drop: agent prose that did not lead to action; helper-function
definitions; speculative discussion that was overridden.

Format: bullet list under headings. Be specific and quantitative. Do
NOT add advice or recommendations of your own — only summarize what
the agent did and learned.
"""


def compact(
    messages: Sequence[dict],
    summarize_fn: Callable[[Sequence[dict]], str],
    *,
    preserve_turns: int = DEFAULT_PRESERVE_TURNS,
) -> list[dict]:
    """Replace older turns with one summary message; preserve last N turns.

    Args:
        messages: Conversation history (OpenAI chat format dicts with
            ``role`` and ``content``). Original leading system instructions
            are preserved; previous generated summaries are summarized again.
        summarize_fn: Callable that accepts a slice of messages and
            returns a string summary. Typically wraps an LLM call.
        preserve_turns: Number of trailing turn-blocks to keep intact.

    Returns:
        New message list. Same object NOT mutated.

    On summarizer failure (any exception), logs a warning and returns
    the input unchanged.
    """
    if not messages:
        return list(messages)

    head, body = _split_off_system(messages)
    prior_summaries = [msg for msg in head if _is_history_summary(msg)]
    head = [msg for msg in head if not _is_history_summary(msg)]
    turn_blocks = _group_into_turns(body)
    if len(turn_blocks) <= preserve_turns:
        return list(messages)

    older = turn_blocks[:-preserve_turns]
    recent = turn_blocks[-preserve_turns:]
    older_msgs = prior_summaries + [msg for block in older for msg in block]

    try:
        summary_text = summarize_fn(older_msgs)
    except TransientAPIError:
        # Transient API errors must propagate so the governor records them
        # as a transient API event (no failure penalty), instead of being
        # collapsed into a generic "compaction_failed" string.
        raise
    except Exception as exc:  # noqa: BLE001 - we explicitly catch all
        log.warning("compaction summarizer failed: %s; keeping full history", exc)
        return list(messages)

    summary_msg = {
        "role": "system",
        "content": (
            f"{_HISTORY_PREFIX}{len(older_msgs)} messages compressed).\n\n"
            f"{summary_text}"
        ),
    }
    out: list[dict] = list(head) + [summary_msg]
    for block in recent:
        out.extend(block)
    return out


def summarization_prompt() -> str:
    """The system prompt for the summarizer LLM call."""
    return _SUMMARIZATION_PROMPT


def _is_history_summary(message: dict) -> bool:
    """Recognize the generated summary format, including saved older histories."""
    content = message.get("content")
    return isinstance(content, str) and content.startswith(_HISTORY_PREFIX)


def _split_off_system(messages: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    """Pull leading ``system`` messages off the front; return (head, body)."""
    head: list[dict] = []
    i = 0
    while i < len(messages) and messages[i].get("role") == "system":
        head.append(messages[i])
        i += 1
    return head, list(messages[i:])


def _group_into_turns(messages: Sequence[dict]) -> list[list[dict]]:
    """Keep assistant calls with native or proxy user-role tool results.

    Genuine user messages start a new block. The proxy represents tool results
    as user messages with a ``tool_result[id]`` fence instead of a tool role.
    """
    blocks: list[list[dict]] = []
    current: list[dict] = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        proxy_tool_result = (
            role == "user"
            and isinstance(content, str)
            and content.startswith("```tool_result[")
        )
        if role in ("user", "assistant") and not proxy_tool_result:
            if current:
                blocks.append(current)
            current = [msg]
        else:
            if not current:
                # Orphan tool message before any user/assistant: keep it
                # in its own block to avoid silent loss.
                blocks.append([msg])
            else:
                current.append(msg)
    if current:
        blocks.append(current)
    return blocks
