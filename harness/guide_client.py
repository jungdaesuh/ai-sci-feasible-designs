"""Adapter wrapping :class:`harness.decision_client.DecisionClient` to
satisfy :class:`harness.beliefs.GuideLLM`.

W2/C1 of STRATEGY_ARCHIVE_PLAN.md and STRATEGY_ARCHIVE_FOLLOWUP_PLAN.md.
:func:`harness.beliefs.bayesian_surprise` fans out async
``feasibility_bucket(prompt)`` calls via ``asyncio.gather``. The synchronous
client runs in the default thread pool to keep the event loop responsive;
strict categorical answer instructions and parsing implement the protocol.

Internal deps: harness.decision_client, harness.beliefs
External deps: asyncio, dataclasses
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from harness.beliefs import FeasibilityBucket
from harness.decision_client import DecisionClient

_FEASIBILITY_BUCKET_SUFFIX = "\n\nReply with exactly one option: <10%, 10-50%, or >50%."
_BUCKET_BY_TOKEN: dict[str, FeasibilityBucket] = {
    "<10%": "lt_10",
    "10-50%": "10_50",
    ">50%": "gt_50",
}


def _token_to_bucket(token: str) -> FeasibilityBucket | None:
    """Map one answer token to its bucket; ``None`` when it is not a bucket."""
    token = token.strip("`'\"*_.,;:")
    if token.endswith(">"):
        # Some replies wrap the answer in angle brackets. Keep its comparison sign.
        inner = token.removesuffix(">")
        return _BUCKET_BY_TOKEN.get(inner) or _BUCKET_BY_TOKEN.get(
            inner.removeprefix("<")
        )
    return _BUCKET_BY_TOKEN.get(token)


def _parse_feasibility_bucket(text: str) -> FeasibilityBucket:
    """Parse the bucket emitted by the guide LLM.

    Accepts the bucket as the leading token (the instructed format) or,
    when that fails, as the entire final non-empty line — guide models
    sometimes reason in prose first and put the answer alone on the last
    line (observed live: fugu guide, ``leaf_ultra_bigto`` cycle 2, whose
    rejection zeroed that strategy's surprise signal). The whole-line
    requirement keeps prose-final percentages like "(12.5% to 50%)." from
    false-positiving; anything else stays a loud ``ValueError``.
    """
    stripped = text.strip()
    first = stripped.split(None, 1)[0] if stripped else ""
    bucket = _token_to_bucket(first)
    if bucket is not None:
        return bucket
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if lines:
        bucket = _token_to_bucket(lines[-1])
        if bucket is not None:
            return bucket
    raise ValueError(
        f"guide LLM must answer with one of <10%, 10-50%, >50%; got {text!r}"
    )


@dataclass(frozen=True)
class CodexGuideLLM:
    """Wraps a :class:`DecisionClient` to satisfy :class:`GuideLLM`.

    The wrapped client is invoked off the event loop (via
    ``asyncio.to_thread``) because it issues blocking httpx calls. Each
    invocation is a one-message round-trip with a strict answer suffix,
    and the assistant's response is parsed as a categorical belief.
    """

    client: DecisionClient
    log_label: str = "guide_feasibility"

    async def feasibility_bucket(self, prompt: str) -> FeasibilityBucket:
        """Return the guide LLM's feasible-candidate fraction bucket."""
        response = await asyncio.to_thread(
            self.client.invoke,
            [{"role": "user", "content": prompt + _FEASIBILITY_BUCKET_SUFFIX}],
            instructions=None,
            log_label=self.log_label,
        )
        return _parse_feasibility_bucket(response)


__all__ = ["CodexGuideLLM"]
