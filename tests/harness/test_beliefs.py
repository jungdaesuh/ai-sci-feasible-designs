"""Unit tests for harness.beliefs.

Graded categorical beliefs use a Dirichlet KL and a dominant-bucket gate.

Async test bridging: the project does not ship pytest-asyncio in the
physics test environment, so the async tests drive ``asyncio.run``
directly inside synchronous ``test_*`` functions. This keeps the
test surface dependency-light and consistent with the rest of the
harness test suite (which has no other async tests today).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator, Sequence

import pytest

from harness.beliefs import (
    FeasibilityBucket,
    bayesian_surprise,
    dirichlet_kl,
)
from harness.guide_client import _parse_feasibility_bucket

# ---------------------------------------------------------------------------
# dirichlet_kl — pure math
# ---------------------------------------------------------------------------


def test_dirichlet_kl_zero_when_distributions_equal() -> None:
    assert dirichlet_kl((2.0, 3.0, 4.0), (2.0, 3.0, 4.0)) == pytest.approx(
        0.0, abs=1e-12
    )


def test_dirichlet_kl_positive_when_distributions_differ() -> None:
    assert dirichlet_kl((6.0, 1.0, 2.0), (2.0, 4.0, 3.0)) > 0.0


def test_dirichlet_kl_matches_known_closed_form() -> None:
    reference = 5.830748240339287
    assert dirichlet_kl((6.0, 1.0, 2.0), (2.0, 4.0, 3.0)) == pytest.approx(
        reference, abs=1e-12
    )


# ---------------------------------------------------------------------------
# bayesian_surprise — fakes + async bridging
# ---------------------------------------------------------------------------


class _FakeGuide:
    """Deterministic GuideLLM stub for graded and binary paths.

    The two prompt phases are distinguished by the prompt prefix — the
    posterior prompt contains "Evidence:", the prior prompt does not.
    """

    def __init__(
        self,
        prior_sequence: Sequence[FeasibilityBucket] | None = None,
        post_sequence: Sequence[FeasibilityBucket] | None = None,
        per_call_sleep: float = 0.0,
    ) -> None:
        self._pre: Iterator[FeasibilityBucket] = iter(prior_sequence or [])
        self._post: Iterator[FeasibilityBucket] = iter(post_sequence or [])
        self._per_call_sleep = per_call_sleep
        self.call_count = 0
        self.prompts: list[str] = []

    async def feasibility_bucket(self, prompt: str) -> FeasibilityBucket:
        self.call_count += 1
        self.prompts.append(prompt)
        if self._per_call_sleep > 0:
            await asyncio.sleep(self._per_call_sleep)
        if "Evidence:" in prompt:
            return next(self._post)
        return next(self._pre)


def _bucket_sequence(*values: FeasibilityBucket) -> tuple[FeasibilityBucket, ...]:
    return values


def _repeat_bucket(
    bucket: FeasibilityBucket, count: int
) -> tuple[FeasibilityBucket, ...]:
    return tuple(bucket for _ in range(count))


def test_bayesian_surprise_returns_zero_when_polarity_not_flipped() -> None:
    """Same dominant bucket before and after → no directional belief shift."""
    guide = _FakeGuide(
        prior_sequence=_repeat_bucket("10_50", 5),
        post_sequence=_repeat_bucket("10_50", 5),
    )
    result = asyncio.run(bayesian_surprise("strategy", "evidence", guide, n=5))
    assert result == 0.0


def test_bayesian_surprise_returns_positive_when_polarity_flipped() -> None:
    """Dominant bucket changes before→after, so Dirichlet KL is counted."""
    guide = _FakeGuide(
        prior_sequence=_repeat_bucket("lt_10", 5),
        post_sequence=_repeat_bucket("gt_50", 5),
    )
    result = asyncio.run(bayesian_surprise("strategy", "evidence", guide, n=5))
    assert result == pytest.approx(2.5751746674277003, abs=1e-12)


def test_bayesian_surprise_returns_zero_when_bucket_membership_ties() -> None:
    guide = _FakeGuide(
        prior_sequence=_bucket_sequence("lt_10", "lt_10", "10_50", "10_50", "gt_50"),
        post_sequence=_bucket_sequence("lt_10", "10_50", "10_50", "gt_50", "gt_50"),
    )
    result = asyncio.run(bayesian_surprise("strategy", "evidence", guide, n=5))
    assert result == 0.0


def test_bayesian_surprise_prompt_asks_for_graded_feasible_fraction() -> None:
    guide = _FakeGuide(
        prior_sequence=["lt_10"],
        post_sequence=["gt_50"],
    )
    asyncio.run(bayesian_surprise("strategy", "evidence", guide, n=1))
    assert all(
        "What fraction of candidates will be feasible? "
        "Choose: <10%, 10-50%, >50%." in prompt
        for prompt in guide.prompts
    )


def test_bayesian_surprise_runs_calls_in_parallel() -> None:
    """asyncio.gather must run the 2n bucket calls concurrently.

    With per_call_sleep=0.1 and n=5, sequential execution would take
    ~1.0s (10 calls × 0.1s). Parallel execution should take ~0.1s
    plus event-loop overhead. Soft tolerance: assert total wall-clock
    is < 0.5s — well under the sequential lower bound but generous
    enough for slow CI machines.
    """
    guide = _FakeGuide(
        prior_sequence=_repeat_bucket("lt_10", 5),
        post_sequence=_repeat_bucket("gt_50", 5),
        per_call_sleep=0.1,
    )
    start = time.perf_counter()
    asyncio.run(bayesian_surprise("strategy", "evidence", guide, n=5))
    elapsed = time.perf_counter() - start
    # 10 sequential calls would be ~1.0s. Parallel execution should be ~0.1s.
    # Generous bound for CI jitter.
    assert elapsed < 0.5, f"Expected parallel execution (~0.1s); got {elapsed:.3f}s"
    assert guide.call_count == 10  # n=5 prior + n=5 post = 10 total


def test_parse_feasibility_bucket_robustness() -> None:
    # Standard formats
    assert _parse_feasibility_bucket("<10%") == "lt_10"
    assert _parse_feasibility_bucket("10-50%") == "10_50"
    assert _parse_feasibility_bucket(">50%") == "gt_50"

    # Formatting artifacts (model dialect drift / punctuation)
    assert _parse_feasibility_bucket("<10%>") == "lt_10"
    assert _parse_feasibility_bucket("<10-50%>") == "10_50"
    assert _parse_feasibility_bucket("<>50%>") == "gt_50"
    assert _parse_feasibility_bucket(">50%>") == "gt_50"
    assert _parse_feasibility_bucket("  <10%  ") == "lt_10"
    assert _parse_feasibility_bucket("<10%.\nSome explanation") == "lt_10"
    assert _parse_feasibility_bucket("<10-50%>; other stuff") == "10_50"

    # Trailing answer on its own final line (observed live: the fugu guide
    # reasoned in prose then ended with "\n\n10-50%" — leaf_ultra_bigto
    # cycle 2 rejected it and zeroed that strategy's surprise signal).
    assert (
        _parse_feasibility_bucket(
            "The slate is a diagnostic test. Expected success of roughly "
            "1 to 4 candidates out of 8 (12.5% to 50%).\n\n10-50%"
        )
        == "10_50"
    )
    assert _parse_feasibility_bucket("Reasoning first.\n<10%") == "lt_10"
    assert _parse_feasibility_bucket("Reasoning.\n`>50%`") == "gt_50"

    # Prose-final percentages must NOT false-positive: the last line is
    # not a bare bucket token, so the parse stays loud.
    with pytest.raises(ValueError, match="guide LLM must answer with one of"):
        _parse_feasibility_bucket("Success of 1-4 of 8 (12.5% to 50%).")

    # Bad formats
    with pytest.raises(ValueError, match="guide LLM must answer with one of"):
        _parse_feasibility_bucket("invalid")
    with pytest.raises(ValueError, match="guide LLM must answer with one of"):
        _parse_feasibility_bucket("")
