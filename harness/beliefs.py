"""Bayesian surprise via graded Dirichlet belief shifts.

Essence ported from AutoDiscovery (Agarwal et al., NeurIPS 2025;
github.com/allenai/autodiscovery). The production path elicits a
three-bucket feasible-candidate fraction before and after evidence is revealed.

Math:
  Buckets:   <10%, 10-50%, >50% feasible candidates
  Prior:     Dirichlet(1 + counts_pre)
  Posterior: Dirichlet(1 + counts_pre + counts_post)
  Surprise:  KL(posterior || prior), gated to 0 unless the dominant
             pre/post bucket changes

The Dirichlet KL uses the multivariate beta function expressed in logspace
with ``scipy.special.gammaln`` and ``scipy.special.digamma``.

Internal deps: (none)
External deps: asyncio, scipy.special
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Literal, Protocol

from scipy.special import digamma, gammaln

FeasibilityBucket = Literal["lt_10", "10_50", "gt_50"]
_BUCKETS: tuple[FeasibilityBucket, ...] = ("lt_10", "10_50", "gt_50")


class GuideLLM(Protocol):
    """Sample categorical beliefs about feasible-candidate yield."""

    async def feasibility_bucket(self, prompt: str) -> FeasibilityBucket: ...


def dirichlet_kl(alpha_post: tuple[float, ...], alpha_pre: tuple[float, ...]) -> float:
    """KL(Dirichlet(alpha_post) || Dirichlet(alpha_pre))."""
    if len(alpha_post) != len(alpha_pre):
        raise ValueError(
            "Dirichlet parameter vectors must have the same length; "
            f"got {len(alpha_post)} and {len(alpha_pre)}"
        )
    alpha_post_sum = sum(alpha_post)
    alpha_pre_sum = sum(alpha_pre)
    log_beta_pre = sum(gammaln(a) for a in alpha_pre) - gammaln(alpha_pre_sum)
    log_beta_post = sum(gammaln(a) for a in alpha_post) - gammaln(alpha_post_sum)
    psi_post_sum = digamma(alpha_post_sum)
    return float(
        log_beta_pre
        - log_beta_post
        + sum(
            (post - pre) * (digamma(post) - psi_post_sum)
            for post, pre in zip(alpha_post, alpha_pre, strict=True)
        )
    )


def _bucket_counts(results: Sequence[FeasibilityBucket]) -> tuple[int, int, int]:
    return (
        results.count("lt_10"),
        results.count("10_50"),
        results.count("gt_50"),
    )


def _dominant_bucket(counts: tuple[int, int, int]) -> FeasibilityBucket | None:
    high = max(counts)
    if counts.count(high) != 1:
        return None
    return _BUCKETS[counts.index(high)]


async def bayesian_surprise(
    strategy_md: str,
    vmec_results: str,
    guide_llm: GuideLLM,
    n: int = 5,
) -> float:
    """KL between graded prior/posterior beliefs about feasible yield.

    Samples ``n`` categorical answers before and after evidence is revealed:
    ``<10%``, ``10-50%``, or ``>50%`` feasible candidates. The samples define
    Dirichlet prior/posterior parameters. Surprise counts only when both
    sample sets have a unique dominant bucket and that bucket changes;
    unchanged or tied bucket membership returns 0.0.
    """
    prior_q = (
        f"Strategy:\n{strategy_md}\n\n"
        "What fraction of candidates will be feasible? "
        "Choose: <10%, 10-50%, >50%."
    )
    post_q = (
        f"{prior_q}\n\nEvidence: VMEC results = {vmec_results}.\n"
        "Now: what fraction of candidates will be feasible? "
        "Choose: <10%, 10-50%, >50%."
    )

    pre_results, post_results = await asyncio.gather(
        asyncio.gather(*(guide_llm.feasibility_bucket(prior_q) for _ in range(n))),
        asyncio.gather(*(guide_llm.feasibility_bucket(post_q) for _ in range(n))),
    )
    pre_counts = _bucket_counts(pre_results)
    post_counts = _bucket_counts(post_results)
    pre_bucket = _dominant_bucket(pre_counts)
    post_bucket = _dominant_bucket(post_counts)
    if pre_bucket is None or post_bucket is None or pre_bucket == post_bucket:
        return 0.0

    alpha_pre = tuple(float(1 + count) for count in pre_counts)
    alpha_post = tuple(
        float(1 + pre_count + post_count)
        for pre_count, post_count in zip(pre_counts, post_counts, strict=True)
    )
    return dirichlet_kl(alpha_post, alpha_pre)


__all__ = [
    "FeasibilityBucket",
    "GuideLLM",
    "bayesian_surprise",
    "dirichlet_kl",
]
