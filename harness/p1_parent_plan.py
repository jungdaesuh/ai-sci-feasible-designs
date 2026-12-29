"""Assign measured P1 shapes and reserve one in four assignments for a new family."""

from __future__ import annotations

import sqlite3
from itertools import groupby

from harness.strategy_config import P1AncestrySignal
from harness.strategy_selection import (
    CandidateParent,
    load_candidate_measurements,
    rank_candidate_parents,
)


def assign_p1_parents(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    cycle_id: int,
    k: int,
    use_surprise: bool,
    use_ancestry: bool = False,
    ancestry_signal: P1AncestrySignal | None = None,
    target_nfp_domain: tuple[int, ...] | None = None,
    measurements: tuple[CandidateParent, ...] | None = None,
) -> tuple[CandidateParent | None, ...]:
    """Choose distinct parents. Ancestry reranks only measured exploration slots.

    Only share measurements between policies in the same decision snapshot.
    The legacy ancestry switch defaults to surprise. An explicit signal uses
    either surprise or a positive physics percentile, discounted by child count.
    Ties prefer fewer children, then the original order.
    """

    signal = ancestry_signal or ("surprise" if use_ancestry else None)
    assigned: list[CandidateParent | None] = []
    used_families: set[str] = set()
    used_shapes: set[str] = set()
    rankings: dict[bool, tuple[CandidateParent, ...]] = {}
    exploration: list[tuple[int, CandidateParent]] = []

    def next_unused(prefer_surprise: bool) -> CandidateParent | None:
        nonlocal measurements
        if measurements is None:
            measurements = load_candidate_measurements(conn, experiment_id)
        if prefer_surprise not in rankings:
            rankings[prefer_surprise] = rank_candidate_parents(
                measurements,
                k=None if signal is not None and prefer_surprise else k,
                use_surprise=use_surprise,
                prefer_surprise=prefer_surprise,
                target_nfp_domain=target_nfp_domain,
            )
        return next(
            (
                parent
                for parent in rankings[prefer_surprise]
                if parent.family not in used_families
                and parent.design_hash not in used_shapes
            ),
            None,
        )

    for leaf in range(k):
        slot = (cycle_id * k + leaf) % 4
        parent = None
        # The surprise slot falls back to physics ranking when all families in
        # its feasibility tier are already assigned.
        if slot == 1 and use_surprise:
            parent = next_unused(prefer_surprise=True)
            if signal is not None and parent is not None:
                exploration.append((leaf, parent))
        if slot != 3 and parent is None:
            parent = next_unused(prefer_surprise=False)
        assigned.append(parent)
        if parent is not None:
            used_families.add(parent.family)
            used_shapes.add(parent.design_hash)

    if exploration:
        children: dict[str, int] = dict(
            conn.execute(
                """
                SELECT e.parent_sha, COUNT(*)
                FROM strategy_edges e
                JOIN strategies parent ON parent.sha = e.parent_sha
                JOIN strategies child ON child.sha = e.child_sha
                WHERE parent.experiment_id = ? AND child.experiment_id = ?
                GROUP BY e.parent_sha
                """,
                (experiment_id, experiment_id),
            )
        )

        # Reserve the whole control plan, so a replacement cannot displace a
        # physics pick. Equal field periods also preserve the novel slot target.
        for leaf, control in exploration:
            used_families.remove(control.family)
            used_shapes.remove(control.design_hash)
            pool = tuple(
                option
                for option in rankings[True]
                if option.n_field_periods == control.n_field_periods
                and option.family not in used_families
                and option.design_hash not in used_shapes
            )
            scores = (
                _physics_percentiles(pool)
                if signal == "physics"
                else {p.candidate_id: max(0.0, p.surprise or 0.0) for p in pool}
            )

            def ancestry_rank(
                parent: CandidateParent, scores: dict[int, float] = scores
            ) -> tuple[float, int]:
                child_count = children.get(parent.strategy_sha or "", 0)
                return -(scores[parent.candidate_id] / (1 + child_count)), child_count

            parent = min(pool, key=ancestry_rank)
            assigned[leaf] = parent
            used_families.add(parent.family)
            used_shapes.add(parent.design_hash)
    return tuple(assigned)


def _physics_percentiles(
    pool: tuple[CandidateParent, ...],
) -> dict[int, float]:
    """Rank the common feasibility tier by average rank, with lower values better."""

    def metric(parent: CandidateParent) -> float:
        return parent.objective if parent.is_feasible else parent.violation

    size = len(pool)
    rank = size
    scores = {}
    for _, group in groupby(sorted(pool, key=metric), key=metric):
        tied = tuple(group)
        percentile = (rank - (len(tied) - 1) / 2) / size
        scores.update((parent.candidate_id, percentile) for parent in tied)
        rank -= len(tied)
    return scores


def p1_parent_instruction(parent: CandidateParent | None) -> str:
    """Tell the agent exactly which geometry to retrieve, or request a new family."""
    if parent is None:
        return (
            "Explore a new P1 design family this cycle. Generate a fresh boundary "
            "and record its strategy so later measurements can be attributed."
        )
    goal = (
        "Reduce maximum elongation while retaining feasibility."
        if parent.is_feasible
        else "Repair the largest constraint violation."
    )
    return (
        f"Start from measured P1 candidate {parent.candidate_id} "
        f"(design hash {parent.design_hash}, "
        f"maximum elongation {parent.objective:.8g}, "
        f"constraint violation {parent.violation:.8g}). "
        f"Read its shape with query_db: SELECT params_json FROM candidates "
        f"WHERE id = {parent.candidate_id}. {goal} Record the strategy for your child."
    )
