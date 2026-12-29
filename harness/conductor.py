"""Algorithmic parent selection and preserved audit records for parallel runs."""

from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from harness.p1_parent_plan import assign_p1_parents, p1_parent_instruction
from harness.strategy_config import (
    StrategyArchiveConfig,
    is_candidate_search_policy,
    p1_ancestry_signal,
    uses_surprise,
)
from harness.strategy_selection import (
    NOVEL_LINEAGE_TOKEN,
    CandidateParent,
    select_lineages_for_parallel,
)

_CONDUCTOR_DECISIONS_TABLE = """
CREATE TABLE IF NOT EXISTS conductor_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle_id INTEGER NOT NULL,
    experiment_id INTEGER NOT NULL,
    conductor TEXT NOT NULL,
    chosen_plan_json TEXT NOT NULL,
    shadow_plan_json TEXT NOT NULL,
    fallback INTEGER NOT NULL DEFAULT 0,
    fallback_reason TEXT,
    nfp_entropy REAL NOT NULL,
    total_tokens INTEGER,
    latency_ms INTEGER,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    signal_shadow_plan_json TEXT
)
"""


@dataclass(frozen=True)
class LineageDirective:
    """One conductor-selected leaf assignment."""

    parent_sha: str
    target_nfp: int
    operator: str
    directive: str | None = None
    parent_design_hash: str | None = None


LineagePlan = tuple[LineageDirective, ...]
TargetNfpResolver = Callable[[int], int]


def active_lineage_ids(width: int, cycle_id: int, cap: int | None) -> tuple[int, ...]:
    """Rotate a bounded batch over the nominal slots, preserving their IDs."""
    if cap is None or cap >= width:
        return tuple(range(width))
    return tuple(sorted((cycle_id + offset) % width for offset in range(cap)))


@dataclass(frozen=True)
class ConductorRequest:
    """Runtime context needed to select and audit a lineage plan."""

    experiment_id: int
    constellaration_sha: str
    k: int
    cycle_id: int
    archive_config: StrategyArchiveConfig
    # Only populated inside the savepoint shared with counterfactual plans.
    measurements: tuple[CandidateParent, ...] | None = field(
        default=None, repr=False, kw_only=True
    )


class AlgorithmicConductor:
    """Control conductor wrapping the existing UCT + MAP-Elites selector."""

    def __init__(self, target_nfp_for_lineage: TargetNfpResolver) -> None:
        self._target_nfp_for_lineage = target_nfp_for_lineage

    def select(
        self, conn: sqlite3.Connection, request: ConductorRequest
    ) -> LineagePlan:
        policy = request.archive_config.p1_search_policy or "archive"
        if is_candidate_search_policy(policy):
            domain = request.archive_config.target_nfp_domain
            assigned = assign_p1_parents(
                conn,
                experiment_id=request.experiment_id,
                cycle_id=request.cycle_id,
                k=request.k,
                use_surprise=uses_surprise(policy),
                ancestry_signal=p1_ancestry_signal(policy),
                target_nfp_domain=domain,
                measurements=request.measurements,
            )
            nfp_counts = Counter(
                parent.n_field_periods for parent in assigned if parent is not None
            )
            plan: list[LineageDirective] = []
            for leaf, parent in enumerate(assigned):
                target_nfp = parent.n_field_periods if parent is not None else None
                if target_nfp is None:
                    # Fill gaps in the measured assignments and rotate ties by cycle.
                    least_used_count = min(nfp_counts[nfp] for nfp in domain)
                    least_used = [
                        nfp for nfp in domain if nfp_counts[nfp] == least_used_count
                    ]
                    target_nfp = least_used[request.cycle_id % len(least_used)]
                    nfp_counts[target_nfp] += 1
                plan.append(
                    LineageDirective(
                        parent_sha=(
                            (parent.strategy_sha or f"candidate:{parent.candidate_id}")
                            if parent
                            else f"{NOVEL_LINEAGE_TOKEN}:{leaf}"
                        ),
                        target_nfp=target_nfp,
                        operator="exploit" if parent else "novel",
                        directive=p1_parent_instruction(parent),
                        parent_design_hash=parent.design_hash if parent else None,
                    )
                )
            return tuple(plan)
        parents = select_lineages_for_parallel(
            conn,
            experiment_id=request.experiment_id,
            constellaration_sha=request.constellaration_sha,
            k=request.k,
            p1_search_policy=policy,
        )
        return tuple(
            LineageDirective(
                parent_sha=parent,
                target_nfp=self._target_nfp_for_lineage(lineage_id),
                operator="algorithmic",
                directive=None,
            )
            for lineage_id, parent in enumerate(parents)
        )


@contextmanager
def _decision_write(conn: sqlite3.Connection) -> Iterator[None]:
    """Serialize schema inspection and insertion, preserving caller transactions."""
    nested = conn.in_transaction
    conn.execute("SAVEPOINT conductor_write" if nested else "BEGIN IMMEDIATE")
    try:
        yield
        conn.execute("RELEASE conductor_write" if nested else "COMMIT")
    except BaseException:
        if conn.in_transaction:
            if nested:
                conn.execute("ROLLBACK TO conductor_write")
                conn.execute("RELEASE conductor_write")
            else:
                conn.execute("ROLLBACK")
        raise


def _migrate_decisions_table(conn: sqlite3.Connection) -> None:
    conn.execute(_CONDUCTOR_DECISIONS_TABLE)
    signal_column = conn.execute(
        "SELECT 1 FROM pragma_table_info('conductor_decisions') "
        "WHERE name = 'signal_shadow_plan_json'"
    ).fetchone()
    if signal_column is None:
        conn.execute(
            "ALTER TABLE conductor_decisions ADD COLUMN signal_shadow_plan_json TEXT"
        )


def ensure_conductor_decisions_table(conn: sqlite3.Connection) -> None:
    """Maintain the audit table, leaving historical signal shadows unknown."""
    with _decision_write(conn):
        _migrate_decisions_table(conn)


def record_conductor_decision(
    conn: sqlite3.Connection,
    *,
    cycle_id: int,
    experiment_id: int,
    plan: LineagePlan,
    latency_ms: int,
    shadow_plan: LineagePlan | None = None,
    signal_shadow_plan: LineagePlan | None = None,
) -> None:
    """Append a decision atomically, committing only outside a caller transaction."""
    plan_json = _plan_json(plan)
    values = (
        cycle_id,
        experiment_id,
        plan_json,
        plan_json if shadow_plan is None else _plan_json(shadow_plan),
        None if signal_shadow_plan is None else _plan_json(signal_shadow_plan),
        _nfp_entropy(plan),
        latency_ms,
    )
    with _decision_write(conn):
        _migrate_decisions_table(conn)
        conn.execute(
            """
            INSERT INTO conductor_decisions
                (cycle_id, experiment_id, conductor, chosen_plan_json,
                 shadow_plan_json, signal_shadow_plan_json, fallback, fallback_reason,
                 nfp_entropy, total_tokens, latency_ms)
            VALUES (?, ?, 'algorithmic', ?, ?, ?, 0, NULL, ?, NULL, ?)
            """,
            values,
        )


def _plan_json(plan: LineagePlan) -> str:
    payload = [
        {
            "parent_sha": directive.parent_sha,
            "target_nfp": directive.target_nfp,
            "operator": directive.operator,
            "directive": directive.directive,
            **(
                {"parent_design_hash": directive.parent_design_hash}
                if directive.parent_design_hash is not None
                else {}
            ),
        }
        for directive in plan
    ]
    return json.dumps(payload, sort_keys=True)


def _nfp_entropy(plan: LineagePlan) -> float:
    if not plan:
        return 0.0
    counts: dict[int, int] = {}
    for directive in plan:
        counts[directive.target_nfp] = counts.get(directive.target_nfp, 0) + 1
    total = float(len(plan))
    return -sum(
        (count / total) * math.log(count / total, 2) for count in counts.values()
    )


__all__ = [
    "AlgorithmicConductor",
    "ConductorRequest",
    "LineageDirective",
    "LineagePlan",
    "active_lineage_ids",
    "ensure_conductor_decisions_table",
    "record_conductor_decision",
]
