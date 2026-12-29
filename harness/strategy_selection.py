"""Measured candidate ranking and Strategy Archive parent selection."""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass

from harness._archive import ArchiveConfig
from harness._archive.select import NOVEL_LINEAGE_TOKEN, sample_parents
from harness._archive.store import wrap_existing
from harness.archive_proxima import (
    compatible_nodes,
    compatible_strategy_sha,
    enrich_nodes,
    experiment_compatibility,
)
from harness.strategy_config import (
    BEHAVIOR_NOVELTY_WEIGHT,
    EMA_ALPHA,
    FEASIBILITY_GAMMA,
    MAP_ELITES_CELL_BONUS,
    REWARD_ALPHA,
    SURPRISE_BETA,
    UCT_EXPLORATION_CONSTANT,
    P1SearchPolicy,
    p1_measurement_issue,
)

__all__ = [
    "NOVEL_LINEAGE_TOKEN",
    "CandidateParent",
    "archive_selector_config",
    "load_candidate_measurements",
    "rank_candidate_parents",
    "select_candidate_parents",
    "select_lineages_for_parallel",
]


@dataclass(frozen=True)
class CandidateParent:
    """One complete P1 measurement; objective is raw maximum elongation.

    Family is strategy:<sha>, operator:<label>, or the shared untagged family.
    Violation and feasibility are the evaluator's stored scalar and decision.
    """

    candidate_id: int
    metrics_id: int
    design_hash: str
    strategy_sha: str | None
    family: str
    objective: float
    violation: float
    is_feasible: bool
    surprise: float | None
    n_field_periods: int | None


def select_candidate_parents(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    k: int | None,
    use_surprise: bool = False,
    prefer_surprise: bool = False,
    target_nfp_domain: tuple[int, ...] | None = None,
) -> tuple[CandidateParent, ...]:
    """Choose distinct measured P1 shapes. k=None returns all representatives.

    Exploitation orders feasible by elongation, then infeasible by violation.
    Surprise breaks physics ties; exploration ranks the best feasibility tier by
    surprise when enabled. Latest metrics and an optional NFP domain define eligibility.
    """
    if k is not None and k <= 0:
        return ()
    return rank_candidate_parents(
        load_candidate_measurements(conn, experiment_id),
        k=k,
        use_surprise=use_surprise,
        prefer_surprise=prefer_surprise,
        target_nfp_domain=target_nfp_domain,
    )


def load_candidate_measurements(
    conn: sqlite3.Connection, experiment_id: int
) -> tuple[CandidateParent, ...]:
    """Read immutable P1 measurements and strategy scores for one decision."""
    compat_key = experiment_compatibility(conn, experiment_id)
    rows = conn.execute(
        """
        WITH latest_metrics AS (
            SELECT m.candidate_id, MAX(m.id) AS metrics_id
            FROM metrics m JOIN candidates c ON c.id = m.candidate_id
            WHERE c.experiment_id = ? AND c.problem = 'p1'
              AND c.status LIKE 'done:%'
            GROUP BY m.candidate_id
        )
        SELECT c.id AS candidate_id, c.design_hash, c.operator_family, c.status,
               c.params_json, m.id AS metrics_id, m.objective,
               m.feasibility, m.is_feasible, m.raw_json
        FROM latest_metrics latest
        JOIN metrics m ON m.id = latest.metrics_id
        JOIN candidates c ON c.id = latest.candidate_id
        ORDER BY c.id
        """,
        (experiment_id,),
    ).fetchall()
    strategies: dict[str, tuple[str | None, float | None]] = {}
    measured: list[CandidateParent] = []
    for row in rows:
        if (
            p1_measurement_issue(row["status"], row["objective"], row["feasibility"])
            is not None
        ):
            continue
        tag = str(row["operator_family"]).strip()
        if tag not in strategies:
            sha = compatible_strategy_sha(conn, tag, compat_key) if tag else None
            surprise = None
            if sha is not None:
                archived = conn.execute(
                    "SELECT surprise_ema FROM strategies WHERE sha = ?", (sha,)
                ).fetchone()
                surprise = _finite_measurement(archived[0])
            strategies[tag] = (sha, surprise)
        sha, surprise = strategies[tag]
        parent = _measured_candidate(row, sha, surprise)
        if parent is not None:
            measured.append(parent)
    return tuple(measured)


def rank_candidate_parents(
    measured: tuple[CandidateParent, ...],
    *,
    k: int | None,
    use_surprise: bool,
    prefer_surprise: bool,
    target_nfp_domain: tuple[int, ...] | None,
) -> tuple[CandidateParent, ...]:
    """Rank a policy's own representatives without mutating shared measurements."""
    if k is not None and k <= 0:
        return ()

    def physics_rank(parent: CandidateParent) -> tuple[bool, float, float]:
        if parent.is_feasible:
            return False, parent.objective, parent.violation
        return True, parent.violation, parent.objective

    def surprise_rank(parent: CandidateParent) -> float:
        return -(parent.surprise or 0.0) if use_surprise else 0.0

    ordered = sorted(
        (
            parent
            for parent in measured
            if target_nfp_domain is None or parent.n_field_periods in target_nfp_domain
        ),
        key=lambda parent: (
            *physics_rank(parent),
            surprise_rank(parent),
            parent.candidate_id,
        ),
    )
    representatives: list[CandidateParent] = []
    families: set[str] = set()
    shapes: set[str] = set()
    for parent in ordered:
        if parent.family in families or parent.design_hash in shapes:
            continue
        representatives.append(parent)
        families.add(parent.family)
        shapes.add(parent.design_hash)
    if prefer_surprise and representatives:
        best_tier = representatives[0].is_feasible
        representatives = [p for p in representatives if p.is_feasible == best_tier]
        representatives.sort(
            key=lambda parent: (
                surprise_rank(parent),
                *physics_rank(parent),
                parent.candidate_id,
            )
        )
    return tuple(representatives[:k])


def _finite_measurement(value: object) -> float | None:
    if isinstance(value, int | float) and math.isfinite(value):
        return float(value)
    return None


def _measured_candidate(
    row: sqlite3.Row, strategy_sha: str | None, surprise: float | None
) -> CandidateParent | None:
    design_hash = str(row["design_hash"])
    if row["is_feasible"] not in (0, 1) or not design_hash.strip():
        return None
    try:
        payload = json.loads(row["raw_json"])
        params = json.loads(row["params_json"])
    except (TypeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(payload, dict)
        or payload.get("error")
        or not isinstance(params, dict)
    ):
        return None
    tag = str(row["operator_family"]).strip()
    family = (
        f"strategy:{strategy_sha}"
        if strategy_sha
        else f"operator:{tag}"
        if tag
        else "untagged"
    )
    nfp = params.get("n_field_periods")
    return CandidateParent(
        candidate_id=int(row["candidate_id"]),
        metrics_id=int(row["metrics_id"]),
        design_hash=design_hash,
        strategy_sha=strategy_sha,
        family=family,
        objective=float(row["objective"]),
        violation=float(row["feasibility"]),
        is_feasible=bool(row["is_feasible"]),
        surprise=surprise,
        n_field_periods=nfp
        if isinstance(nfp, int) and not isinstance(nfp, bool) and nfp > 0
        else None,
    )


def archive_selector_config(
    constellaration_sha: str,
    policy: P1SearchPolicy,
    *,
    use_behavior_diversity: bool,
) -> ArchiveConfig:
    """Build one archive scoring policy for parent selection and prompt ranking."""
    return ArchiveConfig(
        reward_alpha=REWARD_ALPHA,
        surprise_beta=SURPRISE_BETA,
        uct_exploration_constant=UCT_EXPLORATION_CONSTANT,
        feasibility_gamma=FEASIBILITY_GAMMA,
        behavior_novelty_weight=BEHAVIOR_NOVELTY_WEIGHT
        if use_behavior_diversity
        else 0.0,
        map_elites_cell_bonus=MAP_ELITES_CELL_BONUS if use_behavior_diversity else 0.0,
        ema_alpha=EMA_ALPHA,
        child_penalty_mode="off" if policy == "archive-no-ancestry" else "on",
        lineage_weight=0.0,
        compat_key=constellaration_sha,
    )


def select_lineages_for_parallel(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    constellaration_sha: str,
    k: int,
    p1_search_policy: P1SearchPolicy = "archive",
) -> list[str]:
    """Select parent strategies for K process-isolated lineages.

    Scores use the same reward/surprise/exploration terms as the state-message
    UCT table, plus behavior-space novelty. Populated MAP-Elites cells
    first contribute their best-reward elite; remaining slots fall back to the
    full archive. Empty or under-sized archives are filled with ``novel:<index>``
    tokens.
    """
    if (
        str(
            conn.execute(
                "SELECT constellaration_sha FROM experiments WHERE id=?",
                (experiment_id,),
            ).fetchone()[0]
        )
        != constellaration_sha
    ):
        raise ValueError("selection compatibility differs from the experiment's solver")
    archive_config = archive_selector_config(
        constellaration_sha, p1_search_policy, use_behavior_diversity=True
    )
    store = wrap_existing(conn, archive_config)
    compat_key = experiment_compatibility(conn, experiment_id)
    nodes = enrich_nodes(compatible_nodes(store.load_nodes(), conn, compat_key), conn)
    return list(sample_parents(nodes, k=k, n_context=0, config=archive_config).parents)
