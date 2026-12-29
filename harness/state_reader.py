"""Minimal DB read API for the multi-turn governor.

The multi-turn refactor (Phase 2 of MULTI_TURN_AUTONOMY_PLAN.md) removed
hand-curated parent selection, near-feasible thresholds, operator-effect
aggregation, and per-cycle prompt formatters. The agent now investigates
DB state itself via the ``query_db`` tool.

What remains: cheap counts the governor needs to:
  - render the per-turn ``## State`` section in the observation prompt
  - decide whether cycle 0 cold-start seed staging is required (no parents
    in ``RUN_DIR/candidates/`` or DB)
"""

from __future__ import annotations

import math
import sqlite3

from harness.types import CycleSnapshot


def _count_rows(conn: sqlite3.Connection, sql: str, params: tuple) -> int:
    row = conn.execute(sql, params).fetchone()
    return int(row[0]) if row else 0


def query_best_feasibility(
    conn: sqlite3.Connection,
    experiment_id: int,
    problem: str,
    *,
    cycle_id: int | None = None,
    include_cycle: bool = True,
) -> float | None:
    """Return min(feasibility) among infeasible done candidates, or None."""
    scope, params = _cycle_scope(cycle_id, include_cycle)
    row = conn.execute(
        """
        SELECT MIN(m.feasibility) FROM candidates c
        JOIN metrics m ON m.candidate_id = c.id
        WHERE c.experiment_id = ? AND c.problem = ?
          AND c.status LIKE 'done:%' AND m.is_feasible = 0
        """
        + scope,
        (experiment_id, problem, *params),
    ).fetchone()
    if row is None or row[0] is None:
        return None
    return float(row[0])


def _cycle_scope(cycle_id: int | None, include_cycle: bool) -> tuple[str, tuple]:
    if cycle_id is None:
        return "", ()
    operator = "<=" if include_cycle else "<"
    return f" AND (c.cycle_id IS NULL OR c.cycle_id {operator} ?)", (cycle_id,)


def query_feasible_count(
    conn: sqlite3.Connection,
    experiment_id: int,
    problem: str,
    *,
    cycle_id: int | None = None,
    include_cycle: bool = True,
) -> int:
    """Count measured feasible rows in the same scope as the frontier."""
    scope, params = _cycle_scope(cycle_id, include_cycle)
    return _count_rows(
        conn,
        "SELECT COUNT(*) FROM candidates c "
        "JOIN metrics m ON m.candidate_id = c.id "
        "WHERE c.experiment_id = ? AND c.problem = ? "
        "AND c.status LIKE 'done:%' AND m.is_feasible = 1" + scope,
        (experiment_id, problem, *params),
    )


def query_frontier(
    conn: sqlite3.Connection,
    experiment_id: int,
    problem: str,
    *,
    cycle_id: int | None = None,
    include_cycle: bool = True,
) -> float | None:
    """Return the highest feasible scalar objective in the requested cycle scope."""
    scope, params = _cycle_scope(cycle_id, include_cycle)
    row = conn.execute(
        """
        SELECT MAX(m.objective_value)
        FROM candidates c
        JOIN metrics m ON m.candidate_id = c.id
        WHERE c.experiment_id = ? AND c.problem = ?
          AND c.status LIKE 'done:%' AND m.is_feasible = 1
        """
        + scope,
        (experiment_id, problem, *params),
    ).fetchone()
    return float(row[0]) if row is not None and row[0] is not None else None


def query_pareto_hypervolume(
    conn: sqlite3.Connection,
    experiment_id: int,
    *,
    cycle_id: int | None = None,
    include_cycle: bool = True,
) -> float | None:
    """Return the official P3 score, or None for absent/incomplete measurements.

    Use the worker's feasibility decision (including its tolerance), the same
    minimization coordinates (-lgradB, aspect_ratio), and reference (1, 20)
    as MHDStableQIStellarator._score. Missing axes cannot certify a score.
    """
    scope, params = _cycle_scope(cycle_id, include_cycle)
    rows = conn.execute(
        """
        SELECT c.id, m.objective_value,
               CASE WHEN json_valid(m.raw_json)
                    THEN json_extract(m.raw_json, '$.metrics.aspect_ratio')
               END AS aspect_ratio
        FROM candidates c
        JOIN metrics m ON m.candidate_id = c.id
        WHERE c.experiment_id = ? AND c.problem = 'p3'
          AND c.status LIKE 'done:%' AND m.is_feasible = 1
        """
        + scope,
        (experiment_id, *params),
    ).fetchall()
    if not rows:
        return None
    points: list[tuple[float, float]] = []
    for row in rows:
        if not isinstance(row[1], (int, float)) or not isinstance(row[2], (int, float)):
            return None
        length, aspect = float(row[1]), float(row[2])
        if not math.isfinite(length) or not math.isfinite(aspect):
            return None
        points.append((-length, aspect))

    # Increasing x gives disjoint vertical strips whenever the lowest y improves.
    area = 0.0
    lowest_aspect = 20.0
    for negative_length, aspect in sorted(points):
        if negative_length < 1.0 and aspect < lowest_aspect:
            area += (1.0 - negative_length) * (lowest_aspect - aspect)
            lowest_aspect = aspect
    return area


def query_prior_experiment_count(
    conn: sqlite3.Connection,
    experiment_id: int,
) -> int:
    """Return the number of experiments in the DB other than this run.

    Surfaced in the state message so the agent has a concrete signal that
    cross-run history exists in the shared wm.sqlite. The schema block
    and workflow tell the agent it MAY query across runs; this count
    tells it WHETHER doing so is worthwhile (count > 0).
    """
    row = conn.execute(
        "SELECT COUNT(*) FROM experiments WHERE id != ?", (experiment_id,)
    ).fetchone()
    return int(row[0]) if row else 0


def query_best_infeasible_objective(
    conn: sqlite3.Connection,
    experiment_id: int,
    problem: str,
) -> float | None:
    """Return the best (direction-normalised, higher=better) infeasible objective.

    The "best infeasible" is the candidate with the most attractive objective
    among those that *failed* one or more hard constraints. It is the most
    informative non-frontier datum because the agent may discover that the
    blocking constraint is loosely violated and can be pushed toward feasibility.
    """
    row = conn.execute(
        """
        SELECT m.objective_value
        FROM candidates c
        JOIN metrics m ON m.candidate_id = c.id
        WHERE c.experiment_id = ? AND c.problem = ?
          AND c.status LIKE 'done:%' AND m.is_feasible = 0
          AND m.objective_value IS NOT NULL
        ORDER BY m.objective_value DESC
        LIMIT 1
        """,
        (experiment_id, problem),
    ).fetchone()
    if row is None or row[0] is None:
        return None
    return float(row[0])


def read_queue_counts(
    conn: sqlite3.Connection,
    experiment_id: int,
    problem: str,
) -> tuple[int, int, int]:
    """Return ``(pending, running, done)`` candidate counts."""
    pending = _count_rows(
        conn,
        "SELECT COUNT(*) FROM candidates "
        "WHERE experiment_id = ? AND problem = ? AND status = ?",
        (experiment_id, problem, "pending"),
    )
    running = _count_rows(
        conn,
        "SELECT COUNT(*) FROM candidates "
        "WHERE experiment_id = ? AND problem = ? AND status LIKE 'running:%'",
        (experiment_id, problem),
    )
    done = _count_rows(
        conn,
        "SELECT COUNT(*) FROM candidates "
        "WHERE experiment_id = ? AND problem = ? AND status LIKE 'done:%'",
        (experiment_id, problem),
    )
    return pending, running, done


def read_snapshot(
    conn: sqlite3.Connection,
    experiment_id: int,
    problem: str,
) -> CycleSnapshot:
    """Return a CycleSnapshot of cheap, governor-side counts."""
    pending, running, done = read_queue_counts(conn, experiment_id, problem)
    feasible = query_feasible_count(conn, experiment_id, problem)
    return CycleSnapshot(
        frontier_value=query_frontier(conn, experiment_id, problem),
        pending_count=pending,
        running_count=running,
        done_count=done,
        best_feasibility=query_best_feasibility(conn, experiment_id, problem),
        feasible_count=feasible,
        best_infeasible_objective_value=query_best_infeasible_objective(
            conn, experiment_id, problem
        ),
        prior_experiment_count=query_prior_experiment_count(conn, experiment_id),
        progress_is_multi_objective=problem == "p3",
        pareto_hypervolume=(
            query_pareto_hypervolume(conn, experiment_id) if problem == "p3" else None
        ),
    )
