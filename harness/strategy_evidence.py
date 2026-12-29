"""Strategy evidence aggregation shared by reward, selection, and prompts."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

from ai_scientist.p3_enqueue import experiment_config
from harness.archive_proxima import compatible_strategy_sha, experiment_compatibility


@dataclass(frozen=True)
class ConstraintOvershootStats:
    """Positive overshoot summary for one constraint."""

    n_violating: int
    mean_overshoot: float
    min_overshoot: float


@dataclass(frozen=True)
class StrategyCycleEvidence:
    """Evidence observed for one strategy in one evaluated cycle."""

    sha: str
    best_objective: float | None
    best_feasibility_distance: float | None
    feasible_count: int
    constraint_overshoots: dict[str, ConstraintOvershootStats]


class _CycleAccumulator:
    def __init__(self, sha: str) -> None:
        self.sha = sha
        self.objectives: list[float] = []
        self.feasibility_distances: list[float] = []
        self.feasible_count = 0
        self.constraint_values: dict[str, list[float]] = {}

    def add_metric(
        self,
        *,
        objective_value: float | None,
        feasibility: float | None,
        is_feasible: int | None,
        raw_json: str | None,
    ) -> None:
        if objective_value is not None:
            self.objectives.append(float(objective_value))
        if feasibility is not None and feasibility != float("inf"):
            self.feasibility_distances.append(max(float(feasibility), 0.0))
        if bool(is_feasible):
            self.feasible_count += 1
        if raw_json is None:
            return
        for constraint, overshoot in positive_constraint_overshoots(raw_json).items():
            self.constraint_values.setdefault(constraint, []).append(overshoot)

    def evidence(self) -> StrategyCycleEvidence:
        return StrategyCycleEvidence(
            sha=self.sha,
            best_objective=max(self.objectives) if self.objectives else None,
            best_feasibility_distance=(
                min(self.feasibility_distances) if self.feasibility_distances else None
            ),
            feasible_count=self.feasible_count,
            constraint_overshoots={
                constraint: _stats_from_values(values)
                for constraint, values in sorted(self.constraint_values.items())
            },
        )


@dataclass(frozen=True)
class CycleCandidateMeasurement:
    """A compatible candidate and its latest measurement, if evaluated."""

    sha: str
    metric_id: int | None
    objective_value: float | None
    feasibility: float | None
    is_feasible: int | None
    raw_json: str | None


def experiment_evidence_problem(
    conn: sqlite3.Connection, experiment_id: int, *, problem: str | None = None
) -> str | None:
    """Use caller or stored authority, otherwise infer one legacy candidate problem.

    Conflicting authorities raise; empty or mixed legacy experiments without an
    explicit problem have no measurement authority.
    """
    stored = experiment_config(conn, experiment_id).get("problem")
    if problem is not None and stored is not None and problem != stored:
        raise ValueError("evidence problem differs from experiment's problem")
    if problem is not None or stored is not None:
        return str(problem if problem is not None else stored)
    problems = conn.execute(
        "SELECT DISTINCT problem FROM candidates WHERE experiment_id = ? LIMIT 2",
        (experiment_id,),
    ).fetchall()
    return str(problems[0][0]) if len(problems) == 1 else None


def collect_cycle_candidate_measurements(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    cycle_id: int,
    problem: str | None = None,
) -> tuple[CycleCandidateMeasurement, ...]:
    """Read compatible candidates in the governing problem with their latest metric.

    Pending candidates remain visible with metric_id=None. Metrics are grouped
    once for the cycle, avoiding a metrics-table scan for each candidate.
    """
    problem = experiment_evidence_problem(conn, experiment_id, problem=problem)
    if problem is None:
        return ()
    rows = conn.execute(
        """
        WITH cycle_candidates AS (
            SELECT id, operator_family FROM candidates
            WHERE experiment_id = ? AND cycle_id = ? AND problem = ?
              AND operator_family != ''
        ), latest_metrics AS (
            SELECT m.candidate_id, MAX(m.id) AS metric_id
            FROM metrics m JOIN cycle_candidates c ON c.id = m.candidate_id
            GROUP BY m.candidate_id
        )
        SELECT c.operator_family AS sha, m.id AS metric_id,
               m.objective_value, m.feasibility, m.is_feasible, m.raw_json
        FROM cycle_candidates c
        LEFT JOIN latest_metrics latest ON latest.candidate_id = c.id
        LEFT JOIN metrics m ON m.id = latest.metric_id
        ORDER BY c.operator_family, c.id
        """,
        (int(experiment_id), int(cycle_id), problem),
    ).fetchall()
    compat_key = experiment_compatibility(conn, experiment_id)
    resolved: dict[str, str | None] = {}
    measurements: list[CycleCandidateMeasurement] = []
    for row in rows:
        tag = str(row["sha"])
        if tag not in resolved:
            resolved[tag] = compatible_strategy_sha(conn, tag, compat_key)
        sha = resolved[tag]
        if sha is None:
            continue
        measurements.append(
            CycleCandidateMeasurement(
                sha=sha,
                metric_id=None if row["metric_id"] is None else int(row["metric_id"]),
                objective_value=float_or_none(row["objective_value"]),
                feasibility=float_or_none(row["feasibility"]),
                is_feasible=(
                    None if row["is_feasible"] is None else int(row["is_feasible"])
                ),
                raw_json=None if row["raw_json"] is None else str(row["raw_json"]),
            )
        )
    return tuple(measurements)


def collect_cycle_strategy_evidence(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    cycle_id: int,
    problem: str | None = None,
) -> tuple[StrategyCycleEvidence, ...]:
    """Return per-strategy evidence from the evaluated subset of one cycle."""
    measurements = collect_cycle_candidate_measurements(
        conn, experiment_id=experiment_id, cycle_id=cycle_id, problem=problem
    )
    accumulators: dict[str, _CycleAccumulator] = {}
    for measurement in measurements:
        if measurement.metric_id is None:
            continue
        accumulator = accumulators.setdefault(
            measurement.sha, _CycleAccumulator(measurement.sha)
        )
        accumulator.add_metric(
            objective_value=measurement.objective_value,
            feasibility=measurement.feasibility,
            is_feasible=measurement.is_feasible,
            raw_json=measurement.raw_json,
        )
    return tuple(
        accumulator.evidence()
        for _, accumulator in sorted(accumulators.items(), key=lambda item: item[0])
    )


def positive_constraint_overshoots(raw_json: str) -> dict[str, float]:
    """Extract positive signed constraint violations from ``metrics.raw_json``."""
    payload = json.loads(raw_json)
    if not isinstance(payload, dict):
        return {}
    violations = payload.get("violations", payload.get("constraint_margins", {}))
    if not isinstance(violations, dict):
        return {}
    positive: dict[str, float] = {}
    for name, value in violations.items():
        overshoot = float(value)
        if overshoot > 0.0:
            positive[str(name)] = overshoot
    return positive


def merge_constraint_overshoot_json(
    existing_json: str | None,
    current: dict[str, ConstraintOvershootStats],
) -> str:
    """Merge current-cycle overshoot stats into stored cumulative JSON."""
    merged = _parse_constraint_overshoot_json(existing_json)
    for constraint, stats in current.items():
        previous = merged.get(constraint)
        if previous is None:
            merged[constraint] = stats
            continue
        previous_total = previous.mean_overshoot * previous.n_violating
        current_total = stats.mean_overshoot * stats.n_violating
        n_violating = previous.n_violating + stats.n_violating
        merged[constraint] = ConstraintOvershootStats(
            n_violating=n_violating,
            mean_overshoot=(previous_total + current_total) / n_violating,
            min_overshoot=min(previous.min_overshoot, stats.min_overshoot),
        )
    return json.dumps(_stats_to_json_dict(merged), sort_keys=True)


def _stats_from_values(values: list[float]) -> ConstraintOvershootStats:
    return ConstraintOvershootStats(
        n_violating=len(values),
        mean_overshoot=sum(values) / len(values),
        min_overshoot=min(values),
    )


def _parse_constraint_overshoot_json(
    text: str | None,
) -> dict[str, ConstraintOvershootStats]:
    if text is None or not text.strip():
        return {}
    raw = json.loads(text)
    if not isinstance(raw, dict):
        return {}
    parsed: dict[str, ConstraintOvershootStats] = {}
    for constraint, values in raw.items():
        if not isinstance(values, dict):
            continue
        n_violating = int(values["n_violating"])
        parsed[str(constraint)] = ConstraintOvershootStats(
            n_violating=n_violating,
            mean_overshoot=float(values["mean_overshoot"]),
            min_overshoot=float(values["min_overshoot"]),
        )
    return parsed


def _stats_to_json_dict(
    stats: dict[str, ConstraintOvershootStats],
) -> dict[str, dict[str, float | int]]:
    return {
        constraint: {
            "n_violating": item.n_violating,
            "mean_overshoot": item.mean_overshoot,
            "min_overshoot": item.min_overshoot,
        }
        for constraint, item in sorted(stats.items())
    }


def float_or_none(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, int | float | str):
        return float(value)
    raise TypeError(f"expected numeric SQLite value, got {type(value).__name__}")
