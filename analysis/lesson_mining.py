"""Deterministic high-value lesson mining from harness run databases."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from analysis.run_report import _connect_readonly, _latest_experiment_id

_FINITE_FEASIBILITY_LIMIT = 1e18
_DEFAULT_MAX_CLAIMS = 10
_DEFAULT_MIN_SUPPORT = 2
_DEFAULT_MIN_CONDITION_COUNT = 5
_DEFAULT_OUTCOME_SEPARATION_WEIGHT = 4.0
_DEFAULT_SURPRISE_WEIGHT = 1.0
_DEFAULT_SUPPORT_WEIGHT = 0.1
_DEFAULT_ACTIONABILITY_WEIGHT = 0.1
_DEFAULT_REDUNDANCY_WEIGHT = 0.35


@dataclass(frozen=True)
class LessonMiningConfig:
    """Selection knobs for deterministic lesson mining."""

    max_claims: int = _DEFAULT_MAX_CLAIMS
    min_support: int = _DEFAULT_MIN_SUPPORT
    min_condition_count: int = _DEFAULT_MIN_CONDITION_COUNT
    finite_feasibility_limit: float = _FINITE_FEASIBILITY_LIMIT
    outcome_separation_weight: float = _DEFAULT_OUTCOME_SEPARATION_WEIGHT
    surprise_weight: float = _DEFAULT_SURPRISE_WEIGHT
    support_weight: float = _DEFAULT_SUPPORT_WEIGHT
    actionability_weight: float = _DEFAULT_ACTIONABILITY_WEIGHT
    redundancy_weight: float = _DEFAULT_REDUNDANCY_WEIGHT


@dataclass(frozen=True)
class StrategyObservation:
    db_path: str
    run_name: str
    experiment_id: int
    strategy_sha: str
    strategy_summary: str
    strategy_kind: str
    surprise_ema: float | None
    reward_ema: float | None
    cycle_id: int | None
    feasibility: float
    n_field_periods: int | None
    binding_constraint: str | None
    aspect_band: str | None
    parent_handles: tuple[str, ...]


@dataclass(frozen=True)
class ClaimFact:
    feature: str
    condition: str
    polarity: str
    mean_feasibility: float
    contrast_mean_feasibility: float
    outcome_separation: float
    n_condition: int
    n_other: int
    support_experiments: int
    surprise_mean: float
    exemplar_strategy_shas: tuple[str, ...]
    exemplar_cycle_ids: tuple[int, ...]
    exemplar_run_ids: tuple[str, ...]
    exemplar_db_paths: tuple[str, ...]
    parent_handles: tuple[str, ...]


_ACTIONABLE_FEATURES = frozenset(
    ("nfp_family", "operator_kind", "binding_constraint", "aspect_band")
)


def mine_outcome_separations(
    db_paths: tuple[Path, ...],
    *,
    experiment_id: int | None = None,
    constellaration_sha: str | None = None,
    config: LessonMiningConfig = LessonMiningConfig(),
) -> tuple[ClaimFact, ...]:
    """Return deterministic contrastive claims mined from evaluated rows."""
    observations = _load_observations(
        db_paths,
        experiment_id=experiment_id,
        constellaration_sha=constellaration_sha,
        finite_feasibility_limit=config.finite_feasibility_limit,
    )
    candidate_claims = _candidate_claims(observations)
    verified_claims = tuple(
        claim
        for claim in candidate_claims
        if claim.support_experiments >= config.min_support
        and claim.n_condition >= config.min_condition_count
        and has_supporting_rows(
            tuple(Path(path) for path in claim.exemplar_db_paths), claim
        )
    )
    return select_diverse_claims(
        verified_claims,
        limit=config.max_claims,
        config=config,
    )


def select_diverse_claims(
    claims: tuple[ClaimFact, ...],
    *,
    limit: int,
    config: LessonMiningConfig = LessonMiningConfig(),
) -> tuple[ClaimFact, ...]:
    """Select high-value claims with a small redundancy penalty."""
    selected: list[ClaimFact] = []
    remaining = sorted(
        claims,
        key=lambda claim: (
            _claim_value_score(claim, config),
            claim.feature,
            claim.condition,
            claim.exemplar_strategy_shas,
        ),
        reverse=True,
    )
    while remaining and len(selected) < limit:
        best = max(
            remaining,
            key=lambda claim: (
                _claim_value_score(claim, config)
                - _redundancy_penalty(claim, tuple(selected), config),
                claim.feature,
                claim.condition,
                claim.exemplar_strategy_shas,
            ),
        )
        selected.append(best)
        remaining = [
            claim
            for claim in remaining
            if (claim.feature, claim.condition) != (best.feature, best.condition)
        ]
    return tuple(selected)


def has_supporting_rows(db_paths: tuple[Path, ...], claim: ClaimFact) -> bool:
    """Verify that every cited exemplar handle still resolves in a source DB."""
    candidate_paths = tuple(path for path in db_paths if path.is_file())
    for sha in claim.exemplar_strategy_shas:
        found = False
        for path in candidate_paths:
            with _connect_readonly(path) as conn:
                row = conn.execute(
                    "SELECT 1 FROM strategies WHERE sha = ? LIMIT 1",
                    (sha,),
                ).fetchone()
                found = row is not None
            if found:
                break
        if not found:
            return False
    for cycle_id in claim.exemplar_cycle_ids:
        found = False
        for path in candidate_paths:
            with _connect_readonly(path) as conn:
                row = conn.execute(
                    "SELECT 1 FROM candidates WHERE cycle_id = ? LIMIT 1",
                    (cycle_id,),
                ).fetchone()
                found = row is not None
            if found:
                break
        if not found:
            return False
    for parent_sha in _parent_shas_from_handles(claim.parent_handles):
        found = False
        for path in candidate_paths:
            with _connect_readonly(path) as conn:
                row = conn.execute(
                    "SELECT 1 FROM strategy_edges WHERE parent_sha = ? LIMIT 1",
                    (parent_sha,),
                ).fetchone()
                found = row is not None
            if found:
                break
        if not found:
            return False
    return True


def claim_template_line(claim: ClaimFact) -> str:
    """Render one deterministic lesson line from a mined claim."""
    direction = "descends" if claim.polarity == "positive" else "stalls"
    support_text = _support_text(claim.support_experiments)
    handle_text = " ".join(
        [
            *(f"[strategy:{sha}]" for sha in claim.exemplar_strategy_shas[:2]),
            *(f"[cycle:{cycle_id}]" for cycle_id in claim.exemplar_cycle_ids[:2]),
            *(f"[run:{run_id}:LNN]" for run_id in claim.exemplar_run_ids[:1]),
            *claim.parent_handles[:2],
        ]
    )
    return (
        f"{claim.condition} {direction} versus alternatives "
        f"(mean violation {claim.mean_feasibility:.4g} vs "
        f"{claim.contrast_mean_feasibility:.4g}; "
        f"{support_text}). {handle_text}"
    ).strip()


def claim_table(claims: tuple[ClaimFact, ...]) -> str:
    if not claims:
        return ""
    rows = [
        "| claim | polarity | condition | mean_feasibility | contrast_mean | support | handles |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for index, claim in enumerate(claims, start=1):
        handles = " ".join(
            [
                *(f"[strategy:{sha}]" for sha in claim.exemplar_strategy_shas[:2]),
                *(f"[cycle:{cycle_id}]" for cycle_id in claim.exemplar_cycle_ids[:2]),
                *(f"[run:{run_id}:LNN]" for run_id in claim.exemplar_run_ids[:1]),
                *claim.parent_handles[:2],
            ]
        )
        rows.append(
            "| "
            + " | ".join(
                (
                    f"C{index:02d}",
                    claim.polarity,
                    _sanitize_cell(claim.condition),
                    f"{claim.mean_feasibility:.6g}",
                    f"{claim.contrast_mean_feasibility:.6g}",
                    _support_text(claim.support_experiments),
                    _sanitize_cell(handles),
                )
            )
            + " |"
        )
    return "\n".join(rows)


def _load_observations(
    db_paths: tuple[Path, ...],
    *,
    experiment_id: int | None,
    constellaration_sha: str | None,
    finite_feasibility_limit: float,
) -> tuple[StrategyObservation, ...]:
    observations: list[StrategyObservation] = []
    for db_path in db_paths:
        if not db_path.is_file():
            continue
        with _connect_readonly(db_path) as conn:
            selected_experiment_ids = _selected_experiment_ids(
                conn,
                experiment_id=experiment_id,
                constellaration_sha=constellaration_sha,
            )
            parent_handles = _parent_handles(conn)
            for selected_experiment_id in selected_experiment_ids:
                observations.extend(
                    _observations_for_experiment(
                        conn,
                        db_path=db_path,
                        experiment_id=selected_experiment_id,
                        parent_handles=parent_handles,
                        finite_feasibility_limit=finite_feasibility_limit,
                    )
                )
    return tuple(observations)


def _selected_experiment_ids(
    conn: sqlite3.Connection,
    *,
    experiment_id: int | None,
    constellaration_sha: str | None,
) -> tuple[int, ...]:
    if experiment_id is not None:
        return (experiment_id,)
    if constellaration_sha is None:
        return (_latest_experiment_id(conn),)
    rows = conn.execute(
        """
        SELECT id
        FROM experiments
        WHERE constellaration_sha = ?
        ORDER BY id
        """,
        (constellaration_sha,),
    ).fetchall()
    return tuple(int(row["id"]) for row in rows)


def _observations_for_experiment(
    conn: sqlite3.Connection,
    *,
    db_path: Path,
    experiment_id: int,
    parent_handles: dict[str, tuple[str, ...]],
    finite_feasibility_limit: float,
) -> tuple[StrategyObservation, ...]:
    rows = conn.execute(
        """
        SELECT
          s.sha,
          s.summary,
          s.kind,
          s.surprise_ema,
          s.reward_ema,
          c.cycle_id,
          c.params_json,
          m.raw_json,
          m.feasibility
        FROM strategies s
        JOIN candidates c
          ON c.experiment_id = s.experiment_id
         AND c.operator_family = s.sha
        JOIN metrics m ON m.candidate_id = c.id
        WHERE s.experiment_id = ?
          AND m.feasibility < ?
        ORDER BY m.feasibility ASC, s.sha
        """,
        (experiment_id, finite_feasibility_limit),
    ).fetchall()
    observations: list[StrategyObservation] = []
    for row in rows:
        params = _json_object(str(row["params_json"]))
        raw_metrics = _json_object(str(row["raw_json"]))
        strategy_sha = str(row["sha"])
        observations.append(
            StrategyObservation(
                db_path=str(db_path.resolve()),
                run_name=db_path.parent.name,
                experiment_id=experiment_id,
                strategy_sha=strategy_sha,
                strategy_summary=str(row["summary"]),
                strategy_kind=str(row["kind"]),
                surprise_ema=_float_or_none(row["surprise_ema"]),
                reward_ema=_float_or_none(row["reward_ema"]),
                cycle_id=_int_or_none(row["cycle_id"]),
                feasibility=float(row["feasibility"]),
                n_field_periods=_int_or_none(params.get("n_field_periods")),
                binding_constraint=_binding_constraint(raw_metrics),
                aspect_band=_aspect_band(raw_metrics),
                parent_handles=parent_handles.get(strategy_sha, ()),
            )
        )
    return tuple(observations)


def _candidate_claims(
    observations: tuple[StrategyObservation, ...],
) -> tuple[ClaimFact, ...]:
    feature_values: dict[tuple[str, str], list[StrategyObservation]] = {}
    for observation in observations:
        for feature, condition in _feature_conditions(observation):
            feature_values.setdefault((feature, condition), []).append(observation)
    claims: list[ClaimFact] = []
    for (feature, condition), matching in feature_values.items():
        matching_ids = {id(observation) for observation in matching}
        others = [
            observation
            for observation in observations
            if id(observation) not in matching_ids
        ]
        if not matching or not others:
            continue
        mean_condition = _mean(
            tuple(observation.feasibility for observation in matching)
        )
        mean_other = _mean(tuple(observation.feasibility for observation in others))
        outcome_separation = mean_other - mean_condition
        polarity = "positive" if outcome_separation >= 0.0 else "negative"
        exemplar_sort_key = (
            _positive_exemplar_key if polarity == "positive" else _negative_exemplar_key
        )
        exemplars = tuple(
            sorted(
                matching,
                key=exemplar_sort_key,
            )[:3]
        )
        claims.append(
            ClaimFact(
                feature=feature,
                condition=condition,
                polarity=polarity,
                mean_feasibility=mean_condition,
                contrast_mean_feasibility=mean_other,
                outcome_separation=outcome_separation,
                n_condition=len(matching),
                n_other=len(others),
                support_experiments=_support_count(
                    matching,
                    others,
                    polarity=polarity,
                ),
                surprise_mean=_mean(
                    tuple(
                        observation.surprise_ema
                        for observation in matching
                        if observation.surprise_ema is not None
                    )
                ),
                exemplar_strategy_shas=_dedupe(
                    observation.strategy_sha for observation in exemplars
                ),
                exemplar_cycle_ids=tuple(
                    int(cycle_id)
                    for cycle_id in _dedupe(
                        str(observation.cycle_id)
                        for observation in exemplars
                        if observation.cycle_id is not None
                    )
                ),
                exemplar_run_ids=_dedupe(
                    observation.run_name for observation in exemplars
                ),
                exemplar_db_paths=_dedupe(
                    observation.db_path for observation in exemplars
                ),
                parent_handles=_dedupe(
                    parent
                    for observation in exemplars
                    for parent in observation.parent_handles
                ),
            )
        )
    return tuple(claims)


def _feature_conditions(
    observation: StrategyObservation,
) -> tuple[tuple[str, str], ...]:
    conditions: list[tuple[str, str]] = []
    if observation.n_field_periods is not None:
        conditions.append(("nfp_family", f"NFP={observation.n_field_periods}"))
    if observation.strategy_kind:
        conditions.append(
            ("operator_kind", f"operator_kind={observation.strategy_kind}")
        )
    if observation.binding_constraint is not None:
        conditions.append(
            (
                "binding_constraint",
                f"binding_constraint={observation.binding_constraint}",
            )
        )
    if observation.aspect_band is not None:
        conditions.append(("aspect_band", f"aspect_band={observation.aspect_band}"))
    return tuple(conditions)


def _support_count(
    matching: list[StrategyObservation],
    others: list[StrategyObservation],
    *,
    polarity: str,
) -> int:
    matched_by_experiment: dict[tuple[str, int], list[float]] = {}
    other_by_experiment: dict[tuple[str, int], list[float]] = {}
    for observation in matching:
        key = (observation.db_path, observation.experiment_id)
        matched_by_experiment.setdefault(key, []).append(observation.feasibility)
    for observation in others:
        key = (observation.db_path, observation.experiment_id)
        other_by_experiment.setdefault(key, []).append(observation.feasibility)
    support = 0
    for key, matched_values in matched_by_experiment.items():
        other_values = other_by_experiment.get(key)
        if not other_values:
            continue
        matched_mean = _mean(tuple(matched_values))
        other_mean = _mean(tuple(other_values))
        if polarity == "positive" and matched_mean < other_mean:
            support += 1
        if polarity == "negative" and matched_mean > other_mean:
            support += 1
    return support


def _positive_exemplar_key(
    observation: StrategyObservation,
) -> tuple[float, float, str]:
    return (
        observation.feasibility,
        -(observation.surprise_ema or 0.0),
        observation.strategy_sha,
    )


def _negative_exemplar_key(
    observation: StrategyObservation,
) -> tuple[float, float, str]:
    return (
        -observation.feasibility,
        -(observation.surprise_ema or 0.0),
        observation.strategy_sha,
    )


def _parent_handles(conn: sqlite3.Connection) -> dict[str, tuple[str, ...]]:
    rows = conn.execute(
        """
        SELECT
          e.child_sha,
          e.parent_sha,
          c.params_json
        FROM strategy_edges e
        LEFT JOIN strategies parent ON parent.sha = e.parent_sha
        LEFT JOIN candidates c
          ON c.experiment_id = parent.experiment_id
         AND c.operator_family = parent.sha
        ORDER BY e.child_sha, e.parent_sha
        """
    ).fetchall()
    handles: dict[str, list[str]] = {}
    for row in rows:
        parent_sha = str(row["parent_sha"])
        params_text = row["params_json"]
        params = _json_object(str(params_text)) if params_text is not None else {}
        nfp = _int_or_none(params.get("n_field_periods"))
        nfp_text = "unknown" if nfp is None else str(nfp)
        handles.setdefault(str(row["child_sha"]), []).append(
            f"[parent:{parent_sha};nfp={nfp_text}]"
        )
    return {child: tuple(values) for child, values in handles.items()}


def _json_object(raw_text: str) -> dict[str, object]:
    value = json.loads(raw_text)
    if not isinstance(value, dict):
        raise ValueError("expected JSON object")
    return {str(key): item for key, item in value.items()}


def _binding_constraint(raw_metrics: dict[str, object]) -> str | None:
    violations = raw_metrics.get("violations")
    if not isinstance(violations, dict):
        return None
    numeric_violations = tuple(
        (str(key), float(value))
        for key, value in violations.items()
        if isinstance(value, int | float)
    )
    if not numeric_violations:
        return None
    return max(numeric_violations, key=lambda item: (item[1], item[0]))[0]


def _aspect_band(raw_metrics: dict[str, object]) -> str | None:
    metrics = raw_metrics.get("metrics")
    if not isinstance(metrics, dict):
        return None
    aspect = metrics.get("aspect_ratio")
    if not isinstance(aspect, int | float):
        return None
    aspect_value = float(aspect)
    if aspect_value < 4.0:
        return "lt4"
    if aspect_value < 6.0:
        return "4to6"
    if aspect_value < 8.0:
        return "6to8"
    return "gte8"


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    return float(str(value))


def _int_or_none(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value:
        return int(value)
    return None


def _mean(values: tuple[float, ...]) -> float:
    return 0.0 if not values else sum(values) / len(values)


def _dedupe(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value)
        if text in seen:
            continue
        seen.add(text)
        result.append(text)
    return tuple(result)


def _support_text(support_experiments: int) -> str:
    if support_experiments == 1:
        return "[support:1]"
    return f"support {support_experiments}"


def _claim_value_score(claim: ClaimFact, config: LessonMiningConfig) -> float:
    support_bonus = min(claim.support_experiments, 4) * config.support_weight
    actionability_bonus = (
        config.actionability_weight if claim.feature in _ACTIONABLE_FEATURES else 0.0
    )
    return (
        abs(claim.outcome_separation) * config.outcome_separation_weight
        + claim.surprise_mean * config.surprise_weight
        + support_bonus
        + actionability_bonus
    )


def _parent_shas_from_handles(parent_handles: tuple[str, ...]) -> tuple[str, ...]:
    return _dedupe(
        handle.removeprefix("[parent:").split(";", 1)[0]
        for handle in parent_handles
        if handle.startswith("[parent:") and ";" in handle
    )


def _redundancy_penalty(
    claim: ClaimFact,
    selected: tuple[ClaimFact, ...],
    config: LessonMiningConfig,
) -> float:
    if not selected:
        return 0.0
    redundant = max(
        1.0
        if existing.feature == claim.feature or existing.condition == claim.condition
        else 0.0
        for existing in selected
    )
    return redundant * config.redundancy_weight


def _sanitize_cell(value: str) -> str:
    return value.replace("\n", " ").replace("\r", " ").replace("|", "\\|").strip()
