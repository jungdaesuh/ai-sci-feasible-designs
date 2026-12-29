"""On-disk P1 trial protocol shared by preparation, recovery and auditing."""

import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Final
from uuid import uuid4

from ai_scientist.p3_enqueue import PRE_EVALUATION_REJECTION_PREFIXES
from ai_scientist.problem_profiles import P1_PROFILE
from harness.strategy_config import (
    SERIAL_ARM,
    P1SearchPolicy,
    p1_measurement_issue,
)
from harness.strategy_config import arm_policy as arm_policy  # noqa: PLC0414 - public trial helper

ALLOWED_FIELD_PERIODS: Final = (3,)
ARMS: Final[tuple[P1SearchPolicy, ...]] = (
    "archive",
    "candidate",
    "candidate-no-surprise",
)
MATCHED_ARMS: Final = (*ARMS, "archive-no-ancestry", SERIAL_ARM)
ANCESTRY_POLICIES: Final = ("candidate-ancestry", "candidate-ancestry-physics")
CANDIDATE_ANCESTRY_POLICIES: Final = ("candidate", *ANCESTRY_POLICIES)
TRIAL_SCHEMA_VERSION: Final = 2
_ARM_RETRY_PREFIX = "prepare-"


def trial_arms(manifest: dict) -> tuple[str, ...]:
    """Resolve a single ancestry arm before the matched or legacy defaults."""
    common = manifest["common"]
    if "candidate_ancestry_arm" in common:
        policy = common["candidate_ancestry_arm"]
        if policy not in CANDIDATE_ANCESTRY_POLICIES:
            raise ValueError("Unknown candidate ancestry trial arm")
        return (policy,)
    return MATCHED_ARMS if "fresh_hf_history" in common else ARMS


def arm_common(manifest: dict, arm_name: str) -> dict:
    """Use the same solver capacity and budget in the serial proposal arm."""
    common = manifest["common"]
    if arm_name == SERIAL_ARM:
        return {**common, "parallel_lineages_k": 1, "promotion_cap": 1}
    return common


def new_arm_attempt(arm_dir: Path) -> Path:
    """Reserve a fresh arm directory without overwriting a partial attempt."""
    attempt = (
        arm_dir / (_ARM_RETRY_PREFIX + uuid4().hex) if arm_dir.exists() else arm_dir
    )
    attempt.mkdir(parents=True)
    return attempt


def arm_storage(attempt: Path) -> tuple[Path, Path]:
    """Return the database and run root within an arm preparation attempt."""
    return attempt / "wm.sqlite", attempt / "runs"


def registered_arm_paths(arm_dir: Path, database: Path, run_dir: Path) -> bool:
    """Check that resolved paths describe the same direct or retried arm."""
    attempt = database.parent
    if attempt != arm_dir and (
        attempt.parent != arm_dir
        or re.fullmatch(_ARM_RETRY_PREFIX + r"[0-9a-f]{32}", attempt.name) is None
    ):
        return False
    return (database, run_dir.parent) == arm_storage(attempt)


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_name(path.name + f".{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return value


def _attempt_runtime_key(raw: dict) -> str | None:
    provenance = raw.get("runtime_provenance")
    if not isinstance(provenance, dict):
        return None
    solver = provenance.get("solver_compatibility_key")
    archive = provenance.get("archive_compatibility_key", solver)
    if not isinstance(archive, str) or not archive:
        return None
    if "solver_compatibility_key" not in provenance or solver == archive:
        return archive
    # Legacy clean checkouts archived the verified Git revision alongside a
    # distinct runtime fingerprint. A runtime pin never has this exception.
    if (
        not archive.startswith("runtime:")
        and archive == provenance.get("constellaration_sha")
        and isinstance(solver, str)
        and solver.startswith("runtime:")
    ):
        return archive
    return None


def _measurement_fields(row: dict, raw: dict) -> tuple[list[str], list[str]]:
    """Separate contradictory worker evidence from nonfinite observations."""
    issues = [
        key
        for key in ("candidate_id", "experiment_id", "problem", "design_hash")
        if type(raw.get(key)) is not type(row[key]) or raw[key] != row[key]
    ]
    if row["problem"] != "p1" and "problem" not in issues:
        issues.append("problem")
    status = row["status"]
    if status.startswith("failed:"):
        # _publish_evaluation writes sentinels, including +inf, on solver failure.
        if (
            status.startswith(PRE_EVALUATION_REJECTION_PREFIXES)
            or not isinstance(raw.get("error"), str)
            or any(k in raw for k in ("metrics", "is_feasible", "feasibility"))
            or row["objective"] is not None
            or row.get("objective_value") is not None
            or row["is_feasible"] != 0
            or row["feasibility"] != float("inf")
        ):
            issues.append("failure record")
        fields = raw.get("invalid_numeric_fields", [])
        if not isinstance(fields, list) or not all(isinstance(f, str) for f in fields):
            issues.append("invalid_numeric_fields")
            fields = []
        return issues, fields

    if raw.get("error") is not None:
        issues.append("error")
    if raw.get("invalid_numeric_fields"):
        issues.append("invalid_numeric_fields")
    if (
        type(raw.get("is_feasible")) is not bool
        or raw["is_feasible"] != row["is_feasible"]
    ):
        issues.append("is_feasible")
    metrics = raw.get("metrics")
    measured = {field: row[field] for field in ("objective", "feasibility")}
    measured["raw.feasibility"] = raw.get("feasibility")
    for field in (*P1_PROFILE.allowed_constraint_names(), "max_elongation"):
        measured[f"metrics.{field}"] = (
            metrics.get(field) if isinstance(metrics, dict) else None
        )
    violations = raw.get("violations", {})
    if isinstance(violations, dict):
        measured.update((f"violations.{k}", v) for k, v in violations.items())
    else:
        measured["violations"] = None
    invalid = [
        field
        for field, value in measured.items()
        if type(value) not in (int, float)
        or not -sys.float_info.max <= value <= sys.float_info.max
    ]
    # A nonfinite result still accounts for one verified worker attempt.
    issue = p1_measurement_issue(status, row["objective"], row["feasibility"])
    if issue is not None and issue not in invalid:
        issues.append(issue)
    if "feasibility" not in invalid and row["feasibility"] != raw.get("feasibility"):
        issues.append("feasibility")
    if "objective" not in invalid:
        if (
            "metrics.max_elongation" not in invalid
            and row["objective"] != measured["metrics.max_elongation"]
        ):
            issues.append("objective")
        if "objective_value" in row and row["objective_value"] != -row["objective"]:
            issues.append("objective_value")
    return issues, invalid


def trial_measurements(
    conn: sqlite3.Connection, experiment_id: int, compatibility_key: str
) -> list[dict]:
    """Bind committed P1 attempts to the queue, worker payload and runtime.

    Keep invalid attempts for accounting, with issues for every consumer to
    exclude from comparison, restart and subsequent seed qualification.
    """
    attempts = []
    for row in conn.execute(
        "SELECT m.*, c.experiment_id, c.problem, c.design_hash, c.status "
        "FROM metrics m JOIN candidates c ON c.id=m.candidate_id "
        "WHERE c.experiment_id=? ORDER BY m.id",
        (experiment_id,),
    ):
        metric = dict(row)
        try:
            record = json.loads(metric["raw_json"])
        except (ValueError, RecursionError):
            record = None
        raw = record if isinstance(record, dict) else {}
        actual_key = _attempt_runtime_key(raw)
        issues, invalid = _measurement_fields(metric, raw)
        if not actual_key or actual_key != compatibility_key:
            issues.append("runtime_provenance")
        attempts.append(
            {
                **metric,
                "raw": raw,
                "actual_compatibility_key": actual_key,
                "measurement_issues": issues,
                "invalid_numeric_fields": invalid,
            }
        )
    return attempts
