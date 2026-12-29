"""Shared enqueue helpers for P3 candidate queue scripts."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from ai_scientist.memory import hash_payload
from ai_scientist.memory.schema import init_db
from harness.canonicalize import canonicalize_boundary, field_period_domain
from harness.proposal_helpers import validate_parent_design_hashes

log = logging.getLogger(__name__)

# Durable queue statuses describing failures before the physics evaluator ran.
FIELD_PERIOD_REJECTION = "field_period_policy"
DESIGN_INPUT_REJECTION = "design_input_policy"
PRE_EVALUATION_REJECTION = "pre_evaluation_input"
PRE_EVALUATION_REJECTION_PREFIXES = tuple(
    f"failed:{reason}:"
    for reason in (
        FIELD_PERIOD_REJECTION,
        DESIGN_INPUT_REJECTION,
        PRE_EVALUATION_REJECTION,
    )
)


def validate_field_periods(
    boundary: object, allowed_field_periods: tuple[int, ...] | None
) -> None:
    """Check the submitted value before legacy normalization can fill or coerce it."""
    if allowed_field_periods is None:
        return
    if not isinstance(boundary, Mapping):
        raise ValueError("boundary must be an object with n_field_periods")
    n = boundary.get("n_field_periods")
    if type(n) is not int or n not in allowed_field_periods:
        raise ValueError(
            f"n_field_periods {n!r} outside allowed {allowed_field_periods}"
        )


def design_input_policy_payload(
    allowed_field_periods: tuple[int, ...] | None, qualified_design_inputs: bool
) -> dict:
    if type(qualified_design_inputs) is not bool:
        raise ValueError("qualified_design_inputs must be boolean")
    return {
        "allowed_field_periods": list(field_period_domain(allowed_field_periods))
        if allowed_field_periods is not None
        else None,
        "qualified_design_inputs": qualified_design_inputs,
    }


def read_design_input_policy(
    config: Mapping[str, object],
) -> tuple[tuple[int, ...] | None, bool]:
    if not isinstance(config, Mapping):
        raise ValueError("experiment configuration must be an object")
    if "design_input_policy" not in config:
        return None, False
    policy = config["design_input_policy"]
    if (
        not isinstance(policy, dict)
        or policy.keys() != {"allowed_field_periods", "qualified_design_inputs"}
        or type(policy["qualified_design_inputs"]) is not bool
    ):
        raise ValueError("malformed experiment design_input_policy")
    raw = policy["allowed_field_periods"]
    return (None if raw is None else field_period_domain(raw)), policy[
        "qualified_design_inputs"
    ]


def validate_registered_run_dir(config: Mapping[str, object], run_dir: Path) -> None:
    """Require the registered directory when one is present."""
    registered = config.get("run_dir")
    if registered and Path(str(registered)).resolve() != run_dir.resolve():
        raise ValueError("qualified experiment run directory differs from registration")


def require_isolated_experiment(
    conn: sqlite3.Connection,
    experiment_id: int,
    problem: str,
) -> None:
    experiments = conn.execute("SELECT id FROM experiments LIMIT 2").fetchall()
    foreign = conn.execute(
        "SELECT 1 FROM candidates WHERE experiment_id != ? OR problem != ? LIMIT 1",
        (experiment_id, problem),
    ).fetchone()
    if len(experiments) != 1 or experiments[0][0] != experiment_id or foreign:
        raise ValueError(
            "qualified design trial requires a database for this experiment alone"
        )


def experiment_config(conn: sqlite3.Connection, experiment_id: int) -> dict:
    row = conn.execute(
        "SELECT config_json FROM experiments WHERE id = ?", (experiment_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"unknown experiment {experiment_id}")
    config = json.loads(row[0])
    if not isinstance(config, dict):
        raise ValueError("invalid experiment config")
    return config


def registered_seed_hashes(config: dict) -> set[str]:
    trial = config.get("parent_trial")
    provenance = trial.get("seed_provenance") if isinstance(trial, dict) else None
    seeds = provenance.get("seeds") if isinstance(provenance, dict) else None
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("qualified experiments require registered seed provenance")
    hashes = set()
    for seed in seeds:
        digest = seed.get("design_hash") if isinstance(seed, dict) else None
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("invalid registered seed design hash")
        hashes.add(digest)
    return hashes


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_finite_float(value: object, *, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(
            f"Invalid numeric value in {field_name}: booleans not allowed."
        )
    if not isinstance(value, (int, float)):
        raise ValueError(
            f"Invalid numeric value in {field_name}: expected a finite number."
        )
    try:
        float_value = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"Invalid numeric value in {field_name}: outside float range."
        ) from exc
    if not math.isfinite(float_value):
        raise ValueError(
            f"Invalid numeric value in {field_name}: expected a finite number."
        )
    return float_value


def _as_matrix(value: object, *, field_name: str) -> list[list[float]]:
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list of numeric rows.")
    matrix: list[list[float]] = []
    row_len = None
    for row in value:
        if not isinstance(row, list):
            raise ValueError(f"{field_name} must be a list of numeric rows.")
        if row_len is None:
            row_len = len(row)
        elif len(row) != row_len:
            raise ValueError(f"{field_name} rows must be same length.")
        row_values = [
            _as_finite_float(cell, field_name=f"{field_name} value") for cell in row
        ]
        matrix.append(row_values)
    if row_len in (None, 0):
        raise ValueError(f"{field_name} must be a non-empty matrix.")
    return matrix


def sanitize_candidate_boundary(boundary: Mapping[str, object]) -> dict:
    if not isinstance(boundary, dict):
        raise ValueError("Boundary payload must be an object.")
    if "r_cos" not in boundary or "z_sin" not in boundary:
        raise ValueError("Boundary must include r_cos and z_sin.")

    r_cos = _as_matrix(boundary.get("r_cos"), field_name="r_cos")
    z_sin = _as_matrix(boundary.get("z_sin"), field_name="z_sin")
    if len(r_cos) != len(z_sin):
        raise ValueError("r_cos and z_sin must share the same row count.")
    if len(r_cos[0]) != len(z_sin[0]):
        raise ValueError("r_cos and z_sin must share the same column count.")
    if len(r_cos[0]) % 2 == 0:
        raise ValueError("r_cos/z_sin column count must be odd for symmetric n-grid.")

    out = dict(boundary)
    out["r_cos"] = r_cos
    out["z_sin"] = z_sin
    out["is_stellarator_symmetric"] = bool(
        boundary.get("is_stellarator_symmetric", True)
    )
    nfp_raw = boundary.get("n_field_periods", 3)
    out["n_field_periods"] = (
        int(nfp_raw) if isinstance(nfp_raw, (int, float, str)) else 3
    )
    return canonicalize_boundary(out)


_QUALIFIED_BOUNDARY_FIELDS = frozenset(
    {
        "r_cos",
        "z_sin",
        "r_sin",
        "z_cos",
        "n_field_periods",
        "n_periodicity",
        "is_stellarator_symmetric",
    }
)


def sanitize_qualified_boundary(boundary: Mapping[str, object]) -> dict:
    """Canonicalize the qualified Hugging Face surface representation."""
    if not isinstance(boundary, dict):
        raise ValueError("Boundary payload must be an object.")
    extra = boundary.keys() - _QUALIFIED_BOUNDARY_FIELDS
    if extra:
        raise ValueError(f"Unsupported qualified boundary fields: {sorted(extra)}")
    periods = boundary.get("n_field_periods")
    if type(periods) is not int or periods < 1:
        raise ValueError("Qualified n_field_periods must be a positive integer.")
    periodicity = boundary.get("n_periodicity", 1)
    if type(periodicity) is not int or periodicity != 1:
        raise ValueError("Qualified n_periodicity must be 1.")
    symmetric = boundary.get("is_stellarator_symmetric", True)
    if type(symmetric) is not bool:
        raise ValueError("Qualified is_stellarator_symmetric must be boolean.")

    out = sanitize_candidate_boundary(boundary)
    out["n_periodicity"] = 1
    for field in ("r_sin", "z_cos"):
        value = boundary.get(field)
        if symmetric:
            if value is not None:
                raise ValueError(f"{field} must be null for a symmetric boundary.")
            out[field] = None
        else:
            matrix = _as_matrix(value, field_name=field)
            if len(matrix) != len(out["r_cos"]) or len(matrix[0]) != len(
                out["r_cos"][0]
            ):
                raise ValueError(f"{field} must share the shape of r_cos and z_sin.")
            out[field] = matrix
    return out


def validate_stored_qualified_boundary(boundary: object, design_hash: str) -> dict:
    """Verify the stored payload is exactly the registered canonical geometry."""
    if not isinstance(boundary, dict):
        raise ValueError("Qualified boundary payload must be an object.")  # noqa: TRY004
    canonical = sanitize_qualified_boundary(boundary)
    if hash_payload(canonical) != design_hash or hash_payload(boundary) != design_hash:
        raise ValueError(
            "Stored qualified boundary does not match its canonical design hash."
        )
    return canonical


def validate_qualified_design_ancestry(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    problem: str,
    parent_hashes: object,
    config: dict,
    before_candidate_id: int | None = None,
) -> None:
    """Verify selected designs and their ancestor graph to registered roots."""
    roots = registered_seed_hashes(config)
    allowed, _ = read_design_input_policy(config)
    parents = validate_parent_design_hashes(parent_hashes)
    pending = [(digest, before_candidate_id) for digest in parents]
    visited: dict[str, int] = {}
    while pending:
        digest, child_id = pending.pop()
        if digest in visited:
            if child_id is not None and visited[digest] >= child_id:
                raise ValueError(f"Design parent {digest} must precede its child.")
            continue

        rows = conn.execute(
            "SELECT id, params_json, lineage_parent_hashes_json FROM candidates "
            "WHERE experiment_id = ? AND problem = ? AND design_hash = ? LIMIT 2",
            (experiment_id, problem, digest),
        ).fetchall()
        if len(rows) != 1:
            raise ValueError(
                f"Design parent {digest} missing or ambiguous in this experiment and problem."
            )
        parent_id, raw_boundary, raw_parents = rows[0]
        if child_id is not None and parent_id >= child_id:
            raise ValueError(f"Design parent {digest} must precede its child.")
        boundary = json.loads(raw_boundary)
        validate_field_periods(boundary, allowed)
        validate_stored_qualified_boundary(boundary, digest)
        ancestors = validate_parent_design_hashes(json.loads(raw_parents))
        if not ancestors and digest not in roots:
            raise ValueError(f"Unregistered parentless design {digest}.")
        visited[digest] = parent_id
        pending.extend((ancestor, parent_id) for ancestor in ancestors)


def validate_qualified_design_origin(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    problem: str,
    design_hash: str,
    parent_hashes: object,
    config: dict,
    before_candidate_id: int | None = None,
) -> None:
    """Require a registered root or verified earlier parents for one candidate."""
    parents = validate_parent_design_hashes(parent_hashes)
    if not parents:
        if design_hash not in registered_seed_hashes(config):
            raise ValueError(f"Unregistered parentless design {design_hash}.")
        return
    validate_qualified_design_ancestry(
        conn,
        experiment_id=experiment_id,
        problem=problem,
        parent_hashes=parents,
        config=config,
        before_candidate_id=before_candidate_id,
    )


def connect_queue_db(db_path: Path) -> sqlite3.Connection:
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def candidate_seed(*, seed_base: int, batch_id: int, index: int) -> int:
    return int(seed_base) + int(batch_id) * 1_000_000 + int(index)


@dataclass(frozen=True)
class CandidateMeta:
    experiment_id: int
    batch_id: int
    seed: int
    move_family: str
    parents: list[str]
    knobs: dict[str, int | float]
    created_at: str


@dataclass(frozen=True)
class EnqueueRecord:
    candidate_id: int
    design_hash: str
    seed: int
    move_family: str
    model_route: str
    parents: list[str]
    knobs: dict[str, int | float]
    novelty_score: float | None
    created_at: str


def enqueue_candidate(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    problem: str,
    run_dir: Path,
    batch_id: int,
    boundary: Mapping[str, object],
    seed: int,
    move_family: str,
    parents: list[str],
    knobs: Mapping[str, int | float],
    novelty_score: float | None,
    operator_family: str,
    model_route: str,
    cycle_id: int | None = None,
    lineage_id: int = 0,
) -> EnqueueRecord | None:
    config = experiment_config(conn, experiment_id)
    allowed, qualified = read_design_input_policy(config)
    try:
        validate_field_periods(boundary, allowed)
        sanitize = (
            sanitize_qualified_boundary if qualified else sanitize_candidate_boundary
        )
        boundary_payload = sanitize(boundary)
    except ValueError as exc:
        log.warning("enqueue_candidate: boundary validation failed: %s", exc)
        return None

    design_hash = hash_payload(boundary_payload)
    if qualified:
        try:
            validate_qualified_design_origin(
                conn,
                experiment_id=experiment_id,
                problem=problem,
                design_hash=design_hash,
                parent_hashes=parents,
                config=config,
            )
        except (ValueError, OverflowError, RecursionError) as exc:
            log.warning("enqueue_candidate: rejected qualified design origin: %s", exc)
            return None
    row = conn.execute(
        "SELECT 1 FROM candidates WHERE experiment_id = ? AND design_hash = ? LIMIT 1",
        (int(experiment_id), design_hash),
    ).fetchone()
    if row is not None:
        return None

    candidates_dir = run_dir / "candidates"
    batches_dir = run_dir / "batches"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    batches_dir.mkdir(parents=True, exist_ok=True)
    batch_log = batches_dir / f"batch_{int(batch_id):03}.jsonl"

    candidate_path = candidates_dir / f"{design_hash}.json"
    meta_path = candidates_dir / f"{design_hash}_meta.json"

    created_at = _utc_now_iso()
    candidate_path.write_text(json.dumps(boundary_payload, indent=2))
    meta = CandidateMeta(
        experiment_id=int(experiment_id),
        batch_id=int(batch_id),
        seed=int(seed),
        move_family=str(move_family),
        parents=[str(parent) for parent in parents],
        knobs={str(k): v for k, v in knobs.items()},
        created_at=created_at,
    )
    meta_path.write_text(json.dumps(asdict(meta), indent=2))

    cursor = conn.execute(
        """
        INSERT INTO candidates
        (experiment_id, problem, params_json, seed, status, design_hash,
         lineage_parent_hashes_json, novelty_score, operator_family,
         model_route, cycle_id, lineage_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(experiment_id),
            str(problem),
            json.dumps(boundary_payload, separators=(",", ":")),
            int(seed),
            "pending",
            design_hash,
            json.dumps([str(parent) for parent in parents]),
            float(novelty_score) if novelty_score is not None else None,
            str(operator_family),
            str(model_route),
            int(cycle_id) if cycle_id is not None else None,
            int(lineage_id),
        ),
    )
    candidate_id = cursor.lastrowid
    assert candidate_id is not None

    conn.execute(
        "INSERT INTO artifacts (experiment_id, path, kind) VALUES (?, ?, ?)",
        (int(experiment_id), str(candidate_path), "candidate_json"),
    )
    conn.execute(
        "INSERT INTO artifacts (experiment_id, path, kind) VALUES (?, ?, ?)",
        (int(experiment_id), str(meta_path), "candidate_meta"),
    )

    record = EnqueueRecord(
        candidate_id=int(candidate_id),
        design_hash=design_hash,
        seed=int(seed),
        move_family=str(move_family),
        model_route=str(model_route),
        parents=[str(parent) for parent in parents],
        knobs={str(k): v for k, v in knobs.items()},
        novelty_score=float(novelty_score) if novelty_score is not None else None,
        created_at=created_at,
    )
    with batch_log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record)) + "\n")
    return record
