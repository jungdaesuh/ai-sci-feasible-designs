#!/usr/bin/env python
# ruff: noqa: E402
"""Problem-specific high-fidelity worker: claim → evaluate → persist.

Each worker:
- claims one `pending` candidate from the SQLite queue
- runs the official problem's high-fidelity metrics
- writes immutable eval artifacts under <RUN_DIR>/eval/
- records results into SQLite (`metrics`, `pareto_archive` when feasible)

Workers hold a claim lock until publication or exit. Stale recovery can
return abandoned claims to `pending` without interrupting a live worker.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BOOTSTRAP_PATHS = (
    _REPO_ROOT / "constellaration" / "src",
    _REPO_ROOT,
)
for _path in reversed(_BOOTSTRAP_PATHS):
    path_str = str(_path)
    if _path.exists() and path_str not in sys.path:
        sys.path.insert(0, path_str)

# Initialize the application's native-runtime setup before physics imports.
from ai_scientist.memory.schema import configure_writable_connection, init_db
from ai_scientist.p3_enqueue import (
    DESIGN_INPUT_REJECTION,
    FIELD_PERIOD_REJECTION,
    PRE_EVALUATION_REJECTION,
    read_design_input_policy,
    validate_field_periods,
    validate_qualified_design_origin,
    validate_registered_run_dir,
    validate_stored_qualified_boundary,
)
from ai_scientist.problem_profiles import get_problem_profile

# isort: split
import numpy as np
from constellaration.geometry import surface_rz_fourier

import vmecpp
from constellaration import forward_model, problems


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set_thread_env_defaults() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def _connect(db_path: Path) -> sqlite3.Connection:
    # Skip schema migration when the DB already has the canonical
    # tables — re-running init_db on every worker spawn caused
    # "database is locked" pile-ups during multi-turn cycles where
    # 4 fresh workers race the governor's INSERT through the
    # ALTER+UPDATE backfill window. The governor and
    # scripts/p3_init_run.py both call init_db before any worker
    # spawns; the worker only needs to open a connection.
    if not _schema_already_initialised(db_path):
        init_db(db_path)
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    return conn


def _schema_already_initialised(db_path: Path) -> bool:
    if not db_path.exists():
        return False
    try:
        con = sqlite3.connect(str(db_path), timeout=5.0)
        try:
            row = con.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name IN ('candidates','metrics','experiments') "
                "ORDER BY name"
            ).fetchall()
            if len(row) != 3:
                return False
            candidate_columns = {
                str(column[1])
                for column in con.execute("PRAGMA table_info(candidates)")
            }
            return "lineage_id" in candidate_columns
        finally:
            con.close()
    except sqlite3.OperationalError:
        return False


def _begin_immediate_with_retry(
    conn: sqlite3.Connection,
    *,
    max_attempts: int = 6,
    base_delay_sec: float = 0.5,
) -> bool:
    """Acquire RESERVED lock with exponential backoff.

    With 4 workers spawning per cycle plus a busy governor, BEGIN
    IMMEDIATE often loses the busy_timeout race even at conn-level
    timeout=60s. Retry with bounded backoff (0.5, 1.0, 2.0, 4.0, 8.0s,
    last attempt no-delay) so a temporarily contested lock isn't fatal.
    Returns True on success, False if all attempts exhausted.
    """
    for attempt in range(max_attempts):
        try:
            conn.execute("BEGIN IMMEDIATE")
            return True
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower():
                raise
            if attempt + 1 == max_attempts:
                return False
            time.sleep(base_delay_sec * (2**attempt) * (0.7 + 0.6 * random.random()))
    return False


def _claim_lock_path(conn: sqlite3.Connection, token: str) -> Path:
    database = Path(conn.execute("PRAGMA database_list").fetchone()[2])
    return database.with_name(f".{database.name}.worker-claims") / token


@contextmanager
def _hold_claim_lock(conn: sqlite3.Connection, token: str) -> Iterator[None]:
    """Keep the claim live independently of solver duration or cycle ID."""
    path = _claim_lock_path(conn, token)
    path.parent.mkdir(exist_ok=True)
    with path.open("x+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
        finally:
            path.unlink(missing_ok=True)


def _claim_lock_is_held(path: Path) -> bool:
    try:
        with path.open("r+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def _claim_next(
    conn: sqlite3.Connection,
    *,
    claim_scope: ExitStack,
    experiment_id: int,
    problem: str,
    worker_id: int,
    candidate_ids: tuple[int, ...] = (),
    preferred_lineage: int | None = None,
) -> sqlite3.Row | None:
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    if not _begin_immediate_with_retry(conn):
        # All retries exhausted; let the worker poll next iteration.
        return None
    try:
        row = None
        if preferred_lineage is not None:
            row = _select_pending_candidate(
                conn,
                experiment_id=experiment_id,
                problem=problem,
                candidate_ids=candidate_ids,
                preferred_lineage=preferred_lineage,
            )
        if row is None:
            row = _select_pending_candidate(
                conn,
                experiment_id=experiment_id,
                problem=problem,
                candidate_ids=candidate_ids,
                preferred_lineage=None,
            )
        if row is None:
            conn.execute("COMMIT")
            return None
        token = uuid4().hex
        claim_scope.enter_context(_hold_claim_lock(conn, token))
        # Put the lease marker before the timestamp so old workers cannot
        # mistake this status for an age-only claim during a rolling restart.
        new_status = f"running:{worker_id}:leased:{now}:{token}"
        cur = conn.execute(
            "UPDATE candidates SET status = ? WHERE id = ? AND status = 'pending'",
            (new_status, int(row["id"])),
        )
        if cur.rowcount != 1:
            conn.execute("COMMIT")
            return None
        claimed_row = conn.execute(
            "SELECT id, params_json, seed, design_hash, status, "
            "lineage_parent_hashes_json, cycle_id FROM candidates WHERE id = ?",
            (int(row["id"]),),
        ).fetchone()
        conn.execute("COMMIT")
        return claimed_row
    except BaseException:
        conn.rollback()
        raise


def _select_pending_candidate(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    problem: str,
    candidate_ids: tuple[int, ...],
    preferred_lineage: int | None,
) -> sqlite3.Row | None:
    clauses = [
        "experiment_id = ?",
        "problem = ?",
        "status = 'pending'",
        "NOT EXISTS (SELECT 1 FROM metrics WHERE candidate_id = candidates.id)",
    ]
    params: list[object] = [int(experiment_id), str(problem)]
    if preferred_lineage is not None:
        clauses.append("lineage_id = ?")
        params.append(int(preferred_lineage))
    if candidate_ids:
        placeholders = ",".join("?" for _ in candidate_ids)
        clauses.append(f"id IN ({placeholders})")
        params.extend(int(candidate_id) for candidate_id in candidate_ids)
    return conn.execute(
        "SELECT id, params_json, seed, design_hash FROM candidates "
        f"WHERE {' AND '.join(clauses)} ORDER BY id LIMIT 1",
        tuple(params),
    ).fetchone()


def _reclaim_stale(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    problem: str,
    max_age_sec: float,
    eval_dir: Path | None = None,
    candidate_ids: tuple[int, ...] = (),
) -> int:
    """Reset old, unowned running candidates back to pending.

    Legacy statuses lack a liveness lock and fall back to age. A fresh token
    fences every replacement from any revoked claim's publication.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=max_age_sec)
    cutoff_str = cutoff.strftime("%Y%m%dT%H%M%S")

    # Reclaim is an optimisation — use the same backoff the claim path
    # uses; if all attempts fail another worker (or next cycle's batch)
    # will reclaim later.
    if not _begin_immediate_with_retry(conn):
        return 0
    try:
        scope = ""
        if candidate_ids:
            scope = f"AND id IN ({','.join('?' for _ in candidate_ids)}) "
        rows = conn.execute(
            "SELECT id, status, design_hash FROM candidates "
            "WHERE experiment_id = ? AND problem = ? AND status LIKE 'running:%' "
            f"{scope}"
            "AND NOT EXISTS (SELECT 1 FROM metrics WHERE candidate_id = candidates.id)",
            (experiment_id, str(problem), *candidate_ids),
        ).fetchall()

        reclaimed = 0
        for row in rows:
            parts = str(row["status"]).split(":")
            if len(parts) not in (3, 4, 5):
                continue
            started_at = parts[3] if len(parts) == 5 else parts[2]
            if started_at >= cutoff_str:
                continue
            lock_path = None
            if len(parts) == 5:
                if (
                    parts[2] != "leased"
                    or re.fullmatch(r"[0-9a-f]{32}", parts[4]) is None
                ):
                    continue
                lock_path = _claim_lock_path(conn, parts[4])
                if _claim_lock_is_held(lock_path):
                    continue
            updated = conn.execute(
                "UPDATE candidates SET status = 'pending' WHERE id = ? AND status = ?",
                (int(row["id"]), str(row["status"])),
            )
            if updated.rowcount != 1:
                continue
            if eval_dir is not None and len(parts) >= 4:
                orphan_path = (
                    eval_dir / f"{row['design_hash']}_{row['id']}_{parts[-1]}.json"
                )
                if (
                    conn.execute(
                        "SELECT 1 FROM artifacts WHERE path = ?", (str(orphan_path),)
                    ).fetchone()
                    is None
                ):
                    orphan_path.unlink(missing_ok=True)
            if lock_path is not None:
                lock_path.unlink(missing_ok=True)
            reclaimed += 1

        conn.execute("COMMIT")
        return reclaimed
    except BaseException:
        conn.rollback()
        raise


def _insert_artifact(
    conn: sqlite3.Connection, *, experiment_id: int, path: Path, kind: str
) -> None:
    conn.execute(
        "INSERT INTO artifacts (experiment_id, path, kind) VALUES (?, ?, ?)",
        (experiment_id, str(path), kind),
    )


def _insert_metrics(
    conn: sqlite3.Connection,
    *,
    candidate_id: int,
    problem: str,
    metrics_payload: dict,
    feasibility: float,
    objective: float | None,
    is_feasible: bool,
) -> int:
    raw_obj = float(objective) if objective is not None else None
    # objective_value is direction-normalized: higher is always better.
    # P1 minimizes max_elongation → negate; P2/P3 maximize → keep as-is.
    obj_val = (
        (-raw_obj if problem == "p1" else raw_obj) if raw_obj is not None else None
    )
    cursor = conn.execute(
        "INSERT INTO metrics"
        " (candidate_id, raw_json, feasibility, objective, hv, is_feasible, "
        "objective_value)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            int(candidate_id),
            json.dumps(metrics_payload, separators=(",", ":")),
            float(feasibility),
            raw_obj,
            None,
            1 if is_feasible else 0,
            obj_val,
        ),
    )
    metrics_id = cursor.lastrowid
    assert metrics_id is not None
    return int(metrics_id)


def _insert_pareto_archive(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    cycle: int,
    design_hash: str,
    fidelity: str,
    gradient: float,
    aspect: float,
    metrics_id: int,
    git_sha: str,
    constellaration_sha: str,
    settings_json: str,
    seed: int,
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO pareto_archive
        (experiment_id, cycle, design_hash, fidelity, gradient, aspect,
         metrics_id, git_sha, constellaration_sha, settings_json, seed)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            experiment_id,
            int(cycle),
            design_hash,
            fidelity,
            float(gradient),
            float(aspect),
            int(metrics_id),
            git_sha,
            constellaration_sha,
            settings_json,
            int(seed),
        ),
    )


class _PreEvaluationInputError(ValueError):
    """The worker could not prepare the input for a solver call."""


class _NonfiniteP1Measurement(ValueError):
    """The solver ran, but the P1 objective or constraint result is invalid."""

    def __init__(self, fields: list[str]) -> None:
        self.fields = fields
        super().__init__(f"Nonfinite P1 measurement: {', '.join(fields)}")


def _load_meta(run_dir: Path, design_hash: str, *, qualified: bool) -> dict | None:
    meta_path = run_dir / "candidates" / f"{design_hash}_meta.json"
    try:
        if not meta_path.exists():
            return None
        data = json.loads(meta_path.read_text())
        if qualified:
            if not isinstance(data, dict):
                raise ValueError("candidate metadata must be a JSON object")
            for field in ("batch_id", "seed"):
                if field in data and (
                    type(data[field]) is not int or not -(2**63) <= data[field] < 2**63
                ):
                    raise ValueError(
                        f"candidate metadata {field} must be a SQLite integer"
                    )
        return data
    except (OSError, ValueError, RecursionError) as exc:
        if qualified:
            raise _PreEvaluationInputError(
                f"invalid candidate metadata: {exc}"
            ) from exc
        raise


@dataclass(frozen=True)
class EvalSummary:
    feasibility: float
    is_feasible: bool
    objective: float
    aspect: float


def _problem_instance(
    problem: str,
) -> (
    problems.GeometricalProblem
    | problems.SimpleToBuildQIStellarator
    | problems.MHDStableQIStellarator
):
    if problem == "p1":
        return problems.GeometricalProblem()
    if problem == "p2":
        return problems.SimpleToBuildQIStellarator()
    if problem == "p3":
        return problems.MHDStableQIStellarator()
    raise ValueError(f"Unsupported problem: {problem!r}")


def _evaluation_settings(problem: str) -> forward_model.ConstellarationSettings:
    """Match the official problem's QI requirement at high fidelity."""
    if _problem_instance(problem)._does_it_require_qi:
        return forward_model.ConstellarationSettings.default_high_fidelity()
    return forward_model.ConstellarationSettings.default_high_fidelity_skip_qi()


def _settings_payload(settings: forward_model.ConstellarationSettings) -> dict:
    """Serialize the full evaluator settings, including numpy-valued fields."""

    def encode_numpy(value: object) -> object:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported settings value: {type(value).__name__}")

    return json.loads(json.dumps(settings.model_dump(), default=encode_numpy))


def _git_revision(source_path: Path) -> str | None:
    tracked = subprocess.run(
        [
            "git",
            "-C",
            str(source_path.parent),
            "ls-files",
            "--error-unmatch",
            "--",
            source_path.name,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if tracked.returncode != 0:
        return None
    result = subprocess.run(
        ["git", "-C", str(source_path.parent), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _package_identity(package_file: Path, *, distribution: str) -> dict:
    """Fingerprint the imported Python package and its native shared objects."""
    package_file = package_file.resolve()
    package_dir = package_file.parent
    digest = hashlib.sha256()
    for source in sorted(package_dir.rglob("*")):
        if source.is_file() and source.suffix in {".py", ".so", ".pyd", ".dylib"}:
            digest.update(source.relative_to(package_dir).as_posix().encode())
            digest.update(b"\0")
            digest.update(source.read_bytes())
            digest.update(b"\0")
    dirty = subprocess.run(
        [
            "git",
            "-C",
            str(package_dir),
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            str(package_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        version = None
    revision = _git_revision(package_file)
    return {
        "module_path": str(package_file),
        "git_sha": revision,
        "source_sha256": digest.hexdigest(),
        "tracked_dirty": (bool(dirty.stdout.strip()) if revision is not None else None),
        "distribution_version": version,
    }


def _runtime_provenance(settings: forward_model.ConstellarationSettings) -> dict:
    """Measure executing dependencies once; never infer them from sibling repos."""
    constellaration = _package_identity(
        Path(forward_model.__file__).parent / "__init__.py",
        distribution="constellaration",
    )
    actual = {
        "git_sha": _git_revision(Path(__file__)),
        "constellaration_sha": constellaration["git_sha"],
        "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_executable": sys.executable,
        "constellaration": constellaration,
        "vmecpp": _package_identity(Path(vmecpp.__file__), distribution="vmecpp"),
        "settings": _settings_payload(settings),
    }
    scoring_identity = {
        "git_sha": actual["git_sha"],
        "worker_sha256": actual["worker_sha256"],
        "constellaration_source_sha256": constellaration["source_sha256"],
        "vmecpp_source_sha256": actual["vmecpp"]["source_sha256"],
        "settings": actual["settings"],
    }
    digest = hashlib.sha256(
        json.dumps(scoring_identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    # Git availability describes provenance; identical executing bytes and
    # settings remain compatible when restored into an installed package.
    actual["solver_compatibility_key"] = f"runtime:{digest}"
    return actual


def _provenance_expectations(actual: dict) -> dict:
    """Pin scoring inputs while keeping installation paths as descriptive metadata."""
    return {
        "git_sha": actual["git_sha"],
        "worker_sha256": actual["worker_sha256"],
        "solver_compatibility_key": actual["solver_compatibility_key"],
        "constellaration": {
            "source_sha256": actual["constellaration"]["source_sha256"],
        },
        "vmecpp": {"source_sha256": actual["vmecpp"]["source_sha256"]},
        "settings": actual["settings"],
    }


def _verify_runtime_provenance(experiment: sqlite3.Row, actual: dict) -> dict:
    """Reject known revision or configured fingerprint mismatches before claiming.

    Legacy experiments pin Git revisions only. New experiments may additionally
    pin a subset of this record in config_json.evaluation_provenance, including
    source/native fingerprints and full settings; unspecified fields stay visible.
    """
    expected = {
        "git_sha": str(experiment["git_sha"]),
        "constellaration_sha": str(experiment["constellaration_sha"]),
    }
    verified: list[str] = []

    def verify(expected_value: object, actual_value: object, field: str) -> None:
        if isinstance(expected_value, dict) and isinstance(actual_value, dict):
            for key, value in expected_value.items():
                verify(value, actual_value.get(key), f"{field}.{key}")
            return
        if expected_value != actual_value:
            raise ValueError(
                f"Evaluation provenance mismatch for {field}: "
                f"expected {expected_value!r}, executing {actual_value!r}"
            )
        verified.append(field)

    if expected["git_sha"] and expected["git_sha"] != "unknown":
        verify(expected["git_sha"], actual.get("git_sha"), "git_sha")
    config = json.loads(str(experiment["config_json"]))
    configured = config.get("evaluation_provenance", {})
    if not isinstance(configured, dict):
        raise ValueError("config_json.evaluation_provenance must be an object")
    constellaration = actual["constellaration"]
    solver_expectation = configured.get("constellaration", {})
    if constellaration["tracked_dirty"] and (
        not isinstance(solver_expectation, dict)
        or solver_expectation.get("source_sha256") != constellaration["source_sha256"]
    ):
        raise ValueError(
            "Executing ConStellaration has tracked source changes; an explicit "
            "matching evaluation_provenance.constellaration.source_sha256 pin "
            "is required before claiming work"
        )
    compatibility_key = expected["constellaration_sha"]
    if compatibility_key == actual["solver_compatibility_key"]:
        verified.append("solver_compatibility_key")
    elif (
        constellaration["tracked_dirty"]
        or constellaration["git_sha"] is None
        or configured
    ):
        verify(
            compatibility_key,
            actual["solver_compatibility_key"],
            "solver_compatibility_key",
        )
    elif compatibility_key and compatibility_key != "unknown":
        verify(compatibility_key, actual["constellaration_sha"], "constellaration_sha")
    verify(configured, actual, "evaluation_provenance")
    return {
        **actual,
        "archive_compatibility_key": compatibility_key,
        "experiment_expectations": expected,
        "verified_expectations": verified,
    }


def _objective_for_problem(
    *, problem: str, metrics: forward_model.ConstellarationMetrics
) -> float:
    if problem == "p1":
        return float(metrics.max_elongation)
    return float(metrics.minimum_normalized_magnetic_gradient_scale_length)


def _evaluate_boundary(
    *,
    problem: str,
    boundary: dict,
    settings: forward_model.ConstellarationSettings | None = None,
) -> tuple[dict, EvalSummary]:
    try:
        surface = surface_rz_fourier.SurfaceRZFourier.model_validate(boundary)
    except Exception as exc:
        raise _PreEvaluationInputError(f"invalid surface geometry: {exc}") from exc
    if settings is None:
        settings = _evaluation_settings(problem)
    metrics, _equilibrium = forward_model.forward_model(surface, settings=settings)

    problem_profile = get_problem_profile(problem)
    problem_instance = _problem_instance(problem)
    feasibility = problem_instance.compute_feasibility(metrics)
    is_feasible = problem_instance.is_feasible(metrics)
    violations_vec = problem_instance._normalized_constraint_violations(metrics)
    violation_values = list(violations_vec.tolist())
    constraint_names = list(problem_profile.allowed_constraint_names())
    if len(violation_values) != len(constraint_names):
        raise ValueError(
            "Constraint count mismatch between profile and evaluator: "
            f"{len(constraint_names)} != {len(violation_values)}"
        )
    violations = {
        name: float(val) for name, val in zip(constraint_names, violation_values)
    }
    objective = _objective_for_problem(problem=problem, metrics=metrics)
    if problem == "p1":
        measured = {**violations, "objective": objective, "feasibility": feasibility}
        invalid = [name for name, value in measured.items() if not math.isfinite(value)]
        if invalid:
            raise _NonfiniteP1Measurement(invalid)

    qi = metrics.qi
    log10_qi = math.log10(float(qi)) if qi is not None and qi > 0 else None

    metrics_payload = {
        "metrics": {
            "aspect_ratio": float(metrics.aspect_ratio),
            "lgradB": float(metrics.minimum_normalized_magnetic_gradient_scale_length),
            "iota_edge": float(metrics.edge_rotational_transform_over_n_field_periods),
            "qi": float(qi) if qi is not None else None,
            "log10_qi": float(log10_qi) if log10_qi is not None else None,
            "mirror": float(metrics.edge_magnetic_mirror_ratio),
            "flux_compression": float(
                metrics.flux_compression_in_regions_of_bad_curvature
            )
            if metrics.flux_compression_in_regions_of_bad_curvature is not None
            else None,
            "vacuum_well": float(metrics.vacuum_well),
            "max_elongation": float(metrics.max_elongation),
            "average_triangularity": float(metrics.average_triangularity),
        },
        "violations": violations,
        "feasibility": float(feasibility),
        "is_feasible": bool(is_feasible),
    }

    summary = EvalSummary(
        feasibility=float(feasibility),
        is_feasible=bool(is_feasible),
        objective=float(objective),
        aspect=float(metrics.aspect_ratio),
    )
    return metrics_payload, summary


def _publish_evaluation(
    conn: sqlite3.Connection,
    *,
    row: sqlite3.Row,
    record: dict,
    summary: EvalSummary | None,
    eval_dir: Path,
    provenance: dict,
    settings_json: str,
) -> bool:
    """Publish once while the claim owns the row, including failures.

    The SQLite write lock fences cancellation/reclaim until commit. A unique
    immutable file per claim prevents an interrupted transaction's unreferenced
    file from replacing a later result. Only committed artifact rows are results.
    """
    candidate_id = int(row["id"])
    claim_status = str(row["status"])
    claim_token = claim_status.rsplit(":", 1)[-1]
    eval_path = eval_dir / f"{row['design_hash']}_{candidate_id}_{claim_token}.json"
    if not _begin_immediate_with_retry(conn):
        raise sqlite3.OperationalError("Could not lock evaluation publication")
    wrote_artifact = False
    try:
        status = "failed" if summary is None else "done"
        now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        updated = conn.execute(
            "UPDATE candidates SET status = ? WHERE id = ? AND status = ? "
            "AND NOT EXISTS (SELECT 1 FROM metrics WHERE candidate_id = ?)",
            (f"{status}:{now}", candidate_id, claim_status, candidate_id),
        )
        if updated.rowcount != 1:
            conn.rollback()
            return False
        with eval_path.open("x") as artifact:
            wrote_artifact = True
            artifact.write(json.dumps(record, indent=2))
            artifact.flush()
            os.fsync(artifact.fileno())
        _insert_artifact(
            conn,
            experiment_id=int(record["experiment_id"]),
            path=eval_path,
            kind="eval_json",
        )
        metrics_id = _insert_metrics(
            conn,
            candidate_id=candidate_id,
            problem=str(record["problem"]),
            metrics_payload=record,
            feasibility=summary.feasibility if summary is not None else float("inf"),
            objective=summary.objective if summary is not None else None,
            is_feasible=summary.is_feasible if summary is not None else False,
        )
        if summary is not None and summary.is_feasible:
            meta = record["meta"]
            _insert_pareto_archive(
                conn,
                experiment_id=int(record["experiment_id"]),
                cycle=int(
                    row["cycle_id"]
                    if row["cycle_id"] is not None
                    else meta.get("batch_id", 0)
                ),
                design_hash=str(row["design_hash"]),
                fidelity="high_fidelity",
                gradient=summary.objective,
                aspect=summary.aspect,
                metrics_id=metrics_id,
                git_sha=str(provenance["git_sha"] or "unknown"),
                constellaration_sha=str(provenance["archive_compatibility_key"]),
                settings_json=settings_json,
                seed=int(row["seed"]),
            )
        conn.commit()
        return True
    except BaseException:
        conn.rollback()
        if wrote_artifact:
            eval_path.unlink(missing_ok=True)
        raise


def _reject_input_claim(
    conn: sqlite3.Connection, row: sqlite3.Row, *, policy: str, reason: Exception
) -> None:
    """Terminalize an inadmissible input without recording a solver attempt."""
    if not _begin_immediate_with_retry(conn):
        raise sqlite3.OperationalError("Could not lock design input rejection")
    candidate_id = int(row["id"])
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    with conn:
        updated = conn.execute(
            "UPDATE candidates SET status = ? WHERE id = ? AND status = ?",
            (f"failed:{policy}:{now}", candidate_id, row["status"]),
        )
    if updated.rowcount == 1:
        label = (
            "pre-evaluation input checks"
            if policy == PRE_EVALUATION_REJECTION
            else policy.removesuffix("_policy").replace("_", "-") + " policy"
        )
        print(
            f"Candidate {candidate_id} rejected by {label}: {reason}",
            file=sys.stderr,
        )


def _evaluate_claim(
    conn: sqlite3.Connection,
    *,
    row: sqlite3.Row,
    args: argparse.Namespace,
    allowed_field_periods: tuple[int, ...] | None,
    qualified_config: dict | None,
    settings: forward_model.ConstellarationSettings,
    eval_dir: Path,
    provenance: dict,
    settings_json: str,
) -> None:
    candidate_id = int(row["id"])
    design_hash = str(row["design_hash"])
    started_at = _utc_now_iso()
    t0 = time.monotonic()
    error: str | None = None
    eval_payload: dict = {}
    summary: EvalSummary | None = None
    meta: dict = {}

    policy = DESIGN_INPUT_REJECTION if qualified_config is not None else None
    try:
        boundary = json.loads(str(row["params_json"]))
        if allowed_field_periods is not None:
            policy = FIELD_PERIOD_REJECTION
            validate_field_periods(boundary, allowed_field_periods)
        if qualified_config is not None:
            policy = DESIGN_INPUT_REJECTION
            boundary = validate_stored_qualified_boundary(boundary, design_hash)
            validate_qualified_design_origin(
                conn,
                experiment_id=int(args.experiment_id),
                problem=str(args.problem),
                design_hash=design_hash,
                parent_hashes=json.loads(row["lineage_parent_hashes_json"]),
                config=qualified_config,
                before_candidate_id=candidate_id,
            )
    except (ValueError, OverflowError, RecursionError) as exc:
        if policy is not None:
            _reject_input_claim(conn, row, policy=policy, reason=exc)
            return
        error = str(exc)
    else:
        try:
            if qualified_config is not None and type(row["seed"]) is not int:
                raise _PreEvaluationInputError(
                    "candidate queue seed must be an integer"
                )
            meta = (
                _load_meta(
                    args.run_dir, design_hash, qualified=qualified_config is not None
                )
                or {}
            )
            if qualified_config is not None:
                for field, expected in (
                    ("seed", row["seed"]),
                    ("batch_id", row["cycle_id"]),
                ):
                    if (
                        expected is not None
                        and field in meta
                        and meta[field] != expected
                    ):
                        raise _PreEvaluationInputError(
                            f"candidate metadata {field} differs from queue"
                        )
            eval_payload, summary = _evaluate_boundary(
                problem=str(args.problem),
                boundary=boundary,
                settings=settings,
            )
        except _NonfiniteP1Measurement as exc:
            eval_payload = {"invalid_numeric_fields": exc.fields}
            error = str(exc)
        except Exception as exc:
            if qualified_config is not None and isinstance(
                exc, _PreEvaluationInputError
            ):
                _reject_input_claim(
                    conn, row, policy=PRE_EVALUATION_REJECTION, reason=exc
                )
                return
            error = str(exc)

    record = {
        "design_hash": design_hash,
        "candidate_id": candidate_id,
        "experiment_id": int(args.experiment_id),
        "problem": str(args.problem),
        "worker_id": int(args.worker_id),
        "claim_status": str(row["status"]),
        "runtime_provenance": provenance,
        "started_at": started_at,
        "finished_at": _utc_now_iso(),
        "wall_seconds": float(time.monotonic() - t0),
        "meta": meta,
        "error": error,
        **eval_payload,
    }

    _publish_evaluation(
        conn,
        row=row,
        record=record,
        summary=summary,
        eval_dir=eval_dir,
        provenance=provenance,
        settings_json=settings_json,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="High-fidelity worker.")
    parser.add_argument(
        "--problem",
        choices=["p1", "p2", "p3"],
        default="p3",
        help="Problem profile used for deterministic evaluation.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("reports/p3_world_model.sqlite"),
        help="SQLite DB path for P3 runs.",
    )
    parser.add_argument("--experiment-id", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument(
        "--sleep-sec",
        type=float,
        default=2.0,
        help="Sleep interval when no pending candidates exist.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="If >0, stop after processing this many claims.",
    )
    parser.add_argument(
        "--candidate-ids",
        type=str,
        default="",
        help="Comma-separated candidate IDs to scope claims (empty = any pending).",
    )
    parser.add_argument(
        "--preferred-lineage",
        type=int,
        default=None,
        help="Prefer pending rows from this lineage before scoped FIFO fallback.",
    )
    parser.add_argument(
        "--reclaim-after-sec",
        type=float,
        default=0,
        help="Reclaim abandoned claims older than this many seconds. 0 = disabled.",
    )
    args = parser.parse_args()

    _set_thread_env_defaults()
    eval_dir = args.run_dir / "eval"

    conn = _connect(args.db)
    exp = conn.execute(
        "SELECT git_sha, constellaration_sha, config_json "
        "FROM experiments WHERE id = ?",
        (int(args.experiment_id),),
    ).fetchone()
    if exp is None:
        raise SystemExit(f"experiment_id {args.experiment_id} not found in DB")
    settings = _evaluation_settings(str(args.problem))
    try:
        experiment_config = json.loads(str(exp["config_json"]))
        allowed_field_periods, qualified_design_inputs = read_design_input_policy(
            experiment_config
        )
        if qualified_design_inputs:
            validate_registered_run_dir(experiment_config, args.run_dir)
        eval_dir.mkdir(parents=True, exist_ok=True)
        provenance = _verify_runtime_provenance(exp, _runtime_provenance(settings))
    except Exception:
        conn.close()
        raise
    settings_json = json.dumps(
        {
            "vmec_fidelity": settings.vmec_preset_settings.fidelity,
            "boozer": settings.boozer_preset_settings is not None,
            "qi": settings.qi_settings is not None,
            "turbulence": settings.turbulent_settings is not None,
            "parameters": provenance["settings"],
            "runtime_provenance": provenance,
        },
        separators=(",", ":"),
    )

    scoped_ids: tuple[int, ...] = ()
    if args.candidate_ids:
        scoped_ids = tuple(int(x) for x in args.candidate_ids.split(",") if x.strip())

    processed = 0
    next_reclaim_at = 0.0
    reclaim_interval = max(1.0, min(30.0, args.reclaim_after_sec))
    try:
        while True:
            if args.limit > 0 and processed >= args.limit:
                break
            if args.reclaim_after_sec > 0 and time.monotonic() >= next_reclaim_at:
                _reclaim_stale(
                    conn,
                    experiment_id=int(args.experiment_id),
                    problem=str(args.problem),
                    max_age_sec=args.reclaim_after_sec,
                    eval_dir=eval_dir,
                    candidate_ids=scoped_ids,
                )
                next_reclaim_at = time.monotonic() + reclaim_interval

            with ExitStack() as claim_scope:
                row = _claim_next(
                    conn,
                    claim_scope=claim_scope,
                    experiment_id=int(args.experiment_id),
                    problem=str(args.problem),
                    worker_id=int(args.worker_id),
                    candidate_ids=scoped_ids,
                    preferred_lineage=args.preferred_lineage,
                )
                if row is None:
                    time.sleep(float(args.sleep_sec))
                    continue
                _evaluate_claim(
                    conn,
                    row=row,
                    args=args,
                    allowed_field_periods=allowed_field_periods,
                    qualified_config=experiment_config
                    if qualified_design_inputs
                    else None,
                    settings=settings,
                    eval_dir=eval_dir,
                    provenance=provenance,
                    settings_json=settings_json,
                )
                processed += 1

    finally:
        conn.close()


if __name__ == "__main__":
    main()
