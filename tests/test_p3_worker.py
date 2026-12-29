from __future__ import annotations

import json
import select
import sqlite3
import subprocess
import sys
import types
from contextlib import ExitStack
from pathlib import Path

import pytest

from ai_scientist.memory import hash_payload
from ai_scientist.memory.schema import init_db
from ai_scientist.p3_enqueue import sanitize_qualified_boundary

from scripts import p3_worker

pytestmark = pytest.mark.usefixtures("worker_runtime")


@pytest.fixture
def claim_scope():
    with ExitStack() as scope:
        yield scope


def _setup_worker_db(tmp_path: Path, *, problem: str = "p3") -> tuple[Path, str]:
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    boundary = {
        "r_cos": [[1.0, 0.0, 0.0]],
        "z_sin": [[0.0, 0.0, 0.0]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
    design_hash = "design_hash_1"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            """
            INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
            VALUES ('2026-01-01T00:00:00+00:00', '{}', 'sha', 'const_sha', NULL)
            """
        )
        conn.execute(
            """
            INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             operator_family, model_route)
            VALUES (1, ?, ?, 123, 'pending', ?, 'seed', 'test')
            """,
            (problem, json.dumps(boundary), design_hash),
        )
        conn.commit()
    finally:
        conn.close()
    provenance = p3_worker._runtime_provenance(p3_worker._evaluation_settings(problem))
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE experiments SET git_sha = ?, constellaration_sha = ?, "
            "config_json = ?",
            (
                provenance["git_sha"] or "unknown",
                provenance["solver_compatibility_key"],
                json.dumps(
                    {
                        "evaluation_provenance": p3_worker._provenance_expectations(
                            provenance
                        )
                    }
                ),
            ),
        )
    return db_path, design_hash


def test_worker_creates_eval_directory_and_writes_eval(
    tmp_path: Path, monkeypatch
) -> None:
    db_path, design_hash = _setup_worker_db(tmp_path)
    run_dir = tmp_path / "run"

    def _fake_eval(
        *, problem: str, boundary: dict, settings: object
    ) -> tuple[dict, p3_worker.EvalSummary]:
        assert problem == "p3"
        assert isinstance(boundary, dict)
        return (
            {"metrics": {"aspect_ratio": 8.0}, "violations": {}, "feasibility": 0.5},
            p3_worker.EvalSummary(
                feasibility=0.5,
                is_feasible=False,
                objective=1.0,
                aspect=8.0,
            ),
        )

    monkeypatch.setattr(p3_worker, "_evaluate_boundary", _fake_eval)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p3_worker.py",
            "--problem",
            "p3",
            "--db",
            str(db_path),
            "--experiment-id",
            "1",
            "--run-dir",
            str(run_dir),
            "--worker-id",
            "1",
            "--limit",
            "1",
        ],
    )
    p3_worker.main()

    eval_paths = list((run_dir / "eval").glob(f"{design_hash}_*.json"))
    assert len(eval_paths) == 1


def test_worker_handles_malformed_meta_as_failed_candidate(
    tmp_path: Path, monkeypatch
) -> None:
    db_path, design_hash = _setup_worker_db(tmp_path)
    run_dir = tmp_path / "run"
    candidates_dir = run_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    (candidates_dir / f"{design_hash}_meta.json").write_text("{invalid_json")

    called = {"evaluate": False}

    def _fake_eval(
        *, problem: str, boundary: dict, settings: object
    ) -> tuple[dict, p3_worker.EvalSummary]:
        called["evaluate"] = True
        raise AssertionError("should not evaluate when meta parsing fails first")

    monkeypatch.setattr(p3_worker, "_evaluate_boundary", _fake_eval)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p3_worker.py",
            "--problem",
            "p3",
            "--db",
            str(db_path),
            "--experiment-id",
            "1",
            "--run-dir",
            str(run_dir),
            "--worker-id",
            "1",
            "--limit",
            "1",
        ],
    )
    p3_worker.main()
    assert called["evaluate"] is False

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT status FROM candidates WHERE design_hash = ?", (design_hash,)
        ).fetchone()
        assert row is not None
        assert str(row["status"]).startswith("failed:")
    finally:
        conn.close()


def test_worker_handles_malformed_params_json_as_failed_candidate(
    tmp_path: Path, monkeypatch
) -> None:
    db_path, design_hash = _setup_worker_db(tmp_path)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "UPDATE candidates SET params_json = ? WHERE design_hash = ?",
            ("{invalid_json", design_hash),
        )
        conn.commit()
    finally:
        conn.close()

    run_dir = tmp_path / "run"
    called = {"evaluate": False}

    def _fake_eval(
        *, problem: str, boundary: dict, settings: object
    ) -> tuple[dict, p3_worker.EvalSummary]:
        called["evaluate"] = True
        raise AssertionError("should not evaluate when params_json parsing fails")

    monkeypatch.setattr(p3_worker, "_evaluate_boundary", _fake_eval)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p3_worker.py",
            "--problem",
            "p3",
            "--db",
            str(db_path),
            "--experiment-id",
            "1",
            "--run-dir",
            str(run_dir),
            "--worker-id",
            "1",
            "--limit",
            "1",
        ],
    )
    p3_worker.main()
    assert called["evaluate"] is False

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT status FROM candidates WHERE design_hash = ?",
            (design_hash,),
        ).fetchone()
        assert row is not None
        assert str(row["status"]).startswith("failed:")
    finally:
        conn.close()


# ---------- Batch 5: scoped worker claims ----------


def _setup_two_candidates(tmp_path: Path) -> tuple[Path, int, int]:
    """Create DB with two pending candidates, return (db_path, id1, id2)."""
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            "INSERT INTO experiments "
            "(started_at, config_json, git_sha, constellaration_sha, notes) "
            "VALUES ('2026-01-01T00:00:00+00:00', '{}', 'sha', 'const_sha', NULL)"
        )
        for i in range(2):
            boundary = {
                "r_cos": [[1.0 + i * 0.1, 0.0, 0.0]],
                "z_sin": [[0.0, 0.0, 0.0]],
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }
            conn.execute(
                "INSERT INTO candidates "
                "(experiment_id, problem, params_json, seed, status, design_hash, "
                "operator_family, model_route) "
                "VALUES (1, 'p3', ?, ?, 'pending', ?, 'seed', 'test')",
                (json.dumps(boundary), i, f"hash_{i}"),
            )
        conn.commit()
        rows = conn.execute("SELECT id FROM candidates ORDER BY id").fetchall()
        id1, id2 = int(rows[0]["id"]), int(rows[1]["id"])
    finally:
        conn.close()
    return db_path, id1, id2


def test_worker_claims_only_scoped_ids(tmp_path: Path, claim_scope) -> None:
    """With --candidate-ids, worker ignores other pending candidates."""
    db_path, id1, id2 = _setup_two_candidates(tmp_path)

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        # Scope to id2 only.
        row = p3_worker._claim_next(
            conn,
            claim_scope=claim_scope,
            experiment_id=1,
            problem="p3",
            worker_id=1,
            candidate_ids=(id2,),
        )
        assert row is not None
        assert int(row["id"]) == id2

        # id1 should still be pending.
        r1 = conn.execute(
            "SELECT status FROM candidates WHERE id = ?", (id1,)
        ).fetchone()
        assert r1["status"] == "pending"
    finally:
        conn.close()


def test_worker_no_ids_claims_any(tmp_path: Path, claim_scope) -> None:
    """Without --candidate-ids, worker claims the first pending candidate."""
    db_path, id1, id2 = _setup_two_candidates(tmp_path)

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = p3_worker._claim_next(
            conn,
            claim_scope=claim_scope,
            experiment_id=1,
            problem="p3",
            worker_id=1,
        )
        assert row is not None
        assert int(row["id"]) == id1  # first by id
    finally:
        conn.close()


def _setup_lineage_candidates(tmp_path: Path) -> tuple[Path, int, int, int]:
    db_path = tmp_path / "wm_lineage.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            "INSERT INTO experiments "
            "(started_at, config_json, git_sha, constellaration_sha, notes) "
            "VALUES ('2026-01-01T00:00:00+00:00', '{}', 'sha', 'const_sha', NULL)"
        )
        for i, lineage_id in enumerate((0, 1, 1)):
            boundary = {
                "r_cos": [[1.0 + i * 0.1, 0.0, 0.0]],
                "z_sin": [[0.0, 0.0, 0.0]],
                "n_field_periods": 3 + lineage_id,
                "is_stellarator_symmetric": True,
            }
            conn.execute(
                "INSERT INTO candidates "
                "(experiment_id, problem, params_json, seed, status, design_hash, "
                "operator_family, model_route, lineage_id) "
                "VALUES (1, 'p3', ?, ?, 'pending', ?, 'seed', 'test', ?)",
                (json.dumps(boundary), i, f"lineage_hash_{i}", lineage_id),
            )
        conn.commit()
        ids = [
            int(row["id"])
            for row in conn.execute("SELECT id FROM candidates ORDER BY id")
        ]
    finally:
        conn.close()
    return db_path, ids[0], ids[1], ids[2]


def test_worker_prefers_scoped_lineage_before_fifo(tmp_path: Path, claim_scope) -> None:
    db_path, id0, id1, id2 = _setup_lineage_candidates(tmp_path)

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = p3_worker._claim_next(
            conn,
            claim_scope=claim_scope,
            experiment_id=1,
            problem="p3",
            worker_id=1,
            candidate_ids=(id0, id1, id2),
            preferred_lineage=1,
        )
        assert row is not None
        assert int(row["id"]) == id1
    finally:
        conn.close()


def test_worker_fallback_stays_inside_scoped_ids(tmp_path: Path, claim_scope) -> None:
    db_path, id0, id1, _id2 = _setup_lineage_candidates(tmp_path)

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = p3_worker._claim_next(
            conn,
            claim_scope=claim_scope,
            experiment_id=1,
            problem="p3",
            worker_id=1,
            candidate_ids=(id0,),
            preferred_lineage=1,
        )
        assert row is not None
        assert int(row["id"]) == id0

        outside = conn.execute(
            "SELECT status FROM candidates WHERE id = ?", (id1,)
        ).fetchone()
        assert outside["status"] == "pending"
    finally:
        conn.close()


def test_worker_claim_is_not_double_claimed(tmp_path: Path, claim_scope) -> None:
    db_path, _id0, id1, _id2 = _setup_lineage_candidates(tmp_path)

    first_conn = sqlite3.connect(str(db_path))
    first_conn.row_factory = sqlite3.Row
    second_conn = sqlite3.connect(str(db_path))
    second_conn.row_factory = sqlite3.Row
    try:
        first = p3_worker._claim_next(
            first_conn,
            claim_scope=claim_scope,
            experiment_id=1,
            problem="p3",
            worker_id=1,
            candidate_ids=(id1,),
            preferred_lineage=1,
        )
        second = p3_worker._claim_next(
            second_conn,
            claim_scope=claim_scope,
            experiment_id=1,
            problem="p3",
            worker_id=2,
            candidate_ids=(id1,),
            preferred_lineage=1,
        )
        assert first is not None
        assert int(first["id"]) == id1
        assert second is None
    finally:
        first_conn.close()
        second_conn.close()


# ---------- Batch 7: stale-running recovery (CLI integration) ----------


def test_reclaim_via_cli_flag(tmp_path: Path, monkeypatch) -> None:
    """--reclaim-after-sec triggers _reclaim_stale before the main loop."""
    db_path, design_hash = _setup_worker_db(tmp_path)
    run_dir = tmp_path / "run"

    # Mark the candidate as stale-running.
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "UPDATE candidates SET status = 'running:0:20250101T000000' "
            "WHERE design_hash = ?",
            (design_hash,),
        )
        conn.commit()
    finally:
        conn.close()

    def _fake_eval(
        *, problem: str, boundary: dict, settings: object
    ) -> tuple[dict, p3_worker.EvalSummary]:
        return (
            {"metrics": {"aspect_ratio": 8.0}, "violations": {}, "feasibility": 0.5},
            p3_worker.EvalSummary(
                feasibility=0.5,
                is_feasible=False,
                objective=1.0,
                aspect=8.0,
            ),
        )

    monkeypatch.setattr(p3_worker, "_evaluate_boundary", _fake_eval)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p3_worker.py",
            "--problem",
            "p3",
            "--db",
            str(db_path),
            "--experiment-id",
            "1",
            "--run-dir",
            str(run_dir),
            "--worker-id",
            "1",
            "--limit",
            "1",
            "--reclaim-after-sec",
            "60",
        ],
    )
    p3_worker.main()

    # The reclaimed candidate should then be claimed and evaluated.
    eval_paths = list((run_dir / "eval").glob(f"{design_hash}_*.json"))
    assert len(eval_paths) == 1


# ---------- Batch 7: stale-running recovery (unit) ----------


def test_reclaim_stale_running(tmp_path: Path) -> None:
    """Stale running candidate is reclaimed back to pending."""
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            "INSERT INTO experiments "
            "(started_at, config_json, git_sha, constellaration_sha, notes) "
            "VALUES ('2026-01-01T00:00:00+00:00', '{}', 'sha', 'const_sha', NULL)"
        )
        # Stale: running since 2025-01-01 (old).
        conn.execute(
            "INSERT INTO candidates "
            "(experiment_id, problem, params_json, seed, status, design_hash, "
            "operator_family, model_route) "
            "VALUES (1, 'p3', '{}', 1, 'running:0:20250101T000000', "
            "'stale', 'test', 'test')"
        )
        conn.commit()

        reclaimed = p3_worker._reclaim_stale(
            conn, experiment_id=1, problem="p3", max_age_sec=60
        )
        assert reclaimed == 1

        row = conn.execute(
            "SELECT status FROM candidates WHERE design_hash = 'stale'"
        ).fetchone()
        assert row["status"] == "pending"
    finally:
        conn.close()


def test_reclaim_ignores_recent(tmp_path: Path) -> None:
    """Fresh running candidate is not reclaimed."""
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            "INSERT INTO experiments "
            "(started_at, config_json, git_sha, constellaration_sha, notes) "
            "VALUES ('2026-01-01T00:00:00+00:00', '{}', 'sha', 'const_sha', NULL)"
        )
        # Fresh: running since 2099-12-31 (future).
        conn.execute(
            "INSERT INTO candidates "
            "(experiment_id, problem, params_json, seed, status, design_hash, "
            "operator_family, model_route) "
            "VALUES (1, 'p3', '{}', 1, 'running:0:20991231T235959', "
            "'fresh', 'test', 'test')"
        )
        conn.commit()

        reclaimed = p3_worker._reclaim_stale(
            conn, experiment_id=1, problem="p3", max_age_sec=600
        )
        assert reclaimed == 0

        row = conn.execute(
            "SELECT status FROM candidates WHERE design_hash = 'fresh'"
        ).fetchone()
        assert str(row["status"]).startswith("running:")
    finally:
        conn.close()


def test_reclaim_works_across_connections(tmp_path: Path) -> None:
    """Reclaim succeeds when using a fresh connection (not the inserter)."""
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            "INSERT INTO experiments "
            "(started_at, config_json, git_sha, constellaration_sha, notes) "
            "VALUES ('2026-01-01T00:00:00+00:00', '{}', 'sha', 'const_sha', NULL)"
        )
        conn.execute(
            "INSERT INTO candidates "
            "(experiment_id, problem, params_json, seed, status, design_hash, "
            "operator_family, model_route) "
            "VALUES (1, 'p3', '{}', 1, 'running:0:20250101T000000', "
            "'rollback', 'test', 'test')"
        )
        conn.commit()
    finally:
        conn.close()

    # Use a separate connection to verify reclaim works across connections.
    conn2 = sqlite3.connect(str(db_path))
    conn2.row_factory = sqlite3.Row
    try:
        reclaimed = p3_worker._reclaim_stale(
            conn2, experiment_id=1, problem="p3", max_age_sec=60
        )
        assert reclaimed == 1
    finally:
        conn2.close()


def _run_fake_worker(
    monkeypatch,
    *,
    db_path: Path,
    run_dir: Path,
    evaluate,
    worker_id: int = 1,
    problem: str = "p3",
    extra_args: tuple[str, ...] = (),
) -> None:
    with monkeypatch.context() as worker_patch:
        worker_patch.setattr(p3_worker, "_evaluate_boundary", evaluate)
        worker_patch.setattr(
            sys,
            "argv",
            [
                "p3_worker.py",
                "--problem",
                problem,
                "--db",
                str(db_path),
                "--experiment-id",
                "1",
                "--run-dir",
                str(run_dir),
                "--worker-id",
                str(worker_id),
                "--limit",
                "1",
                *extra_args,
            ],
        )
        p3_worker.main()


def _register_synthetic_root(conn: sqlite3.Connection) -> tuple[dict, str]:
    config = json.loads(
        conn.execute("SELECT config_json FROM experiments").fetchone()[0]
    )
    boundary = sanitize_qualified_boundary(
        json.loads(conn.execute("SELECT params_json FROM candidates").fetchone()[0])
    )
    design_hash = hash_payload(boundary)
    config["design_input_policy"] = {
        "allowed_field_periods": [3],
        "qualified_design_inputs": True,
    }
    config["parent_trial"] = {
        "seed_provenance": {
            "source": "synthetic test fixture",
            "seeds": [{"design_hash": design_hash}],
        }
    }
    conn.execute("UPDATE experiments SET config_json = ?", (json.dumps(config),))
    conn.execute(
        "UPDATE candidates SET params_json = ?, design_hash = ?",
        (json.dumps(boundary), design_hash),
    )
    return boundary, design_hash


def test_qualified_worker_rejects_wrong_run_dir_before_creating_it(
    tmp_path, monkeypatch
):
    db_path, _ = _setup_worker_db(tmp_path, problem="p1")
    with sqlite3.connect(db_path) as conn:
        _register_synthetic_root(conn)
        config = json.loads(
            conn.execute("SELECT config_json FROM experiments").fetchone()[0]
        )
        config["run_dir"] = str(tmp_path / "registered")
        conn.execute("UPDATE experiments SET config_json = ?", (json.dumps(config),))
    other = tmp_path / "other"
    with pytest.raises(ValueError, match="run directory differs"):
        _run_fake_worker(
            monkeypatch,
            db_path=db_path,
            run_dir=other,
            evaluate=lambda **_: None,
            problem="p1",
        )
    assert not other.exists()
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT status FROM candidates").fetchone()[0] == "pending"


@pytest.mark.parametrize("field", ["seed", "batch_id"])
def test_qualified_worker_rejects_conflicting_metadata(tmp_path, monkeypatch, field):
    db_path, _ = _setup_worker_db(tmp_path, problem="p1")
    run_dir = tmp_path / "run"
    with sqlite3.connect(db_path) as conn:
        _, design_hash = _register_synthetic_root(conn)
        conn.execute("UPDATE candidates SET cycle_id = 4")
    (run_dir / "candidates").mkdir(parents=True)
    meta = {"seed": 123, "batch_id": 4}
    meta[field] = 999
    (run_dir / "candidates" / f"{design_hash}_meta.json").write_text(json.dumps(meta))
    calls = []
    _run_fake_worker(
        monkeypatch,
        db_path=db_path,
        run_dir=run_dir,
        evaluate=lambda **kwargs: calls.append(kwargs),
        problem="p1",
    )
    with sqlite3.connect(db_path) as conn:
        assert (
            conn.execute("SELECT status FROM candidates")
            .fetchone()[0]
            .startswith("failed:pre_evaluation_input:")
        )
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 0
    assert calls == []


@pytest.mark.parametrize(
    "boundary_patch", [{}, {"n_field_periods": 5}, {"n_field_periods": True}, None]
)
def test_registered_field_period_policy_applies_to_existing_db_row(
    tmp_path: Path, monkeypatch, capsys, boundary_patch: dict | None
) -> None:
    db_path, _ = _setup_worker_db(tmp_path, problem="p1")
    run_dir = tmp_path / "run"
    with sqlite3.connect(db_path) as conn:
        boundary, _ = _register_synthetic_root(conn)
        if boundary_patch is None:
            boundary = None
        else:
            boundary.update(boundary_patch)
        conn.execute("UPDATE candidates SET params_json = ?", (json.dumps(boundary),))

    solver_calls = []

    def evaluation(*, problem, boundary, settings):
        solver_calls.append((problem, boundary["n_field_periods"]))
        return {}, p3_worker.EvalSummary(0.0, True, 7.0, 8.0)

    _run_fake_worker(
        monkeypatch, db_path=db_path, run_dir=run_dir, evaluate=evaluation, problem="p1"
    )
    with sqlite3.connect(db_path) as conn:
        status = conn.execute("SELECT status FROM candidates").fetchone()[0]
        metric_count = conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
        artifact_count = conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0]
    eval_files = list((run_dir / "eval").iterdir())
    if boundary_patch != {}:
        assert status.startswith("failed:field_period_policy:")
        assert "Candidate 1 rejected by field-period policy" in capsys.readouterr().err
        assert solver_calls == []
        assert metric_count == artifact_count == len(eval_files) == 0
    else:
        assert status.startswith("done:")
        assert solver_calls == [("p1", 3)]
        assert metric_count == artifact_count == len(eval_files) == 1


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("checked_parent", None),
        ("unregistered_root", "Unregistered parentless design"),
        ("wrong_hash", "does not match its canonical design hash"),
        ("noncanonical", "does not match its canonical design hash"),
        ("orphan_parent", "Unregistered parentless design"),
        ("corrupt_parent", "does not match its canonical design hash"),
        ("self_parent", "must precede its child"),
        ("forward_parent", "must precede its child"),
        (
            "foreign_problem_parent",
            "missing or ambiguous in this experiment and problem",
        ),
    ],
)
def test_worker_verifies_qualified_rows_added_directly_to_queue(
    tmp_path: Path, monkeypatch, capsys, case: str, reason: str | None
) -> None:
    db_path, _ = _setup_worker_db(tmp_path, problem="p1")
    run_dir = tmp_path / "run"
    with sqlite3.connect(db_path) as conn:
        seed, seed_hash = _register_synthetic_root(conn)
        parent = {**seed, "r_cos": [[0.0, 1.25, 0.0]]}
        child = {**seed, "r_cos": [[0.0, 1.5, 0.0]]}
        parent_hash, child_hash = hash_payload(parent), hash_payload(child)
        parent_id, child_id = (3, 2) if case == "forward_parent" else (2, 3)
        conn.execute(
            "INSERT INTO candidates (id, experiment_id, problem, params_json, seed, "
            "status, design_hash, lineage_parent_hashes_json) "
            "VALUES (?, 1, ?, ?, 0, 'pending', ?, ?)",
            (
                parent_id,
                "p3" if case == "foreign_problem_parent" else "p1",
                json.dumps(seed if case == "corrupt_parent" else parent),
                parent_hash,
                json.dumps([] if case == "orphan_parent" else [seed_hash]),
            ),
        )
        parents = [parent_hash]
        if case == "checked_parent":
            parents.append(seed_hash)
        elif case == "unregistered_root":
            parents = []
        elif case == "self_parent":
            parents = [child_hash]
        if case == "wrong_hash":
            child_hash = "f" * 64
        elif case == "noncanonical":
            del child["n_periodicity"]
        conn.execute(
            "INSERT INTO candidates (id, experiment_id, problem, params_json, seed, "
            "status, design_hash, lineage_parent_hashes_json) "
            "VALUES (?, 1, 'p1', ?, 1, 'pending', ?, ?)",
            (child_id, json.dumps(child), child_hash, json.dumps(parents)),
        )

    solver_calls = []

    def evaluation(*, problem, boundary, settings):
        solver_calls.append(hash_payload(boundary))
        return {}, p3_worker.EvalSummary(0.0, True, 7.0, 8.0)

    _run_fake_worker(
        monkeypatch,
        db_path=db_path,
        run_dir=run_dir,
        evaluate=evaluation,
        problem="p1",
        extra_args=("--candidate-ids", str(child_id)),
    )
    with sqlite3.connect(db_path) as conn:
        status = conn.execute(
            "SELECT status FROM candidates WHERE id = ?", (child_id,)
        ).fetchone()[0]
        metric_count = conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
        artifact_count = conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0]
    eval_files = list((run_dir / "eval").iterdir())
    if reason is None:
        assert status.startswith("done:")
        assert solver_calls == [child_hash]
        assert metric_count == artifact_count == len(eval_files) == 1
    else:
        assert status.startswith("failed:design_input_policy:")
        assert reason in capsys.readouterr().err
        assert solver_calls == []
        assert metric_count == artifact_count == len(eval_files) == 0


@pytest.mark.parametrize(
    ("metadata", "queue_seed", "invalid_surface", "expected_error"),
    [
        ("{truncated", 123, False, "invalid candidate metadata"),
        ("[]", 123, False, "metadata must be a JSON object"),
        ('{"batch_id": "invalid"}', 123, False, "batch_id must be a SQLite integer"),
        ('{"seed": 9223372036854775808}', 123, False, "seed must be a SQLite integer"),
        (None, "invalid", False, "candidate queue seed must be an integer"),
        (None, 123, True, "The number of toroidal modes should be odd"),
        (None, 123, False, None),
    ],
)
@pytest.mark.usefixtures("real_constellaration")
def test_qualified_worker_records_attempt_only_after_entering_forward_model(
    tmp_path: Path,
    monkeypatch,
    capsys,
    metadata: str | None,
    queue_seed: int | str,
    invalid_surface: bool,
    expected_error: str | None,
) -> None:
    db_path, _ = _setup_worker_db(tmp_path, problem="p1")
    run_dir = tmp_path / "run"
    with sqlite3.connect(db_path) as conn:
        _, design_hash = _register_synthetic_root(conn)
        conn.execute("UPDATE candidates SET seed = ?", (queue_seed,))
    if metadata is not None:
        metadata_dir = run_dir / "candidates"
        metadata_dir.mkdir(parents=True)
        (metadata_dir / f"{design_hash}_meta.json").write_text(metadata)
    if invalid_surface:
        surface_model = p3_worker.surface_rz_fourier.SurfaceRZFourier
        validate = surface_model.model_validate

        def reject_invalid_toroidal_mode_count(boundary):
            # Use the real model validator to simulate a geometry rejected
            # at this layer after the queue's format and provenance checks.
            return validate({**boundary, "r_cos": [[1.0, 0.0]]})

        monkeypatch.setattr(
            surface_model, "model_validate", reject_invalid_toroidal_mode_count
        )

    solver_entries = []

    def fail_after_entry(surface, *, settings):
        solver_entries.append(surface.n_field_periods)
        raise ValueError("fixture solver failure after entry")

    monkeypatch.setattr(p3_worker.forward_model, "forward_model", fail_after_entry)
    _run_fake_worker(
        monkeypatch,
        db_path=db_path,
        run_dir=run_dir,
        evaluate=p3_worker._evaluate_boundary,
        problem="p1",
    )

    with sqlite3.connect(db_path) as conn:
        status = conn.execute("SELECT status FROM candidates").fetchone()[0]
        metric_rows = conn.execute("SELECT raw_json FROM metrics").fetchall()
        artifact_rows = conn.execute("SELECT path FROM artifacts").fetchall()
    eval_paths = list((run_dir / "eval").iterdir())
    if expected_error is not None:
        assert status.startswith("failed:pre_evaluation_input:")
        assert expected_error in capsys.readouterr().err
        assert solver_entries == metric_rows == artifact_rows == eval_paths == []
    else:
        assert status.startswith("failed:") and status.count(":") == 1
        assert solver_entries == [3]
        assert len(metric_rows) == len(artifact_rows) == len(eval_paths) == 1
        assert artifact_rows[0][0] == str(eval_paths[0])
        record = json.loads(metric_rows[0][0])
        assert record == json.loads(eval_paths[0].read_text())
        assert record["error"] == "fixture solver failure after entry"


@pytest.mark.usefixtures("real_constellaration")
def test_p1_worker_charges_nonfinite_objective_without_archiving_shape(
    tmp_path, monkeypatch
):
    db_path, _ = _setup_worker_db(tmp_path, problem="p1")
    run_dir = tmp_path / "run"
    with sqlite3.connect(db_path) as conn:
        _register_synthetic_root(conn)
    metrics = p3_worker.forward_model.ConstellarationMetrics(
        aspect_ratio=3.5,
        aspect_ratio_over_edge_rotational_transform=10.0,
        max_elongation=float("inf"),
        axis_rotational_transform_over_n_field_periods=0.4,
        edge_rotational_transform_over_n_field_periods=0.4,
        axis_magnetic_mirror_ratio=0.1,
        edge_magnetic_mirror_ratio=0.1,
        average_triangularity=-0.6,
        vacuum_well=0.1,
        minimum_normalized_magnetic_gradient_scale_length=1.0,
    )
    monkeypatch.setattr(
        p3_worker.forward_model,
        "forward_model",
        lambda surface, settings: (metrics, None),
    )
    _run_fake_worker(
        monkeypatch,
        db_path=db_path,
        run_dir=run_dir,
        evaluate=p3_worker._evaluate_boundary,
        problem="p1",
    )
    with sqlite3.connect(db_path) as conn:
        (record,) = conn.execute(
            "SELECT objective, is_feasible, raw_json FROM metrics"
        ).fetchall()
        assert record[:2] == (None, 0)
        assert json.loads(record[2])["invalid_numeric_fields"] == ["objective"]
        assert conn.execute("SELECT COUNT(*) FROM pareto_archive").fetchone()[0] == 0
        assert (
            conn.execute("SELECT status FROM candidates")
            .fetchone()[0]
            .startswith("failed:")
        )


@pytest.mark.usefixtures("real_constellaration")
def test_reclaim_preserves_live_worker_even_after_its_claim_is_stale(
    tmp_path: Path,
) -> None:
    db_path, _ = _setup_worker_db(tmp_path)
    run_dir = tmp_path / "run"
    child_code = """
import sys
from scripts import p3_worker

def evaluation(**kwargs):
    print("evaluating", flush=True)
    sys.stdin.readline()
    return {"metrics": {"origin": "live-worker"}}, p3_worker.EvalSummary(0.0, True, 7.0, 8.0)

p3_worker._evaluate_boundary = evaluation
sys.argv = [
    "p3_worker.py", "--db", sys.argv[1], "--run-dir", sys.argv[2],
    "--experiment-id", "1", "--worker-id", "1", "--limit", "1",
]
p3_worker.main()
"""
    with subprocess.Popen(
        [sys.executable, "-c", child_code, str(db_path), str(run_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            assert child.stdout is not None
            assert select.select([child.stdout], [], [], 30)[0], "worker did not start"
            assert child.stdout.readline().strip() == "evaluating"
            with sqlite3.connect(db_path) as conn, ExitStack() as claim_scope:
                conn.row_factory = sqlite3.Row
                live_status = conn.execute("SELECT status FROM candidates").fetchone()[
                    0
                ]
                # Advance the cutoff without making the solver sleep for the stale age.
                assert (
                    p3_worker._reclaim_stale(
                        conn, experiment_id=1, problem="p3", max_age_sec=-60
                    )
                    == 0
                )
                assert (
                    conn.execute("SELECT status FROM candidates").fetchone()[0]
                    == live_status
                )
                assert (
                    p3_worker._claim_next(
                        conn,
                        claim_scope=claim_scope,
                        experiment_id=1,
                        problem="p3",
                        worker_id=1,
                    )
                    is None
                )
            _, stderr = child.communicate(input="finish\n", timeout=30)
            assert child.returncode == 0, stderr
        finally:
            if child.poll() is None:
                child.kill()
    with sqlite3.connect(db_path) as conn:
        status = conn.execute("SELECT status FROM candidates").fetchone()[0]
        results = conn.execute("SELECT raw_json FROM metrics").fetchall()
    assert status.startswith("done:")
    assert [json.loads(row[0])["metrics"]["origin"] for row in results] == [
        "live-worker"
    ]


def test_idle_worker_rechecks_after_its_startup_sweep(
    tmp_path: Path, monkeypatch
) -> None:
    db_path, _ = _setup_worker_db(tmp_path)
    run_dir = tmp_path / "run"
    with sqlite3.connect(db_path) as conn, ExitStack() as owner_scope:
        conn.row_factory = sqlite3.Row
        first = p3_worker._claim_next(
            conn, claim_scope=owner_scope, experiment_id=1, problem="p3", worker_id=1
        )
        assert first is not None
        parts = str(first["status"]).split(":")
        parts[3] = "20250101T000000"
        stale_status = ":".join(parts)
        conn.execute("UPDATE candidates SET status = ?", (stale_status,))
        conn.commit()
        now = 0.0

        def wait_for_work(seconds):
            nonlocal now
            assert now == 0.0, "replacement did not pick up the abandoned claim"
            assert (
                conn.execute("SELECT status FROM candidates").fetchone()[0]
                == stale_status
            )
            owner_scope.close()
            now += seconds

        monkeypatch.setattr(
            p3_worker,
            "time",
            types.SimpleNamespace(monotonic=lambda: now, sleep=wait_for_work),
        )
        _run_fake_worker(
            monkeypatch,
            db_path=db_path,
            run_dir=run_dir,
            evaluate=lambda **_: ({}, p3_worker.EvalSummary(0.0, True, 7.0, 8.0)),
            worker_id=2,
            extra_args=(
                "--reclaim-after-sec",
                "1",
                "--sleep-sec",
                "1",
                "--candidate-ids",
                "1",
            ),
        )
        assert (
            conn.execute("SELECT status FROM candidates")
            .fetchone()[0]
            .startswith("done:")
        )
        raw = conn.execute("SELECT raw_json FROM metrics").fetchone()[0]
        assert json.loads(raw)["worker_id"] == 2


@pytest.mark.parametrize("stale_succeeds", [True, False])
@pytest.mark.parametrize("replacement_succeeds", [True, False])
def test_reassigned_claim_discards_late_result_and_preserves_replacement(
    tmp_path: Path, monkeypatch, stale_succeeds: bool, replacement_succeeds: bool
) -> None:
    """Exercise both actual entry points and inspect committed rows and files."""
    db_path, _design_hash = _setup_worker_db(tmp_path)
    run_dir = tmp_path / "run"
    summary = p3_worker.EvalSummary(0.0, True, 7.0, 8.0)

    def replacement_evaluation(**kwargs):
        if not replacement_succeeds:
            raise RuntimeError("replacement failure")
        return {"metrics": {"origin": "replacement"}}, summary

    def stale_evaluation(**kwargs):
        with sqlite3.connect(db_path) as reclaim_conn:
            # Explicit operator reassignment still revokes publication authority.
            assert (
                reclaim_conn.execute(
                    "UPDATE candidates SET status = 'pending' WHERE status LIKE 'running:%'"
                ).rowcount
                == 1
            )
        _run_fake_worker(
            monkeypatch,
            db_path=db_path,
            run_dir=run_dir,
            evaluate=replacement_evaluation,
            worker_id=2,
        )
        if not stale_succeeds:
            raise RuntimeError("stale failure")
        return {"metrics": {"origin": "stale"}}, summary

    _run_fake_worker(
        monkeypatch, db_path=db_path, run_dir=run_dir, evaluate=stale_evaluation
    )
    with sqlite3.connect(db_path) as conn:
        metrics = conn.execute("SELECT raw_json, is_feasible FROM metrics").fetchall()
        artifacts = conn.execute("SELECT path FROM artifacts").fetchall()
        archive_size = conn.execute("SELECT COUNT(*) FROM pareto_archive").fetchone()[0]
        status = conn.execute("SELECT status FROM candidates").fetchone()[0]
    assert len(metrics) == 1, "a revoked claim must never add a second metric row"
    assert metrics[0][1] == int(replacement_succeeds)
    assert json.loads(metrics[0][0])["worker_id"] == 2
    assert len(artifacts) == 1
    assert archive_size == int(replacement_succeeds)
    assert status.startswith("done:" if replacement_succeeds else "failed:")
    eval_paths = list((run_dir / "eval").glob("*.json"))
    assert eval_paths == [Path(artifacts[0][0])]
    artifact = json.loads(eval_paths[0].read_text())
    assert artifact["worker_id"] == 2, "late worker must not replace the winner's file"
    assert artifact["error"] == (
        None if replacement_succeeds else "replacement failure"
    )


@pytest.mark.parametrize("succeeds", [True, False])
@pytest.mark.parametrize(
    "terminal_status", ["aborted_by_stop:now", "failed:eval_timed_out:now"]
)
def test_cancelled_claim_cannot_publish_success_or_failure(
    tmp_path: Path, monkeypatch, terminal_status: str, succeeds: bool
) -> None:
    db_path, _design_hash = _setup_worker_db(tmp_path)
    run_dir = tmp_path / "run"

    def cancelled_evaluation(**kwargs):
        with sqlite3.connect(db_path) as conn:
            conn.execute("UPDATE candidates SET status = ?", (terminal_status,))
        if not succeeds:
            raise RuntimeError("cancelled evaluator failed")
        return {}, p3_worker.EvalSummary(0.0, True, 7.0, 8.0)

    _run_fake_worker(
        monkeypatch, db_path=db_path, run_dir=run_dir, evaluate=cancelled_evaluation
    )
    with sqlite3.connect(db_path) as conn:
        assert (
            conn.execute("SELECT status FROM candidates").fetchone()[0]
            == terminal_status
        )
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 0
    assert list((run_dir / "eval").iterdir()) == []


def test_same_worker_reclaim_gets_a_distinct_durable_claim(
    tmp_path: Path, claim_scope
) -> None:
    db_path, _design_hash = _setup_worker_db(tmp_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        first = p3_worker._claim_next(
            conn, claim_scope=claim_scope, experiment_id=1, problem="p3", worker_id=1
        )
        conn.execute("UPDATE candidates SET status = 'pending'")
        conn.commit()
        second = p3_worker._claim_next(
            conn, claim_scope=claim_scope, experiment_id=1, problem="p3", worker_id=1
        )
    assert first is not None and second is not None
    assert first["status"] != second["status"], (
        "worker reuse must not revive an old lease"
    )


def test_restart_does_not_claim_completed_candidate_even_if_status_was_reset(
    tmp_path: Path, monkeypatch, claim_scope
) -> None:
    db_path, _design_hash = _setup_worker_db(tmp_path)
    run_dir = tmp_path / "run"

    def evaluation(**kwargs):
        return {}, p3_worker.EvalSummary(0.0, True, 7.0, 8.0)

    _run_fake_worker(monkeypatch, db_path=db_path, run_dir=run_dir, evaluate=evaluation)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("UPDATE candidates SET status = 'pending'")
        conn.commit()
    with sqlite3.connect(db_path) as restarted_conn:
        restarted_conn.row_factory = sqlite3.Row
        assert (
            p3_worker._claim_next(
                restarted_conn,
                claim_scope=claim_scope,
                experiment_id=1,
                problem="p3",
                worker_id=1,
            )
            is None
        )
        assert restarted_conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 1


def test_interrupted_publication_rolls_back_rows_and_own_artifact_then_restarts(
    tmp_path: Path, monkeypatch
) -> None:
    db_path, _design_hash = _setup_worker_db(tmp_path)
    run_dir = tmp_path / "run"

    def evaluation(**kwargs):
        return {}, p3_worker.EvalSummary(0.0, True, 7.0, 8.0)

    original_insert = p3_worker._insert_metrics

    def interrupted_insert(*args, **kwargs):
        original_insert(*args, **kwargs)
        raise KeyboardInterrupt("interrupt before commit")

    with monkeypatch.context() as interrupt_patch:
        interrupt_patch.setattr(p3_worker, "_insert_metrics", interrupted_insert)
        with pytest.raises(KeyboardInterrupt, match="interrupt before commit"):
            _run_fake_worker(
                monkeypatch, db_path=db_path, run_dir=run_dir, evaluate=evaluation
            )
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 0
        assert (
            p3_worker._reclaim_stale(
                conn, experiment_id=1, problem="p3", max_age_sec=-60
            )
            == 1
        )
    assert list((run_dir / "eval").iterdir()) == []
    _run_fake_worker(monkeypatch, db_path=db_path, run_dir=run_dir, evaluate=evaluation)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 1
    assert len(list((run_dir / "eval").iterdir())) == 1


@pytest.mark.usefixtures("real_constellaration")
def test_process_exit_before_commit_reclaims_only_unpublished_artifact(
    tmp_path: Path, monkeypatch
) -> None:
    db_path, _design_hash = _setup_worker_db(tmp_path)
    run_dir = tmp_path / "run"
    child_code = """
import os
import sys
from scripts import p3_worker

p3_worker._evaluate_boundary = lambda **kwargs: (
    {"metrics": {"origin": "interrupted"}},
    p3_worker.EvalSummary(0.0, True, 7.0, 8.0),
)
original_insert = p3_worker._insert_metrics

def interrupted_insert(*args, **kwargs):
    original_insert(*args, **kwargs)
    os._exit(17)

p3_worker._insert_metrics = interrupted_insert
sys.argv = [
    "p3_worker.py", "--db", sys.argv[1], "--run-dir", sys.argv[2],
    "--experiment-id", "1", "--worker-id", "1", "--limit", "1",
]
p3_worker.main()
"""
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            child_code,
            str(db_path),
            str(run_dir),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert child.returncode == 17, child.stderr
    orphan_paths = list((run_dir / "eval").iterdir())
    assert len(orphan_paths) == 1
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 0
        assert (
            p3_worker._reclaim_stale(
                conn,
                experiment_id=1,
                problem="p3",
                max_age_sec=-60,
                eval_dir=run_dir / "eval",
            )
            == 1
        )
    assert list((run_dir / "eval").iterdir()) == []

    def replacement(**kwargs):
        return {"metrics": {"origin": "replacement"}}, p3_worker.EvalSummary(
            0.0, True, 7.0, 8.0
        )

    _run_fake_worker(
        monkeypatch, db_path=db_path, run_dir=run_dir, evaluate=replacement
    )
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 1
        artifact_path = Path(conn.execute("SELECT path FROM artifacts").fetchone()[0])
    assert artifact_path not in orphan_paths
    assert json.loads(artifact_path.read_text())["metrics"]["origin"] == "replacement"
    assert list((run_dir / "eval").iterdir()) == [artifact_path]
