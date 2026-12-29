"""Exercise both sides of the shared SQLite schema with the public WorldModel."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest

from ai_scientist import memory
from ai_scientist.memory import schema
from harness.state_reader import query_frontier


@pytest.mark.parametrize(
    ("problem", "raw", "frontier"),
    [("p1", 2.5, -2.5), ("p2", 4.0, 4.0), ("p3", 0.0, 0.0), ("p1", None, None)],
)
def test_world_model_writes_visible_to_harness_before_reopen(
    tmp_path: Path, problem: str, raw: float | None, frontier: float | None
) -> None:
    db = tmp_path / "world.sqlite"
    payload = {"β": (2, 3.0), "a": {4: "x"}}
    digest = "47544cc8a237bc9f2db9b147a41596618952db937ff3204338ebddc1a296e89c"
    assert memory.hash_payload(payload) == digest
    with memory.WorldModel(db) as world, closing(sqlite3.connect(db)) as conn:
        schema.configure_writable_connection(conn)
        assert conn.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert conn.execute("PRAGMA synchronous").fetchone() == (1,)
        experiment = world.start_experiment({}, "revision")
        candidate, metric = world.log_candidate(
            experiment,
            problem,
            payload,
            7,
            "done:ok",
            {"objective": raw},
            design_hash=digest,
        )
        assert query_frontier(conn, experiment, problem) == frontier
        assert conn.execute(
            "SELECT design_hash, lineage_id, cycle_id, objective FROM candidates c "
            "JOIN metrics m ON c.id=m.candidate_id WHERE c.id=? AND m.id=?",
            (candidate, metric),
        ).fetchone() == (digest, 0, None, raw)

        # An explicit worker value must survive subsequent initialization.
        conn.execute(
            "INSERT INTO metrics(candidate_id, raw_json, feasibility, objective, "
            "is_feasible, objective_value) VALUES (?, '{}', 0, 42, 1, 17)",
            (candidate,),
        )
        conn.commit()
    with memory.WorldModel(path=db) as reopened, closing(sqlite3.connect(db)) as conn:
        assert (
            reopened.recent_stage_candidates(experiment, problem, "done:ok")
            == [({"β": [2, 3.0], "a": {"4": "x"}}, 0.0)] * 2
        )
        assert query_frontier(conn, experiment, problem) == 17.0


def test_simultaneous_startup_preserves_legacy_rows(tmp_path: Path) -> None:
    db = tmp_path / "legacy.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript(
            """
            CREATE TABLE experiments (
                id INTEGER PRIMARY KEY, started_at TEXT, config_json TEXT,
                git_sha TEXT, constellaration_sha TEXT, notes TEXT
            );
            INSERT INTO experiments VALUES (1, 'start', '{}', 'rev', 'solver', NULL);
            CREATE TABLE metrics (
                id INTEGER PRIMARY KEY, candidate_id INTEGER, raw_json TEXT,
                feasibility REAL, objective REAL, hv REAL, is_feasible INTEGER
            );
            CREATE TABLE candidates (
                id INTEGER PRIMARY KEY, experiment_id INTEGER, problem TEXT,
                params_json TEXT, seed INTEGER, status TEXT, design_hash TEXT
            );
            INSERT INTO candidates VALUES (1, 1, 'p1', '{}', 3, 'done:ok', 'saved');
            INSERT INTO metrics VALUES (1, 1, '{}', 0, 1.8, NULL, 1);
            CREATE TABLE harness_cycles (
                id INTEGER PRIMARY KEY, cycle_id INTEGER, experiment_id INTEGER,
                snapshot_hash TEXT, experience_summary TEXT
            );
            INSERT INTO harness_cycles VALUES (1, 1, 1, 'snapshot', 'retained');
            """
        )
    ready = Barrier(4)

    def open_worker() -> None:
        ready.wait(timeout=10)
        memory.init_db(db)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(open_worker) for _ in range(4)]
        for future in futures:
            future.result()

    with closing(sqlite3.connect(db)) as conn:
        assert query_frontier(conn, 1, "p1") == -1.8
        assert conn.execute(
            "SELECT design_hash, lineage_id, cycle_id FROM candidates"
        ).fetchall() == [("saved", 0, None)]
        assert conn.execute(
            "SELECT experience_summary, attribution_completed FROM harness_cycles"
        ).fetchall() == [("retained", 0)]
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_failed_migration_does_not_commit_partial_columns(tmp_path: Path) -> None:
    db = tmp_path / "invalid.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript(
            """
            CREATE TABLE metrics (id INTEGER PRIMARY KEY, candidate_id INTEGER);
            INSERT INTO metrics VALUES (1, 9);
            """
        )
    with pytest.raises(sqlite3.OperationalError, match="no such column: objective"):
        memory.init_db(db)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT * FROM metrics").fetchall() == [(1, 9)]
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall() == [("metrics",)]


def test_busy_migration_reports_lock_and_retries_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "writer.sqlite"
    memory.init_db(db)
    monkeypatch.setattr(schema, "_BUSY_TIMEOUT", 0.0)
    with closing(sqlite3.connect(db)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute(
            "INSERT INTO experiments (started_at, config_json, git_sha, "
            "constellaration_sha) VALUES ('start', '{}', 'rev', 'solver')"
        )
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            memory.init_db(db)
        writer.commit()
        memory.init_db(db)
        assert writer.execute("SELECT git_sha FROM experiments").fetchall() == [
            ("rev",)
        ]
