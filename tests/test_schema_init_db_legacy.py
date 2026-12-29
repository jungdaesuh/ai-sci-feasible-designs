"""Regression tests for legacy schema migration in init_db()."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ai_scientist.memory.schema import init_db


def _create_legacy_db(path: Path) -> None:
    con = sqlite3.connect(path)
    try:
        con.executescript(
            """
            CREATE TABLE experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT NOT NULL,
                config_json TEXT NOT NULL,
                git_sha TEXT NOT NULL,
                notes TEXT
            );

            CREATE TABLE candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                problem TEXT NOT NULL,
                params_json TEXT NOT NULL,
                seed INTEGER NOT NULL,
                status TEXT NOT NULL,
                FOREIGN KEY(experiment_id) REFERENCES experiments(id)
            );

            CREATE TABLE metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_id INTEGER NOT NULL,
                raw_json TEXT NOT NULL,
                feasibility REAL NOT NULL,
                objective REAL,
                hv REAL,
                is_feasible INTEGER NOT NULL,
                FOREIGN KEY(candidate_id) REFERENCES candidates(id)
            );
            """
        )
        con.execute(
            """
            INSERT INTO experiments (started_at, config_json, git_sha, notes)
            VALUES (?, ?, ?, ?)
            """,
            ("2026-03-05T00:00:00Z", "{}", "testsha", "legacy"),
        )
        con.execute(
            """
            INSERT INTO candidates (
                experiment_id, problem, params_json, seed, status
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (1, "p1", "{}", 0, "done:ok"),
        )
        con.execute(
            """
            INSERT INTO candidates (
                experiment_id, problem, params_json, seed, status
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (1, "p3", "{}", 1, "done:ok"),
        )
        con.execute(
            """
            INSERT INTO metrics (
                candidate_id, raw_json, feasibility, objective, hv, is_feasible
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (1, "{}", 0.0, 2.0, None, 1),
        )
        con.execute(
            """
            INSERT INTO metrics (
                candidate_id, raw_json, feasibility, objective, hv, is_feasible
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (2, "{}", 0.0, 3.0, None, 1),
        )
        con.commit()
    finally:
        con.close()


def test_init_db_migrates_legacy_metrics_objective_value(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.sqlite"
    _create_legacy_db(db_path)

    init_db(db_path)

    con = sqlite3.connect(db_path)
    try:
        metric_cols = [row[1] for row in con.execute("PRAGMA table_info(metrics)")]
        assert "objective_value" in metric_cols
        candidate_cols = [
            row[1] for row in con.execute("PRAGMA table_info(candidates)")
        ]
        assert "lineage_id" in candidate_cols
        lineage_rows = con.execute(
            "SELECT lineage_id FROM candidates ORDER BY id ASC"
        ).fetchall()
        assert lineage_rows == [(0,), (0,)]

        values = con.execute(
            """
            SELECT c.problem, m.objective, m.objective_value
            FROM metrics m
            JOIN candidates c ON c.id = m.candidate_id
            ORDER BY c.id ASC
            """
        ).fetchall()
        assert values == [("p1", 2.0, -2.0), ("p3", 3.0, 3.0)]

        index_names = {row[1] for row in con.execute("PRAGMA index_list('metrics')")}
        assert "idx_metrics_frontier" in index_names
        candidate_index_names = {
            row[1] for row in con.execute("PRAGMA index_list('candidates')")
        }
        assert "idx_candidates_claim_lineage" in candidate_index_names
        assert "idx_candidates_claim_fifo" in candidate_index_names
    finally:
        con.close()
