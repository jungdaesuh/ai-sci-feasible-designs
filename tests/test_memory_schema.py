"""Tests for ai_scientist.memory.schema — strategy archive foundation (W0).

These tests pin the schema invariants for the Strategy Archive plan:

* the three new objects (``strategies``, ``strategy_edges``,
  ``strategy_subtree``) are created on a fresh DB,
* foreign-key enforcement on ``strategy_edges`` rejects dangling refs
  (the writable-connection PRAGMA contract from
  :func:`configure_writable_connection`),
* the depth-capped recursive view truncates at depth 6 and tolerates
  multi-parent crossover edges without divergence.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ai_scientist.memory.schema import (
    SCHEMA,
    configure_writable_connection,
    init_db,
)


def _open_fresh_db(tmp_path: Path) -> sqlite3.Connection:
    """Return a writable connection on a freshly initialised DB."""
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    configure_writable_connection(conn)
    conn.row_factory = sqlite3.Row
    return conn


def _insert_experiment(conn: sqlite3.Connection) -> int:
    cur = conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-05-20T00:00:00Z', '{}', 'g', 'cs', NULL)
        """
    )
    eid = cur.lastrowid
    assert eid is not None
    return int(eid)


def _insert_strategy(
    conn: sqlite3.Connection,
    *,
    sha: str,
    experiment_id: int,
    summary: str = "s",
    kind: str = "novel",
    provenance: str = "agent_authored",
) -> None:
    conn.execute(
        """
        INSERT INTO strategies
            (sha, experiment_id, summary, kind, provenance, visits, created_at)
        VALUES (?, ?, ?, ?, ?, 0, '2026-05-20T00:00:00Z')
        """,
        (sha, experiment_id, summary, kind, provenance),
    )


class TestStrategiesTable:
    def test_strategies_table_created_on_fresh_db(self, tmp_path: Path) -> None:
        conn = _open_fresh_db(tmp_path)
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            assert "strategies" in tables
            assert "strategy_edges" in tables

            views = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='view'"
                )
            }
            assert "strategy_subtree" in views

            cols = {row[1] for row in conn.execute("PRAGMA table_info(strategies)")}
            # Plan §4 spec — all of these must exist on a fresh DB.
            for column in (
                "sha",
                "experiment_id",
                "summary",
                "kind",
                "provenance",
                "reward_ema",
                "feasibility_distance_ema",
                "feasible_count",
                "constraint_overshoot_json",
                "surprise_ema",
                "visits",
                "behavior_descriptor_json",
                "summary_md",
                "summary_generated_at",
                "summary_evidence_version",
                "summary_at_version",
                "created_at",
            ):
                assert column in cols, f"strategies.{column} missing"

            edge_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(strategy_edges)")
            }
            assert edge_cols == {"parent_sha", "child_sha"}

            # The two helper indexes (idx_edges_parent, idx_edges_child).
            indexes = {
                row[1] for row in conn.execute("PRAGMA index_list('strategy_edges')")
            }
            assert "idx_edges_parent" in indexes
            assert "idx_edges_child" in indexes
        finally:
            conn.close()

    def test_lineage_summary_and_search_tables_created(self, tmp_path: Path) -> None:
        conn = _open_fresh_db(tmp_path)
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            assert "strategy_lineage_summaries" in tables
            assert "strategy_search_docs" in tables
            virtual_tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            assert "strategy_search" in virtual_tables
        finally:
            conn.close()

    def test_reward_and_surprise_ema_are_nullable(self, tmp_path: Path) -> None:
        """Nullable EMAs distinguish 'no observation' from 'observed zero'."""
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            _insert_strategy(conn, sha="abc123def456", experiment_id=eid)
            conn.commit()
            row = conn.execute(
                "SELECT reward_ema, feasibility_distance_ema, feasible_count, "
                "constraint_overshoot_json, surprise_ema, visits "
                "FROM strategies WHERE sha=?",
                ("abc123def456",),
            ).fetchone()
            assert row["reward_ema"] is None
            assert row["feasibility_distance_ema"] is None
            assert row["feasible_count"] == 0
            assert row["constraint_overshoot_json"] == "{}"
            assert row["surprise_ema"] is None
            # visits is NOT NULL DEFAULT 0 — meaningful zero, distinct from EMA.
            assert row["visits"] == 0
        finally:
            conn.close()


class TestStrategyEdgesFK:
    def test_strategy_edges_fk_constraint_enforced(self, tmp_path: Path) -> None:
        """An edge whose parent_sha is missing from strategies must fail."""
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            _insert_strategy(conn, sha="child0000001", experiment_id=eid)
            conn.commit()

            # Sanity: FK enforcement is actually on for this connection.
            fk_on = conn.execute("PRAGMA foreign_keys").fetchone()[0]
            assert fk_on == 1, "configure_writable_connection failed to set FKs ON"

            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
                    ("nonexistent0", "child0000001"),
                )
        finally:
            conn.close()

    def test_strategy_edges_child_fk_enforced(self, tmp_path: Path) -> None:
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            _insert_strategy(conn, sha="parent000001", experiment_id=eid)
            conn.commit()
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
                    ("parent000001", "nonexistent0"),
                )
        finally:
            conn.close()


class TestStrategySubtreeView:
    def test_strategy_subtree_view_traverses_depth_capped_at_6(
        self, tmp_path: Path
    ) -> None:
        """Chain of 8 strategies: subtree from root returns depths 0..6 only.

        The recursive CTE in the view stops at ``WHERE w.depth < 6``, so a
        chain of length 8 yields 7 rows (depths 0..6) descending from the
        root; depth 7 is intentionally pruned to bound runtime.
        """
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            shas = [f"chain{i:02d}xx00" for i in range(8)]
            for sha in shas:
                _insert_strategy(conn, sha=sha, experiment_id=eid)
            for parent, child in zip(shas, shas[1:]):
                conn.execute(
                    "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
                    (parent, child),
                )
            conn.commit()

            rows = conn.execute(
                "SELECT sha, depth FROM strategy_subtree WHERE root = ? ORDER BY depth",
                (shas[0],),
            ).fetchall()
            assert [r["depth"] for r in rows] == [0, 1, 2, 3, 4, 5, 6]
            assert [r["sha"] for r in rows] == shas[:7]
            # depth 7 is intentionally pruned.
            assert shas[7] not in {r["sha"] for r in rows}
        finally:
            conn.close()

    def test_strategy_subtree_view_handles_dag_crossover(self, tmp_path: Path) -> None:
        """Multi-parent crossover edges terminate and preserve both roots."""
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            for sha in ("parent00001x", "parent00002x", "child0000001"):
                _insert_strategy(conn, sha=sha, experiment_id=eid)
            conn.execute(
                "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
                ("parent00001x", "child0000001"),
            )
            conn.execute(
                "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
                ("parent00002x", "child0000001"),
            )
            conn.commit()

            p1_rows = conn.execute(
                "SELECT sha, depth FROM strategy_subtree WHERE root = ? "
                "ORDER BY depth, sha",
                ("parent00001x",),
            ).fetchall()
            assert [(r["sha"], r["depth"]) for r in p1_rows] == [
                ("parent00001x", 0),
                ("child0000001", 1),
            ]

            p2_rows = conn.execute(
                "SELECT sha, depth FROM strategy_subtree WHERE root = ? "
                "ORDER BY depth, sha",
                ("parent00002x",),
            ).fetchall()
            assert [(r["sha"], r["depth"]) for r in p2_rows] == [
                ("parent00002x", 0),
                ("child0000001", 1),
            ]

            c_rows = conn.execute(
                "SELECT sha, depth FROM strategy_subtree WHERE root = ?",
                ("child0000001",),
            ).fetchall()
            assert [(r["sha"], r["depth"]) for r in c_rows] == [
                ("child0000001", 0),
            ]

            descendant_of_child = conn.execute(
                "SELECT root FROM strategy_subtree "
                "WHERE sha = ? AND depth > 0 ORDER BY root",
                ("child0000001",),
            ).fetchall()
            assert [r["root"] for r in descendant_of_child] == [
                "parent00001x",
                "parent00002x",
            ]
        finally:
            conn.close()


class TestStrategySearchFts:
    def test_insert_update_delete_and_rebuild_roundtrip(self, tmp_path: Path) -> None:
        conn = _open_fresh_db(tmp_path)
        try:
            conn.execute(
                """
                INSERT INTO strategy_search_docs
                    (doc_key, kind, constellaration_sha, sha, summary)
                VALUES ('strategy:cs:s1', 'strategy', 'cs', 's1',
                        'compact ellipse refinement')
                """
            )
            assert _fts_hits(conn, "compact") == ["s1"]

            conn.execute(
                """
                UPDATE strategy_search_docs
                SET summary = 'banana current sweep'
                WHERE doc_key = 'strategy:cs:s1'
                """
            )
            assert _fts_hits(conn, "compact") == []
            assert _fts_hits(conn, "banana") == ["s1"]

            conn.execute(
                "DELETE FROM strategy_search_docs WHERE doc_key = 'strategy:cs:s1'"
            )
            assert _fts_hits(conn, "banana") == []

            conn.execute(
                """
                INSERT INTO strategy_search_docs
                    (doc_key, kind, constellaration_sha, sha, summary)
                VALUES ('strategy:cs:s2', 'strategy', 'cs', 's2',
                        'coil simplicity search')
                """
            )
            conn.execute("DELETE FROM strategy_search")
            assert _fts_hits(conn, "coil") == []
            conn.execute(
                "INSERT INTO strategy_search(strategy_search) VALUES('rebuild')"
            )
            assert _fts_hits(conn, "coil") == ["s2"]
        finally:
            conn.close()


def _fts_hits(conn: sqlite3.Connection, query: str) -> list[str]:
    rows = conn.execute(
        """
        SELECT d.sha
        FROM strategy_search
        JOIN strategy_search_docs d ON d.id = strategy_search.rowid
        WHERE strategy_search MATCH ?
        ORDER BY d.sha
        """,
        (query,),
    ).fetchall()
    return [str(row["sha"]) for row in rows]


class TestAdditiveMigration:
    """The W0 additions must be backwards-compatible: a legacy DB without
    the new objects must continue to open cleanly via ``init_db``."""

    def test_init_db_adds_strategy_objects_to_legacy_db(self, tmp_path: Path) -> None:
        db_path = tmp_path / "legacy.sqlite"
        con = sqlite3.connect(db_path)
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
                """
            )
            con.commit()
        finally:
            con.close()

        # Re-running init_db on a legacy DB must add the new objects without
        # destroying any existing rows.
        init_db(db_path)

        con = sqlite3.connect(db_path)
        try:
            tables = {
                row[0]
                for row in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            views = {
                row[0]
                for row in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='view'"
                )
            }
            assert "strategies" in tables
            assert "strategy_edges" in tables
            assert "strategy_lineage_summaries" in tables
            assert "strategy_search_docs" in tables
            assert "strategy_search" in tables
            assert "strategy_subtree" in views
        finally:
            con.close()


class TestSchemaScriptIdempotent:
    """``CREATE … IF NOT EXISTS`` for tables, indexes, and views must be safe
    to re-execute on an already-populated DB."""

    def test_schema_script_is_idempotent(self, tmp_path: Path) -> None:
        conn = _open_fresh_db(tmp_path)
        try:
            # Re-applying SCHEMA must not raise.
            conn.executescript(SCHEMA)
            conn.executescript(SCHEMA)
        finally:
            conn.close()
