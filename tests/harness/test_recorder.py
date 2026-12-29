"""Tests for harness.recorder — M1 acceptance."""

from __future__ import annotations

from harness.recorder import ensure_harness_table, record_cycle
from harness.types import EnqueueResult


def test_ensure_table_idempotent(harness_db):
    """Calling ensure_harness_table twice does not raise."""
    ensure_harness_table(harness_db)
    ensure_harness_table(harness_db)
    # Table exists and is queryable.
    row = harness_db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='harness_cycles'"
    ).fetchone()
    assert row is not None


def test_record_cycle_persists(harness_db):
    record_cycle(
        harness_db,
        cycle_id=1,
        experiment_id=1,
        snapshot_hash="abc123",
        proposal_source="print('hello')",
        script_hash="def456",
        model="test-model",
        latency_ms=500,
        candidate_count=3,
        enqueue_result=EnqueueResult(
            inserted=2,
            skipped=1,
            skipped_duplicate_count=1,
            skipped_trim_count=2,
            lineage_trim_counts_json='{"0": 1, "1": 1}',
        ),
        frontier_pre=8.0,
        frontier_post=8.5,
        frontier_delta=0.5,
        progress_kind="frontier_improved",
        feasibility_delta=0.0,
    )

    row = harness_db.execute(
        "SELECT * FROM harness_cycles WHERE cycle_id = 1"
    ).fetchone()
    assert row is not None
    assert row["cycle_id"] == 1
    assert row["experiment_id"] == 1
    assert row["snapshot_hash"] == "abc123"
    assert row["proposal_source"] == "print('hello')"
    assert row["model"] == "test-model"
    assert row["candidate_count"] == 3
    assert row["inserted"] == 2
    assert row["skipped"] == 1
    assert row["skipped_duplicate_count"] == 1
    assert row["skipped_invalid_count"] == 0
    assert row["skipped_trim_count"] == 2
    assert row["lineage_trim_counts_json"] == '{"0": 1, "1": 1}'
    assert row["eval_state"] == "not_started"
    assert row["eval_terminal_at"] is None
    assert row["attribution_completed"] == 0
    assert row["frontier_delta"] == 0.5
    assert row["progress_kind"] == "frontier_improved"
    assert row["feasibility_delta"] == 0.0
    assert row["stop_decision"] == 0
    assert row["created_at"] is not None


def test_record_cycle_exact_counts(harness_db):
    """Exact per-cycle outcome counts are stored and retrievable."""
    record_cycle(
        harness_db,
        cycle_id=3,
        experiment_id=1,
        snapshot_hash="xyz789",
        evaluated_count=8,
        feasible_count_cycle=3,
        failed_count_cycle=1,
    )
    row = harness_db.execute(
        "SELECT evaluated_count, feasible_count_cycle, failed_count_cycle "
        "FROM harness_cycles WHERE cycle_id = 3"
    ).fetchone()
    assert row is not None
    assert row["evaluated_count"] == 8
    assert row["feasible_count_cycle"] == 3
    assert row["failed_count_cycle"] == 1


def test_ensure_table_migrates_exact_count_columns(tmp_path):
    """ensure_harness_table adds new columns to pre-existing tables."""
    import sqlite3 as _sqlite3

    db_path = tmp_path / "old.sqlite"
    conn = _sqlite3.connect(str(db_path))
    conn.row_factory = _sqlite3.Row
    # Create a legacy table without the new columns.
    conn.execute(
        """
        CREATE TABLE harness_cycles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cycle_id INTEGER NOT NULL,
            experiment_id INTEGER NOT NULL,
            snapshot_hash TEXT NOT NULL,
            stop_decision INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    # Migration should add the missing columns without error.
    from harness.recorder import ensure_harness_table

    ensure_harness_table(conn)
    # Verify columns are now queryable.
    conn.execute(
        "SELECT evaluated_count, feasible_count_cycle, failed_count_cycle, "
        "skipped_duplicate_count, skipped_invalid_count, skipped_trim_count, "
        "lineage_trim_counts_json, progress_kind, "
        "feasibility_delta, eval_state, eval_terminal_at, attribution_completed, "
        "eval_probe_count, directive_deviation "
        "FROM harness_cycles LIMIT 1"
    )
    conn.close()


def test_record_cycle_persists_eval_probe_count(harness_db):
    record_cycle(
        harness_db,
        cycle_id=7,
        experiment_id=1,
        snapshot_hash="probe_hash",
        eval_probe_count=5,
    )
    row = harness_db.execute(
        "SELECT eval_probe_count FROM harness_cycles WHERE cycle_id = 7"
    ).fetchone()
    assert row is not None
    assert row["eval_probe_count"] == 5


def test_record_cycle_eval_probe_count_defaults_zero(harness_db):
    record_cycle(
        harness_db,
        cycle_id=8,
        experiment_id=1,
        snapshot_hash="no_probe_hash",
    )
    row = harness_db.execute(
        "SELECT eval_probe_count FROM harness_cycles WHERE cycle_id = 8"
    ).fetchone()
    assert row is not None
    assert row["eval_probe_count"] == 0


def test_record_cycle_persists_directive_deviation(harness_db):
    record_cycle(
        harness_db,
        cycle_id=9,
        experiment_id=1,
        snapshot_hash="deviation_hash",
        directive_deviation="pivoted leaf 2 from NFP=5 to NFP=3",
    )
    row = harness_db.execute(
        "SELECT directive_deviation FROM harness_cycles WHERE cycle_id = 9"
    ).fetchone()
    assert row is not None
    assert row["directive_deviation"] == "pivoted leaf 2 from NFP=5 to NFP=3"


def test_record_cycle_directive_deviation_defaults_null(harness_db):
    record_cycle(
        harness_db,
        cycle_id=10,
        experiment_id=1,
        snapshot_hash="no_deviation_hash",
    )
    row = harness_db.execute(
        "SELECT directive_deviation FROM harness_cycles WHERE cycle_id = 10"
    ).fetchone()
    assert row is not None
    assert row["directive_deviation"] is None


class _ConnSpy:
    """Wrapper that records or hijacks ``conn.execute`` calls.

    sqlite3.Connection.execute is a read-only C-level attribute, so we
    proxy through a wrapper that the production code can still call as
    if it were a Connection (it forwards every other attribute).
    """

    def __init__(self, real, *, hijack=None):
        self._real = real
        self._hijack = hijack
        self.alters: list[str] = []

    def execute(self, sql, *args, **kwargs):
        if "ALTER TABLE" in sql.upper():
            self.alters.append(sql)
            if self._hijack is not None:
                return self._hijack(sql, *args, **kwargs)
        return self._real.execute(sql, *args, **kwargs)

    def executescript(self, *args, **kwargs):
        return self._real.executescript(*args, **kwargs)

    def commit(self, *args, **kwargs):
        return self._real.commit(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_ensure_table_skips_existing_columns_via_pragma(tmp_path):
    """Codex F3 regression: migration must enumerate existing columns via
    PRAGMA table_info instead of ``except OperationalError: pass``. With
    every column already present, no ALTER TABLE statement should run."""
    import sqlite3 as _sqlite3

    db_path = tmp_path / "old.sqlite"
    conn = _sqlite3.connect(str(db_path))
    conn.row_factory = _sqlite3.Row
    conn.execute(
        """
        CREATE TABLE harness_cycles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cycle_id INTEGER NOT NULL,
            experiment_id INTEGER NOT NULL,
            snapshot_hash TEXT NOT NULL,
            observation TEXT,
            evaluated_count INTEGER NOT NULL DEFAULT 0,
            feasible_count_cycle INTEGER NOT NULL DEFAULT 0,
            failed_count_cycle INTEGER NOT NULL DEFAULT 0,
            eval_state TEXT NOT NULL DEFAULT 'not_started',
            eval_terminal_at TEXT,
            attribution_completed INTEGER NOT NULL DEFAULT 0,
            eval_probe_count INTEGER NOT NULL DEFAULT 0,
            directive_deviation TEXT,
            harness_version TEXT,
            skipped_duplicate_count INTEGER NOT NULL DEFAULT 0,
            skipped_invalid_count INTEGER NOT NULL DEFAULT 0,
            skipped_trim_count INTEGER NOT NULL DEFAULT 0,
            lineage_trim_counts_json TEXT NOT NULL DEFAULT '{}',
            progress_kind TEXT,
            progress_metric TEXT NOT NULL DEFAULT 'scalar_objective',
            feasibility_delta REAL,
            stop_decision INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()

    spy = _ConnSpy(conn)
    ensure_harness_table(spy)  # type: ignore[arg-type]
    assert spy.alters == []
    conn.close()


def test_ensure_table_propagates_non_duplicate_errors(tmp_path):
    """Codex F3 regression: a real OperationalError (not 'column exists')
    must surface at startup so the governor never proceeds with a half-
    migrated table."""
    import sqlite3 as _sqlite3

    import pytest as _pytest

    db_path = tmp_path / "broken.sqlite"
    conn = _sqlite3.connect(str(db_path))
    conn.row_factory = _sqlite3.Row
    conn.execute(
        """
        CREATE TABLE harness_cycles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cycle_id INTEGER NOT NULL,
            experiment_id INTEGER NOT NULL,
            snapshot_hash TEXT NOT NULL,
            stop_decision INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()

    def hijack(sql, *args, **kwargs):
        raise _sqlite3.OperationalError("database is locked")

    spy = _ConnSpy(conn, hijack=hijack)
    with _pytest.raises(_sqlite3.OperationalError, match="locked"):
        ensure_harness_table(spy)  # type: ignore[arg-type]
    conn.close()


def test_record_cycle_with_error_context(harness_db):
    record_cycle(
        harness_db,
        cycle_id=2,
        experiment_id=1,
        snapshot_hash="err_hash",
        error_type="SandboxViolation",
        error_context="import os detected in proposal",
        stop_decision=True,
        stop_reason="circuit_break",
    )

    row = harness_db.execute(
        "SELECT * FROM harness_cycles WHERE cycle_id = 2"
    ).fetchone()
    assert row is not None
    assert row["error_type"] == "SandboxViolation"
    assert row["error_context"] == "import os detected in proposal"
    assert row["stop_decision"] == 1
    assert row["stop_reason"] == "circuit_break"
    assert row["candidate_count"] == 0
    assert row["inserted"] == 0
