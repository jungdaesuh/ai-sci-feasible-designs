"""Persist cycle audit records to the harness_cycles table.

Additive only: creates ``harness_cycles`` via CREATE TABLE IF NOT EXISTS
and runs idempotent ADD COLUMN migrations for columns added after the
initial schema. Does not modify any other tables in schema.py.

The ``error_type`` column carries the multi-turn loop's failure taxonomy:
``compaction_failed``, ``oauth_refresh_failed``, ``max_turns_no_output``,
``candidate_validation_failed``, ``empty_output_done`` (cycle terminated
with zero candidates AND at least one non-terminal tool returned
ok=False — distinguishes pathological cycles from clean no-improvement
cycles).

Legacy column ``experience_summary`` is preserved on existing DBs but
the recorder no longer reads or writes it.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from harness import __version__ as _HARNESS_VERSION
from harness.types import EnqueueResult

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS harness_cycles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle_id INTEGER NOT NULL,
    experiment_id INTEGER NOT NULL,
    snapshot_hash TEXT NOT NULL,
    proposal_source TEXT,
    script_hash TEXT,
    model TEXT,
    latency_ms INTEGER,
    candidate_count INTEGER NOT NULL DEFAULT 0,
    inserted INTEGER NOT NULL DEFAULT 0,
    skipped INTEGER NOT NULL DEFAULT 0,
    skipped_duplicate_count INTEGER NOT NULL DEFAULT 0,
    skipped_invalid_count INTEGER NOT NULL DEFAULT 0,
    skipped_trim_count INTEGER NOT NULL DEFAULT 0,
    lineage_trim_counts_json TEXT NOT NULL DEFAULT '{}',
    evaluated_count INTEGER NOT NULL DEFAULT 0,
    feasible_count_cycle INTEGER NOT NULL DEFAULT 0,
    failed_count_cycle INTEGER NOT NULL DEFAULT 0,
    eval_state TEXT NOT NULL DEFAULT 'not_started',
    eval_terminal_at TEXT,
    attribution_completed INTEGER NOT NULL DEFAULT 0,
    eval_probe_count INTEGER NOT NULL DEFAULT 0,
    directive_deviation TEXT,
    frontier_pre REAL,
    frontier_post REAL,
    frontier_delta REAL,
    progress_kind TEXT,
    progress_metric TEXT NOT NULL DEFAULT 'scalar_objective',
    feasibility_delta REAL,
    error_type TEXT,
    error_context TEXT,
    stop_decision INTEGER NOT NULL DEFAULT 0,
    stop_reason TEXT,
    observation TEXT,
    harness_version TEXT,
    created_at TEXT NOT NULL
)
"""

# Columns added after the initial schema — migrated on startup if absent.
# Legacy tables that already carry ``experience_summary`` keep it because
# additive migrations never DROP columns.
_MIGRATIONS: tuple[str, ...] = (
    "ALTER TABLE harness_cycles ADD COLUMN observation TEXT",
    "ALTER TABLE harness_cycles ADD COLUMN evaluated_count INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE harness_cycles ADD COLUMN feasible_count_cycle INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE harness_cycles ADD COLUMN failed_count_cycle INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE harness_cycles ADD COLUMN harness_version TEXT",
    "ALTER TABLE harness_cycles ADD COLUMN skipped_duplicate_count INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE harness_cycles ADD COLUMN skipped_invalid_count INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE harness_cycles ADD COLUMN skipped_trim_count INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE harness_cycles ADD COLUMN lineage_trim_counts_json TEXT NOT NULL DEFAULT '{}'",
    "ALTER TABLE harness_cycles ADD COLUMN progress_kind TEXT",
    "ALTER TABLE harness_cycles ADD COLUMN progress_metric TEXT NOT NULL DEFAULT 'scalar_objective'",
    "ALTER TABLE harness_cycles ADD COLUMN feasibility_delta REAL",
    "ALTER TABLE harness_cycles ADD COLUMN eval_state TEXT NOT NULL DEFAULT 'not_started'",
    "ALTER TABLE harness_cycles ADD COLUMN eval_terminal_at TEXT",
    "ALTER TABLE harness_cycles ADD COLUMN attribution_completed INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE harness_cycles ADD COLUMN eval_probe_count INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE harness_cycles ADD COLUMN directive_deviation TEXT",
)


def _existing_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """Return the set of column names that already exist on ``table``."""
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _migration_column_name(stmt: str) -> str:
    """Extract the column name from an ``ALTER TABLE ... ADD COLUMN <name> ...`` stmt."""
    upper = stmt.upper()
    idx = upper.find("ADD COLUMN")
    if idx < 0:
        raise ValueError(f"_MIGRATIONS entry is not an ADD COLUMN statement: {stmt!r}")
    tail = stmt[idx + len("ADD COLUMN") :].strip()
    return tail.split()[0]


def ensure_harness_table(conn: sqlite3.Connection) -> None:
    """Create the harness_cycles table if it does not exist.

    Idempotent — safe to call on every governor startup.
    Runs additive migrations for columns added after the initial schema.
    Driven by ``PRAGMA table_info`` so we only ALTER for missing columns
    and let any other ``OperationalError`` (database locked, read-only,
    malformed table) surface at startup instead of silently swallowing it.
    """
    conn.executescript(_CREATE_TABLE)
    existing = _existing_columns(conn, "harness_cycles")
    for stmt in _MIGRATIONS:
        column = _migration_column_name(stmt)
        if column in existing:
            continue
        conn.execute(stmt)
        conn.commit()
        existing.add(column)


def record_cycle(
    conn: sqlite3.Connection,
    *,
    cycle_id: int,
    experiment_id: int,
    snapshot_hash: str,
    proposal_source: str | None = None,
    script_hash: str | None = None,
    model: str | None = None,
    latency_ms: int | None = None,
    candidate_count: int = 0,
    enqueue_result: EnqueueResult | None = None,
    evaluated_count: int = 0,
    feasible_count_cycle: int = 0,
    failed_count_cycle: int = 0,
    eval_state: str = "not_started",
    eval_terminal_at: str | None = None,
    attribution_completed: bool = False,
    eval_probe_count: int = 0,
    directive_deviation: str | None = None,
    frontier_pre: float | None = None,
    frontier_post: float | None = None,
    frontier_delta: float | None = None,
    progress_kind: str | None = None,
    progress_metric: str = "scalar_objective",
    feasibility_delta: float | None = None,
    error_type: str | None = None,
    error_context: str | None = None,
    stop_decision: bool = False,
    stop_reason: str | None = None,
    observation: str | None = None,
    harness_version: str | None = None,
) -> None:
    """Insert one audit row into harness_cycles.

    Does NOT commit — caller controls the transaction boundary,
    consistent with enqueue_candidate() in p3_enqueue.py. ``progress_metric``
    labels frontier_* units; legacy rows/defaults retain scalar objective units.
    """
    inserted = enqueue_result.inserted if enqueue_result else 0
    skipped = enqueue_result.skipped if enqueue_result else 0
    skipped_duplicate = enqueue_result.skipped_duplicate_count if enqueue_result else 0
    skipped_invalid = enqueue_result.skipped_invalid_count if enqueue_result else 0
    skipped_trim = enqueue_result.skipped_trim_count if enqueue_result else 0
    lineage_trim_counts = (
        enqueue_result.lineage_trim_counts_json if enqueue_result else "{}"
    )
    created_at = datetime.now(timezone.utc).isoformat()
    version_value = harness_version if harness_version is not None else _HARNESS_VERSION

    conn.execute(
        """
        INSERT INTO harness_cycles (
            cycle_id, experiment_id, snapshot_hash,
            proposal_source, script_hash, model, latency_ms,
            candidate_count, inserted, skipped,
            skipped_duplicate_count, skipped_invalid_count,
            skipped_trim_count, lineage_trim_counts_json,
            evaluated_count, feasible_count_cycle, failed_count_cycle,
            eval_state, eval_terminal_at, attribution_completed,
            eval_probe_count, directive_deviation,
            frontier_pre, frontier_post, frontier_delta,
            progress_kind, progress_metric, feasibility_delta,
            error_type, error_context,
            stop_decision, stop_reason,
            observation, harness_version, created_at
        ) VALUES (
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?,
            ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?,
            ?, ?,
            ?, ?, ?
        )
        """,
        (
            int(cycle_id),
            int(experiment_id),
            str(snapshot_hash),
            proposal_source,
            script_hash,
            model,
            latency_ms,
            int(candidate_count),
            int(inserted),
            int(skipped),
            int(skipped_duplicate),
            int(skipped_invalid),
            int(skipped_trim),
            str(lineage_trim_counts),
            int(evaluated_count),
            int(feasible_count_cycle),
            int(failed_count_cycle),
            str(eval_state),
            eval_terminal_at,
            int(attribution_completed),
            int(eval_probe_count),
            directive_deviation,
            frontier_pre,
            frontier_post,
            frontier_delta,
            progress_kind,
            progress_metric,
            feasibility_delta,
            error_type,
            error_context,
            int(stop_decision),
            stop_reason,
            observation,
            version_value,
            created_at,
        ),
    )


__all__ = ["ensure_harness_table", "record_cycle"]
