"""Database schema and initialization for the AI Scientist world model."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from harness.recorder import ensure_harness_table


@dataclass(frozen=True)
class StatementRecord:
    id: int
    experiment_id: int
    cycle: int
    stage: str
    text: str
    status: str
    metrics_id: int | None
    tool_name: str
    tool_input_hash: str
    seed: int | None
    git_sha: str
    repro_cmd: str
    created_at: str


@dataclass(frozen=True)
class StageHistoryEntry:
    cycle: int
    stage: str
    selected_at: str


@dataclass(frozen=True)
class BudgetUsage:
    screen_evals: int
    promoted_evals: int
    high_fidelity_evals: int
    wall_seconds: float


_WAL = "PRAGMA journal_mode=WAL;"
_TABLES = """
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    config_json TEXT NOT NULL,
    git_sha TEXT NOT NULL,
    constellaration_sha TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    problem TEXT NOT NULL,
    params_json TEXT NOT NULL,
    seed INTEGER NOT NULL,
    status TEXT NOT NULL,
    design_hash TEXT NOT NULL,
    lineage_parent_hashes_json TEXT NOT NULL DEFAULT '[]',
    novelty_score REAL,
    operator_family TEXT NOT NULL DEFAULT '',
    model_route TEXT NOT NULL DEFAULT '',
    lineage_id INTEGER NOT NULL DEFAULT 0,
    cycle_id INTEGER,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    raw_json TEXT NOT NULL,
    feasibility REAL NOT NULL,
    objective REAL,
    hv REAL,
    is_feasible INTEGER NOT NULL,
    objective_value REAL,
    FOREIGN KEY(candidate_id) REFERENCES candidates(id)
);

CREATE TABLE IF NOT EXISTS pareto (
    experiment_id INTEGER NOT NULL,
    candidate_id INTEGER NOT NULL,
    PRIMARY KEY (experiment_id, candidate_id),
    FOREIGN KEY(experiment_id) REFERENCES experiments(id),
    FOREIGN KEY(candidate_id) REFERENCES candidates(id)
);

CREATE TABLE IF NOT EXISTS citations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    source_path TEXT NOT NULL,
    anchor TEXT,
    quote TEXT,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    path TEXT NOT NULL,
    kind TEXT NOT NULL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS budgets (
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    screen_evals INTEGER NOT NULL,
    promoted_evals INTEGER NOT NULL,
    high_fidelity_evals INTEGER NOT NULL,
    wall_seconds REAL NOT NULL,
    best_objective REAL,
    best_feasibility REAL,
    best_score REAL,
    best_stage TEXT,
    PRIMARY KEY (experiment_id, cycle),
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS cycles (
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    stage TEXT NOT NULL,
    feasible_count INTEGER NOT NULL,
    hv_score REAL,
    hv_exists INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY (experiment_id, cycle),
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS cycle_stats (
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    hv_score REAL NOT NULL,
    reference_point TEXT NOT NULL,
    pareto_json TEXT NOT NULL,
    PRIMARY KEY (experiment_id, cycle),
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS cycle_hv (
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    hv_value REAL NOT NULL,
    hv_delta REAL,
    hv_delta_moving_avg REAL,
    n_feasible INTEGER NOT NULL,
    n_archive INTEGER NOT NULL,
    PRIMARY KEY (experiment_id, cycle),
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS pareto_archive (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    design_hash TEXT NOT NULL,
    fidelity TEXT NOT NULL,
    gradient REAL NOT NULL,
    aspect REAL NOT NULL,
    metrics_id INTEGER,
    git_sha TEXT,
    constellaration_sha TEXT,
    settings_json TEXT NOT NULL,
    seed INTEGER NOT NULL,
    UNIQUE(experiment_id, cycle, design_hash, fidelity),
    FOREIGN KEY(experiment_id) REFERENCES experiments(id),
    FOREIGN KEY(metrics_id) REFERENCES metrics(id)
);

CREATE TABLE IF NOT EXISTS statements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    stage TEXT NOT NULL,
    text TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    metrics_id INTEGER,
    tool_name TEXT NOT NULL,
    tool_input_hash TEXT NOT NULL,
    seed INTEGER,
    git_sha TEXT NOT NULL,
    repro_cmd TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id),
    FOREIGN KEY(metrics_id) REFERENCES metrics(id),
    UNIQUE(experiment_id, cycle, tool_input_hash)
);

CREATE TABLE IF NOT EXISTS stage_history (
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    stage TEXT NOT NULL,
    selected_at TEXT NOT NULL,
    PRIMARY KEY (experiment_id, cycle),
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS deterministic_snapshots (
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    snapshot_json TEXT NOT NULL,
    constellaration_sha TEXT NOT NULL,
    seed INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (experiment_id, cycle),
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS literature_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS optimization_state (
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    alm_multipliers_json TEXT NOT NULL,
    penalty_parameter REAL NOT NULL,
    optimizer_state_json TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (experiment_id, cycle),
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS alm_state_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    step_index INTEGER NOT NULL,
    constraint_name TEXT NOT NULL,
    multiplier_value REAL NOT NULL,
    penalty_parameter REAL NOT NULL,
    violation_magnitude REAL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS surrogate_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    backend_type TEXT NOT NULL,
    training_samples INTEGER NOT NULL,
    validation_mse REAL,
    model_hash TEXT NOT NULL,
    weights_path TEXT NOT NULL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS surrogate_checkpoints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    backend TEXT NOT NULL,
    filepath TEXT NOT NULL,
    metrics_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS model_router_reward_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    problem TEXT NOT NULL,
    model_route TEXT NOT NULL,
    window_size INTEGER NOT NULL,
    previous_feasible_yield REAL NOT NULL,
    current_feasible_yield REAL NOT NULL,
    previous_hv REAL NOT NULL,
    current_hv REAL NOT NULL,
    reward REAL NOT NULL,
    reward_components_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS scratchpad_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    step INTEGER NOT NULL,
    planner_intent_json TEXT NOT NULL,
    aso_action TEXT NOT NULL,
    intent_agreement TEXT NOT NULL,
    override_reason TEXT,
    diagnostics_json TEXT NOT NULL,
    outcome_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

-- Content-addressable nodes scoped to compatible solver revisions. Legacy
-- content_sha NULL means sha is the text identity; incompatible reuse gets a
-- separate archive key while preserving that text identity in content_sha.
-- Nullable EMAs distinguish "no observation" from "observed zero" — avoids
-- the cold-start halving bias from 0.5·obs + 0.5·0 semantics.
CREATE TABLE IF NOT EXISTS strategies (
    sha            TEXT PRIMARY KEY,
    content_sha    TEXT,
    experiment_id  INTEGER NOT NULL,
    summary        TEXT NOT NULL,
    kind           TEXT NOT NULL,
    provenance     TEXT NOT NULL,
    reward_ema     REAL,
    feasibility_distance_ema REAL,
    feasible_count INTEGER NOT NULL DEFAULT 0,
    constraint_overshoot_json TEXT NOT NULL DEFAULT '{}',
    surprise_ema   REAL,
    visits         INTEGER NOT NULL DEFAULT 0,
    behavior_descriptor_json TEXT,
    summary_md TEXT,
    summary_generated_at TEXT,
    summary_evidence_version INTEGER NOT NULL DEFAULT 0,
    summary_at_version INTEGER NOT NULL DEFAULT -1,
    created_at     TEXT NOT NULL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

-- DAG edges between strategies (normalized adjacency; not JSON).
-- Multiple parents = crossover; empty parents = novel/library/transferred.
CREATE TABLE IF NOT EXISTS strategy_edges (
    parent_sha     TEXT NOT NULL,
    child_sha      TEXT NOT NULL,
    PRIMARY KEY (parent_sha, child_sha),
    FOREIGN KEY (parent_sha) REFERENCES strategies(sha),
    FOREIGN KEY (child_sha)  REFERENCES strategies(sha)
);
CREATE INDEX IF NOT EXISTS idx_edges_parent ON strategy_edges(parent_sha);
CREATE INDEX IF NOT EXISTS idx_edges_child  ON strategy_edges(child_sha);

CREATE INDEX IF NOT EXISTS idx_strategies_experiment_id
ON strategies(experiment_id);

CREATE TABLE IF NOT EXISTS strategy_lineage_summaries (
    constellaration_sha TEXT NOT NULL,
    root_sha TEXT NOT NULL,
    summary_md TEXT NOT NULL,
    member_count INTEGER NOT NULL,
    best_violation REAL,
    terminal_state TEXT,
    generated_at TEXT NOT NULL,
    evidence_version INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(constellaration_sha, root_sha),
    FOREIGN KEY(root_sha) REFERENCES strategies(sha)
);

CREATE TABLE IF NOT EXISTS strategy_search_docs (
    id INTEGER PRIMARY KEY,
    doc_key TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL CHECK(kind IN ('strategy', 'lineage')),
    constellaration_sha TEXT NOT NULL,
    sha TEXT NOT NULL,
    summary TEXT NOT NULL
);

-- Cross-run Strategy Archive prior import mapping. Source experiment IDs
-- are only meaningful inside their original wm.sqlite, so imports first
-- allocate/reuse local experiment rows and persist this source-to-local map.
CREATE TABLE IF NOT EXISTS imported_run_experiments (
    source_db_fingerprint TEXT NOT NULL,
    source_db_path_last_seen TEXT NOT NULL,
    source_experiment_id INTEGER NOT NULL,
    local_experiment_id INTEGER NOT NULL,
    source_constellaration_sha TEXT NOT NULL,
    imported_at TEXT NOT NULL,
    PRIMARY KEY (source_db_fingerprint, source_experiment_id),
    FOREIGN KEY(local_experiment_id) REFERENCES experiments(id)
);

-- Recursive descent helper (depth-capped at 6 for safety).
CREATE VIEW IF NOT EXISTS strategy_subtree AS
WITH RECURSIVE walk(root, sha, depth) AS (
    SELECT sha, sha, 0 FROM strategies
    UNION ALL
    SELECT w.root, e.child_sha, w.depth + 1
    FROM walk w JOIN strategy_edges e ON e.parent_sha = w.sha
    WHERE w.depth < 6
)
SELECT root, sha, depth FROM walk;

CREATE INDEX IF NOT EXISTS idx_scratchpad_events_cycle_step
ON scratchpad_events(experiment_id, cycle, step);
"""

# Public bootstrap script, also used to validate the agent-visible schema.
SCHEMA = _WAL + "\n" + _TABLES

_SEARCH_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS strategy_search USING fts5(
    summary,
    content='strategy_search_docs',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS strategy_search_docs_ai
AFTER INSERT ON strategy_search_docs BEGIN
    INSERT INTO strategy_search(rowid, summary)
    VALUES (new.id, new.summary);
END;

CREATE TRIGGER IF NOT EXISTS strategy_search_docs_ad
AFTER DELETE ON strategy_search_docs BEGIN
    INSERT INTO strategy_search(strategy_search, rowid, summary)
    VALUES('delete', old.id, old.summary);
END;

CREATE TRIGGER IF NOT EXISTS strategy_search_docs_au
AFTER UPDATE ON strategy_search_docs BEGIN
    INSERT INTO strategy_search(strategy_search, rowid, summary)
    VALUES('delete', old.id, old.summary);
    INSERT INTO strategy_search(rowid, summary)
    VALUES (new.id, new.summary);
END;
"""

# SQLite's CREATE TABLE IF NOT EXISTS leaves inherited tables unchanged.
# These definitions also cover databases from before design hashes and cycle
# attribution. A missing cycle_id preserves the historical seed-range fallback.
_ADDITIONS = {
    "experiments": ("constellaration_sha TEXT NOT NULL DEFAULT 'unknown'",),
    "candidates": (
        "design_hash TEXT NOT NULL DEFAULT ''",
        "lineage_parent_hashes_json TEXT NOT NULL DEFAULT '[]'",
        "novelty_score REAL",
        "operator_family TEXT NOT NULL DEFAULT ''",
        "model_route TEXT NOT NULL DEFAULT ''",
        "lineage_id INTEGER NOT NULL DEFAULT 0",
        "cycle_id INTEGER",
    ),
    "metrics": ("objective_value REAL",),
    "cycle_hv": ("hv_delta REAL", "hv_delta_moving_avg REAL"),
    "strategies": (
        "content_sha TEXT",
        "behavior_descriptor_json TEXT",
        "feasibility_distance_ema REAL",
        "feasible_count INTEGER NOT NULL DEFAULT 0",
        "constraint_overshoot_json TEXT NOT NULL DEFAULT '{}'",
        "summary_md TEXT",
        "summary_generated_at TEXT",
        "summary_evidence_version INTEGER NOT NULL DEFAULT 0",
        "summary_at_version INTEGER NOT NULL DEFAULT -1",
    ),
    "strategy_lineage_summaries": ("evidence_version INTEGER NOT NULL DEFAULT 0",),
}

# WorldModel writes the raw objective. Harness readers always maximize, so
# negate P1 only. Keep explicit worker values and missing measurements intact.
_FILL_OBJECTIVE = """
UPDATE metrics
SET objective_value = CASE
    WHEN (SELECT problem FROM candidates WHERE id = metrics.candidate_id) = 'p1'
        THEN -objective
    ELSE objective
END
WHERE objective_value IS NULL AND objective IS NOT NULL
"""

_BUSY_TIMEOUT = 30.0


def configure_writable_connection(conn: sqlite3.Connection) -> None:
    """Set harness writer options on a newly opened connection, before writes."""
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=NORMAL")


def _migrate_world_model(con: sqlite3.Connection) -> None:
    """Serialize column discovery, migration and backfill with other writers."""
    # executescript commits an existing transaction, so begin inside the script.
    con.executescript("BEGIN IMMEDIATE;\n" + _TABLES + _SEARCH_SCHEMA)
    for table, definitions in _ADDITIONS.items():
        columns = {row[1].lower() for row in con.execute(f"PRAGMA table_info({table})")}
        for definition in definitions:
            if definition.split()[0] not in columns:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {definition}")

    con.execute(_FILL_OBJECTIVE)
    con.execute(
        f"""
        CREATE TRIGGER IF NOT EXISTS metrics_fill_objective
        AFTER INSERT ON metrics
        WHEN new.objective_value IS NULL AND new.objective IS NOT NULL
        BEGIN
            {_FILL_OBJECTIVE} AND id = new.id;
        END
        """
    )
    # These indexes depend on columns that can be absent on inherited tables.
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_metrics_frontier "
        "ON metrics(is_feasible, objective_value DESC, candidate_id)"
    )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_experiments_constellaration_sha "
        "ON experiments(constellaration_sha)"
    )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_candidates_cycle_attr "
        "ON candidates(experiment_id, cycle_id, operator_family)"
    )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_candidates_claim_lineage "
        "ON candidates(experiment_id, problem, status, lineage_id, id)"
    )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_candidates_claim_fifo "
        "ON candidates(experiment_id, problem, status, id)"
    )
    con.commit()


def init_db(path: str | Path) -> None:
    """Create or additively upgrade a world model, preserving legacy records."""
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=_BUSY_TIMEOUT)
    try:
        configure_writable_connection(con)
        # A concurrent first WAL transition can return SQLITE_BUSY immediately
        # without invoking SQLite's normal busy timeout.
        deadline = time.monotonic() + _BUSY_TIMEOUT
        while True:
            try:
                con.execute(_WAL)
                break
            except sqlite3.OperationalError as exc:
                if str(exc) != "database is locked" or time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        _migrate_world_model(con)
        # The recorder commits each column separately. If another initializer
        # won an ALTER race, rediscover the remaining columns and finish them.
        raced_columns: set[str] = set()
        while True:
            try:
                ensure_harness_table(con)
                break
            except sqlite3.OperationalError as exc:
                message = str(exc)
                if (
                    not message.startswith("duplicate column name: ")
                    or message in raced_columns
                ):
                    raise
                raced_columns.add(message)
    finally:
        con.close()
