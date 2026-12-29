"""Single source of truth for the agent-visible slice of wm.sqlite.

The agent reads ``wm.sqlite`` via the ``query_db`` tool. This module declares
which tables, columns, and JSON-key paths are surfaced in the system prompt's
schema section, and validates that declaration against
``ai_scientist.memory.schema`` SSOT at module import time. The process refuses
to start if a declared column does not exist — drift between the prompt and
the underlying schema is impossible by construction, not merely detected by
a test.

Design intent (recorded for future maintainers):

  * **Capability surface.** Run, candidate, metric, and strategy join keys:
    ``experiments``, ``candidates``, ``metrics``, ``harness_cycles``,
    ``strategies``, ``strategy_edges``. Only the
    columns the agent needs to join, scope, and read JSON blobs are listed.
    Derived columns (``progress_kind``, ``error_type``) and remaining tables
    (``pareto``, ``cycle_hv``, subtree, lineage-summary and FTS sources, …)
    are left out — the agent can ``SELECT * FROM <t> LIMIT 1`` to discover
    them. Lineage expansion and archive search are tools, not extra schema
    rows. Enumerating enum values would impose our categorical partition
    on the agent's state-space reasoning.

  * **No analytical directives.** This block is pure capability information
    (what exists, how to join). It does not prescribe what to compute.

  * **Dependency direction.** Agent UX (this module) depends on the DB
    schema (``ai_scientist.memory.schema``); never the reverse.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from ai_scientist.memory.schema import SCHEMA
from harness.recorder import ensure_harness_table


@dataclass(frozen=True)
class SurfacedTable:
    """One table surfaced in the agent's system prompt schema block."""

    name: str
    columns: tuple[str, ...]  # the subset of the table's columns we surface
    note: str  # rendered after the column list (multi-line allowed)


SURFACED: tuple[SurfacedTable, ...] = (
    SurfacedTable(
        name="experiments",
        columns=(
            "id",
            "started_at",
            "config_json",
            "git_sha",
            "constellaration_sha",
            "notes",
        ),
        note=(
            "One row per run, including prior runs. config_json carries the problem. "
            "constellaration_sha is the solver compatibility key. Legacy rows pin "
            "only the solver revision."
        ),
    ),
    SurfacedTable(
        name="candidates",
        columns=("id", "experiment_id", "problem", "params_json", "status"),
        note=(
            "params_json holds the boundary "
            "(r_cos, z_sin, n_field_periods, is_stellarator_symmetric)."
        ),
    ),
    SurfacedTable(
        name="metrics",
        columns=(
            "id",
            "candidate_id",
            "raw_json",
            "feasibility",
            "objective",
            "objective_value",
            "is_feasible",
        ),
        note=(
            "Joined to candidates by candidate_id.\n"
            "  feasibility is the worst positive normalized violation "
            "(0 = no overshoot). Official tolerance: <= 0.01; use is_feasible "
            "for the official decision.\n"
            "  raw_json key paths: $.metrics (per-metric breakdown), "
            "$.violations (signed: negative = constraint slack, positive = "
            "overshoot), $.error (null on success, VMEC error string on "
            "failure)."
        ),
    ),
    SurfacedTable(
        name="harness_cycles",
        columns=("cycle_id", "experiment_id"),
        note=(
            "Cycle audits; eval_state marks work status, "
            "progress_metric labels frontier_* units."
        ),
    ),
    SurfacedTable(
        name="strategies",
        columns=(
            "sha",
            "summary",
            "kind",
            "reward_ema",
            "feasibility_distance_ema",
            "feasible_count",
            "constraint_overshoot_json",
            "surprise_ema",
            "visits",
            "summary_md",
        ),
        note=(
            "Strategy archive across runs. Each row is one approach. "
            "candidates.operator_family = strategies.sha attributes each "
            "candidate to its strategy. summary_md is the off-path "
            "distilled summary. expand_strategy shows the archived evidence "
            "and the rationale path when available. reward_ema "
            "and surprise_ema are NULL until first observation. "
            "feasibility_distance_ema is the rolling closest-violation "
            "distance (smaller is better), feasible_count is "
            "cumulative, and constraint_overshoot_json stores per-constraint "
            "positive overshoot stats."
        ),
    ),
    SurfacedTable(
        name="strategy_edges",
        columns=("parent_sha", "child_sha"),
        note=(
            "DAG edges. Multiple parents = crossover. Empty parents = "
            "novel/library/transferred. Use expand_lineage(root_sha) "
            "for bounded tree detail and search_archive(query, k) "
            "to find strategies."
        ),
    ),
)


def render_block() -> str:
    """Render the schema section as Markdown for the system prompt."""
    lines = [
        "## World model schema (wm.sqlite, read-only via query_db)",
        (
            "The DB persists across runs. Writes are scoped to your "
            "`experiment_id` (in the State block). Reads are unrestricted — "
            "filter by `experiment_id = <your ID>` for this run only, or "
            "query across runs (the `experiments` table maps every prior "
            "run to its problem and physics-oracle build)."
        ),
    ]
    for entry in SURFACED:
        lines.append("")
        lines.append(f"{entry.name}({', '.join(entry.columns)}, ...)")
        for note_line in entry.note.split("\n"):
            lines.append(note_line if note_line.startswith("  ") else f"  {note_line}")
    lines.append("")
    lines.append(
        "Other columns and tables: `SELECT * FROM <table> LIMIT 1` to inspect."
    )
    return "\n".join(lines)


def _validate_against_ssot() -> None:
    """Fail-fast at import: every column in SURFACED must exist in the SSOT.

    Constructs an in-memory SQLite, applies the wm.sqlite SCHEMA plus the
    harness-owned ``harness_cycles`` table (with its additive migrations),
    and verifies every column declared in :data:`SURFACED` is present.
    """
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(SCHEMA)
        ensure_harness_table(conn)
        for entry in SURFACED:
            actual = {
                row[1] for row in conn.execute(f"PRAGMA table_info({entry.name})")
            }
            missing = tuple(c for c in entry.columns if c not in actual)
            if missing:
                raise RuntimeError(
                    "world_model_schema.SURFACED declares non-existent columns "
                    f"on {entry.name!r}: {missing}. "
                    "Either remove from SURFACED or add to schema.py."
                )
    finally:
        conn.close()


_validate_against_ssot()


__all__ = ["SURFACED", "SurfacedTable", "render_block"]
