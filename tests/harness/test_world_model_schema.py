"""Tests for harness.world_model_schema — agent-visible wm.sqlite slice."""

from __future__ import annotations

import pytest

from harness import world_model_schema
from harness.world_model_schema import SURFACED, SurfacedTable, render_block

# Character budget for the capability block, not a tokenizer measurement.
_SCHEMA_CHAR_BUDGET = 2400


class TestSurfacedDeclaration:
    def test_no_duplicate_table_names(self):
        names = [e.name for e in SURFACED]
        assert len(names) == len(set(names))

    def test_no_duplicate_columns_within_table(self):
        for entry in SURFACED:
            assert len(entry.columns) == len(set(entry.columns))


class TestSSotValidation:
    """The module's import-time validator is the contract. Re-exercise it."""

    def test_validator_accepts_current_surface(self):
        world_model_schema._validate_against_ssot()

    def test_validator_rejects_nonexistent_column(self, monkeypatch):
        bogus = SurfacedTable(
            name="candidates",
            columns=("id", "definitely_not_a_real_column_xyz"),
            note="bogus",
        )
        monkeypatch.setattr(world_model_schema, "SURFACED", (bogus,))
        with pytest.raises(RuntimeError, match="non-existent columns"):
            world_model_schema._validate_against_ssot()

    def test_validator_rejects_nonexistent_table(self, monkeypatch):
        bogus = SurfacedTable(
            name="table_that_does_not_exist",
            columns=("id",),
            note="bogus",
        )
        monkeypatch.setattr(world_model_schema, "SURFACED", (bogus,))
        # PRAGMA table_info on an unknown table returns no rows, so every
        # declared column is "missing" — validator raises.
        with pytest.raises(RuntimeError, match="non-existent columns"):
            world_model_schema._validate_against_ssot()


class TestRenderBlock:
    def test_header_present(self):
        block = render_block()
        assert "## World model schema" in block
        assert "wm.sqlite" in block
        assert "query_db" in block

    def test_experiment_id_scoping_rule_present(self):
        """Writes are scoped to the agent's own experiment_id; reads are
        unrestricted across runs. The block must surface both halves of
        the rule so the agent does not over-restrict its own queries
        (v13 cycle 0 regression: agent ran zero query_db calls because
        the old wording read as 'scope every query')."""
        block = render_block()
        assert "experiment_id" in block
        assert "across runs" in block
        # The agent must learn that the experiments table is the map
        # from prior-run ids to physics-oracle build, not just an
        # opaque field.
        assert "experiments" in block

    def test_every_surfaced_table_rendered(self):
        block = render_block()
        for entry in SURFACED:
            assert f"{entry.name}(" in block, f"{entry.name} not rendered"

    def test_every_surfaced_column_rendered(self):
        block = render_block()
        for entry in SURFACED:
            for col in entry.columns:
                assert col in block, f"{entry.name}.{col} not rendered"

    def test_raw_json_key_paths_rendered(self):
        """JSON-key paths cannot be discovered via PRAGMA; the prompt is the
        only place the agent learns them, so they must appear verbatim."""
        block = render_block()
        assert "$.metrics" in block
        assert "$.violations" in block
        assert "$.error" in block

    def test_escape_hatch_for_other_tables(self):
        block = render_block()
        assert "SELECT * FROM" in block
        assert "LIMIT 1" in block

    def test_ellipsis_after_column_list(self):
        """Every surfaced table ends with ', ...' to signal the column list
        is a curated subset, not the full table."""
        block = render_block()
        for entry in SURFACED:
            line = f"{entry.name}({', '.join(entry.columns)}, ...)"
            assert line in block

    def test_no_progress_kind_enum(self):
        """Minimalist decision: do not enumerate the 11 progress_kind values.
        Listing them would impose our categorical partition on the agent's
        reasoning. Anti-regression lock."""
        block = render_block()
        for value in (
            "first_feasible",
            "frontier_improved",
            "frontier_regressed",
            "frontier_unchanged",
            "feasibility_improved",
        ):
            assert value not in block

    def test_no_analytical_directives(self):
        """The block must not prescribe how to analyze (capability, not
        strategy). Anti-regression lock for the data-vs-analysis principle."""
        block = render_block().lower()
        for directive in (
            "compute",
            "analyze the",
            "compare cycles",
            "interpolate",
            "trend",
        ):
            assert directive not in block

    def test_render_block_fits_capability_budget(self):
        assert len(SURFACED) <= 6
        assert len(render_block()) <= _SCHEMA_CHAR_BUDGET


class TestDiscoveryContracts:
    """Preserve query affordances without pinning whole column tuples."""

    def test_tool_backed_storage_details_are_not_surfaced(self):
        block = render_block()
        for storage_detail in (
            "strategy_subtree",
            "strategy_lineage_summaries",
            "strategy_search_docs",
            "behavior_descriptor_json",
            "summary_evidence_version",
            "summary_at_version",
        ):
            assert storage_detail not in block
        assert "expand_lineage(root_sha)" in block
        assert "search_archive(query, k)" in block

    def test_experiments_table_surfaces_constellaration_sha(self):
        """Cross-run queries pivot on constellaration_sha — that column
        is what tells the agent which prior runs share its physics
        oracle. The note must explain the join semantics so the agent
        knows what to filter on."""
        entry = next(e for e in SURFACED if e.name == "experiments")
        assert "constellaration_sha" in entry.columns
        assert "config_json" in entry.columns
        assert "constellaration_sha" in entry.note

    def test_candidate_run_and_boundary_discovery(self):
        entry = next(e for e in SURFACED if e.name == "candidates")
        assert {
            "id",
            "experiment_id",
            "problem",
            "params_json",
            "status",
        } <= set(entry.columns)

    def test_metric_join_and_feasibility_discovery(self):
        entry = next(e for e in SURFACED if e.name == "metrics")
        assert {
            "id",
            "candidate_id",
            "raw_json",
            "feasibility",
            "objective",
            "objective_value",
            "is_feasible",
        } <= set(entry.columns)
        assert "Joined to candidates by candidate_id" in entry.note
        assert "0 = no overshoot" in entry.note
        assert "<= 0.01" in entry.note
        assert "use is_feasible" in entry.note
        assert "negative = constraint slack" in entry.note

    def test_harness_cycles_columns_minimal(self):
        """harness_cycles intentionally surfaces only the join keys.
        Derived columns (progress_kind, error_type, feasibility_delta,
        frontier_*) are reachable via SELECT * but not pre-anchored in
        the prompt — see the design note in world_model_schema.py."""
        entry = next(e for e in SURFACED if e.name == "harness_cycles")
        assert {"cycle_id", "experiment_id"} <= set(entry.columns)

    def test_strategy_join_and_summary_discovery(self):
        """Strategy Archive (W0): surfaced columns are the discovery /
        ranking signal the agent needs to read an archive index."""
        entry = next(e for e in SURFACED if e.name == "strategies")
        assert {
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
        } <= set(entry.columns)
        # The note must point the agent at the file-system rationale and
        # explain the candidate→strategy join so cross-run reasoning works.
        assert "candidates.operator_family = strategies.sha" in entry.note
        assert "summary_md" in entry.note
        assert "expand_strategy" in entry.note
        assert "rationale path" in entry.note
        assert "NULL until first observation" in entry.note
        assert "feasibility_distance_ema" in entry.note
        assert "constraint_overshoot_json" in entry.note

    def test_strategy_parent_join_and_crossover_discovery(self):
        entry = next(e for e in SURFACED if e.name == "strategy_edges")
        assert {"parent_sha", "child_sha"} <= set(entry.columns)
        # Multi-parent semantics must be surfaced — that mechanic is what
        # distinguishes crossover from mutate strategies.
        assert "crossover" in entry.note
        assert "expand_lineage" in entry.note
