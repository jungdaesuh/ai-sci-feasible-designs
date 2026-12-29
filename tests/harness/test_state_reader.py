"""Tests for harness.state_reader — minimal multi-turn API."""

from __future__ import annotations

from harness.state_reader import (
    query_best_feasibility,
    query_best_infeasible_objective,
    query_frontier,
    query_prior_experiment_count,
    read_queue_counts,
    read_snapshot,
)
from harness.types import CycleSnapshot

_BOUNDARY = {
    "r_cos": [[1.0, 0.0, 0.0]],
    "z_sin": [[0.0, 0.0, 0.0]],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}


class TestReadQueueCounts:
    def test_empty_db_returns_zero(self, harness_db):
        assert read_queue_counts(harness_db, 1, "p2") == (0, 0, 0)

    def test_counts_pending_running_done(
        self, harness_db, insert_candidate_with_metric
    ):
        # done candidate via insert helper
        insert_candidate_with_metric(
            harness_db,
            boundary=_BOUNDARY,
            feasibility=0.0,
            is_feasible=1,
            objective=8.0,
        )
        # raw inserts for pending/running
        harness_db.execute(
            "INSERT INTO candidates "
            "(experiment_id, problem, params_json, seed, status, design_hash, "
            " operator_family, model_route) "
            "VALUES (1, 'p2', '{}', 99, 'pending', 'hp', 'test', 'test')"
        )
        harness_db.execute(
            "INSERT INTO candidates "
            "(experiment_id, problem, params_json, seed, status, design_hash, "
            " operator_family, model_route) "
            "VALUES (1, 'p2', '{}', 100, 'running:abc', 'hr', 'test', 'test')"
        )
        harness_db.commit()
        pending, running, done = read_queue_counts(harness_db, 1, "p2")
        assert (pending, running, done) == (1, 1, 1)


class TestQueryFrontier:
    def test_empty_db_returns_none(self, harness_db):
        assert query_frontier(harness_db, 1, "p2") is None

    def test_returns_max_objective_value(
        self, harness_db, insert_candidate_with_metric
    ):
        insert_candidate_with_metric(
            harness_db,
            boundary=_BOUNDARY,
            feasibility=0.0,
            is_feasible=1,
            objective=5.0,
        )
        insert_candidate_with_metric(
            harness_db,
            boundary={**_BOUNDARY, "r_cos": [[1.1, 0.0, 0.0]]},
            feasibility=0.0,
            is_feasible=1,
            objective=8.5,
        )
        assert query_frontier(harness_db, 1, "p2") == 8.5

    def test_skips_infeasible(self, harness_db, insert_candidate_with_metric):
        insert_candidate_with_metric(
            harness_db,
            boundary=_BOUNDARY,
            feasibility=0.5,
            is_feasible=0,
            objective=10.0,
        )
        assert query_frontier(harness_db, 1, "p2") is None


class TestQueryBestFeasibility:
    def test_empty_db_returns_none(self, harness_db):
        assert query_best_feasibility(harness_db, 1, "p2") is None

    def test_returns_min_among_infeasible(
        self, harness_db, insert_candidate_with_metric
    ):
        insert_candidate_with_metric(
            harness_db,
            boundary=_BOUNDARY,
            feasibility=0.5,
            is_feasible=0,
            objective=10.0,
        )
        insert_candidate_with_metric(
            harness_db,
            boundary={**_BOUNDARY, "r_cos": [[1.2, 0.0, 0.0]]},
            feasibility=0.1,
            is_feasible=0,
            objective=10.0,
        )
        assert query_best_feasibility(harness_db, 1, "p2") == 0.1

    def test_skips_feasible(self, harness_db, insert_candidate_with_metric):
        insert_candidate_with_metric(
            harness_db,
            boundary=_BOUNDARY,
            feasibility=0.0,
            is_feasible=1,
            objective=8.0,
        )
        assert query_best_feasibility(harness_db, 1, "p2") is None


class TestQueryBestInfeasibleObjective:
    def test_empty_db_returns_none(self, harness_db):
        assert query_best_infeasible_objective(harness_db, 1, "p2") is None

    def test_returns_max_objective_among_infeasible(
        self, harness_db, insert_candidate_with_metric
    ):
        """Symmetric to query_frontier but filters to is_feasible=0."""
        insert_candidate_with_metric(
            harness_db,
            boundary=_BOUNDARY,
            feasibility=0.5,
            is_feasible=0,
            objective=4.0,
        )
        insert_candidate_with_metric(
            harness_db,
            boundary={**_BOUNDARY, "r_cos": [[1.1, 0.0, 0.0]]},
            feasibility=0.7,
            is_feasible=0,
            objective=7.5,
        )
        assert query_best_infeasible_objective(harness_db, 1, "p2") == 7.5

    def test_skips_feasible(self, harness_db, insert_candidate_with_metric):
        insert_candidate_with_metric(
            harness_db,
            boundary=_BOUNDARY,
            feasibility=0.0,
            is_feasible=1,
            objective=10.0,
        )
        assert query_best_infeasible_objective(harness_db, 1, "p2") is None

    def test_skips_rows_without_objective_value(
        self, harness_db, insert_candidate_with_metric
    ):
        """Failed evaluations have objective_value=NULL — must not surface."""
        insert_candidate_with_metric(
            harness_db,
            boundary=_BOUNDARY,
            feasibility=1.0,
            is_feasible=0,
            objective=None,
        )
        assert query_best_infeasible_objective(harness_db, 1, "p2") is None


class TestQueryPriorExperimentCount:
    def test_returns_zero_when_no_other_experiments(self, harness_db):
        """harness_db fixture seeds exactly one experiment (id=1).
        Passing that id back must yield 0 — no priors."""
        assert query_prior_experiment_count(harness_db, 1) == 0

    def test_counts_other_experiments(self, harness_db):
        """Cross-run signal: when the DB has 3 other experiments beyond
        the agent's current one, the agent must see 3 — not 0 (the count
        of cycles in the current experiment, which is what state-reader's
        OTHER queries return). This is the disambiguation signal the v13
        regression motivated."""
        harness_db.executescript(
            """
            INSERT INTO experiments (started_at, config_json, git_sha, constellaration_sha, notes)
            VALUES ('2026-02-01T00:00:00+00:00', '{}', 'sha_b', 'const_sha', NULL);
            INSERT INTO experiments (started_at, config_json, git_sha, constellaration_sha, notes)
            VALUES ('2026-03-01T00:00:00+00:00', '{}', 'sha_c', 'const_sha', NULL);
            INSERT INTO experiments (started_at, config_json, git_sha, constellaration_sha, notes)
            VALUES ('2026-04-01T00:00:00+00:00', '{}', 'sha_d', 'const_sha', NULL);
            """
        )
        harness_db.commit()
        # 4 experiments total (ids 1, 2, 3, 4); current=1 → 3 priors
        assert query_prior_experiment_count(harness_db, 1) == 3
        # current=4 → 3 priors (excludes 4 itself)
        assert query_prior_experiment_count(harness_db, 4) == 3


class TestReadSnapshot:
    def test_empty_db_returns_zeroed_snapshot(self, harness_db):
        snap = read_snapshot(harness_db, 1, "p2")
        assert isinstance(snap, CycleSnapshot)
        assert snap.frontier_value is None
        assert snap.best_feasibility is None
        assert snap.best_infeasible_objective_value is None
        assert snap.pending_count == snap.running_count == snap.done_count == 0
        assert snap.feasible_count == 0

    def test_populated_db_reflects_counts(
        self, harness_db, insert_candidate_with_metric
    ):
        insert_candidate_with_metric(
            harness_db,
            boundary=_BOUNDARY,
            feasibility=0.0,
            is_feasible=1,
            objective=7.5,
        )
        insert_candidate_with_metric(
            harness_db,
            boundary={**_BOUNDARY, "r_cos": [[1.1, 0.0, 0.0]]},
            feasibility=0.2,
            is_feasible=0,
            objective=10.0,
        )
        snap = read_snapshot(harness_db, 1, "p2")
        assert snap.done_count == 2
        assert snap.feasible_count == 1
        assert snap.frontier_value == 7.5
        assert snap.best_feasibility == 0.2
        assert snap.best_infeasible_objective_value == 10.0
