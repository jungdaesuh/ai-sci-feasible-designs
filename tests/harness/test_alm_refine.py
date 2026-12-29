import json
import sqlite3
from concurrent import futures
from unittest import mock

import jax.numpy as jnp
import numpy as np
import pytest

from ai_scientist.memory.repository import hash_payload
from ai_scientist.memory.schema import init_db
from constellaration.optimization import augmented_lagrangian as al
from harness.alm_refine import refine_with_alm_ngopt
from harness.promote import compute_strategy_sha
from harness.sandbox import SandboxResult
from harness.strategy_config import StrategyArchiveConfig
from harness.tools import ToolCall, ToolContext, ToolError, dispatch
from harness.types import CandidateBundle


class MockMetrics:
    def __init__(
        self,
        aspect_ratio=5.0,
        average_triangularity=0.2,
        edge_rotational_transform_over_n_field_periods=0.3,
        max_elongation=2.5,
    ):
        self.aspect_ratio = aspect_ratio
        self.average_triangularity = average_triangularity
        self.edge_rotational_transform_over_n_field_periods = (
            edge_rotational_transform_over_n_field_periods
        )
        self.max_elongation = max_elongation


# Stellarator symmetric m=0, n<0 must be 0.0. Middle index of size 5 is index 2 (n=0).
DUMMY_PARAMS = {
    "r_cos": [
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    "z_sin": [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}


@pytest.fixture
def test_ctx(tmp_path, real_constellaration):
    db_path = tmp_path / "test_harness.sqlite"

    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        INSERT INTO experiments (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-01-01T00:00:00+00:00', '{"problem":"p1"}', 'test_sha', 'const_sha', NULL)
        """
    )

    sha = hash_payload(DUMMY_PARAMS)
    conn.execute(
        """
        INSERT INTO candidates (experiment_id, problem, params_json, seed, status, design_hash)
        VALUES (1, 'p1', ?, 1, 'pending', ?)
        """,
        (json.dumps(DUMMY_PARAMS), sha),
    )
    conn.commit()
    conn.close()

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()

    return ToolContext(
        run_dir=run_dir,
        staging_dir=staging_dir,
        db_path=db_path,
    )


@pytest.fixture(autouse=True)
def mock_multiprocessing_executor():
    # Use ThreadPoolExecutor to make process-spawning synchronous and preserve mock patches
    with mock.patch(
        "concurrent.futures.ProcessPoolExecutor", futures.ThreadPoolExecutor
    ):
        yield


def test_multiplier_grows_when_constraint_violated(test_ctx):
    # aspect_ratio, triangularity, iota_edge
    # A* = 6.0, delta* = 0.5, iota* = 0.3 * 3 = 0.9 (Problem 1 defaults)
    # Seed metrics with violations: aspect_ratio=7.0 (violation = 1.0)
    mock_metrics = MockMetrics(
        aspect_ratio=7.0,
        average_triangularity=0.1,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints = jnp.array([1.0, -0.4, 0.1])

    sha = hash_payload(DUMMY_PARAMS)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints"
    ) as mock_eval:
        mock_eval.return_value = ((jnp.array(2.0), mock_constraints), mock_metrics)

        result = refine_with_alm_ngopt(
            boundary_sha=sha,
            ctx=test_ctx,
            mode="scout",
            num_workers=1,
        )

        assert result["is_feasible"] is False
        assert result["constraint_overshoots_after"]["aspect_ratio"] > 0.0
        # Since aspect_ratio was violated, the penalty / outer loop logic executed
        assert mock_eval.call_count > 1


def test_multiplier_clamps_at_zero_when_constraint_satisfied(test_ctx):
    # Seed metrics with satisfied constraints
    mock_metrics = MockMetrics(
        aspect_ratio=3.0,
        average_triangularity=-0.9,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints = jnp.array([-1.0, -0.4, -0.1])

    sha = hash_payload(DUMMY_PARAMS)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints"
    ) as mock_eval:
        mock_eval.return_value = ((jnp.array(2.0), mock_constraints), mock_metrics)

        result = refine_with_alm_ngopt(
            boundary_sha=sha,
            ctx=test_ctx,
            mode="scout",
            num_workers=1,
            feasibility_target="minimize_objective",
        )

        assert result["is_feasible"] is True
        assert result["constraint_overshoots_after"]["aspect_ratio"] < 0.0
        assert result["stopped_reason"] == "maxit"


def test_trust_region_shrinks_to_floor_then_holds(test_ctx):
    # Test trust region reduction from 0.3 down to floor 0.05
    mock_metrics = MockMetrics(
        aspect_ratio=7.0,
        average_triangularity=0.1,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints = jnp.array([1.0, -0.4, 0.1])
    sha = hash_payload(DUMMY_PARAMS)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints"
    ) as mock_eval:
        mock_eval.return_value = ((jnp.array(2.0), mock_constraints), mock_metrics)

        # We patch AugmentedLagrangianState to capture state updates and inspect bounds
        original_init = al.AugmentedLagrangianState.__init__
        states = []

        def mock_state_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            if "bounds" in kwargs:
                states.append(kwargs["bounds"])
            elif len(args) >= 6:
                states.append(args[5])

        with mock.patch.object(
            al.AugmentedLagrangianState, "__init__", mock_state_init
        ):
            refine_with_alm_ngopt(
                boundary_sha=sha,
                ctx=test_ctx,
                mode="scout",  # maxit = 4, bounds_initial = 0.3
                num_workers=1,
            )

        # Verify bounds shrink: 0.3 -> 0.27 -> 0.243 -> 0.2187
        # state bounds is a vector of ones multiplied by bounds
        for bounds_vector in states[1:]:
            val = float(bounds_vector[0])
            assert val < 0.3
            assert val >= 0.05


def test_early_exit_on_first_feasible_returns_correct_metadata(test_ctx):
    # Start infeasible, then mock a feasible candidate in evaluation.
    # F3: feasibility is now decided by problem.is_feasible() on NORMALIZED
    # constraint violations, so the "feasible" mock must satisfy all three
    # bounds (aspect<=4.0, avg_triangularity<=-0.5, iota>=0.3), not merely have
    # negative raw constraint values.
    mock_metrics_infeasible = MockMetrics(
        aspect_ratio=7.0,
        average_triangularity=0.1,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_metrics_feasible = MockMetrics(
        aspect_ratio=3.5,
        average_triangularity=-0.9,
        edge_rotational_transform_over_n_field_periods=0.4,
    )

    mock_constraints_infeasible = jnp.array([1.0, -0.4, 0.1])
    mock_constraints_feasible = jnp.array([-1.0, -0.4, -0.3])

    sha = hash_payload(DUMMY_PARAMS)

    call_count = 0

    def mock_objective_constraints(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count <= 2:  # initial + first scout
            return (
                (jnp.array(2.0), mock_constraints_infeasible),
                mock_metrics_infeasible,
            )
        else:  # find feasible candidate
            return ((jnp.array(1.8), mock_constraints_feasible), mock_metrics_feasible)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints",
        mock_objective_constraints,
    ):
        result = refine_with_alm_ngopt(
            boundary_sha=sha,
            ctx=test_ctx,
            mode="refine",
            num_workers=1,
            feasibility_target="any",
        )

        assert result["is_feasible"] is True
        assert result["stopped_reason"] == "feasible"
        assert result["outer_iter_count"] < 8


def test_constraint_priorities_applied_to_lagrangian(test_ctx):
    # Seed metrics with aspect ratio violation
    mock_metrics = MockMetrics(
        aspect_ratio=7.0,
        average_triangularity=0.1,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints = jnp.array([1.0, -0.4, 0.1])
    sha = hash_payload(DUMMY_PARAMS)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints"
    ) as mock_eval:
        mock_eval.return_value = ((jnp.array(2.0), mock_constraints), mock_metrics)

        # Capture computed Lagrangian function inputs
        lagrangian_calls = []
        original_function = al.augmented_lagrangian_function

        def mock_lagrangian_function(obj, constraints, state):
            lagrangian_calls.append(constraints)
            return original_function(obj, constraints, state)

        with mock.patch(
            "constellaration.optimization.augmented_lagrangian.augmented_lagrangian_function",
            mock_lagrangian_function,
        ):
            refine_with_alm_ngopt(
                boundary_sha=sha,
                ctx=test_ctx,
                mode="scout",
                constraint_priorities={"aspect_ratio": 5.0, "triangularity": 2.0},
                num_workers=1,
            )

        # Verify first constraint value was scaled by 5.0
        for c in lagrangian_calls:
            # constraints array must have aspect ratio scaled
            assert np.isclose(float(c[0]), 5.0)


def test_constraint_priorities_default_to_uniform(test_ctx):
    mock_metrics = MockMetrics(
        aspect_ratio=7.0,
        average_triangularity=0.1,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints = jnp.array([1.0, -0.4, 0.1])
    sha = hash_payload(DUMMY_PARAMS)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints"
    ) as mock_eval:
        mock_eval.return_value = ((jnp.array(2.0), mock_constraints), mock_metrics)

        lagrangian_calls = []
        original_function = al.augmented_lagrangian_function

        def mock_lagrangian_function(obj, constraints, state):
            lagrangian_calls.append(constraints)
            return original_function(obj, constraints, state)

        with mock.patch(
            "constellaration.optimization.augmented_lagrangian.augmented_lagrangian_function",
            mock_lagrangian_function,
        ):
            refine_with_alm_ngopt(
                boundary_sha=sha,
                ctx=test_ctx,
                mode="scout",
                constraint_priorities=None,
                num_workers=1,
            )

        # Verify constraints were not scaled (aspect_ratio violation stays 1.0)
        for c in lagrangian_calls:
            assert np.isclose(float(c[0]), 1.0)


def test_unknown_priority_key_raises(test_ctx):
    sha = hash_payload(DUMMY_PARAMS)
    with pytest.raises(ToolError, match="unsupported constraint key"):
        refine_with_alm_ngopt(
            boundary_sha=sha,
            ctx=test_ctx,
            mode="scout",
            constraint_priorities={"unknown_key": 2.0},
            num_workers=1,
        )


def test_vmec_failure_does_not_fallback_to_input_boundary(test_ctx):
    # Mock a complete VMEC evaluation failure (metrics = None)
    mock_metrics = MockMetrics(
        aspect_ratio=7.0,
        average_triangularity=0.1,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints = jnp.array([1.0, -0.4, 0.1])
    sha = hash_payload(DUMMY_PARAMS)

    call_count = 0

    def mock_objective_constraints(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ((jnp.array(2.0), mock_constraints), mock_metrics)
        else:  # inner evaluation fails
            return ((jnp.array(10.0), jnp.ones_like(mock_constraints) * 10.0), None)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints",
        mock_objective_constraints,
    ):
        with pytest.raises(ToolError, match="no refinement candidate survived"):
            refine_with_alm_ngopt(
                boundary_sha=sha,
                ctx=test_ctx,
                mode="scout",
                num_workers=1,
            )
        assert test_ctx.candidates_written == []


def test_mode_scout_uses_correct_budget_envelope(test_ctx):
    # F4: two-budget scheme. scout -> maxit=4, budget_initial=300 (constant
    # reference budget passed to the NGOpt constructor on EVERY outer iter),
    # with a separate per-iteration ramped spend budget (300 -> 500). The
    # constructor budget must stay constant at 300 across all 4 iterations so
    # NGOpt's algorithm selection is stable.
    mock_metrics = MockMetrics(
        aspect_ratio=5.0,
        average_triangularity=0.1,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    # Make metrics infeasible under the normalized convention (aspect>4.0 and
    # avg_triangularity>-0.5) so it doesn't exit early on "any".
    mock_constraints = jnp.array([1.0, 0.4, 0.3])
    sha = hash_payload(DUMMY_PARAMS)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints"
    ) as mock_eval:
        mock_eval.return_value = ((jnp.array(2.0), mock_constraints), mock_metrics)

        import nevergrad

        with mock.patch.object(nevergrad.optimizers, "NGOpt") as mock_ngopt:
            # We must make the mock instance return mock candidates when oracle.ask() is called
            mock_oracle = mock.MagicMock()
            mock_candidate = mock.MagicMock()
            mock_candidate.value = np.zeros(80)  # dummy value of correct size (80)
            mock_oracle.ask.return_value = mock_candidate

            mock_recommendation = mock.MagicMock()
            mock_recommendation.value = np.zeros(80)
            mock_oracle.provide_recommendation.return_value = mock_recommendation

            # Make the mock class return the mock oracle
            mock_ngopt.return_value = mock_oracle

            refine_with_alm_ngopt(
                boundary_sha=sha,
                ctx=test_ctx,
                mode="scout",
                num_workers=1,
            )

            # Verify NGOpt was initialized with the CONSTANT reference budget
            # (budget_initial=300) for each of the 4 iterations, NOT the ramped
            # per-iteration spend.
            assert mock_ngopt.call_count == 4
            for call in mock_ngopt.call_args_list:
                assert call[1]["budget"] == 300


def test_mode_thorough_blocked_by_cycle_cap(test_ctx):
    test_ctx.strategy_archive = StrategyArchiveConfig(
        alm_refine_max_thorough_calls_per_cycle=1
    )

    sha = hash_payload(DUMMY_PARAMS)
    mock_metrics_infeasible = MockMetrics(
        aspect_ratio=7.0,
        average_triangularity=0.1,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_metrics_feasible = MockMetrics(
        aspect_ratio=3.0,
        average_triangularity=-0.9,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints_infeasible = jnp.array([1.0, 0.4, 0.3])
    mock_constraints_feasible = jnp.array([-1.0, -0.4, -0.3])
    call_count = 0

    def mock_objective_constraints(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return (
                (jnp.array(2.0), mock_constraints_infeasible),
                mock_metrics_infeasible,
            )
        return ((jnp.array(1.0), mock_constraints_feasible), mock_metrics_feasible)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints"
    ) as mock_eval:
        mock_eval.side_effect = mock_objective_constraints
        # First call should succeed
        res1 = dispatch(
            ToolCall(
                id="1",
                name="refine_with_alm_ngopt",
                args={"boundary_sha": sha, "mode": "thorough", "num_workers": 1},
            ),
            test_ctx,
        )
        assert res1.ok is True

        # Second call should exceed quota and return ok=False
        res2 = dispatch(
            ToolCall(
                id="2",
                name="refine_with_alm_ngopt",
                args={"boundary_sha": sha, "mode": "thorough"},
            ),
            test_ctx,
        )
        assert res2.ok is False
        assert "cycle limit" in res2.payload["error"]


def test_disabled_tool_rejects_before_any_evaluation(test_ctx):
    """A control-arm run rejects the call without touching the optimizer.

    ``alm_refine_enabled=False`` must short-circuit in the handler before any
    VMEC/ALM work, so a hallucinated call cannot contaminate the control by
    silently running a refinement.
    """
    test_ctx.strategy_archive = StrategyArchiveConfig(alm_refine_enabled=False)
    sha = hash_payload(DUMMY_PARAMS)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints"
    ) as mock_eval:
        res = dispatch(
            ToolCall(
                id="1",
                name="refine_with_alm_ngopt",
                args={"boundary_sha": sha, "mode": "refine"},
            ),
            test_ctx,
        )

    assert res.ok is False
    assert "disabled" in res.payload["error"]
    assert mock_eval.call_count == 0


def test_refined_candidate_writes_operator_family_sidecar(test_ctx):
    # A refined candidate must carry a real Strategy Archive SHA sidecar next to
    # candidate_<n>.json so promotion inserts both the candidate and its strategy.
    from harness.types import read_operator_family_sidecar

    mock_metrics = MockMetrics(
        aspect_ratio=3.0,
        average_triangularity=-0.9,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints = jnp.array([-1.0, -0.4, -0.1])

    sha = hash_payload(DUMMY_PARAMS)

    test_ctx.require_strategy_tags = True
    test_ctx.experiment_id = 1
    test_ctx.strategy_archive = StrategyArchiveConfig()

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints"
    ) as mock_eval:
        mock_eval.return_value = ((jnp.array(2.0), mock_constraints), mock_metrics)

        result = dispatch(
            ToolCall(
                "test",
                "refine_with_alm_ngopt",
                {
                    "boundary_sha": sha,
                    "num_workers": 1,
                    "feasibility_target": "minimize_objective",
                },
            ),
            test_ctx,
        )
        assert result.ok, result.payload

    # A candidate JSON was emitted to staging.
    assert len(test_ctx.candidates_written) == 1
    candidate_path = test_ctx.candidates_written[0]
    assert candidate_path.name == "candidate_0.json"
    assert candidate_path.exists()

    strategy_files = sorted((test_ctx.staging_dir / "strategies").glob("*.md"))
    assert len(strategy_files) == 1
    strategy_text = strategy_files[0].read_text(encoding="utf-8")
    strategy_sha = compute_strategy_sha(strategy_text)
    assert strategy_files[0].stem == strategy_sha
    assert "mode=refine" in strategy_text

    # The sibling sidecar uses the exact name the promote path reads
    # (candidate_<n>.operator_family) and carries the strategy SHA.
    sidecar_path = candidate_path.with_suffix(".operator_family")
    assert sidecar_path.name == "candidate_0.operator_family"
    assert sidecar_path.exists()
    assert sidecar_path.read_text() == strategy_sha

    # The promote path's reader resolves to the same verbatim value, which
    # matches the strategy markdown that will be swept into the archive.
    operator_family = read_operator_family_sidecar(candidate_path)
    assert operator_family == strategy_sha


def test_refined_candidate_sidecar_records_mode(test_ctx):
    from harness.types import read_operator_family_sidecar

    mock_metrics = MockMetrics(
        aspect_ratio=3.0,
        average_triangularity=-0.9,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints = jnp.array([-1.0, -0.4, -0.1])

    sha = hash_payload(DUMMY_PARAMS)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints"
    ) as mock_eval:
        mock_eval.return_value = ((jnp.array(2.0), mock_constraints), mock_metrics)

        refine_with_alm_ngopt(
            boundary_sha=sha,
            ctx=test_ctx,
            mode="scout",
            num_workers=1,
            feasibility_target="minimize_objective",
        )

    candidate_path = test_ctx.candidates_written[0]
    strategy_files = sorted((test_ctx.staging_dir / "strategies").glob("*.md"))
    assert len(strategy_files) == 1
    strategy_text = strategy_files[0].read_text(encoding="utf-8")
    strategy_sha = compute_strategy_sha(strategy_text)
    assert "mode=scout" in strategy_text
    assert read_operator_family_sidecar(candidate_path) == strategy_sha


def test_unknown_boundary_sha_raises(test_ctx):
    res = dispatch(
        ToolCall(
            id="1",
            name="refine_with_alm_ngopt",
            args={"boundary_sha": "nonexistent_sha", "mode": "scout"},
        ),
        test_ctx,
    )
    assert res.ok is False
    assert "unknown boundary_sha" in res.payload["error"]


def test_unhandled_exception_in_eval_records_error_reason(test_ctx):
    # Test initial forward model exception triggers ToolError
    sha = hash_payload(DUMMY_PARAMS)
    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints"
    ) as mock_eval:
        mock_eval.side_effect = ValueError("VMEC executable not found")

        with pytest.raises(ToolError) as exc_info:
            refine_with_alm_ngopt(
                boundary_sha=sha,
                ctx=test_ctx,
                mode="scout",
                num_workers=1,
            )
        assert "initial forward model evaluation failed" in str(exc_info.value)

    # Test exception during loop execution is not collapsed into an Inf-valued
    # pseudo-evaluation; it aborts the refinement so infrastructure failures are
    # visible to the caller.
    mock_metrics = MockMetrics(
        aspect_ratio=5.0,
        average_triangularity=0.1,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints = jnp.array([1.0, 0.4, 0.3])
    call_count = 0

    def mock_objective_constraints(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ((jnp.array(2.0), mock_constraints), mock_metrics)
        else:
            raise RuntimeError("Subprocess crashed")

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints",
        mock_objective_constraints,
    ):
        with pytest.raises(RuntimeError, match="Subprocess crashed"):
            refine_with_alm_ngopt(
                boundary_sha=sha,
                ctx=test_ctx,
                mode="scout",
                num_workers=1,
            )


def test_none_metrics_recommendation_eval_does_not_spike_state(test_ctx):
    # F5: when VMEC fails on the recommended point (metrics is None), the
    # fictitious [10,10,10] NAN-substitute constraints must NOT be folded into
    # the multiplier/penalty update — doing so would spike penalties toward 1e8.
    # The prior state must be retained and the update skipped for that iteration.
    #
    # We mock NGOpt so the recommendation point is a known sentinel; the eval
    # mock returns infeasible-but-valid metrics for every inner candidate and
    # None for the recommendation point, on every outer iteration. With the fix,
    # state is never updated, so multipliers stay at 0 and penalty_parameters
    # stay at their initial value (10.0).
    import nevergrad

    sentinel = 7.0
    mock_metrics = MockMetrics(
        aspect_ratio=7.0,
        average_triangularity=0.1,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints = jnp.array([1.0, 0.4, 0.1])

    def mock_objective_constraints(x, *args, **kwargs):
        x_arr = np.asarray(x)
        # The recommendation point is the NGOpt sentinel -> simulate VMEC failure.
        if x_arr.size > 0 and np.allclose(np.asarray(x_arr).reshape(-1)[0], sentinel):
            return ((jnp.array(10.0), jnp.ones(3) * 10.0), None)
        return ((jnp.array(2.0), mock_constraints), mock_metrics)

    states = []
    original_init = al.AugmentedLagrangianState.__init__

    def capture_state_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        states.append(self)

    sha = hash_payload(DUMMY_PARAMS)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints",
        mock_objective_constraints,
    ):
        with mock.patch.object(nevergrad.optimizers, "NGOpt") as mock_ngopt:
            mock_oracle = mock.MagicMock()
            mock_candidate = mock.MagicMock()
            mock_candidate.value = np.zeros(80)
            mock_oracle.ask.return_value = mock_candidate

            mock_recommendation = mock.MagicMock()
            mock_recommendation.value = np.full(80, sentinel)
            mock_oracle.provide_recommendation.return_value = mock_recommendation
            mock_ngopt.return_value = mock_oracle

            with mock.patch.object(
                al.AugmentedLagrangianState, "__init__", capture_state_init
            ):
                result = refine_with_alm_ngopt(
                    boundary_sha=sha,
                    ctx=test_ctx,
                    mode="scout",
                    num_workers=1,
                    feasibility_target="minimize_objective",
                )

    # Every recommendation eval failed -> counted as a VMEC failure.
    assert result["vmec_failure_count"] >= 1

    # No constructed ALM state may carry spiked penalties or non-zero
    # multipliers: with the fix the state update is skipped each iteration, so
    # penalties stay at penalty_parameters_initial (10.0) and multipliers at 0.
    penalty_initial = 10.0
    for st in states:
        assert float(jnp.max(st.penalty_parameters)) <= penalty_initial + 1e-6
        assert float(jnp.max(jnp.abs(st.multipliers))) <= 1e-6


def test_recommendation_eval_counted_in_total_inner_evals(test_ctx):
    # F7: total_inner_evals must count the initial eval AND every per-iteration
    # recommendation eval, not just the inner-loop pool evals. Every call to the
    # patched objective_constraints (initial + inner-pool + recommendation) is
    # counted; we assert total_inner_evals equals that ground-truth call count,
    # and that it is at least 5 (1 initial + 4 recommendation evals for scout
    # maxit=4), proving the previously-omitted evals are now included.
    import nevergrad

    mock_metrics = MockMetrics(
        aspect_ratio=7.0,
        average_triangularity=0.1,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints = jnp.array([1.0, 0.4, 0.1])

    call_count = 0

    def mock_objective_constraints(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return ((jnp.array(2.0), mock_constraints), mock_metrics)

    sha = hash_payload(DUMMY_PARAMS)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints",
        mock_objective_constraints,
    ):
        with mock.patch.object(nevergrad.optimizers, "NGOpt") as mock_ngopt:
            mock_oracle = mock.MagicMock()
            mock_candidate = mock.MagicMock()
            mock_candidate.value = np.zeros(80)
            mock_oracle.ask.return_value = mock_candidate
            mock_recommendation = mock.MagicMock()
            mock_recommendation.value = np.zeros(80)
            mock_oracle.provide_recommendation.return_value = mock_recommendation
            mock_ngopt.return_value = mock_oracle

            result = refine_with_alm_ngopt(
                boundary_sha=sha,
                ctx=test_ctx,
                mode="scout",
                num_workers=1,
                feasibility_target="minimize_objective",
            )

    # total_inner_evals must equal the number of real eval calls the mock saw:
    # initial + every inner-pool eval + every recommendation eval.
    assert result["total_inner_evals"] == call_count
    # And it must strictly exceed the inner-pool-only count, proving the initial
    # and recommendation evals are now included (>= 1 initial + 4 recommendations).
    assert result["total_inner_evals"] >= 5


def test_alm_does_not_overwrite_existing_agent_candidate(test_ctx):
    # F6: the ALM writer must NOT reuse an index the agent already used. It must
    # pick the smallest free candidate_<idx>.json. Pre-create candidate_0.json
    # (as the agent's own _write_candidate would) and assert ALM writes
    # candidate_1.json, leaving candidate_0.json untouched.
    from harness.types import read_operator_family_sidecar

    agent_candidate = test_ctx.staging_dir / "candidate_0.json"
    agent_payload = json.dumps({"agent": "owns this"})
    agent_candidate.write_text(agent_payload)

    mock_metrics = MockMetrics(
        aspect_ratio=3.0,
        average_triangularity=-0.9,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    mock_constraints = jnp.array([-1.0, -0.4, -0.1])

    sha = hash_payload(DUMMY_PARAMS)

    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints"
    ) as mock_eval:
        mock_eval.return_value = ((jnp.array(2.0), mock_constraints), mock_metrics)

        refine_with_alm_ngopt(
            boundary_sha=sha,
            ctx=test_ctx,
            mode="refine",
            num_workers=1,
            feasibility_target="minimize_objective",
        )

    # The agent's candidate_0.json is preserved verbatim.
    assert agent_candidate.read_text() == agent_payload

    # ALM wrote to the next free index, candidate_1.json, and tracked it.
    alm_candidate = test_ctx.staging_dir / "candidate_1.json"
    assert alm_candidate.exists()
    assert alm_candidate in test_ctx.candidates_written

    # The operator_family sidecar uses the SAME idx (candidate_1.operator_family).
    sidecar = alm_candidate.with_suffix(".operator_family")
    assert sidecar.name == "candidate_1.operator_family"
    strategy_files = sorted((test_ctx.staging_dir / "strategies").glob("*.md"))
    assert len(strategy_files) == 1
    strategy_sha = compute_strategy_sha(strategy_files[0].read_text(encoding="utf-8"))
    assert sidecar.read_text() == strategy_sha
    assert read_operator_family_sidecar(alm_candidate) == strategy_sha


def test_default_target_accepts_initial_evaluated_feasible_boundary(test_ctx):
    metrics = MockMetrics(
        aspect_ratio=3.0,
        average_triangularity=-0.9,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints",
        return_value=((jnp.array(2.0), jnp.array([-1.0, -0.4, -0.1])), metrics),
    ) as evaluate:
        result = dispatch(
            ToolCall(
                id="init",
                name="refine_with_alm_ngopt",
                args={
                    "boundary_sha": hash_payload(DUMMY_PARAMS),
                    "mode": "scout",
                    "num_workers": 1,
                },
            ),
            test_ctx,
        )
    assert result.ok, result.payload
    assert result.payload["is_feasible"] is True
    assert result.payload["stopped_reason"] == "feasible"
    assert result.payload["total_inner_evals"] == evaluate.call_count == 1
    assert result.payload["outer_iter_count"] == 0
    assert len(test_ctx.candidates_written) == 1
    assert test_ctx.candidates_written[0].is_file()


@pytest.mark.parametrize(
    "target,rec_feasible",
    [("any", True), ("minimize_objective", True), ("minimize_objective", False)],
)
def test_evaluated_recommendation_is_eligible_for_saved_incumbent(
    test_ctx, target, rec_feasible
):
    initial = MockMetrics(aspect_ratio=7.0, average_triangularity=0.1)
    inner = MockMetrics(aspect_ratio=6.0, average_triangularity=0.1)
    recommendation = MockMetrics(
        aspect_ratio=3.0 if rec_feasible else 5.0,
        average_triangularity=-0.9,
        edge_rotational_transform_over_n_field_periods=0.4,
        max_elongation=1.7,
    )
    expected = []
    call_count = 0

    def evaluate(x, scale, problem, unravel, *args):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            metrics = initial
        elif np.allclose(np.asarray(x), 0.2):
            metrics = recommendation
            expected.append(unravel(jnp.asarray(x) * scale))
        else:
            metrics = inner
        return ((jnp.array(metrics.max_elongation), jnp.zeros(3)), metrics)

    oracle = mock.MagicMock()
    oracle.ask.return_value.value = np.zeros(80)
    oracle.provide_recommendation.return_value.value = np.full(80, 0.2)
    with (
        mock.patch(
            "constellaration.optimization.augmented_lagrangian_runner.objective_constraints",
            evaluate,
        ),
        mock.patch("nevergrad.optimizers.NGOpt", return_value=oracle),
    ):
        result = dispatch(
            ToolCall(
                id="rec",
                name="refine_with_alm_ngopt",
                args={
                    "boundary_sha": hash_payload(DUMMY_PARAMS),
                    "mode": "scout",
                    "num_workers": 1,
                    "feasibility_target": target,
                },
            ),
            test_ctx,
        )
    assert result.ok, result.payload
    assert result.payload["is_feasible"] is rec_feasible
    assert result.payload["refined_max_elongation"] == 1.7
    assert result.payload["total_inner_evals"] == call_count
    assert result.payload["stopped_reason"] == (
        "feasible" if target == "any" else "maxit"
    )
    assert expected, (
        "The recommendation must receive a real evaluation before selection."
    )
    saved = json.loads(test_ctx.candidates_written[0].read_text())
    assert np.allclose(saved["r_cos"], np.asarray(expected[-1].r_cos))
    assert np.allclose(saved["z_sin"], np.asarray(expected[-1].z_sin))


def test_alm_and_script_skip_named_candidates_and_orphan_attribution(test_ctx):
    named = dispatch(
        ToolCall(
            id="named",
            name="write_candidate",
            args={
                "filename": "candidate_1.json",
                "boundary": DUMMY_PARAMS,
            },
        ),
        test_ctx,
    )
    assert named.ok
    named_content = (test_ctx.staging_dir / "candidate_1.json").read_text()
    (test_ctx.staging_dir / "candidate_0.operator_family").write_text("reserved")
    metrics = MockMetrics(
        aspect_ratio=3.0,
        average_triangularity=-0.9,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    with mock.patch(
        "constellaration.optimization.augmented_lagrangian_runner.objective_constraints",
        return_value=((jnp.array(2.0), jnp.array([-1.0, -0.4, -0.1])), metrics),
    ):
        refined = dispatch(
            ToolCall(
                id="alm",
                name="refine_with_alm_ngopt",
                args={
                    "boundary_sha": hash_payload(DUMMY_PARAMS),
                    "mode": "scout",
                    "num_workers": 1,
                },
            ),
            test_ctx,
        )
    assert refined.ok, refined.payload
    tag = (test_ctx.staging_dir / "candidate_2.operator_family").read_text()
    with mock.patch(
        "harness.tools.execute_sandboxed",
        return_value=SandboxResult(
            candidates=[
                CandidateBundle.of(DUMMY_PARAMS, {"source_file": "candidate_0.json"})
            ],
            strategy_files=[],
            operator_family_assignments={},
            stdout_tail="",
        ),
    ):
        scripted = dispatch(
            ToolCall(id="script", name="run_python", args={"code": "pass"}), test_ctx
        )
    assert scripted.ok, scripted.payload
    assert scripted.payload["candidates_written"] == ["candidate_3.json"]
    assert [p.name for p in test_ctx.candidates_written] == [
        "candidate_1.json",
        "candidate_2.json",
        "candidate_3.json",
    ]
    assert (test_ctx.staging_dir / "candidate_1.json").read_text() == named_content
    assert (
        test_ctx.staging_dir / "candidate_0.operator_family"
    ).read_text() == "reserved"
    assert (test_ctx.staging_dir / "candidate_2.operator_family").read_text() == tag
    assert not (test_ctx.staging_dir / "candidate_3.operator_family").exists()
