"""Tests for the evaluate_boundary in-cycle VMEC probe (P4).

The real ``forward_model`` is mocked everywhere here — these tests pin the
tool's payload shape, budget enforcement, gating, and failure handling, not
VMEC physics (which the sub-task-1 benchmark exercised live).
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from harness.eval_probe import evaluate_boundary
from harness.strategy_config import StrategyArchiveConfig
from harness.tools import ToolCall, ToolContext, ToolError, dispatch

_FORWARD_MODEL = "harness.eval_probe.forward_model.forward_model"

# Stellarator-symmetric boundary that passes SurfaceRZFourier.model_validate
# (the middle column is n=0; m=0,n<0 entries are zero).
VALID_BOUNDARY = {
    "r_cos": [
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.1, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    "z_sin": [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.1, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}


class MockMetrics:
    """Carries every attribute the probe reads across p1/p2/p3."""

    def __init__(
        self,
        *,
        aspect_ratio: float = 5.0,
        max_elongation: float = 2.5,
        average_triangularity: float = -0.6,
        edge_rotational_transform_over_n_field_periods: float = 0.3,
        minimum_normalized_magnetic_gradient_scale_length: float = 6.0,
        edge_magnetic_mirror_ratio: float = 0.1,
        vacuum_well: float = 0.05,
        qi: float | None = 1e-5,
        flux_compression_in_regions_of_bad_curvature: float | None = 0.8,
    ) -> None:
        self.aspect_ratio = aspect_ratio
        self.max_elongation = max_elongation
        self.average_triangularity = average_triangularity
        self.edge_rotational_transform_over_n_field_periods = (
            edge_rotational_transform_over_n_field_periods
        )
        self.minimum_normalized_magnetic_gradient_scale_length = (
            minimum_normalized_magnetic_gradient_scale_length
        )
        self.edge_magnetic_mirror_ratio = edge_magnetic_mirror_ratio
        self.vacuum_well = vacuum_well
        self.qi = qi
        self.flux_compression_in_regions_of_bad_curvature = (
            flux_compression_in_regions_of_bad_curvature
        )


def _ctx(
    tmp_path: Path,
    *,
    problem: str = "p1",
    strategy_archive: StrategyArchiveConfig | None = None,
) -> ToolContext:
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    staging = run_dir / "staging"
    staging.mkdir(exist_ok=True)
    return ToolContext(
        run_dir=run_dir,
        staging_dir=staging,
        db_path=run_dir / "wm.sqlite",
        problem=problem,
        strategy_archive=strategy_archive,
    )


# ---------------------------------------------------------------------------
# Direct evaluate_boundary payload shape
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("real_constellaration")
def test_payload_shape_p1(tmp_path):
    ctx = _ctx(tmp_path, problem="p1")
    with mock.patch(_FORWARD_MODEL, return_value=(MockMetrics(), None)):
        payload = evaluate_boundary(VALID_BOUNDARY, ctx, fidelity="low")

    assert set(payload) == {
        "metrics",
        "violations",
        "feasibility",
        "is_feasible",
        "error",
        "fidelity",
    }
    assert payload["error"] is None
    assert payload["fidelity"] == "low"
    assert isinstance(payload["feasibility"], float)
    assert isinstance(payload["is_feasible"], bool)
    # p1 constraint names (order from the problem profile).
    assert set(payload["violations"]) == {
        "aspect_ratio",
        "average_triangularity",
        "iota_edge",
    }
    assert set(payload["metrics"]) == {
        "aspect_ratio",
        "lgradB",
        "iota_edge",
        "qi",
        "log10_qi",
        "mirror",
        "flux_compression",
        "vacuum_well",
        "max_elongation",
        "average_triangularity",
    }


@pytest.mark.usefixtures("real_constellaration")
def test_payload_high_fidelity_selects_high_preset(tmp_path):
    ctx = _ctx(tmp_path, problem="p1")
    with mock.patch(_FORWARD_MODEL, return_value=(MockMetrics(), None)) as fm:
        payload = evaluate_boundary(VALID_BOUNDARY, ctx, fidelity="high")

    assert payload["fidelity"] == "high"
    settings = fm.call_args.kwargs["settings"]
    assert settings.vmec_preset_settings.fidelity == "high_fidelity"


@pytest.mark.usefixtures("real_constellaration")
def test_low_fidelity_uses_cheap_preset(tmp_path):
    from harness.eval_probe import _LOW_FIDELITY_PRESET

    ctx = _ctx(tmp_path, problem="p1")
    with mock.patch(_FORWARD_MODEL, return_value=(MockMetrics(), None)) as fm:
        evaluate_boundary(VALID_BOUNDARY, ctx, fidelity="low")

    settings = fm.call_args.kwargs["settings"]
    assert settings.vmec_preset_settings.fidelity == _LOW_FIDELITY_PRESET
    assert _LOW_FIDELITY_PRESET == "very_low_fidelity"


@pytest.mark.usefixtures("real_constellaration")
def test_payload_shape_p2_has_qi_violations(tmp_path):
    ctx = _ctx(tmp_path, problem="p2")
    with mock.patch(_FORWARD_MODEL, return_value=(MockMetrics(), None)):
        payload = evaluate_boundary(VALID_BOUNDARY, ctx, fidelity="low")

    assert set(payload["violations"]) == {
        "aspect_ratio",
        "iota_edge",
        "log10_qi",
        "mirror",
        "max_elongation",
    }
    assert payload["metrics"]["log10_qi"] is not None


@pytest.mark.usefixtures("real_constellaration")
def test_payload_shape_p3_has_flux_and_vacuum_violations(tmp_path):
    ctx = _ctx(tmp_path, problem="p3")
    with mock.patch(_FORWARD_MODEL, return_value=(MockMetrics(), None)):
        payload = evaluate_boundary(VALID_BOUNDARY, ctx, fidelity="low")

    assert set(payload["violations"]) == {
        "iota",
        "log10_qi",
        "mirror",
        "flux",
        "vacuum",
    }


@pytest.mark.usefixtures("real_constellaration")
def test_feasible_metrics_report_is_feasible_true(tmp_path):
    # p1 feasibility: aspect<=4.0, avg_triangularity<=-0.5, iota_edge>=0.3.
    ctx = _ctx(tmp_path, problem="p1")
    feasible = MockMetrics(
        aspect_ratio=3.5,
        average_triangularity=-0.9,
        edge_rotational_transform_over_n_field_periods=0.4,
    )
    with mock.patch(_FORWARD_MODEL, return_value=(feasible, None)):
        payload = evaluate_boundary(VALID_BOUNDARY, ctx, fidelity="low")

    assert payload["is_feasible"] is True
    assert payload["feasibility"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


def test_vmec_failure_returns_structured_payload_not_raise(tmp_path):
    ctx = _ctx(tmp_path, problem="p1")
    with mock.patch(_FORWARD_MODEL, side_effect=RuntimeError("VMEC did not converge")):
        payload = evaluate_boundary(VALID_BOUNDARY, ctx, fidelity="low")

    assert payload["error"] == "VMEC did not converge"
    assert payload["metrics"] is None
    assert payload["violations"] is None
    assert payload["feasibility"] is None
    assert payload["is_feasible"] is False
    assert payload["fidelity"] == "low"


@pytest.mark.usefixtures("real_constellaration")
def test_bad_geometry_raises_tool_error(tmp_path):
    ctx = _ctx(tmp_path, problem="p1")
    with pytest.raises(ToolError, match="failed to parse boundary"):
        evaluate_boundary({"r_cos": "not a matrix"}, ctx, fidelity="low")


def test_unsupported_problem_raises_tool_error(tmp_path):
    ctx = _ctx(tmp_path, problem="p9")
    with pytest.raises(ToolError, match="unsupported problem"):
        evaluate_boundary(VALID_BOUNDARY, ctx, fidelity="low")


# ---------------------------------------------------------------------------
# Handler gating + budgets (dispatch path)
# ---------------------------------------------------------------------------


def _probe_call(fidelity: str = "low") -> ToolCall:
    return ToolCall(
        id="c-0-0",
        name="evaluate_boundary",
        args={"boundary": VALID_BOUNDARY, "fidelity": fidelity},
    )


def test_disabled_run_rejects_before_any_evaluation(tmp_path):
    ctx = _ctx(
        tmp_path, strategy_archive=StrategyArchiveConfig(eval_probe_enabled=False)
    )
    with mock.patch(_FORWARD_MODEL) as fm:
        result = dispatch(_probe_call(), ctx)

    assert result.ok is False
    assert "disabled" in result.payload["error"]
    assert fm.call_count == 0


@pytest.mark.usefixtures("real_constellaration")
def test_low_budget_enforced_per_cycle(tmp_path):
    ctx = _ctx(
        tmp_path,
        strategy_archive=StrategyArchiveConfig(eval_probe_max_low_calls_per_cycle=2),
    )
    with mock.patch(_FORWARD_MODEL, return_value=(MockMetrics(), None)):
        assert dispatch(_probe_call("low"), ctx).ok is True
        assert dispatch(_probe_call("low"), ctx).ok is True
        rejected = dispatch(_probe_call("low"), ctx)

    assert rejected.ok is False
    assert "cycle limit" in rejected.payload["error"]
    assert ctx.eval_probe_calls["low"] == 2


@pytest.mark.usefixtures("real_constellaration")
def test_high_budget_independent_of_low(tmp_path):
    ctx = _ctx(
        tmp_path,
        strategy_archive=StrategyArchiveConfig(
            eval_probe_max_low_calls_per_cycle=10,
            eval_probe_max_high_calls_per_cycle=1,
        ),
    )
    with mock.patch(_FORWARD_MODEL, return_value=(MockMetrics(), None)):
        assert dispatch(_probe_call("high"), ctx).ok is True
        rejected_high = dispatch(_probe_call("high"), ctx)
        # A low-fidelity probe is still allowed: the counters do not interfere.
        allowed_low = dispatch(_probe_call("low"), ctx)

    assert rejected_high.ok is False
    assert "cycle limit" in rejected_high.payload["error"]
    assert allowed_low.ok is True
    assert ctx.eval_probe_calls == {"high": 1, "low": 1}


def test_invalid_fidelity_rejected(tmp_path):
    ctx = _ctx(tmp_path, strategy_archive=StrategyArchiveConfig())
    result = dispatch(
        ToolCall(
            id="c-0-0",
            name="evaluate_boundary",
            args={"boundary": VALID_BOUNDARY, "fidelity": "medium"},
        ),
        ctx,
    )
    assert result.ok is False
    assert "unsupported fidelity" in result.payload["error"]


def test_non_dict_boundary_rejected(tmp_path):
    ctx = _ctx(tmp_path, strategy_archive=StrategyArchiveConfig())
    result = dispatch(
        ToolCall(
            id="c-0-0",
            name="evaluate_boundary",
            args={"boundary": "not-a-dict"},
        ),
        ctx,
    )
    assert result.ok is False
    assert "boundary must be a JSON object" in result.payload["error"]
