"""Budgeted in-cycle VMEC probe for screening candidate boundaries.

:func:`evaluate_boundary` runs ONE ``forward_model`` evaluation at a
caller-chosen fidelity and returns the same
``{metrics, violations, feasibility, is_feasible}`` shape the official
worker records — but at low fidelity the numbers are a SCREEN, not ground
truth: they can diverge from the high-fidelity worker metric the promoted
candidate is later scored on (the ``alm_refine.py`` fidelity-match comment
is the precedent for why divergence matters).

The low-fidelity preset is ``very_low_fidelity``: the P4 sub-task-1
benchmark showed it converges on every dataset seed at ~2x the speed of
``low_fidelity`` with matching ``max_elongation`` — see the plan's Open
Questions. The public API stays ``fidelity="low"|"high"``; only the
internal VMEC preset name is fixed here.
"""

from __future__ import annotations

import math
from typing import Any, Final, Literal

from ai_scientist.problem_profiles import get_problem_profile
from constellaration import forward_model, problems
from constellaration.geometry import surface_rz_fourier
from constellaration.mhd import vmec_settings as vmec_settings_module

from harness.tools import ToolContext, ToolError

# The "low" fidelity mode maps onto this VMEC preset. Chosen by the P4
# sub-task-1 benchmark (cheapest preset that still converges on dataset
# seeds); the tool's public fidelity remains "low"/"high".
_LOW_FIDELITY_PRESET: Final[str] = "very_low_fidelity"


def _problem_instance(problem: str) -> problems._Problem:
    if problem == "p1":
        return problems.GeometricalProblem()
    if problem == "p2":
        return problems.SimpleToBuildQIStellarator()
    if problem == "p3":
        return problems.MHDStableQIStellarator()
    raise ToolError(f"unsupported problem: {problem!r}")


def evaluate_boundary(
    boundary: dict,
    ctx: ToolContext,
    fidelity: Literal["low", "high"] = "low",
) -> dict[str, Any]:
    """Screen one boundary with a real (lower-fidelity) VMEC evaluation.

    ``boundary`` is a plain candidate dict (NOT a committed ``boundary_sha``
    — that is the difference from ``refine_with_alm_ngopt``). Returns
    ``{metrics, violations, feasibility, is_feasible, error, fidelity}``.
    A VMEC failure is an EXPECTED, informative outcome for a screening
    probe, so it returns a structured ``error`` payload rather than raising
    ``ToolError`` (which means the tool was called wrong).
    """
    problem_instance = _problem_instance(ctx.problem)

    try:
        surface = surface_rz_fourier.SurfaceRZFourier.model_validate(boundary)
    except Exception as exc:
        raise ToolError(f"failed to parse boundary: {exc}") from None

    # Match each problem's own evaluate() branching: QI problems compute the
    # full metric set, geometric-only problems skip QI. Then override ONLY
    # the VMEC preset to the cheap probe fidelity (or high_fidelity), leaving
    # the QI/boozer/turbulent settings the branch chose.
    if problem_instance._does_it_require_qi:
        settings = forward_model.ConstellarationSettings.default_high_fidelity()
    else:
        settings = forward_model.ConstellarationSettings.default_high_fidelity_skip_qi()
    preset = _LOW_FIDELITY_PRESET if fidelity == "low" else "high_fidelity"
    settings = settings.model_copy(
        update={
            "vmec_preset_settings": vmec_settings_module.VmecPresetSettings(
                fidelity=preset,
            )
        }
    )

    try:
        metrics, _equilibrium = forward_model.forward_model(surface, settings=settings)
    except Exception as exc:
        return {
            "metrics": None,
            "violations": None,
            "feasibility": None,
            "is_feasible": False,
            "error": str(exc),
            "fidelity": fidelity,
        }

    problem_profile = get_problem_profile(ctx.problem)
    feasibility = problem_instance.compute_feasibility(metrics)
    is_feasible = problem_instance.is_feasible(metrics)
    violation_values = list(
        problem_instance._normalized_constraint_violations(metrics).tolist()
    )
    constraint_names = list(problem_profile.allowed_constraint_names())
    if len(violation_values) != len(constraint_names):
        raise ToolError(
            "constraint count mismatch between profile and evaluator: "
            f"{len(constraint_names)} != {len(violation_values)}"
        )
    violations = {
        name: float(value) for name, value in zip(constraint_names, violation_values)
    }

    qi = metrics.qi
    log10_qi = math.log10(float(qi)) if qi is not None and qi > 0 else None
    flux = metrics.flux_compression_in_regions_of_bad_curvature

    return {
        "metrics": {
            "aspect_ratio": float(metrics.aspect_ratio),
            "lgradB": float(metrics.minimum_normalized_magnetic_gradient_scale_length),
            "iota_edge": float(metrics.edge_rotational_transform_over_n_field_periods),
            "qi": float(qi) if qi is not None else None,
            "log10_qi": float(log10_qi) if log10_qi is not None else None,
            "mirror": float(metrics.edge_magnetic_mirror_ratio),
            "flux_compression": float(flux) if flux is not None else None,
            "vacuum_well": float(metrics.vacuum_well),
            "max_elongation": float(metrics.max_elongation),
            "average_triangularity": float(metrics.average_triangularity),
        },
        "violations": violations,
        "feasibility": float(feasibility),
        "is_feasible": bool(is_feasible),
        "error": None,
        "fidelity": fidelity,
    }
