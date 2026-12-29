"""Custom ALM-NGOpt outer loop refinement tool.

Re-implements the outer Augmented Lagrangian loop to enable:
1. Scaling constraints by priority weights (constraint_priorities).
2. Proper trust region shrinkage (bounds_reduction_factor bug fix).
3. Upstream's two-budget scheme: a CONSTANT reference budget for the NGOpt
   constructor (stable algorithm selection) plus a per-iteration ramped spend
   budget (budget_initial -> budget_max via budget_increment).
4. Early exit on first feasible candidate (feasibility_target="any").
5. Dual mode support (any vs minimize_objective).
6. Operational safety under VMEC failures.

Feasibility gates and reported feasibility numbers use the official
GeometricalProblem convention (problem.is_feasible / problem.compute_feasibility
on normalized constraint violations) so they match the governor's re-eval. The
raw constraint vector is still used for the augmented-Lagrangian math
(multipliers / penalties / weighted constraints).
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import sqlite3
import time
from concurrent import futures
from concurrent.futures.process import ProcessPoolExecutor as _ProcessPoolExecutor
from typing import Any, Literal

import jax.numpy as jnp
import nevergrad
import numpy as np

from ai_scientist.memory.repository import hash_payload
from constellaration import forward_model, problems
from constellaration.geometry import surface_rz_fourier as rz_fourier
from constellaration.mhd import vmec_settings as vmec_settings_module
from constellaration.optimization import augmented_lagrangian as al
from constellaration.optimization import augmented_lagrangian_runner as runner
from constellaration.utils import pytree
from harness.canonicalize import canonicalize_boundary
from harness.promote import compute_strategy_sha
from harness.proposal_helpers import stage_candidate
from harness.tools import ToolContext, ToolError, validate_proposal_strategy_tags

log = logging.getLogger(__name__)

NAN_TO_HIGH_VALUE = 10.0


def _alm_strategy_markdown(
    *,
    mode: str,
    input_sha: str,
    refined_sha: str,
    stopped_reason: str,
) -> str:
    summary = (
        f"ALM-NGOpt {mode} refinement of boundary {input_sha[:12]} "
        f"to {refined_sha[:12]}"
    )
    return (
        "---\n"
        f'summary: "{summary}"\n'
        "parents: []\n"
        'kind: "novel"\n'
        "---\n"
        f"Refined `{input_sha}` with `refine_with_alm_ngopt(mode={mode})`.\n\n"
        f"Stopped reason: `{stopped_reason}`.\n"
    )


def to_serializable(val: Any) -> Any:
    if isinstance(val, (np.ndarray, jnp.ndarray)):
        return val.tolist()
    if isinstance(val, dict):
        return {k: to_serializable(v) for k, v in val.items()}
    if isinstance(val, list):
        return [to_serializable(x) for x in val]
    return val


class FeasibleEarlyExit(Exception):
    """Raised when a candidate satisfies all constraints to trigger an early return."""

    def __init__(
        self,
        boundary: rz_fourier.SurfaceRZFourier,
        metrics: Any,
        iter_count: int,
        evals_count: int,
    ):
        self.boundary = boundary
        self.metrics = metrics
        self.iter_count = iter_count
        self.evals_count = evals_count


def refine_with_alm_ngopt(
    boundary_sha: str,
    ctx: ToolContext,
    mode: Literal["scout", "refine", "thorough"] = "refine",
    constraint_priorities: dict[str, float] | None = None,
    feasibility_target: Literal["any", "minimize_objective"] = "any",
    num_workers: int | None = None,
) -> dict[str, Any]:
    """Refine a candidate using the Augmented Lagrangian Method with NGOpt.

    Re-implements the outer loop to support priorities, early exit, and bug fixes.
    """
    t_start = time.time()

    # 1. Fetch the starting candidate from DB
    conn = sqlite3.connect(str(ctx.db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT params_json, problem FROM candidates WHERE design_hash = ?",
            (boundary_sha,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        raise ToolError(f"unknown boundary_sha: {boundary_sha}")

    problem_name = str(row["problem"]).strip().lower()
    if problem_name != "p1":
        raise ToolError("only Problem 1 (p1) is supported currently")

    # 2. Validate constraint priority keys
    weights = np.ones(3, dtype=np.float32)
    if constraint_priorities is not None:
        for key, w in constraint_priorities.items():
            if key == "aspect_ratio":
                weights[0] = w
            elif key == "triangularity":
                weights[1] = w
            elif key == "iota_edge":
                weights[2] = w
            else:
                raise ToolError(f"unsupported constraint key: {key}")

    # 3. Setup parameters based on mode (F4: two-budget scheme).
    #
    # Upstream's augmented_lagrangian_runner.run() uses TWO distinct budgets:
    #   * a CONSTANT reference budget passed to the NGOpt constructor
    #     (`budget=budget_initial`) so Nevergrad's algorithm selection is fixed
    #     across all outer iterations, and
    #   * a per-iteration `rest_budget` that starts at a RAMPED `budget`
    #     (initialized to `budget_initial`) and grows each outer iteration via
    #     `budget = min(budget_max, budget + budget_increment)`.
    # The geometric-problem launcher uses (initial=1500, increment=260,
    # max=20000) over maxit=40 (launch_alm_geometric_problem.py:15-20).
    #
    # We restore that scheme but anchor the numbers so each mode's TOTAL spend
    # envelope (sum of the ramp over its maxit iterations) stays close to the
    # mode's prior fixed per-iteration budget * maxit, preserving the
    # scout-cheap / refine-medium / thorough-expensive cost tiers:
    #   * scout  (maxit=4):  300 + 400 + 500 + 500            = 1700  (~prior 4*500 = 2000)
    #   * refine (maxit=8):  1000 + 1300 + 1600 + 1900 + 2000*4 = 13800 (~prior 8*2000 = 16000)
    #   * thorough(maxit=15): 2000 + 2500 + ... ramp capped at 8000   (~prior 15*8000 ceiling)
    # increments mirror upstream's "grow toward a higher ceiling" ratio
    # (increment ~= a fraction of initial; max several-x initial).
    if mode == "scout":
        maxit = 4
        bounds_initial = 0.3
        budget_initial = 300
        budget_increment = 100
        budget_max = 500
    elif mode == "refine":
        maxit = 8
        bounds_initial = 0.05
        budget_initial = 1000
        budget_increment = 300
        budget_max = 2000
    elif mode == "thorough":
        maxit = 15
        bounds_initial = 0.05
        budget_initial = 2000
        budget_increment = 500
        budget_max = 8000
    else:
        raise ToolError(f"unsupported mode: {mode}")

    # Setup defaults for other optimization and forward model settings
    max_poloidal_mode = 4
    max_toroidal_mode = 4
    infinity_norm_spectrum_scaling = 1.5
    penalty_parameters_initial = 10.0
    constraint_violation_tolerance_reduction_factor = 0.8
    penalty_parameters_increase_factor = 5.0
    bounds_reduction_factor = 0.9
    bounds_min = 0.05
    penalty_parameters_max = 1e8

    if num_workers is None:
        # No-governor fallback ONLY (direct CLI / tests). Inside the harness
        # the SSOT for pool sizing is the tool boundary: the governor computes
        # ``ToolContext.alm_max_workers`` (eval-worker- and leaf-aware) and
        # ``tools._refine_with_alm_ngopt`` clamps ``num_workers`` to it before
        # this function is reached — see HARNESS_RELIABILITY_PATCH_PLAN P0.3.
        num_workers = min(multiprocessing.cpu_count(), 48)

    # 4. Initialize surface and optimization arrays
    params = json.loads(row["params_json"])
    try:
        boundary = rz_fourier.SurfaceRZFourier.model_validate(params)
    except Exception as exc:
        raise ToolError(f"failed to parse boundary params: {exc}") from None

    boundary = rz_fourier.set_max_mode_numbers(
        surface=boundary,
        max_poloidal_mode=max_poloidal_mode,
        max_toroidal_mode=max_toroidal_mode,
    )
    mask = rz_fourier.build_mask(
        boundary,
        max_poloidal_mode=max_poloidal_mode,
        max_toroidal_mode=max_toroidal_mode,
    )
    initial_guess, unravel_and_unmask_fn = pytree.mask_and_ravel(
        pytree=boundary,
        mask=mask,
    )
    scale = rz_fourier.compute_infinity_norm_spectrum_scaling_fun(
        poloidal_modes=boundary.poloidal_modes.flatten(),
        toroidal_modes=boundary.toroidal_modes.flatten(),
        alpha=infinity_norm_spectrum_scaling,
    ).reshape(boundary.poloidal_modes.shape)
    scale = jnp.array(np.concatenate([scale[mask.r_cos], scale[mask.z_sin]]))
    x0 = jnp.array(initial_guess) / scale

    problem = problems.GeometricalProblem()
    # Optimize against the SAME oracle the official eval uses. The governor
    # spawns scripts/p3_worker.py for every problem (harness/governor.py:107),
    # and that worker re-evaluates promoted P1 candidates at high_fidelity via
    # ConstellarationSettings.default_high_fidelity() (scripts/p3_worker.py:340).
    # Optimizing at low_fidelity here would make the agent's reported
    # feasibility diverge from the official metric, so we match high_fidelity.
    fm_settings = forward_model.ConstellarationSettings(
        qi_settings=None,
        turbulent_settings=None,
        vmec_preset_settings=vmec_settings_module.VmecPresetSettings(
            fidelity="high_fidelity",
        ),
    )

    # Counts EVERY real forward-model (VMEC) evaluation so total_inner_evals
    # reflects the true cost (F7): the initial eval, every inner-loop eval, and
    # every per-iteration recommendation eval.
    n_function_evals = 0

    # Compute initial objective and constraints
    try:
        ((init_obj, init_constraints), init_metrics) = runner.objective_constraints(
            x0,
            scale,
            problem,
            unravel_and_unmask_fn,
            fm_settings,
            None,
        )
    except Exception as exc:
        raise ToolError(f"initial forward model evaluation failed: {exc}") from None

    # F7: the initial forward-model call is a real VMEC evaluation.
    n_function_evals += 1

    # Treat initial VMEC failure as error
    if init_metrics is None:
        raise ToolError("initial boundary fails VMEC evaluation")

    # F3: report feasibility on the official normalized scale
    # (problem.compute_feasibility = max(max(normalized_violations, 0))) rather
    # than the raw infinity-norm, so this tool's numbers match the governor's
    # official re-eval.
    input_feasibility = problem.compute_feasibility(init_metrics)

    # Initialize ALM state. F10: seed state.constraints with the WEIGHTED init
    # constraints (init_constraints * weights) so the iteration-0
    # penalty-escalation comparison uses the same weighted basis the loop uses
    # from iteration 1 onward (where state.constraints holds weighted_constraints).
    state = al.AugmentedLagrangianState(
        x=jnp.copy(x0),
        multipliers=jnp.zeros_like(init_constraints),
        penalty_parameters=penalty_parameters_initial * jnp.ones_like(init_constraints),
        objective=init_obj,
        constraints=init_constraints * jnp.array(weights),
        bounds=jnp.ones_like(x0) * bounds_initial,
    )

    # Track best found candidates
    best_feasible_boundary = None
    best_feasible_metrics = None
    best_feasible_obj = float("inf")

    best_infeasible_boundary = None
    best_infeasible_metrics = None
    best_infeasible_feas = float("inf")

    def consider_evaluated(x, objective, metrics) -> None:
        """Keep the best feasible objective or smallest infeasibility evaluated."""
        nonlocal best_feasible_boundary, best_feasible_metrics, best_feasible_obj
        nonlocal best_infeasible_boundary, best_infeasible_metrics, best_infeasible_feas
        candidate_boundary = unravel_and_unmask_fn(jnp.asarray(x) * scale)
        if problem.is_feasible(metrics):
            obj_val = float(objective)
            if obj_val < best_feasible_obj:
                best_feasible_boundary = candidate_boundary
                best_feasible_metrics = metrics
                best_feasible_obj = obj_val
            return
        feas_val = problem.compute_feasibility(metrics)
        if feas_val < best_infeasible_feas:
            best_infeasible_boundary = candidate_boundary
            best_infeasible_metrics = metrics
            best_infeasible_feas = feas_val

    # The initial forward-model call is already an evaluated candidate.
    if problem.is_feasible(init_metrics):
        consider_evaluated(x0, init_obj, init_metrics)

    vmec_failure_count = 0
    stopped_reason = "maxit"
    outer_iter_count = maxit
    mp_context = multiprocessing.get_context("forkserver")

    # F4: per-iteration ramped spend budget, initialized to the constant
    # reference budget (mirrors upstream `budget = ...budget_initial`).
    budget = budget_initial

    try:
        for k in range(maxit):
            # Check early exit at start of iteration
            if feasibility_target == "any" and best_feasible_boundary is not None:
                raise FeasibleEarlyExit(
                    best_feasible_boundary, best_feasible_metrics, k, n_function_evals
                )

            parametrization = nevergrad.p.Array(
                init=np.array(state.x),
                lower=np.array(state.x - state.bounds),
                upper=np.array(state.x + state.bounds),
            )
            random_state = np.random.get_state()  # noqa: NPY002
            parametrization.random_state.set_state(random_state)

            # F4: pass the CONSTANT reference budget (budget_initial) to the
            # NGOpt constructor so Nevergrad's internal algorithm selection is
            # stable across outer iterations, decoupled from the per-iteration
            # ramped spend (`rest_budget`, set below). This mirrors upstream's
            # augmented_lagrangian_runner.run(), which constructs NGOpt with
            # `budget=...budget_initial` while ramping `rest_budget` separately.
            oracle = nevergrad.optimizers.NGOpt(
                parametrization=parametrization,
                budget=budget_initial,
                num_workers=num_workers,
            )
            oracle.suggest(np.array(state.x))

            iter_evals = 0
            iter_failures = 0

            executor_kwargs: dict[str, Any] = {"max_workers": num_workers}
            # mp_context only applies to the real ProcessPoolExecutor; tests
            # mock-swap futures.ProcessPoolExecutor for ThreadPoolExecutor
            # (which rejects mp_context). An identity check against the real
            # class is robust where the original `__name__ == "ProcessPoolExecutor"`
            # string-compare merely looked tautological.
            if futures.ProcessPoolExecutor is _ProcessPoolExecutor:
                executor_kwargs["mp_context"] = mp_context
            executor = futures.ProcessPoolExecutor(**executor_kwargs)
            try:
                rest_budget = budget
                running_evaluations: list[
                    tuple[futures.Future, nevergrad.parametrization.parameter.Parameter]
                ] = []

                while rest_budget or running_evaluations:
                    while len(running_evaluations) < min(num_workers, rest_budget):
                        candidate = oracle.ask()
                        future = executor.submit(
                            runner.objective_constraints,
                            jnp.array(candidate.value),
                            scale,
                            problem,
                            unravel_and_unmask_fn,
                            fm_settings,
                            None,
                        )
                        running_evaluations.append((future, candidate))
                        rest_budget -= 1

                    completed, _ = futures.wait(
                        [fut for fut, _ in running_evaluations],
                        return_when=futures.FIRST_COMPLETED,
                    )

                    for future, candidate in running_evaluations:
                        if future in completed:
                            n_function_evals += 1
                            iter_evals += 1
                            (objective, constraints), metrics = future.result()

                            if metrics is None:
                                iter_failures += 1
                                vmec_failure_count += 1
                                # NGOpt needs numeric inputs; tell it a high penalty value
                                weighted_c = constraints * weights
                                state_with_high_c = al.AugmentedLagrangianState(
                                    x=state.x,
                                    multipliers=state.multipliers,
                                    penalty_parameters=state.penalty_parameters,
                                    objective=jnp.array(NAN_TO_HIGH_VALUE),
                                    constraints=constraints,
                                    bounds=state.bounds,
                                )
                                val = al.augmented_lagrangian_function(
                                    jnp.array(NAN_TO_HIGH_VALUE),
                                    weighted_c,
                                    state_with_high_c,
                                ).item()
                                oracle.tell(candidate, val)
                                continue

                            consider_evaluated(candidate.value, objective, metrics)
                            if (
                                feasibility_target == "any"
                                and best_feasible_boundary is not None
                            ):
                                raise FeasibleEarlyExit(
                                    best_feasible_boundary,
                                    best_feasible_metrics,
                                    k + 1,
                                    n_function_evals,
                                )

                            # Scale constraints by priorities before passing to Lagrangian
                            weighted_c = constraints * weights
                            val = al.augmented_lagrangian_function(
                                objective,
                                weighted_c,
                                state,
                            ).item()
                            oracle.tell(candidate, val)

                    running_evaluations = [
                        (fut, cand)
                        for fut, cand in running_evaluations
                        if fut not in completed
                    ]
            finally:
                # Fast unwind (P0): drop queued evals and do NOT join workers.
                # The old ``with`` called ``shutdown(wait=True)``, blocking any
                # unwind — including ``FeasibleEarlyExit`` — for minutes on
                # in-flight VMEC. Running tasks finish their current eval and
                # the workers then exit; on the leaf path they live in the
                # leaf's own process group, which the governor ``killpg``s on
                # STOP/timeout regardless. On the normal path the loop has
                # already drained every future, so nothing is pending.
                executor.shutdown(wait=False, cancel_futures=True)

            # Iteration stagnation check: 100% VMEC failure rate
            if iter_evals > 0 and iter_failures == iter_evals:
                stopped_reason = "stalled"
                outer_iter_count = k + 1
                break

            recommendation = oracle.provide_recommendation()
            x = recommendation.value

            ((objective, constraints), rec_metrics) = runner.objective_constraints(
                x,
                scale,
                problem,
                unravel_and_unmask_fn,
                fm_settings,
                None,
            )
            # F7: the recommendation eval is a real VMEC evaluation.
            n_function_evals += 1

            # F4: ramp the per-iteration spend budget toward budget_max. This is
            # iteration-progression bookkeeping (independent of the eval result),
            # mirroring upstream's `budget = min(budget_max, budget + increment)`.
            budget = min(budget_max, budget + budget_increment)

            # F5: guard the recommendation eval against VMEC failure. If VMEC
            # failed on the recommended point, runner returns the fictitious
            # [10,10,10] NAN-substitute constraints; folding those into the
            # multiplier/penalty update would spike them toward 1e8. Retain the
            # prior `state` and skip the update for this iteration instead.
            if rec_metrics is None:
                vmec_failure_count += 1
                continue

            consider_evaluated(x, objective, rec_metrics)
            if feasibility_target == "any" and best_feasible_boundary is not None:
                raise FeasibleEarlyExit(
                    best_feasible_boundary,
                    best_feasible_metrics,
                    k + 1,
                    n_function_evals,
                )
            weighted_constraints = constraints * weights

            # State updates (with fixed trust region bounds shrinking)
            state = al.AugmentedLagrangianState(
                x=jnp.copy(x),
                multipliers=jnp.maximum(
                    0.0,
                    state.multipliers + state.penalty_parameters * weighted_constraints,
                ),
                penalty_parameters=jnp.where(
                    jnp.maximum(0.0, weighted_constraints)
                    > constraint_violation_tolerance_reduction_factor
                    * jnp.maximum(0.0, state.constraints),
                    jnp.minimum(
                        penalty_parameters_max,
                        penalty_parameters_increase_factor * state.penalty_parameters,
                    ),
                    state.penalty_parameters,
                ),
                objective=objective,
                constraints=weighted_constraints,
                bounds=jnp.maximum(bounds_min, state.bounds * bounds_reduction_factor),
            )

    except FeasibleEarlyExit as exit_trigger:
        best_feasible_boundary = exit_trigger.boundary
        best_feasible_metrics = exit_trigger.metrics
        n_function_evals = exit_trigger.evals_count
        stopped_reason = "feasible"
        outer_iter_count = exit_trigger.iter_count

    t_end = time.time()
    elapsed_seconds = t_end - t_start

    # Determine final result candidate
    if best_feasible_boundary is not None:
        final_boundary = best_feasible_boundary
        final_metrics = best_feasible_metrics
        is_feasible = True
    elif best_infeasible_boundary is not None:
        final_boundary = best_infeasible_boundary
        final_metrics = best_infeasible_metrics
        is_feasible = False
    else:
        raise ToolError("no refinement candidate survived VMEC evaluation")

    # In every branch above, the chosen metrics object is assigned together with
    # its boundary (or is the non-None init_metrics), so it is never None here.
    # The assert narrows the type for problem.compute_feasibility below.
    assert final_metrics is not None

    # Format return boundary and write to staging dir
    boundary_dict = to_serializable(final_boundary.model_dump())
    canonical = canonicalize_boundary(boundary_dict)
    refined_sha = hash_payload(canonical)

    strategy_md = _alm_strategy_markdown(
        mode=mode,
        input_sha=boundary_sha,
        refined_sha=refined_sha,
        stopped_reason=stopped_reason,
    )
    strategy_sha = compute_strategy_sha(strategy_md)
    name = f"{strategy_sha}.md"
    validate_proposal_strategy_tags(ctx, [(None, strategy_sha)], [(name, strategy_md)])
    strategies_dir = ctx.staging_dir / "strategies"
    strategies_dir.mkdir(exist_ok=True)
    (strategies_dir / name).write_text(strategy_md, encoding="utf-8")

    target = stage_candidate(ctx.staging_dir, canonical, operator_family=strategy_sha)
    ctx.candidates_written.append(target)

    # Compute final constraint overshoots (RAW, un-normalized:
    # aspect_ratio, triangularity, iota). These remain on the raw metric scale
    # for direct interpretability of each constraint's margin.
    overshoots = {
        "aspect_ratio": float(
            final_metrics.aspect_ratio - problem._aspect_ratio_upper_bound
        ),
        "triangularity": float(
            final_metrics.average_triangularity
            - problem._average_triangularity_upper_bound
        ),
        "iota_edge": float(
            problem._edge_rotational_transform_over_n_field_periods_lower_bound
            - final_metrics.edge_rotational_transform_over_n_field_periods
        ),
    }
    # F3: report feasibility on the official NORMALIZED scale
    # (problem.compute_feasibility), matching the governor's re-eval, rather than
    # the raw infinity-norm of the overshoots above.
    refined_feasibility = problem.compute_feasibility(final_metrics)

    return {
        "input_sha": boundary_sha,
        "refined_sha": refined_sha,
        "input_feasibility": input_feasibility,
        "refined_feasibility": refined_feasibility,
        "refined_max_elongation": float(final_metrics.max_elongation),
        "is_feasible": is_feasible,
        "constraint_overshoots_after": overshoots,
        "outer_iter_count": outer_iter_count,
        "total_inner_evals": n_function_evals,
        "vmec_failure_count": vmec_failure_count,
        "stopped_reason": stopped_reason,
        "elapsed_seconds": elapsed_seconds,
        "operator_family": strategy_sha,
    }
