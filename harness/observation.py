"""Per-turn prompt assembly for the multi-turn agent.

The multi-turn refactor (Phase 2 of MULTI_TURN_AUTONOMY_PLAN.md) replaces
the old single-shot, hand-curated observation with a per-turn prompt
rendered fresh each turn from current sandbox state. The agent queries
the world-model DB and reads files for remaining context; parent dossiers
and hypothesis adjudications are not baked into the prompt.

System prompt assembled by :func:`build_system_prompt`:

  * **Identity** — one-line role + problem id.
  * **Goal.** Per-problem objective + constraints + win condition (re-uses
    :func:`profile_prompt_block` plus the ConStellaration baseline targets).
  * **Domain context** (P1 only) — failure-dictionary, seed-selection
    facts, and the hard NFP/coefficient self-consistency rule.
  * **Workflow directive (REQUIRED).** Four ordered steps: query DB,
    analyze pattern, plan frontier, emit + report. Mentions the
    cross-run pivot (`experiments.constellaration_sha`) so the agent
    does not read "the database" as "your own experiment only".
  * **Tools.** ReAct one-liners from :func:`harness.tools.leaf_tool_catalog_markdown`
    plus calling-protocol prose owned here (fences, caps, sandbox policy).
  * **World-model schema** (from :mod:`harness.world_model_schema`) —
    the agent-visible slice of wm.sqlite (tables, columns, JSON-key
    paths, scoping rules); validated against the DB schema at import.

State message assembled by :func:`build_state_message` (re-rendered each
turn from fresh DB state, never anchored in conversation history):

  * Cycle index + within-experiment cycle count
  * ``experiment_id``
  * Prior-experiment count in the shared DB (cross-run signal; rendered
    only when > 0)
  * Queue counts (pending / running / done)
  * Feasible candidate count
  * Best feasible objective in native units (P1/P2) or scalar with
    Pareto-axis hint (P3); best infeasible objective; worst-violation
    magnitude fallback when no objective has been measured
  * ``notes.md`` mtime (if present)
  * Cold-start ``seeds/`` (if present)
  * Per-cycle staging dir + candidates emitted so far
  * Injected prior-run / explicit lessons (when provided; drill sentence
    is owned by :mod:`harness.lessons`)
  * When ``conn`` and ``constellaration_sha`` are passed: archive index
    (composite-UCT strategy table). A per-experiment stall hint needs ``conn``.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from ai_scientist.problem_profiles import ProblemProfile, profile_prompt_block
from harness import sandbox as _sandbox  # module ref so monkeypatch + SSOT stay live
from harness._archive.select import sample_parents
from harness._archive.store import wrap_existing
from harness.archive_proxima import (
    compatible_neighbors,
    compatible_nodes,
    experiment_compatibility,
)
from harness.lessons import (
    ExplicitLessonSource,
    join_lesson_blocks,
    render_explicit_lessons_block,
    render_previous_lessons_block,
)
from harness.problem_adapter import BASELINE_TARGETS
from harness.sandbox import describe_sandbox_policy
from harness.seeds import describe_seed_selection
from harness.strategy_config import (
    ARCHIVE_INDEX_TOP_K,
    LibraryLoadMode,
    P1SearchPolicy,
    PromptStrictness,
    StrategyArchiveConfig,
    is_candidate_search_policy,
)
from harness.strategy_selection import archive_selector_config
from harness.tools import leaf_tool_catalog_markdown
from harness.types import CycleSnapshot, summary_excerpt
from harness.world_model_schema import render_block as _render_world_model_schema

# Rendered once at import; the SURFACED declaration is validated against
# wm.sqlite SSOT inside world_model_schema, so this constant is guaranteed
# consistent with the live schema.
_WORLD_MODEL_SCHEMA_BLOCK = _render_world_model_schema()

_SANDBOX_POLICY_TOKEN = "__SANDBOX_POLICY__"
_MAX_CANDIDATES_TOKEN = "__MAX_CANDIDATES__"
_TOOL_CATALOG_TOKEN = "__TOOL_CATALOG__"
_EVAL_PROBE_WORKFLOW_TOKEN = "__EVAL_PROBE_WORKFLOW__"
_WORKFLOW_HEADING_TOKEN = "__WORKFLOW_HEADING__"
_TOOL_FILES_TOKEN = "__TOOL_FILES__"
_WORKFLOW_HISTORY_TOKEN = "__WORKFLOW_HISTORY__"
_WORKFLOW_EMIT_TOKEN = "__WORKFLOW_EMIT__"
_WORKFLOW_TAG_TOKEN = "__WORKFLOW_TAG__"
_WORKFLOW_TAG_INTRO_TOKEN = "__WORKFLOW_TAG_INTRO__"

# Swappable workflow heading (P6 item 5). "strict" is the default and keeps
# today's imperative wording for weaker leaf models; "relaxed" frames the
# steps as a deviatable default and is opt-in behind --prompt-strictness.
_STRICT_WORKFLOW_HEADING = "## Workflow (REQUIRED — execute every cycle)"
_RELAXED_WORKFLOW_HEADING = (
    "## Workflow (Default workflow — deviate when you have a better plan and "
    "say why in done(reason))"
)

# Workflow nudge, gated the same way as the catalog line so a control-arm
# (eval_probe_enabled=False) prompt never mentions the tool it cannot call.
_EVAL_PROBE_WORKFLOW_LINE = (
    "\n   Screen candidates with evaluate_boundary before emitting to catch"
    "\n   degenerate geometry and infeasibility early (cheap, unofficial probe)."
)

_GENERAL_TOOL_FILES = """\
run_python executes in an ISOLATED sandbox (fresh tempdir cwd; CANNOT open()
files from RUN_DIR — read seeds/notes via read_file first and pass content
into your code as JSON literals). The workspace/ dir (see write_file) is copied
into cwd and changes you make to it persist across calls and cycles.
`write_candidate` optionally records `parent_design_hashes`; omit it for
unknown ancestry or pass `[]` for an explicitly parentless design.
"""

_QUALIFIED_TOOL_FILES = """\
## Qualified design inputs

Use admitted boundaries from the current experiment and its own observations.
Query `candidates.design_hash` in the current experiment to select parents.
Pass their full hashes in `run_python(code, parent_design_hashes=[...])`.
Inside the script, import `load_design_parent` and `write_candidate` from
`harness.proposal_helpers`. Read each selected boundary with
`load_design_parent(hash)`. After deriving a new boundary, write it with
`write_candidate("candidate_0.json", boundary, operator_family=strategy_name,
parent_design_hashes=[hash])`. Use the hashes of all input shapes that output
used. A new strategy may declare `parents: []` in its rationale and still
derive its design from one or more admitted boundaries.

Use generic numerical algorithms and physics. Keep any fit based on the
current experiment's admitted inputs. Exclude benchmark submissions, copied
geometry, fitted external models, and the rotating ellipse and near-axis
generators in `constellaration.initial_guess`. Use an admitted parent to
develop a new design family. Sandbox calls accept reviewed numerical imports
and enter with only their selected parent files and no persistent workspace.
"""

_TOOLS_BLOCK = """\
## Tools
__TOOL_CATALOG__

__TOOL_FILES__
Cap: __MAX_CANDIDATES__ candidate_<n>.json
boundary files per invocation (other JSON files are ignored by candidate
promotion); stdout is returned, tail-capped at 32KB — print your results.

## Calling tools (REQUIRED — text-only responses end the cycle immediately)
Invoke a tool by emitting a fenced code block tagged ``tool_call`` whose
body is a single JSON object with ``name`` and ``args``. Multiple
tool_call blocks may appear in one response and are dispatched in order.
Free-form reasoning text outside the fence is allowed and encouraged;
the harness ignores it for dispatch.

Exact fence syntax (note the literal ``tool_call`` tag):

````
```tool_call
{"name": "query_db", "args": {"sql": "SELECT MIN(feasibility) FROM metrics"}}
```
````

The harness replies with a ``tool_result`` block tagged with the call's
harness-assigned id (you do NOT write ``id`` or ``tool_result`` blocks):

````
```tool_result[c-3-0]
{"ok": true, "payload": {"rows": [[0.4654]]}}
```
````

A response with NO ``tool_call`` blocks ends the cycle (treated as
implicit ``done``). To finish a cycle deliberately, emit:

````
```tool_call
{"name": "done", "args": {"reason": "emitted 4 candidates around frontier"}}
```
````

When ``done``/``stop_run`` appears anywhere in a response, that response
ends the cycle only if it does not also contain read/query/list tools.
``query_db`` / ``read_file`` / ``list_files`` in a response that also
contains ``done``/``stop_run`` is a protocol error: the entire response
is rejected and no tools are dispatched. Investigate first, then emit writes
in a separate response. Wait for the write result before calling ``done``.
For ``run_python``, count only the candidates listed in a successful result's
``payload.candidates_written``. Correct a failed write while turns remain,
or report what actually happened in ``done(reason)``.

Emitting two ``done`` (or ``done`` + ``stop_run``) calls in the same
response is a protocol error: only the first terminal is honored, and
the extras come back with an ``ok=false`` ``protocol_error`` payload —
do not rely on a second ``done`` "overriding" the first.

## Candidate JSON schema (physics required)
{"r_cos": [[float, ...]], "z_sin": [[float, ...]],
 "n_field_periods": <int>, "is_stellarator_symmetric": true}
Fourier convention: r_cos[m][col]; col = n + ntor; ntor = (n_cols - 1) // 2.
Stellarator symmetry: R is even and Z is odd in mode phases — the harness
canonicaliser zeros the redundant entries before evaluation.
Do not call `model_validate` on user-constructed boundaries inline;
use `write_candidate` (it canonicalizes).

## Sandbox
__SANDBOX_POLICY__
"""

_P1_DOMAIN_CONTEXT_TEMPLATE = """\
## Domain context

You are designing the plasma boundary shape for a stellarator: a closed
2D surface in 3D space defined by Fourier coefficients r_cos[m][n] and
z_sin[m][n]. The workers run VMEC++ on each candidate to compute the
ideal-MHD equilibrium and the resulting metrics. If VMEC cannot
converge or the boundary is geometrically degenerate, the candidate
yields no measurement.

### Current cold-start seed selection (P1)

Cold-start seed selection is defined by the seed-selection code:
{seed_selection}. The selection is looser than P1 final feasibility,
so check all three constraints for each proposal.

### Tools beyond perturbation

`constellaration.initial_guess.generate_rotating_ellipse` and
`generate_nae` synthesize a fresh NFP-aware boundary from physical
parameters (aspect ratio, elongation, mirror ratio, etc.) - useful
when you want to start somewhere other than the seeds.
`constellaration.geometry.surface_rz_fourier` provides spectral helpers
(`set_max_mode_numbers`, `get_largest_non_zero_modes`,
`evaluate_minor_radius`, `spectral_width`). `scipy.optimize` is in the
sandbox allowlist for surrogate-objective search; you cannot call
`constellaration.forward_model` inside `run_python` (full VMEC eval is
worker-owned).
"""

_WORKFLOW_BLOCK = """\
__WORKFLOW_HEADING__
1. **Query the database first.** Before emitting any candidate, query
   `wm.sqlite` for context. Look at prior cycles in your experiment
   (your `experiment_id` is in the State block)__WORKFLOW_HISTORY__.
   Identify feasible candidates,
   near-feasible candidates, the dominant violation on each blocker,
   and the VMEC failure patterns (`metrics.raw_json -> $.error` and
   `$.violations`).
2. **Analyze the pattern.** Where does the feasibility boundary lie?
   Which design families converge in VMEC and which fail? How far is
   the current best from the baseline target named in the Win
   condition?
3. **Plan for the frontier.** Decide what to emit next based on the
   analysis: refinement near a feasible candidate, exploration of an
   untried family, or repair of a near-feasible whose only blocker is
   a single soft constraint.
4. **Emit and report.** Emit candidates via __WORKFLOW_EMIT__, then call
   `done(reason)`. The `reason` should
   name the pattern you identified and the move you made.__EVAL_PROBE_WORKFLOW__
4b. __WORKFLOW_TAG_INTRO__
    __WORKFLOW_TAG__ for each candidate you emit this cycle. The
    cross-cycle archive surfaced in the State block is built from
    these files.

    You pick any readable `<your-name>` (e.g. `compact_mode_rebalance`); the
    harness re-keys both the rationale file and every matching sidecar
    to the canonical content SHA after the cycle, so the agent never
    has to predict a hash before writing. Existing strategy SHAs may
    be cited directly as sidecar values for refinement-of-an-archived-
    strategy candidates (`candidate_<n>.operator_family` containing
    `7a2f3b1c9d4e` without a local `.md` is treated as a bare SHA
    reference).

    YAML frontmatter required in `strategies/<your-name>.md`:
      summary: "one-line index entry"
      parents: []          # [] novel; [X] mutate; [X,Y,...] crossover
      kind: "novel"        # optional; inferred from parents if omitted
    Every parent must be an existing registered archive SHA, not a
    filename, readable strategy name, or an unregistered reference SHA.
"""


def _format_library_guidance(mode: LibraryLoadMode) -> str:
    if mode == "off":
        return ""
    archive_guidance = (
        "Active mode registers library entries at cycle-0 setup. Use a library "
        "entry as a parent only after confirming its registered SHA in the archive."
        if mode == "active"
        else "Reference-only mode does not register library entries in the archive "
        "or bias archive selection. Use them as inspiration; an unregistered "
        "reference cannot be a parent. Record a new approach with `parents=[]`."
    )
    return (
        "\nReference library: when the repository library is available, Markdown "
        "snapshots are published under RUN_DIR at `strategies/library/INDEX.md`. "
        "Use `read_file` on the index and its descriptive category paths, such as "
        "`strategies/library/generation/rotating_ellipse_compact.md`; files are "
        "not named by strategy SHA. Existing run snapshots are preserved.\n"
        f"{archive_guidance}\n"
        "The rotating-ellipse entry provides a tested generation recipe with "
        "explicit physical parameters and NFP. Serialize the generated surface "
        'with `surface.model_dump(mode="json")`, then use '
        "`harness.proposal_helpers.write_candidate` to emit `candidate_<n>.json` "
        "inside `run_python`. Emission does not establish physics feasibility.\n"
    )


def _format_goal(profile: ProblemProfile) -> str:
    block = profile_prompt_block(profile)
    lines = [
        f"## Goal ({block['problem'].upper()} physics)",
        f"{block['objective']['expression']} ({block['objective']['direction']})",
        "Subject to:",
    ]
    for c in block["constraints"]:
        lines.append(f"  - {c['name']} {c['relation']} {c['threshold']}")
    win = _format_win_condition(profile)
    if win is not None:
        lines.append(f"Win condition: {win}")
    return "\n".join(lines)


def _format_win_condition(profile: ProblemProfile) -> str | None:
    if profile.problem == "p3":
        return (
            "Pareto reference (aspect_ratio, lgradB): "
            "(6.0, 3.0), (8.0, 5.6), (10.0, 8.5), (12.0, 11.1)"
        )
    target = BASELINE_TARGETS.get(profile.problem)
    if target is None or target == 0.0:
        return None
    relation = (
        "<=" if profile.frontier_recipe.objective_direction == "minimize" else ">="
    )
    return f"beat ALM-NGOpt baseline (objective {relation} {target:.2f})"


def _format_domain_context(profile: ProblemProfile) -> str:
    if profile.problem == "p1":
        return (
            _P1_DOMAIN_CONTEXT_TEMPLATE.format(
                seed_selection=describe_seed_selection(profile.problem)
            )
            + "\n"
        )
    return ""


def _format_tools_block(
    *,
    alm_refine_enabled: bool,
    eval_probe_enabled: bool,
    qualified_design_inputs: bool,
    require_strategy_tags: bool,
) -> str:
    return (
        _TOOLS_BLOCK.replace(
            _TOOL_CATALOG_TOKEN,
            leaf_tool_catalog_markdown(
                alm_refine_enabled=alm_refine_enabled,
                eval_probe_enabled=eval_probe_enabled,
                qualified_design_inputs=qualified_design_inputs,
                require_strategy_tags=require_strategy_tags,
            ),
        )
        .replace(
            _TOOL_FILES_TOKEN,
            _QUALIFIED_TOOL_FILES if qualified_design_inputs else _GENERAL_TOOL_FILES,
        )
        .replace(
            _SANDBOX_POLICY_TOKEN,
            describe_sandbox_policy(qualified_design_inputs=qualified_design_inputs),
        )
        .replace(_MAX_CANDIDATES_TOKEN, str(_sandbox.MAX_CANDIDATES))
    )


def _to_native_units(
    direction_normalised: float | None,
    direction: str,
) -> float | None:
    """Un-negate a direction-normalised optimizer scalar to native units.

    Convention: ``objective_value`` is stored with higher-is-better sign.
    For "minimize" problems the stored value is the negation of the raw
    metric; for "maximize" problems it matches.
    """
    if direction_normalised is None:
        return None
    return -direction_normalised if direction == "minimize" else direction_normalised


def _format_worst_violation_line(best_feasibility: float) -> str:
    """Render the closest-to-feasible candidate's worst-constraint violation.

    ``metrics.feasibility`` is the L-infinity norm of POSITIVE constraint
    violations (``max(max(violations, 0))``). Zero has no overshoot;
    positive values may still be officially feasible within solver tolerance.
    The legacy label ``feasibility margin`` colloquially implies slack
    (room to spare), which is the inverse of what the number means.
    """
    return (
        "- Closest-to-feasible candidate's worst-constraint violation: "
        f"{best_feasibility:.4f} (smaller is closer; use metrics.is_feasible "
        "for the official tolerance-aware decision)"
    )


def _render_strategy_block(
    conn: sqlite3.Connection,
    constellaration_sha: str,
    experiment_id: int,
    *,
    p1_search_policy: P1SearchPolicy = "archive",
) -> str:
    """Render top-K strategies for the active experiment's archive scope.

    Ordering is the normalized composite UCT score (plan §6.5):

        reward_alpha * reward_norm + surprise_beta * surprise_norm
            + feasibility_gamma * feasibility_pressure
            + uct_exploration_constant
              * sqrt(ln(max(total_visits, 1)) / (visits + 1))

    where ``reward_norm`` and ``surprise_norm`` are min-max normalized to
    [0, 1] over the compatible archive so that bounded KL nats and unbounded
    objective units compose linearly. Cold-start fallbacks: when there is
    no spread (single row or NULL EMA), normalized reward defaults to
    0.5 and normalized surprise to 0.0. ``MAX(total_visits, 1)`` clamps
    the exploration logarithm so cycle-0 evaluation does not divide by
    log(0); the exploration bonus degenerates to 0 there, which makes
    the score reduce to pure normalized reward — an intentional bias
    toward transferred priors at cycle 0.

    Renders an empty-but-explicit block when the archive has no rows for
    this ``constellaration_sha`` (e.g., first-ever run): the agent reads
    that as a meaningful signal, not as a missing section.

    The composite weights, exploration constant, and row cap are fixed
    policy constants in :mod:`harness.strategy_config`.

    Ranking uses the same archive ancestry policy as parent selection.
    The default divides each score by one plus its child count.
    MAP-Elites / descriptor novelty stay off in the state table.
    """
    archive_config = archive_selector_config(
        constellaration_sha, p1_search_policy, use_behavior_diversity=False
    )
    store = wrap_existing(conn, archive_config)
    compat_key = experiment_compatibility(conn, experiment_id)
    nodes = compatible_nodes(store.load_nodes(), conn, compat_key)
    if not nodes:
        return _format_strategy_table([])
    ranked = sample_parents(
        nodes, k=ARCHIVE_INDEX_TOP_K, n_context=0, config=archive_config
    )
    by_sha = {node.sha: node for node in nodes}
    rows: list[tuple] = []
    for sha in ranked.parents:
        node = by_sha.get(sha)
        if node is None:
            continue
        parent_labels = compatible_neighbors(conn, sha, compat_key, direction="parents")
        parents = (
            ", ".join(parent for parent, _summary in parent_labels)
            if parent_labels
            else "(root)"
        )
        rows.append(
            (
                node.sha,
                node.summary_md or node.summary,
                node.kind,
                parents,
                node.visits,
                node.reward_ema,
                node.feasibility_distance_ema,
                node.feasible_count,
                node.surprise_ema,
            )
        )
    return _format_strategy_table(rows)


def _format_strategy_table(rows: list[tuple]) -> str:
    """Render strategy rows as a fixed-column Markdown table.

    Each row: (sha, summary, kind, parents, visits, reward_ema,
    feasibility_distance_ema, feasible_count, surprise_ema).
    NULL EMAs render as ``-`` so the agent
    can distinguish "unobserved" from "observed and zero".
    """
    header = "## Strategy archive (top by composite UCT)"
    if not rows:
        return f"{header}\n(no strategies recorded for this constellaration_sha yet)"
    table_lines = [
        (
            "| sha          | kind        | summary | parents | reward | "
            "feas_dist | feasible | surprise | visits |"
        ),
        (
            "|--------------|-------------|---------|---------|--------|"
            "-----------|----------|----------|--------|"
        ),
    ]
    for (
        sha,
        summary,
        kind,
        parents,
        visits,
        reward,
        feasibility_distance,
        feasible_count,
        surprise,
    ) in rows:
        reward_cell = f"{reward:.3f}" if reward is not None else "-"
        distance_cell = (
            f"{feasibility_distance:.3f}" if feasibility_distance is not None else "-"
        )
        surprise_cell = f"{surprise:.3f}" if surprise is not None else "-"
        summary_cell = summary_excerpt(str(summary), cap=240)
        table_lines.append(
            f"| {sha} | {kind} | {summary_cell} | {parents} | "
            f"{reward_cell} | {distance_cell} | {int(feasible_count)} | "
            f"{surprise_cell} | {visits} |"
        )
    return header + "\n" + "\n".join(table_lines)


def _cycle_improved(row: sqlite3.Row) -> bool:
    progress_kind = row["progress_kind"]
    if progress_kind in {
        "first_feasible",
        "first_infeasible_measurement",
        "frontier_improved",
        "feasibility_improved",
    }:
        return True
    frontier_delta = row["frontier_delta"]
    feasibility_delta = row["feasibility_delta"]
    return (
        frontier_delta is not None
        and float(frontier_delta) > 0.0
        or feasibility_delta is not None
        and float(feasibility_delta) > 0.0
    )


def _render_stall_hint(
    conn: sqlite3.Connection,
    experiment_id: int,
    progress_metric: str = "scalar_objective",
) -> str:
    """Render a novelty pivot hint after three non-improving cycles."""
    rows = conn.execute(
        """
        SELECT cycle_id, progress_kind, frontier_delta, feasibility_delta
        FROM harness_cycles
        WHERE experiment_id = ?
          AND eval_state = 'completed'
          AND evaluated_count > 0
          AND progress_metric = ?
        ORDER BY cycle_id DESC
        LIMIT 3
        """,
        (int(experiment_id), progress_metric),
    ).fetchall()
    if len(rows) < 3:
        return ""
    measured_flat_kinds = {
        "frontier_unchanged",
        "frontier_regressed",
        "feasibility_unchanged",
        "feasibility_regressed",
    }
    if any(
        _cycle_improved(row) or row["progress_kind"] not in measured_flat_kinds
        for row in rows
    ):
        return ""
    return (
        "Stall detected: 3 cycles without improvement. Consider authoring "
        "a novel approach (parents=[]) targeting a different NFP or "
        "boundary family."
    )


def _format_state(
    *,
    cycle_id: int,
    snapshot: CycleSnapshot,
    run_dir: Path,
    staging_dir: Path,
    candidates_emitted: int,
    seeds_available: bool,
    profile: ProblemProfile,
    experiment_id: int,
    max_candidates_per_cycle_per_lineage: int,
    parallel_lineages_k: int,
    qualified_design_inputs: bool,
) -> str:
    lines = [
        "## State (re-rendered each turn)",
        f"- Cycle: {cycle_id} ({cycle_id} prior cycle(s) in this experiment)",
        f"- experiment_id: {experiment_id}",
    ]
    # Cross-run signal: surface a hard count of other experiments in the
    # shared DB so the agent's "0 prior cycle(s) in this experiment" line
    # is not misread as "no history exists anywhere." Suppressed when the
    # count is 0 (clean first-ever-run case).
    if not qualified_design_inputs and snapshot.prior_experiment_count > 0:
        lines.append(f"- Prior experiments in DB: {snapshot.prior_experiment_count}")
    lines.extend(
        [
            (
                f"- Queue: {snapshot.pending_count} pending / "
                f"{snapshot.running_count} running / {snapshot.done_count} done"
            ),
            f"- Feasible candidates so far: {snapshot.feasible_count}",
        ]
    )

    # Native-unit objective rendering. Single-objective problems (P1/P2) show
    # the raw metric in problem-native units so the agent does not have to
    # mentally invert the optimizer-sign convention every turn. Multi-objective
    # problems (P3) fall back to the direction-normalised scalar — a single raw
    # number is lossy when the frontier is a Pareto set.
    metric_name = profile.frontier_recipe.objective_metric
    direction = profile.frontier_recipe.objective_direction
    is_multi_objective = profile.problem == "p3"

    if is_multi_objective:
        if snapshot.pareto_hypervolume is not None:
            lines.append(
                "- P3 Pareto hypervolume (official two-objective score; higher is better): "
                f"{snapshot.pareto_hypervolume:.4f}"
            )
        elif snapshot.frontier_value is not None or snapshot.feasible_count > 0:
            lines.append(
                "- P3 Pareto hypervolume: unavailable (some feasible records lack "
                "a measured axis; progress is unknown)."
            )
        # P3 stores objective_value un-negated (direction=maximize) so the
        # scalar IS native lgradB. Label it explicitly + remind the agent
        # aspect_ratio is the other Pareto axis (query raw_json for it).
        if snapshot.frontier_value is not None:
            lines.append(
                f"- Best feasible {metric_name} (native): "
                f"{snapshot.frontier_value:.4f} "
                "(display scalar only; P3 is multi-objective — query "
                "raw_json.$.metrics.aspect_ratio "
                "for the other axis)"
            )
        elif snapshot.best_feasibility is not None:
            lines.append(_format_worst_violation_line(snapshot.best_feasibility))
    else:
        best_feasible_raw = _to_native_units(snapshot.frontier_value, direction)
        best_infeasible_raw = _to_native_units(
            snapshot.best_infeasible_objective_value, direction
        )
        if best_feasible_raw is not None:
            lines.append(f"- Best feasible {metric_name}: {best_feasible_raw:.4f}")
        if best_infeasible_raw is not None:
            lines.append(f"- Best infeasible {metric_name}: {best_infeasible_raw:.4f}")
        if (
            best_feasible_raw is None
            and best_infeasible_raw is None
            and snapshot.best_feasibility is not None
        ):
            lines.append(_format_worst_violation_line(snapshot.best_feasibility))

    notes_path = run_dir / "notes.md"
    if not qualified_design_inputs and notes_path.is_file():
        mtime = datetime.fromtimestamp(notes_path.stat().st_mtime).isoformat(
            timespec="seconds"
        )
        lines.append(f"- notes.md (last modified: {mtime})")
    if seeds_available:
        lines.append(
            "- Select admitted seed designs by querying candidates.design_hash."
            if qualified_design_inputs
            else "- seeds/ contains cold-start dataset seed boundaries"
        )
    if not qualified_design_inputs:
        lines.append(
            f"- staging dir: {staging_dir.relative_to(run_dir)} "
            "(write candidate_<n>.json here)"
        )
    lines.append(f"- candidates emitted this cycle so far: {candidates_emitted}")
    if parallel_lineages_k > 1 and max_candidates_per_cycle_per_lineage > 0:
        lines.append(
            f"- Promotion accepts up to {max_candidates_per_cycle_per_lineage} "
            "admissible unique designs per lineage. Emit candidates in priority order."
        )
    return "\n".join(lines)


def build_system_prompt(
    profile: ProblemProfile,
    *,
    memory_md_path: Path | None = None,
    alm_refine_enabled: bool = True,
    eval_probe_enabled: bool = True,
    prompt_strictness: PromptStrictness = "strict",
    library_load_mode: LibraryLoadMode = "reference_only",
    qualified_design_inputs: bool = False,
    require_strategy_tags: bool = False,
) -> str:
    """The system message — invariant identity + goal + optional context + tools.

    When ``memory_md_path`` points to an existing file, its contents are
    injected as a ``## Durable laws (MEMORY.md)`` block between the
    goal and the domain-context block. The file is read at prompt-build
    time by the governor (never via the agent's ``read_file`` tool) so
    the durable laws are always in context without burning a tool turn.

    ``memory_md_path`` defaults to ``None`` to preserve backwards
    compatibility for existing callers — wave W2 wires the governor to
    pass the path to the bundled domain notes explicitly.

    ``alm_refine_enabled`` (default True) controls whether the
    ``refine_with_alm_ngopt`` line appears in the tool catalog. The
    governor passes ``StrategyArchiveConfig.alm_refine_enabled``; the
    control arm of the ALM experiment sets it False so the agent never
    learns the tool exists (the dispatch handler enforces the same gate).

    ``eval_probe_enabled`` (default True) is the identical gate for the
    ``evaluate_boundary`` probe line, driven by
    ``StrategyArchiveConfig.eval_probe_enabled``.

    ``prompt_strictness`` (default ``"strict"``) selects the workflow
    heading: ``"strict"`` keeps today's ``REQUIRED — execute every cycle``
    wording; ``"relaxed"`` reframes the steps as a deviatable default. The
    governor passes ``StrategyArchiveConfig.prompt_strictness``.

    ``library_load_mode`` describes reference access and parent registration;
    ``off`` omits library guidance. Default reference-only preserves callers.

    ``qualified_design_inputs`` restricts sources, proposal tools, and guidance
    to the current experiment's admitted design lineage.
    """
    memory_block = ""
    if (
        not qualified_design_inputs
        and memory_md_path is not None
        and memory_md_path.is_file()
    ):
        memory_block = (
            "## Durable laws (MEMORY.md)\n\n"
            + memory_md_path.read_text(encoding="utf-8").strip()
            + "\n\n"
        )
    workflow_heading = (
        _RELAXED_WORKFLOW_HEADING
        if prompt_strictness == "relaxed"
        else _STRICT_WORKFLOW_HEADING
    )
    workflow_block = (
        _WORKFLOW_BLOCK.replace(_WORKFLOW_HEADING_TOKEN, workflow_heading)
        .replace(
            _WORKFLOW_HISTORY_TOKEN,
            ""
            if qualified_design_inputs
            else " AND prior experiments\n"
            "   on the same physics oracle (filter on\n"
            "   `experiments.constellaration_sha`)",
        )
        .replace(
            _WORKFLOW_EMIT_TOKEN,
            "`run_python`"
            if qualified_design_inputs
            else "`run_python` or\n   `write_candidate`",
        )
        .replace(
            _WORKFLOW_TAG_INTRO_TOKEN,
            "**Record the strategy for every proposed shape.** "
            "Set `operator_family` to a compatible registered strategy SHA. "
            "To register a new strategy,"
            if require_strategy_tags
            else "**(Optional but recommended) Record the approach.** "
            "If your move represents a new approach or a refinement worth naming,",
        )
        .replace(
            _WORKFLOW_TAG_TOKEN,
            "use `write_strategy(<your-name>, markdown)` and pass\n"
            "    `operator_family=<your-name>` to the sandbox `write_candidate` helper"
            if qualified_design_inputs or require_strategy_tags
            else "write `strategies/<your-name>.md` and a sidecar\n"
            "    `candidate_<n>.operator_family` file (one line with `<your-name>`)",
        )
        .replace(
            _EVAL_PROBE_WORKFLOW_TOKEN,
            _EVAL_PROBE_WORKFLOW_LINE
            if eval_probe_enabled and not qualified_design_inputs
            else "",
        )
    )
    tools_block = _format_tools_block(
        alm_refine_enabled=alm_refine_enabled,
        eval_probe_enabled=eval_probe_enabled,
        qualified_design_inputs=qualified_design_inputs,
        require_strategy_tags=require_strategy_tags,
    )
    domain_context = "" if qualified_design_inputs else _format_domain_context(profile)
    library_guidance = (
        "" if qualified_design_inputs else _format_library_guidance(library_load_mode)
    )
    return (
        "You are an autonomous stellarator optimization agent for problem "
        f"{profile.problem}.\n\n"
        f"{_format_goal(profile)}\n\n"
        f"{memory_block}"
        f"{domain_context}"
        f"{workflow_block}\n"
        f"{library_guidance}"
        f"{tools_block}\n"
        f"{_WORLD_MODEL_SCHEMA_BLOCK}"
    )


def build_state_message(
    *,
    cycle_id: int,
    snapshot: CycleSnapshot,
    run_dir: Path,
    staging_dir: Path,
    candidates_emitted: int,
    seeds_available: bool,
    profile: ProblemProfile,
    experiment_id: int,
    conn: sqlite3.Connection | None = None,
    constellaration_sha: str | None = None,
    archive_config: StrategyArchiveConfig | None = None,
    prior_runs_glob: str | None = None,
    active_db_path: Path | None = None,
    explicit_lesson_sources: tuple[ExplicitLessonSource, ...] = (),
    p1_parent_directive: str | None = None,
    qualified_design_inputs: bool = False,
) -> str:
    """The per-turn user message — pointers to current sandbox state.

    ``experiment_id`` is rendered so the agent can scope every wm.sqlite
    query with ``WHERE experiment_id = <ID>`` (per the world-model schema
    block). Without it the agent guesses, hits an empty namespace, and
    cold-starts blind to prior history in the shared DB.

    The archive policy shows the ranked table for this physics oracle.
    The P1 candidate policies display their fixed cycle assignment when supplied.
    Parallel leaves receive their assignment from the conductor.

    ``archive_config`` controls the per-lineage promotion budget displayed in
    the state block. Archive ranking weights and row cap use the fixed policy
    in :mod:`harness.strategy_config`.
    """
    config = archive_config if archive_config is not None else StrategyArchiveConfig()
    state = _format_state(
        cycle_id=cycle_id,
        snapshot=snapshot,
        run_dir=run_dir,
        staging_dir=staging_dir,
        candidates_emitted=candidates_emitted,
        seeds_available=seeds_available,
        profile=profile,
        experiment_id=experiment_id,
        max_candidates_per_cycle_per_lineage=config.max_candidates_per_cycle_per_lineage,
        parallel_lineages_k=config.parallel_lineages_k,
        qualified_design_inputs=qualified_design_inputs,
    )
    lesson_context = (
        ""
        if qualified_design_inputs
        else join_lesson_blocks(
            render_previous_lessons_block(
                prior_runs_glob,
                exclude_db_path=active_db_path,
            ),
            render_explicit_lessons_block(explicit_lesson_sources),
        )
    )
    lesson_context_blocks = (lesson_context,) if lesson_context else ()
    if conn is None:
        return (
            state
            if not lesson_context_blocks
            else state + "\n\n" + "\n\n".join(lesson_context_blocks)
        )
    stall_hint = _render_stall_hint(
        conn,
        experiment_id,
        "pareto_hypervolume" if profile.problem == "p3" else "scalar_objective",
    )
    if constellaration_sha is None:
        blocks = [*lesson_context_blocks, *[block for block in (stall_hint,) if block]]
        return state if not blocks else state + "\n\n" + "\n\n".join(blocks)
    archive_blocks = list(lesson_context_blocks)
    if not is_candidate_search_policy(config.p1_search_policy):
        archive_blocks.append(
            _render_strategy_block(
                conn,
                constellaration_sha,
                experiment_id,
                p1_search_policy=config.p1_search_policy or "archive",
            )
        )
    elif p1_parent_directive is not None:
        archive_blocks.append(p1_parent_directive)
    if stall_hint:
        archive_blocks.append(stall_hint)
    return state + "\n\n" + "\n\n".join(block for block in archive_blocks if block)


__all__ = [
    "build_state_message",
    "build_system_prompt",
]
