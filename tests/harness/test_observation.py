"""Tests for harness.observation — multi-turn prompt assembly."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_scientist.problem_profiles import get_problem_profile
from harness.lessons import _LESSON_DRILL_AFFORDANCE, ExplicitLessonSource
from harness.observation import build_state_message, build_system_prompt
from harness.sandbox import describe_sandbox_policy
from harness.strategy_config import StrategyArchiveConfig
from harness.tools import leaf_tool_catalog_markdown
from harness.types import CycleSnapshot

P1_PROFILE = get_problem_profile("p1")
P2_PROFILE = get_problem_profile("p2")
P3_PROFILE = get_problem_profile("p3")


def _snapshot(**overrides) -> CycleSnapshot:
    defaults: dict[str, object] = {
        "frontier_value": None,
        "pending_count": 0,
        "running_count": 0,
        "done_count": 0,
        "best_feasibility": None,
        "feasible_count": 0,
    }
    defaults.update(overrides)
    return CycleSnapshot(**defaults)  # type: ignore[arg-type]


class TestBuildSystemPrompt:
    @pytest.mark.parametrize("profile", [P1_PROFILE, P2_PROFILE, P3_PROFILE])
    def test_reference_only_guidance_uses_real_paths_and_registered_parents(
        self, profile
    ):
        prompt = build_system_prompt(profile)
        assert "strategies/library/INDEX.md" in prompt
        assert "strategies/library/generation/rotating_ellipse_compact.md" in prompt
        assert "Reference-only mode does not register library entries" in prompt
        assert "an unregistered reference cannot be a parent" in prompt
        assert "Every parent must be an existing registered archive SHA" in prompt
        assert 'surface.model_dump(mode="json")' in prompt
        assert "harness.proposal_helpers.write_candidate" in prompt
        assert "Emission does not establish physics feasibility" in prompt

    def test_active_guidance_requires_confirming_registered_library_sha(self):
        prompt = build_system_prompt(P1_PROFILE, library_load_mode="active")
        assert "Active mode registers library entries at cycle-0 setup" in prompt
        assert "confirming its registered SHA in the archive" in prompt
        assert "They are NOT in the active archive" not in prompt
        assert "Reference-only mode" not in prompt

    def test_off_omits_library_guidance(self):
        prompt = build_system_prompt(P1_PROFILE, library_load_mode="off")
        assert "Reference library" not in prompt
        assert "strategies/library/" not in prompt
        assert "registered archive SHA" in prompt

    def test_includes_goal_block_for_p1(self):
        prompt = build_system_prompt(P1_PROFILE)
        assert "## Goal (P1 physics)" in prompt
        assert "minimize" in prompt
        for constraint in P1_PROFILE.constraints:
            assert constraint.name in prompt

    def test_includes_win_condition_for_p1(self):
        prompt = build_system_prompt(P1_PROFILE)
        assert "Win condition" in prompt
        assert "ALM-NGOpt baseline" in prompt
        assert "2.10" in prompt

    def test_includes_win_condition_for_p2(self):
        prompt = build_system_prompt(P2_PROFILE)
        assert "Win condition" in prompt
        assert "8.61" in prompt

    def test_p3_uses_pareto_reference(self):
        prompt = build_system_prompt(P3_PROFILE)
        assert "Win condition" in prompt
        assert "Pareto" in prompt
        assert "(6.0, 3.0)" in prompt

    def test_includes_workflow_directive(self):
        """The 4-step workflow tells the agent to query the DB first,
        analyze the pattern, plan, then emit. Live regression v13
        cycle 0: agent emitted 96 cold-start candidates with zero
        query_db calls because the prior 3-line workflow read as a
        soft hint rather than a directive."""
        prompt = build_system_prompt(P2_PROFILE)
        assert "Workflow (REQUIRED" in prompt
        assert "Query the database first" in prompt
        assert "Analyze the pattern" in prompt
        assert "Plan for the frontier" in prompt
        assert "Emit and report" in prompt
        # The directive must mention the cross-run mechanism so the
        # agent does not interpret "the database" as its own
        # experiment only — exp 37 has 820 prior feasible candidates
        # invisible without this hint.
        assert "constellaration_sha" in prompt

    def test_embeds_shared_tool_catalog(self):
        prompt = build_system_prompt(P1_PROFILE)
        catalog = leaf_tool_catalog_markdown(
            alm_refine_enabled=True, eval_probe_enabled=True
        )
        assert catalog in prompt

    def test_omits_alm_refine_tool_when_disabled(self):
        """The control arm hides refine_with_alm_ngopt from the catalog.

        With ``alm_refine_enabled=False`` the agent must have no knowledge the
        tool exists; every other tool stays listed so only the ALM line is
        gated.
        """
        enabled = build_system_prompt(P1_PROFILE)
        disabled = build_system_prompt(P1_PROFILE, alm_refine_enabled=False)
        assert "refine_with_alm_ngopt" in enabled
        assert "refine_with_alm_ngopt" not in disabled
        for tool in (
            "write_candidate",
            "write_notes",
            "write_file",
            "run_python",
            "query_db",
        ):
            assert tool in disabled

    def test_omits_eval_probe_tool_when_disabled(self):
        """The control arm hides evaluate_boundary from the catalog AND the
        workflow nudge, so the agent never learns the probe exists.
        """
        enabled = build_system_prompt(P1_PROFILE)
        disabled = build_system_prompt(P1_PROFILE, eval_probe_enabled=False)
        assert "evaluate_boundary" in enabled
        assert "evaluate_boundary" not in disabled
        for tool in (
            "write_candidate",
            "write_notes",
            "write_file",
            "run_python",
            "query_db",
        ):
            assert tool in disabled

    def test_workflow_heading_strict_by_default(self):
        """Default (strict) keeps the imperative 'REQUIRED' heading so weaker
        leaf models still read the workflow as a directive."""
        prompt = build_system_prompt(P1_PROFILE)
        assert "## Workflow (REQUIRED — execute every cycle)" in prompt
        assert "deviate when you have a better plan" not in prompt

    def test_workflow_heading_relaxed_when_requested(self):
        """prompt_strictness='relaxed' swaps only the heading to the deviatable
        framing; the four workflow steps are unchanged."""
        prompt = build_system_prompt(P1_PROFILE, prompt_strictness="relaxed")
        assert "## Workflow (REQUIRED — execute every cycle)" not in prompt
        assert "deviate when you have a better plan and say" in prompt
        assert "done(reason)" in prompt
        for step in (
            "Query the database first",
            "Analyze the pattern",
            "Plan for the frontier",
            "Emit and report",
        ):
            assert step in prompt

    def test_includes_candidate_schema(self):
        prompt = build_system_prompt(P1_PROFILE)
        assert "r_cos" in prompt
        assert "z_sin" in prompt
        assert "n_field_periods" in prompt
        assert "is_stellarator_symmetric" in prompt

    def test_includes_sandbox_policy_from_sandbox_ssot(self):
        prompt = build_system_prompt(P1_PROFILE)
        assert "## Sandbox" in prompt
        assert describe_sandbox_policy() in prompt
        assert "stdout is returned, tail-capped at 32KB" in prompt

    def test_includes_domain_context_block(self):
        """P1-only domain-context block carries the problem-specific
        seed-selection criteria and the sandbox tool inventory.

        Post-W2: the invariants previously duplicated here (NFP self-
        consistency, VMEC failure dictionary, dataset reality stats)
        live in MEMORY.md instead and reach the agent via
        ``build_system_prompt(..., memory_md_path=...)``. The covering
        test for those invariants is in
        ``test_observation_memory_md.py``. Keeping the assertions here
        focused on what the P1 template UNIQUELY contributes avoids
        double-pinning the same text.
        """
        prompt = build_system_prompt(P1_PROFILE)
        # Section anchors that are unique to the P1 domain context
        assert "## Domain context" in prompt
        assert "Current cold-start seed selection" in prompt
        assert "Tools beyond perturbation" in prompt
        # Problem framing line that survives in the template
        assert "check all three constraints for each proposal" in prompt
        # Seed-selection reality comes from harness.seeds (this is the
        # P1-specific information the durable laws block can't carry
        # because seed selection differs per problem)
        assert "`metrics.aspect_ratio` <= 6.8" in prompt
        assert "`metrics.average_triangularity` <= 0.05" in prompt
        assert "lowest `metrics.max_elongation`" in prompt
        # Tools surfaced (not prescribed)
        assert "generate_rotating_ellipse" in prompt
        assert "scipy.optimize" in prompt

    def test_domain_context_does_not_duplicate_memory_md_invariants(self):
        """Post-W2 cleanup: the NFP rule, failure dictionary, and
        dataset stats MUST NOT live in both the P1 domain template
        AND in MEMORY.md. The duplicates were removed in W2 — this
        test pins that they stay removed (the durable-laws block is
        their single source of truth)."""
        prompt = build_system_prompt(P1_PROFILE)
        # These strings were duplicated and have been removed. They
        # still reach the agent via MEMORY.md injection but the
        # default ``memory_md_path=None`` path here is the bare
        # template — so the assertions confirm the duplicates are
        # gone.
        assert "JACOBIAN_75_TIMES_BAD" not in prompt
        assert "pinned Hugging Face training split" not in prompt
        assert "same evaluated design" not in prompt
        assert "What the seeds are" not in prompt
        assert "Failure modes" not in prompt
        assert "transplant" not in prompt

    def test_memory_md_completes_the_picture(self):
        """When the governor passes ``memory_md_path`` the durable laws
        reach the agent — verifying that the invariants hoisted in
        W2 are still available end-to-end via the MEMORY.md route.
        """
        repo_root = Path(__file__).resolve().parents[2]
        memory_path = repo_root / "harness" / "DOMAIN.md"
        prompt = build_system_prompt(P1_PROFILE, memory_md_path=memory_path)
        # All the invariants previously asserted in the duplicate
        # block now surface through MEMORY.md instead.
        assert "JACOBIAN_75_TIMES_BAD" in prompt
        assert "did not converge" in prompt
        assert "self-consistency rule" in prompt or "NFP self-consistency" in prompt
        assert "pinned Hugging Face training split" in prompt
        assert "same evaluated design" in prompt
        # And the P1 domain block is still present
        assert "Tools beyond perturbation" in prompt

    def test_p1_domain_context_is_not_added_to_p2_or_p3(self):
        """The P1 domain block is P1-specific (seed selection differs
        per problem and the tools sub-section references the P1
        cold-start convention). Applying it to P2/P3 would contaminate
        those prompts with the wrong search prior."""
        for profile in (P2_PROFILE, P3_PROFILE):
            prompt = build_system_prompt(profile)
            assert "## Domain context" not in prompt
            assert "Current cold-start seed selection" not in prompt
            assert "Tools beyond perturbation" not in prompt

    def test_run_python_advertises_sandbox_isolation(self):
        """v5 live regression: agent's run_python script tried
        open('seeds/...') and crashed with FileNotFoundError because
        the sandbox cwd is an isolated tempdir, not RUN_DIR. The prompt
        MUST tell the model the sandbox is filesystem-isolated and that
        seeds must be passed in as code literals (read via read_file
        first)."""
        prompt = build_system_prompt(P1_PROFILE)
        assert "ISOLATED" in prompt or "isolated" in prompt
        assert "CANNOT open" in prompt
        assert "read_file" in prompt  # the recommended workaround

    def test_run_python_documents_candidate_cap(self):
        """C4 fix: agent must see the JSON boundary-file cap. Live regressions
        in v10 cycle 15 (lost 95 candidates) and v11b cycle 14 (lost 70)
        silently dropped entire batches when the agent's script produced
        more than 64 files. Prompt must surface the cap explicitly so
        the agent can size its sweeps accordingly. The value is derived
        from ``harness.sandbox.MAX_CANDIDATES`` (SSOT) — see
        :meth:`test_tools_block_advertises_current_max_candidates` for
        the drift detector."""
        from harness import sandbox

        prompt = build_system_prompt(P1_PROFILE)
        assert str(sandbox.MAX_CANDIDATES) in prompt
        assert "boundary files" in prompt
        assert "candidate_<n>.json" in prompt
        assert "other JSON" in prompt

    def test_tools_block_advertises_current_max_candidates(self, monkeypatch):
        """SSOT drift detector (Crucible Phase 3 finding F1-MERGED):
        the prompt's candidate-file cap must always reflect
        harness.sandbox.MAX_CANDIDATES. Hardcoding the literal value
        re-introduces the regression class the cap was raised to fix —
        operators bumping MAX_CANDIDATES without realising the prompt
        is silently lying to the agent."""
        from harness import sandbox as sandbox_mod

        monkeypatch.setattr(sandbox_mod, "MAX_CANDIDATES", 256)
        prompt = build_system_prompt(P1_PROFILE)
        assert "256" in prompt
        cap_idx = prompt.find("candidate_<n>.json")
        assert cap_idx >= 0
        cap_window = prompt[max(0, cap_idx - 80) : cap_idx]
        assert "128" not in cap_window

    def test_prompt_deprecates_inline_model_validate(self):
        """OS-sandbox refactor removed the runtime patch that silently
        canonicalised non-canonical boundaries fed to
        ``SurfaceRZFourier.model_validate``. The prompt must direct the
        agent to ``write_candidate`` (the canonicalisation SSOT) instead
        of validating inline."""
        prompt = build_system_prompt(P1_PROFILE)
        assert (
            "Do not call `model_validate` on user-constructed boundaries inline"
            in prompt
        )

    def test_includes_tool_call_fence_example(self):
        """Live-run regression: without an explicit ReAct fence example
        the model emits text-only responses every cycle (M4 failure mode
        per MULTI_TURN_AUTONOMY_PLAN.md). The system prompt MUST show
        the literal ``tool_call`` fence syntax with at least one JSON
        example so the model knows how to invoke a tool."""
        prompt = build_system_prompt(P1_PROFILE)
        # Calling-tools section anchor
        assert "Calling tools" in prompt
        # Literal opening + closing fences for tool_call (the protocol the
        # parser in turn_loop._TOOL_CALL_FENCE matches)
        assert "```tool_call" in prompt
        # At least one fully-formed JSON example with name + args keys
        assert '"name"' in prompt
        assert '"args"' in prompt
        # Reciprocal tool_result example so the model knows what comes back
        assert "```tool_result[" in prompt
        # Explicit mention that text-only ends the cycle (otherwise the
        # model thinks free-form prose is a valid response)
        assert "text-only" in prompt or "no ``tool_call``" in prompt
        # Terminal-call ordering rule: reads in the same response as a
        # terminal reject the whole response before any dispatch.
        assert "entire response" in prompt
        assert "no tools are dispatched" in prompt
        # Anti-regression: multi-terminal protocol error documented
        assert "protocol error" in prompt
        assert "only the first terminal is honored" in prompt

    def test_includes_world_model_schema_block(self):
        """The system prompt MUST expose the agent-visible slice of
        wm.sqlite so the agent does not pay a per-cycle schema-discovery
        tax. The slice is declared in harness.world_model_schema; this
        test verifies the block reaches the rendered prompt."""
        prompt = build_system_prompt(P1_PROFILE)
        assert "## World model schema" in prompt
        # Run and strategy discovery remain in the capability surface.
        # `experiments` maps prior runs to physics-oracle build via
        # constellaration_sha.
        assert "experiments(" in prompt
        assert "candidates(" in prompt
        assert "metrics(" in prompt
        assert "harness_cycles(" in prompt
        assert "strategies(" in prompt
        assert "strategy_edges(" in prompt
        assert "strategy_subtree(" not in prompt
        # Writes are scoped, reads are not — the DB persists across runs
        # and the prompt must invite cross-run queries.
        assert "experiment_id" in prompt
        assert "across runs" in prompt
        # JSON-key paths cannot be discovered via PRAGMA reflection — the
        # prompt is the only place the agent learns them.
        assert "$.metrics" in prompt
        assert "$.violations" in prompt
        assert "$.error" in prompt
        # Escape hatch for unmentioned tables/columns.
        assert "SELECT * FROM" in prompt

    def test_schema_block_present_for_all_problems(self):
        """The wm.sqlite schema is problem-agnostic; the schema block must
        appear in P1, P2, and P3 system prompts alike."""
        for profile in (P1_PROFILE, P2_PROFILE, P3_PROFILE):
            assert "## World model schema" in build_system_prompt(profile)

    def test_schema_block_does_not_enumerate_progress_kind_values(self):
        """Anti-regression: the minimalist decision (lock in 2026-05-13)
        omits the 11-value progress_kind enum from the prompt. Listing
        them would impose our categorical partition on the agent's
        state-space reasoning."""
        prompt = build_system_prompt(P1_PROFILE)
        # These five strings are the progress_kind values most likely to
        # leak in if someone re-adds the enum for "convenience". If they
        # appear, the minimalist contract is broken.
        for value in (
            "frontier_improved",
            "frontier_unchanged",
            "first_feasible",
            "feasibility_improved",
            "no_progress_signal",
        ):
            assert value not in prompt, (
                f"progress_kind enum value {value!r} leaked into prompt"
            )


def _build_msg(
    *,
    snapshot,
    run_dir,
    staging_dir,
    cycle_id: int = 1,
    candidates_emitted: int = 0,
    seeds_available: bool = False,
    profile=P1_PROFILE,
    experiment_id: int = 1,
):
    """Test-local default-bearing wrapper around :func:`build_state_message`."""
    return build_state_message(
        cycle_id=cycle_id,
        snapshot=snapshot,
        run_dir=run_dir,
        staging_dir=staging_dir,
        candidates_emitted=candidates_emitted,
        seeds_available=seeds_available,
        profile=profile,
        experiment_id=experiment_id,
    )


class TestBuildStateMessage:
    def test_state_includes_explicit_current_and_meta_lessons(self, tmp_path):
        current = tmp_path / "run" / "lessons.md"
        current.parent.mkdir()
        current.write_text("L01. current partial lesson", encoding="utf-8")
        meta = tmp_path / "run" / "priors" / "abc" / "lessons.md"
        meta.parent.mkdir(parents=True)
        meta.write_text("L01. cached prior-set lesson", encoding="utf-8")

        msg = build_state_message(
            cycle_id=2,
            snapshot=_snapshot(),
            run_dir=tmp_path / "run",
            staging_dir=tmp_path / "run" / "stg",
            candidates_emitted=0,
            seeds_available=False,
            profile=P1_PROFILE,
            experiment_id=1,
            explicit_lesson_sources=(
                ExplicitLessonSource("cached prior-set lessons", meta),
                ExplicitLessonSource("current run lessons", current),
            ),
        )

        assert "## Lessons context" in msg
        assert "cached prior-set lesson" in msg
        assert "current partial lesson" in msg
        assert msg.count(_LESSON_DRILL_AFFORDANCE) == 1
        assert "use `query_db`" in msg
        assert "`strategies`" in msg
        assert "Prior experiments in DB" not in msg

    def test_prior_lessons_exclude_active_db_path(self, tmp_path):
        active = tmp_path / "active"
        active.mkdir()
        active_db = active / "wm.sqlite"
        active_db.write_text("", encoding="utf-8")
        (active / "lessons.md").write_text("active lesson", encoding="utf-8")
        prior = tmp_path / "prior"
        prior.mkdir()
        (prior / "wm.sqlite").write_text("", encoding="utf-8")
        (prior / "lessons.md").write_text("prior lesson", encoding="utf-8")

        msg = build_state_message(
            cycle_id=2,
            snapshot=_snapshot(),
            run_dir=active,
            staging_dir=active / "stg",
            candidates_emitted=0,
            seeds_available=False,
            profile=P1_PROFILE,
            experiment_id=1,
            prior_runs_glob=str(tmp_path / "*" / "wm.sqlite"),
            active_db_path=active_db,
        )

        assert "prior lesson" in msg
        assert msg.count(_LESSON_DRILL_AFFORDANCE) == 1
        assert "use `query_db`" in msg
        assert "`strategies`" in msg
        assert "active lesson" not in msg

    def test_dual_lesson_sources_inject_drill_once(self, tmp_path):
        current = tmp_path / "run" / "lessons.md"
        current.parent.mkdir()
        current.write_text("L01. current", encoding="utf-8")
        active_db = tmp_path / "run" / "wm.sqlite"
        active_db.write_text("", encoding="utf-8")
        prior = tmp_path / "prior"
        prior.mkdir()
        (prior / "wm.sqlite").write_text("", encoding="utf-8")
        (prior / "lessons.md").write_text("L01. prior", encoding="utf-8")

        msg = build_state_message(
            cycle_id=2,
            snapshot=_snapshot(),
            run_dir=tmp_path / "run",
            staging_dir=tmp_path / "run" / "stg",
            candidates_emitted=0,
            seeds_available=False,
            profile=P1_PROFILE,
            experiment_id=1,
            prior_runs_glob=str(tmp_path / "*" / "wm.sqlite"),
            active_db_path=active_db,
            explicit_lesson_sources=(
                ExplicitLessonSource("current run lessons", current),
            ),
        )

        assert "L01. prior" in msg
        assert "L01. current" in msg
        assert msg.count(_LESSON_DRILL_AFFORDANCE) == 1

    def test_state_includes_experiment_id(self, tmp_path):
        """C1 fix: state must surface the agent's experiment_id so it can
        scope queries to the active experiment instead of guessing an ID."""
        msg = _build_msg(
            snapshot=_snapshot(),
            run_dir=tmp_path,
            staging_dir=tmp_path / "stg",
            cycle_id=84,
            experiment_id=38,
        )
        assert "experiment_id: 38" in msg
        assert "Cycle: 84" in msg
        # Anti-ambiguity: cycle_id != experiment_id so they cannot
        # be mistaken for each other

    def test_state_includes_prior_experiment_count_when_present(self, tmp_path):
        """Cross-run disambiguation: the per-experiment ``Cycle: 0 (0
        prior cycle(s) in this experiment)`` reads as a global emptiness
        claim without a complementary cross-run count. Surfacing the
        count of OTHER experiments in the DB is the concrete signal that
        history exists elsewhere (live v13 cycle 0 regression: agent
        cold-started blind to 1,775 prior P1-feasibles in the shared
        DB)."""
        msg = _build_msg(
            snapshot=_snapshot(prior_experiment_count=38),
            run_dir=tmp_path,
            staging_dir=tmp_path / "stg",
        )
        assert "Prior experiments in DB: 38" in msg

    def test_state_suppresses_prior_experiment_line_on_first_ever_run(self, tmp_path):
        """When the count is 0 (first-ever run on a fresh DB), suppress
        the line — rendering ``Prior experiments in DB: 0`` would just
        repeat the per-experiment zero signal already in ``Cycle: 0``."""
        msg = _build_msg(
            snapshot=_snapshot(prior_experiment_count=0),
            run_dir=tmp_path,
            staging_dir=tmp_path / "stg",
        )
        assert "Prior experiments in DB" not in msg

    def test_renders_state_pointers(self, tmp_path):
        snap = _snapshot(
            pending_count=2, running_count=1, done_count=4, feasible_count=2
        )
        msg = _build_msg(
            snapshot=snap,
            run_dir=tmp_path,
            staging_dir=tmp_path / "stg",
            cycle_id=3,
        )
        assert "Cycle: 3" in msg
        assert "2 pending" in msg
        assert "1 running" in msg
        assert "4 done" in msg
        assert "Feasible candidates so far: 2" in msg

    def test_shows_best_feasible_in_native_units_p1(self, tmp_path):
        """P1 minimizes max_elongation. ``frontier_value`` is stored
        direction-normalised (higher-is-better → negated for minimize),
        so the renderer must un-negate and label with the native metric
        name. Live evidence (V10 cycle 79): frontier_value=-2.3329
        corresponds to max_elongation=2.3329."""
        snap = _snapshot(frontier_value=-2.3329)
        msg = _build_msg(snapshot=snap, run_dir=tmp_path, staging_dir=tmp_path / "stg")
        assert "Best feasible max_elongation: 2.3329" in msg
        # Anti-regression: do not render the misleading signed scalar
        assert "Best feasible objective_value:" not in msg
        assert "-2.3329" not in msg

    def test_shows_best_feasible_in_native_units_p2(self, tmp_path):
        """P2 maximizes magnetic gradient scale length. direction='maximize',
        so direction-normalised value equals raw — no negation."""
        snap = _snapshot(frontier_value=8.61)
        msg = _build_msg(
            snapshot=snap,
            run_dir=tmp_path,
            staging_dir=tmp_path / "stg",
            profile=P2_PROFILE,
        )
        assert (
            f"Best feasible {P2_PROFILE.frontier_recipe.objective_metric}: 8.6100"
            in msg
        )

    def test_shows_best_infeasible_when_present_p1(self, tmp_path):
        """The most-attractive infeasible candidate's raw metric is rendered
        alongside the feasible best. Both axes inform the agent's next move."""
        snap = _snapshot(
            frontier_value=-2.3329,
            best_infeasible_objective_value=-2.181,
        )
        msg = _build_msg(snapshot=snap, run_dir=tmp_path, staging_dir=tmp_path / "stg")
        assert "Best feasible max_elongation: 2.3329" in msg
        assert "Best infeasible max_elongation: 2.1810" in msg

    def test_p3_renders_native_lgradb_and_flags_pareto_axis(self, tmp_path):
        """P3 stores objective_value un-negated (direction='maximize') so the
        scalar IS native lgradB. Label it explicitly and remind the agent
        aspect_ratio is the other Pareto axis (the agent must query
        raw_json for it). Anti-regression vs the previous label
        'objective_value', which read as a hypervolume scalar but is
        actually a single-axis projection."""
        snap = _snapshot(frontier_value=5.6, best_infeasible_objective_value=4.2)
        msg = _build_msg(
            snapshot=snap,
            run_dir=tmp_path,
            staging_dir=tmp_path / "stg",
            profile=P3_PROFILE,
        )
        assert "Best feasible lgradB (native): 5.6000" in msg
        assert "P3 is multi-objective" in msg
        assert "aspect_ratio" in msg
        # The P3 path does not render a 'Best infeasible <metric>:' line —
        # only the feasible-side scalar (worker stores objective_value
        # un-negated only on the feasible candidates' frontier query).
        assert "Best infeasible lgradB" not in msg

    def test_does_not_render_gap_or_blocker(self, tmp_path):
        """Anti-regression: state message must not pre-frame the gap to
        target or call out a dominant violation. Both would install a
        greedy/exploitation bias (gap framing: 'narrow the gap'; blocker
        framing: 'push this constraint'). Capability-eval requires the
        agent to derive both from query_db if it wants them."""
        snap = _snapshot(
            frontier_value=-2.3329,
            best_infeasible_objective_value=-2.181,
            best_feasibility=0.548,
        )
        msg = _build_msg(snapshot=snap, run_dir=tmp_path, staging_dir=tmp_path / "stg")
        assert "gap" not in msg.lower()
        assert "blocked by" not in msg.lower()
        assert "target" not in msg.lower()

    def test_falls_back_to_worst_violation_when_no_objective(self, tmp_path):
        """Pre-first-evaluation cycles have neither a frontier nor any
        infeasible objective — only the worst-constraint-violation scalar
        from candidates that failed before yielding an objective. The
        rendered label must communicate the sign convention: 0 means
        feasible, >0 is the L-infinity violation magnitude (NOT slack).
        The prior 'feasibility margin' framing inverted the colloquial
        reading."""
        snap = _snapshot(best_feasibility=0.123)
        msg = _build_msg(snapshot=snap, run_dir=tmp_path, staging_dir=tmp_path / "stg")
        assert (
            "Closest-to-feasible candidate's worst-constraint violation: 0.1230" in msg
        )
        assert "smaller is closer" in msg
        assert "metrics.is_feasible" in msg
        assert "tolerance-aware decision" in msg

    def test_no_objective_lines_when_no_data(self, tmp_path):
        """Cycle 0 / pre-first-eval: no frontier, no infeasible objective,
        no violation magnitude. None of the objective lines should appear."""
        msg = _build_msg(
            snapshot=_snapshot(), run_dir=tmp_path, staging_dir=tmp_path / "stg"
        )
        assert "Best feasible" not in msg
        assert "Best infeasible" not in msg
        assert "worst-constraint violation" not in msg

    def test_shows_notes_mtime_when_present(self, tmp_path):
        notes = tmp_path / "notes.md"
        notes.write_text("hello")
        msg = _build_msg(
            snapshot=_snapshot(), run_dir=tmp_path, staging_dir=tmp_path / "stg"
        )
        assert "notes.md (last modified:" in msg

    def test_omits_notes_line_when_absent(self, tmp_path):
        msg = _build_msg(
            snapshot=_snapshot(), run_dir=tmp_path, staging_dir=tmp_path / "stg"
        )
        assert "notes.md" not in msg

    def test_shows_seeds_line_when_available(self, tmp_path):
        msg = _build_msg(
            snapshot=_snapshot(),
            run_dir=tmp_path,
            staging_dir=tmp_path / "stg",
            cycle_id=0,
            seeds_available=True,
        )
        assert "seeds/" in msg
        assert "cycle 0 only" not in msg

    def test_omits_seeds_line_when_unavailable(self, tmp_path):
        msg = _build_msg(
            snapshot=_snapshot(), run_dir=tmp_path, staging_dir=tmp_path / "stg"
        )
        assert "seeds/" not in msg

    def test_includes_staging_relative_path(self, tmp_path):
        staging = tmp_path / "cycle_0001_staging"
        staging.mkdir()
        msg = _build_msg(snapshot=_snapshot(), run_dir=tmp_path, staging_dir=staging)
        assert "cycle_0001_staging" in msg

    def test_reports_running_candidate_count(self, tmp_path):
        msg = _build_msg(
            snapshot=_snapshot(),
            run_dir=tmp_path,
            staging_dir=tmp_path / "stg",
            candidates_emitted=4,
        )
        assert "candidates emitted this cycle so far: 4" in msg

    def test_omits_promotion_trim_on_default_single_lineage(self, tmp_path):
        """k=1 uses promote_atomic, which does not trim. Disclosing a
        FIRST-N cap would be a false budget."""
        msg = _build_msg(
            snapshot=_snapshot(), run_dir=tmp_path, staging_dir=tmp_path / "stg"
        )
        assert "Promotion accepts up to" not in msg

    def test_discloses_promotion_trim_when_parallel_lineages_trim(self, tmp_path):
        msg = build_state_message(
            cycle_id=1,
            snapshot=_snapshot(),
            run_dir=tmp_path,
            staging_dir=tmp_path / "stg",
            candidates_emitted=0,
            seeds_available=False,
            profile=P1_PROFILE,
            experiment_id=1,
            archive_config=StrategyArchiveConfig(parallel_lineages_k=2),
        )
        assert "Promotion accepts up to 8 admissible unique designs per lineage" in msg

    def test_omits_promotion_trim_line_when_cap_zero(self, tmp_path):
        """A cap of 0 disables trimming entirely, so the disclosure line
        must not render (it would be false)."""
        msg = build_state_message(
            cycle_id=1,
            snapshot=_snapshot(),
            run_dir=tmp_path,
            staging_dir=tmp_path / "stg",
            candidates_emitted=0,
            seeds_available=False,
            profile=P1_PROFILE,
            experiment_id=1,
            archive_config=StrategyArchiveConfig(
                parallel_lineages_k=2,
                max_candidates_per_cycle_per_lineage=0,
            ),
        )
        assert "Promotion accepts up to" not in msg

    def test_staging_must_be_under_run_dir(self, tmp_path):
        outside = Path("/tmp/elsewhere")
        with pytest.raises(ValueError):
            _build_msg(snapshot=_snapshot(), run_dir=tmp_path, staging_dir=outside)
