"""Tests for harness.observation strategy block (W1D of STRATEGY_ARCHIVE_PLAN).

The strategy block is suffixed to ``build_state_message`` when the
optional ``conn`` and ``constellaration_sha`` parameters are supplied. It
renders the top-K rows of the ``strategies`` table for the matching
``constellaration_sha``, ordered by the normalized composite UCT score
defined in plan §6.5.

These tests pin:

* the kwarg backwards-compat contract (``conn=None`` skips the block),
* the empty-archive rendering ("no strategies recorded ..." sentinel),
* the UCT ordering when rewards/visits vary,
* the NULL-EMA tolerance (COALESCE in the SQL must mean no row crashes),
* the cycle-0 zero-visits clamp (``MAX(total_visits, 1)`` keeps LN well-
  defined),
* the parents column COALESCE to ``'(root)'`` for edge-less rows,
* the per-``constellaration_sha`` filter (cross-oracle rows excluded).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

from ai_scientist.memory.schema import configure_writable_connection, init_db
from ai_scientist.problem_profiles import get_problem_profile
from harness.conductor import AlgorithmicConductor, ConductorRequest
from harness.observation import build_state_message
from harness.p1_parent_plan import assign_p1_parents, p1_parent_instruction
from harness.recorder import ensure_harness_table
from harness.strategy_config import StrategyArchiveConfig
from harness.strategy_selection import archive_selector_config
from harness.types import CycleSnapshot

P1_PROFILE = get_problem_profile("p1")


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


def _open_fresh_db(tmp_path: Path) -> sqlite3.Connection:
    """Initialise wm.sqlite and return a writable connection."""
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    configure_writable_connection(conn)
    conn.row_factory = sqlite3.Row
    ensure_harness_table(conn)
    return conn


def _insert_experiment(conn: sqlite3.Connection, sha: str = "cs-main") -> int:
    cur = conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-05-20T00:00:00Z', '{}', 'g', ?, NULL)
        """,
        (sha,),
    )
    eid = cur.lastrowid
    assert eid is not None
    return int(eid)


def _insert_strategy(
    conn: sqlite3.Connection,
    *,
    sha: str,
    experiment_id: int,
    summary: str = "summary",
    kind: str = "novel",
    provenance: str = "agent_authored",
    reward_ema: float | None = None,
    surprise_ema: float | None = None,
    visits: int = 0,
) -> None:
    conn.execute(
        """
        INSERT INTO strategies
            (sha, experiment_id, summary, kind, provenance,
             reward_ema, surprise_ema, visits, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, '2026-05-20T00:00:00Z')
        """,
        (
            sha,
            experiment_id,
            summary,
            kind,
            provenance,
            reward_ema,
            surprise_ema,
            visits,
        ),
    )


def _insert_candidate_metric(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    sha: str,
    cycle_id: int,
    feasibility: float,
    is_feasible: int,
    max_elongation: float,
    objective_value: float = 1.0,
    violations: dict[str, float] | None = None,
) -> None:
    cursor = conn.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             operator_family, model_route, cycle_id)
        VALUES (?, 'p1', '{}', ?, 'done:test', ?, ?, 'test', ?)
        """,
        (
            experiment_id,
            cycle_id * 1000,
            f"design-{sha}-{cycle_id}",
            sha,
            cycle_id,
        ),
    )
    candidate_id = cursor.lastrowid
    assert candidate_id is not None
    conn.execute(
        """
        INSERT INTO metrics
            (candidate_id, raw_json, feasibility, objective, hv,
             is_feasible, objective_value)
        VALUES (?, ?, ?, ?, NULL, ?, ?)
        """,
        (
            int(candidate_id),
            json.dumps(
                {
                    "metrics": {"max_elongation": max_elongation},
                    "violations": {} if violations is None else violations,
                }
            ),
            feasibility,
            max_elongation,
            is_feasible,
            objective_value,
        ),
    )


def _build_msg(
    *,
    conn=None,
    constellaration_sha=None,
    archive_config: StrategyArchiveConfig | None = None,
    prior_runs_glob: str | None = None,
    tmp_path,
    **kwargs,
):
    """Wrapper that fills in CycleSnapshot defaults and run/staging paths."""
    snapshot = kwargs.pop("snapshot", _snapshot())
    return build_state_message(
        cycle_id=kwargs.pop("cycle_id", 1),
        snapshot=snapshot,
        run_dir=tmp_path,
        staging_dir=tmp_path / "stg",
        candidates_emitted=kwargs.pop("candidates_emitted", 0),
        seeds_available=kwargs.pop("seeds_available", False),
        profile=kwargs.pop("profile", P1_PROFILE),
        experiment_id=kwargs.pop("experiment_id", 1),
        conn=conn,
        constellaration_sha=constellaration_sha,
        archive_config=archive_config,
        prior_runs_glob=prior_runs_glob,
        p1_parent_directive=kwargs.pop("p1_parent_directive", None),
    )


class TestBackwardsCompat:
    def test_build_state_message_skips_strategy_block_when_conn_none(self, tmp_path):
        """Legacy callers (passing neither ``conn`` nor ``constellaration_sha``)
        must continue to receive the state block alone — wave W2 has not
        yet wired the governor to pass them, so this is a real production
        code path until then."""
        msg = _build_msg(tmp_path=tmp_path)
        assert "## Strategy archive" not in msg

    def test_previous_lessons_injected_above_strategy_block(self, tmp_path):
        prior_run = tmp_path / "prior-run"
        prior_run.mkdir()
        (prior_run / "wm.sqlite").write_text("")
        (prior_run / "lessons.md").write_text("L01. lesson marker", encoding="utf-8")
        conn = _open_fresh_db(tmp_path)
        try:
            _insert_experiment(conn, sha="cs-main")
            conn.commit()

            msg = _build_msg(
                conn=conn,
                constellaration_sha="cs-main",
                prior_runs_glob=str(prior_run / "wm.sqlite"),
                tmp_path=tmp_path,
            )

            lessons_idx = msg.find("## Previous run lessons")
            archive_idx = msg.find("## Strategy archive")
            assert 0 <= lessons_idx < archive_idx
            assert "L01. lesson marker" in msg
        finally:
            conn.close()
        # And the state block must still be intact
        assert "Cycle: 1" in msg

    def test_build_state_message_skips_strategy_block_when_sha_none(self, tmp_path):
        """``conn`` without ``constellaration_sha`` is also a skip — the SQL
        scope is meaningless without a physics-oracle pivot."""
        conn = _open_fresh_db(tmp_path)
        try:
            msg = _build_msg(tmp_path=tmp_path, conn=conn)
            assert "## Strategy archive" not in msg
        finally:
            conn.close()


class TestRendering:
    def test_build_state_message_renders_empty_table_when_no_strategies(self, tmp_path):
        """Empty archive must produce an explicit "(no strategies recorded
        ...)" sentinel — not a silent skip. The header anchors the block
        even when the table body is empty so the agent reads it as a
        meaningful "nothing here yet" signal."""
        conn = _open_fresh_db(tmp_path)
        try:
            _insert_experiment(conn, sha="cs-main")
            conn.commit()
            msg = _build_msg(
                tmp_path=tmp_path, conn=conn, constellaration_sha="cs-main"
            )
            assert "## Strategy archive" in msg
            assert "no strategies recorded" in msg
            # Anti-regression: no table header rendered for empty archive
            assert "| sha " not in msg
        finally:
            conn.close()

    def test_build_state_message_renders_strategies_ordered_by_uct(self, tmp_path):
        """Three strategies with varying reward / visits: the renderer must
        order them by the normalized composite UCT, not by insertion order
        or by raw reward. The strategy with the highest normalized
        reward AND under-visited should outrank the strategy with the
        highest raw reward but more visits.
        """
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            # high reward, many visits -> reward_norm=1.0 but tiny exploration
            _insert_strategy(
                conn,
                sha="aaaaaaaaaaaa",
                experiment_id=eid,
                summary="high reward many visits",
                reward_ema=0.9,
                surprise_ema=0.1,
                visits=50,
            )
            # mid reward, very few visits -> moderate reward_norm + big bonus
            _insert_strategy(
                conn,
                sha="bbbbbbbbbbbb",
                experiment_id=eid,
                summary="mid reward few visits",
                reward_ema=0.5,
                surprise_ema=0.3,
                visits=1,
            )
            # low reward, many visits -> reward_norm=0 + tiny bonus
            _insert_strategy(
                conn,
                sha="cccccccccccc",
                experiment_id=eid,
                summary="low reward many visits",
                reward_ema=0.1,
                surprise_ema=0.0,
                visits=50,
            )
            conn.commit()

            msg = _build_msg(
                tmp_path=tmp_path, conn=conn, constellaration_sha="cs-main"
            )
            # All three should appear in the table
            idx_a = msg.find("aaaaaaaaaaaa")
            idx_b = msg.find("bbbbbbbbbbbb")
            idx_c = msg.find("cccccccccccc")
            assert idx_a >= 0 and idx_b >= 0 and idx_c >= 0
            # Under UCT with sqrt(2) constant and total_visits=101, the
            # exploration bonus for visits=1 (~1.36) easily beats the
            # 0.4 normalized-reward gap between b and a. So b > a > c.
            assert idx_b < idx_a < idx_c, (
                f"Expected UCT-driven order b > a > c (b={idx_b}, a={idx_a}, c={idx_c})"
            )
        finally:
            conn.close()

    def test_strategy_block_prefers_distilled_summary_when_present(self, tmp_path):
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            _insert_strategy(
                conn,
                sha="strategy001",
                experiment_id=eid,
                summary="legacy one-liner",
            )
            conn.execute(
                """
                UPDATE strategies
                SET summary_md = '[strategy:strategy001] distilled paragraph'
                WHERE sha = 'strategy001'
                """
            )
            conn.commit()

            msg = _build_msg(
                tmp_path=tmp_path,
                conn=conn,
                constellaration_sha="cs-main",
            )

            assert "distilled paragraph" in msg
            assert "legacy one-liner" not in msg
        finally:
            conn.close()

    def test_build_state_message_uct_handles_null_reward_ema(self, tmp_path):
        """A strategy with NULL ``reward_ema`` (untouched since insert)
        must not crash the SQL — the COALESCE in the score formula
        substitutes the cold-start 0.5 default. Live shape: cycle-0
        archive has just-transferred priors with NULL EMAs."""
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            _insert_strategy(
                conn,
                sha="nnnnnnnnnnnn",
                experiment_id=eid,
                summary="never observed",
                reward_ema=None,
                surprise_ema=None,
                visits=0,
            )
            _insert_strategy(
                conn,
                sha="oooooooooooo",
                experiment_id=eid,
                summary="observed once",
                reward_ema=0.7,
                surprise_ema=0.1,
                visits=1,
            )
            conn.commit()
            # Must not raise
            msg = _build_msg(
                tmp_path=tmp_path, conn=conn, constellaration_sha="cs-main"
            )
            assert "nnnnnnnnnnnn" in msg
            assert "oooooooooooo" in msg
            # NULL reward cell renders as '-' so the agent can distinguish
            # 'unobserved' from 'observed zero'
            assert "| - |" in msg
        finally:
            conn.close()

    def test_build_state_message_uct_handles_zero_total_visits_at_cycle_zero(
        self, tmp_path
    ):
        """At cycle 0 every transferred prior has ``visits=0``, so
        ``SUM(visits) = 0``. The ``MAX(total_visits, 1)`` clamp keeps
        ``LN(...)`` finite (LN(1) = 0) and the score reduces to pure
        normalized reward — the intentional cold-start bias toward the
        transferred priors. The rendering must not raise."""
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            _insert_strategy(
                conn,
                sha="zzzzzzzzzzzz",
                experiment_id=eid,
                summary="transferred prior",
                reward_ema=0.6,
                surprise_ema=0.2,
                visits=0,
            )
            conn.commit()
            msg = _build_msg(
                tmp_path=tmp_path, conn=conn, constellaration_sha="cs-main"
            )
            assert "zzzzzzzzzzzz" in msg
            # visits cell is rendered as 0
            assert " 0 |" in msg
        finally:
            conn.close()

    def test_build_state_message_parents_column_renders_root_for_no_edges(
        self, tmp_path
    ):
        """A strategy with no parent edges must render ``(root)`` in the
        parents column — the COALESCE on ``GROUP_CONCAT`` is what
        produces that label, not a Python-side branch."""
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            _insert_strategy(
                conn,
                sha="rrrrrrrrrrrr",
                experiment_id=eid,
                summary="root node",
                reward_ema=0.5,
                visits=1,
            )
            conn.commit()
            msg = _build_msg(
                tmp_path=tmp_path, conn=conn, constellaration_sha="cs-main"
            )
            assert "(root)" in msg
            # And the parents column on this row must contain it
            row_line = next(line for line in msg.splitlines() if "rrrrrrrrrrrr" in line)
            assert "(root)" in row_line
        finally:
            conn.close()

    def test_build_state_message_parents_column_renders_concatenation(self, tmp_path):
        """Multi-parent (crossover) nodes must list both parent SHAs in
        the parents column. The SQL uses ``GROUP_CONCAT`` with a ``', '``
        separator."""
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            _insert_strategy(
                conn,
                sha="parent111111",
                experiment_id=eid,
                summary="parent A",
                reward_ema=0.4,
                visits=2,
            )
            _insert_strategy(
                conn,
                sha="parent222222",
                experiment_id=eid,
                summary="parent B",
                reward_ema=0.4,
                visits=2,
            )
            _insert_strategy(
                conn,
                sha="childcrosvr1",
                experiment_id=eid,
                summary="crossover",
                kind="crossover",
                reward_ema=0.6,
                visits=1,
            )
            conn.execute(
                "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
                ("parent111111", "childcrosvr1"),
            )
            conn.execute(
                "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
                ("parent222222", "childcrosvr1"),
            )
            conn.commit()
            msg = _build_msg(
                tmp_path=tmp_path, conn=conn, constellaration_sha="cs-main"
            )
            # Find the crossover row and verify both parents are listed
            row = next(line for line in msg.splitlines() if "childcrosvr1" in line)
            assert "parent111111" in row
            assert "parent222222" in row
        finally:
            conn.close()

    def test_build_state_message_filters_by_constellaration_sha(self, tmp_path):
        """Strategies from a different ``constellaration_sha`` (i.e.
        physics oracle version) must NOT appear — they are not
        directly comparable. The SQL filter is the only protection;
        this test catches regressions that drop the WHERE clause."""
        conn = _open_fresh_db(tmp_path)
        try:
            eid_main = _insert_experiment(conn, sha="cs-main")
            eid_other = _insert_experiment(conn, sha="cs-other")
            _insert_strategy(
                conn,
                sha="mainstrat001",
                experiment_id=eid_main,
                summary="main oracle",
                reward_ema=0.5,
                visits=1,
            )
            _insert_strategy(
                conn,
                sha="otherstrat02",
                experiment_id=eid_other,
                summary="other oracle",
                reward_ema=0.9,
                visits=1,
            )
            conn.commit()
            msg = _build_msg(
                tmp_path=tmp_path, conn=conn, constellaration_sha="cs-main"
            )
            assert "mainstrat001" in msg
            assert "otherstrat02" not in msg
        finally:
            conn.close()

    def test_build_state_message_respects_top_k_implicit_15(self, tmp_path):
        """The strategy block caps at top-K=15 rows by default (memory
        efficiency guardrail). Insert 20 strategies and verify the
        rendered table has at most 15 data rows."""
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            for i in range(20):
                _insert_strategy(
                    conn,
                    sha=f"s{i:011d}",  # 12-char sha (s + 11 digits)
                    experiment_id=eid,
                    summary=f"strategy {i}",
                    reward_ema=float(i) / 20.0,
                    visits=1,
                )
            conn.commit()
            msg = _build_msg(
                tmp_path=tmp_path, conn=conn, constellaration_sha="cs-main"
            )
            # Count rendered data rows by counting unique strategy SHAs
            # (summaries are not unique-substring-safe: "strategy 1" is a
            # substring of "strategy 10").
            rendered = sum(1 for i in range(20) if f"s{i:011d}" in msg)
            assert rendered <= 15, f"expected <=15 rows, got {rendered}"
            assert rendered == 15
        finally:
            conn.close()

    def test_strategy_block_appended_after_state_block(self, tmp_path):
        """Layout: the state block comes first, then the strategy block.
        The agent reads top-down; reversing the order would push the
        per-turn pointers out of the model's most-recent attention."""
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            _insert_strategy(
                conn,
                sha="aaaaaaaaaaaa",
                experiment_id=eid,
                summary="one strategy",
                reward_ema=0.5,
                visits=1,
            )
            conn.commit()
            msg = _build_msg(
                tmp_path=tmp_path, conn=conn, constellaration_sha="cs-main"
            )
            state_idx = msg.find("## State")
            archive_idx = msg.find("## Strategy archive")
            assert 0 <= state_idx < archive_idx
        finally:
            conn.close()


class TestArchiveCapabilities:
    def test_populated_archive_omits_policy_overlays(self, tmp_path):
        """Measured strategies stay discoverable without prescriptive overlays.

        These rows previously produced all three policy overlays: productivity,
        constraint pressure, and a crossover recommendation between split axes.
        """
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            for cycle_id, (sha, violation, elongation) in enumerate(
                (("lowviolat01", 0.20, 4.0), ("lowelongat1", 0.30, 2.0))
            ):
                _insert_strategy(
                    conn,
                    sha=sha,
                    experiment_id=eid,
                    reward_ema=0.8,
                    visits=2,
                )
                conn.execute(
                    "UPDATE strategies SET constraint_overshoot_json = ? WHERE sha = ?",
                    (
                        json.dumps(
                            {
                                "iota_edge": {
                                    "n_violating": 1,
                                    "mean_overshoot": violation,
                                    "min_overshoot": violation,
                                }
                            }
                        ),
                        sha,
                    ),
                )
                _insert_candidate_metric(
                    conn,
                    experiment_id=eid,
                    sha=sha,
                    cycle_id=cycle_id,
                    feasibility=violation,
                    is_feasible=0,
                    max_elongation=elongation,
                    violations={"iota_edge": violation},
                )
            conn.commit()

            msg = _build_msg(
                tmp_path=tmp_path, conn=conn, constellaration_sha="cs-main"
            )

            assert "## Strategy archive" in msg
            assert "lowviolat01" in msg
            assert "lowelongat1" in msg
            assert "## Strategy productivity" not in msg
            assert "## Constraint pressure" not in msg
            assert "A crossover authored as" not in msg
        finally:
            conn.close()


def test_archive_ancestry_control_changes_conductor_and_prompt_ranking(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        experiment = _insert_experiment(conn)
        for sha, reward in (
            ("prolific", 0.9),
            ("alternative", 0.1),
            ("child-one", 0.1),
            ("child-two", 0.1),
        ):
            _insert_strategy(
                conn, experiment_id=experiment, sha=sha, reward_ema=reward, visits=10
            )
        conn.executemany(
            "INSERT INTO strategy_edges(parent_sha, child_sha) VALUES ('prolific', ?)",
            [("child-one",), ("child-two",)],
        )
        conn.commit()
        conductor = AlgorithmicConductor((3,).__getitem__)
        for config, expected in (
            (StrategyArchiveConfig(p1_search_policy="archive"), "alternative"),
            (StrategyArchiveConfig(p1_search_policy="archive-no-ancestry"), "prolific"),
        ):
            request = ConductorRequest(experiment, "cs-main", 1, 0, config)
            (leaf,) = conductor.select(conn, request)
            assert leaf.parent_sha == expected
            assert leaf.target_nfp == 3
            assert leaf.directive is None
            message = _build_msg(
                tmp_path=tmp_path,
                conn=conn,
                constellaration_sha="cs-main",
                experiment_id=experiment,
                archive_config=config,
            )
            ranking = message.split("## Strategy archive", 1)[1].splitlines()
            assert ranking[3].startswith(f"| {expected} |")
            assert "| child-one | novel | summary | prolific |" in message
        for use_behavior_diversity in (False, True):
            control = archive_selector_config(
                "cs-main", "archive", use_behavior_diversity=use_behavior_diversity
            )
            ablation = archive_selector_config(
                "cs-main",
                "archive-no-ancestry",
                use_behavior_diversity=use_behavior_diversity,
            )
            assert ablation == replace(control, child_penalty_mode="off")
    finally:
        conn.close()


def test_p1_parent_policy_changes_the_measured_shape_and_reserves_a_new_family(
    tmp_path,
):
    conn = _open_fresh_db(tmp_path)
    try:
        experiment = _insert_experiment(conn)
        for sha, elongation, surprise in (("best", 1.5, 0.0), ("unusual", 1.9, 1.0)):
            _insert_strategy(
                conn, experiment_id=experiment, sha=sha, surprise_ema=surprise
            )
            _insert_candidate_metric(
                conn,
                experiment_id=experiment,
                sha=sha,
                cycle_id=0,
                feasibility=0.001,
                is_feasible=1,
                max_elongation=elongation,
            )

        def render(policy, cycle):
            directive = None
            if policy != "archive":
                (parent,) = assign_p1_parents(
                    conn,
                    experiment_id=experiment,
                    cycle_id=cycle,
                    k=1,
                    use_surprise=policy == "candidate",
                )
                directive = p1_parent_instruction(parent)
            return _build_msg(
                conn=conn,
                constellaration_sha="cs-main",
                tmp_path=tmp_path,
                cycle_id=cycle,
                archive_config=StrategyArchiveConfig(p1_search_policy=policy),
                p1_parent_directive=directive,
            )

        assert "design-best-0" in render("candidate", 0)
        assert "design-unusual-0" in render("candidate", 1)
        assert "design-best-0" in render("candidate-no-surprise", 1)
        assert "Explore a new P1 design family" in render("candidate", 3)
        assert "Explore a new P1 design family" in render("candidate-no-surprise", 3)
        assert "Start from measured P1 candidate" not in render("archive", 0)
    finally:
        conn.close()
