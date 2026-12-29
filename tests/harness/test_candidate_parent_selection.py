from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from harness import governor
from harness.conductor import AlgorithmicConductor, ConductorRequest
from harness.decision_client import FileClient
from harness.p1_parent_plan import assign_p1_parents
from harness.strategy_config import StrategyArchiveConfig
from harness.strategy_selection import select_candidate_parents


def _strategy(
    conn: sqlite3.Connection,
    sha: str,
    *,
    surprise: float | None = None,
    experiment_id: int = 1,
    content_sha: str | None = None,
) -> None:
    conn.execute(
        """INSERT INTO strategies
        (sha, content_sha, experiment_id, summary, kind, provenance,
         surprise_ema, created_at)
        VALUES (?, ?, ?, 'strategy', 'novel', 'agent_authored', ?, 'today')""",
        (sha, content_sha, experiment_id, surprise),
    )


def _candidate(
    conn: sqlite3.Connection,
    *,
    tag: str = "",
    objective: float | str | None = 2.0,
    violation: float | str = 0.0,
    is_feasible: int = 1,
    status: str = "done:20261118T120000",
    design_hash: str | None = None,
    experiment_id: int = 1,
    problem: str = "p1",
    nfp: object = 3,
    raw_json: str = '{"metrics": {}}',
    params_json: str | None = None,
    with_metric: bool = True,
    lineage_id: int = 0,
) -> int:
    cursor = conn.execute(
        """INSERT INTO candidates
        (experiment_id, problem, params_json, seed, status, design_hash,
         operator_family, lineage_id)
        VALUES (?, ?, ?, 0, ?, ?, ?, ?)""",
        (
            experiment_id,
            problem,
            json.dumps({"n_field_periods": nfp})
            if params_json is None
            else params_json,
            status,
            "temporary" if design_hash is None else design_hash,
            tag,
            lineage_id,
        ),
    )
    assert cursor.lastrowid is not None
    candidate_id = int(cursor.lastrowid)
    if design_hash is None:
        conn.execute(
            "UPDATE candidates SET design_hash = ? WHERE id = ?",
            (f"shape-{candidate_id}", candidate_id),
        )
    if with_metric:
        conn.execute(
            """INSERT INTO metrics
            (candidate_id, raw_json, feasibility, objective, is_feasible,
             objective_value)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (candidate_id, raw_json, violation, objective, is_feasible, -99.0),
        )
    return candidate_id


def _other_experiment(conn: sqlite3.Connection, revision: str = "other") -> int:
    cursor = conn.execute(
        """INSERT INTO experiments
        (started_at, config_json, git_sha, constellaration_sha)
        VALUES ('today', '{}', 'git', ?)""",
        (revision,),
    )
    assert cursor.lastrowid is not None
    return int(cursor.lastrowid)


def test_qualified_plans_share_only_one_decisions_measurements(
    tmp_path, harness_db, monkeypatch
):
    conn = harness_db
    db_path = Path(conn.execute("PRAGMA database_list").fetchone()["file"])
    config = governor.GovernorConfig(
        problem="p1",
        experiment_id=1,
        db_path=db_path,
        run_dir=tmp_path,
        decision_client=FileClient(tmp_path / "unused"),
        workers=0,
        strategy_archive=StrategyArchiveConfig(
            parallel_lineages_k=4, p1_search_policy="candidate-ancestry"
        ),
        qualified_design_inputs=True,
        bounded_proposal_width=True,
        max_promoted_per_cycle=1,
    )
    for objective, tag in enumerate("ABCDE", start=2):
        _strategy(conn, tag, surprise=objective - 2)
        _candidate(conn, tag=tag, objective=objective)
    conn.execute(
        "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES ('E', 'A'), ('E', 'B')"
    )
    conn.commit()

    started = []

    def suppress_launch(spec, **kwargs):
        started.append(spec.parent_strategy_sha)
        raise RuntimeError("launch suppressed")

    monkeypatch.setattr(governor, "_start_leaf_process", suppress_launch)
    statements = []
    with closing(sqlite3.connect(db_path, timeout=0)) as writer:

        def trace(sql):
            statements.append(sql)
            if "WITH latest_metrics AS" in sql and not writer.total_changes:
                with writer:
                    writer.execute(
                        "UPDATE strategies SET surprise_ema=10 WHERE sha='C'"
                    )

        conn.set_trace_callback(trace)
        for cycle in (1, 2):
            governor._run_parallel_leaves(
                config, conn, cycle_id=cycle, constellaration_sha="const_sha"
            )
        conn.set_trace_callback(None)
        assert writer.total_changes == 1

    rows = conn.execute(
        "SELECT chosen_plan_json, shadow_plan_json, signal_shadow_plan_json "
        "FROM conductor_decisions ORDER BY cycle_id"
    ).fetchall()
    # First D wins on discounted surprise, E on raw surprise and C on physics.
    # The concurrent score change reaches the next decision only.
    assert [[json.loads(plan)[1]["parent_sha"] for plan in row] for row in rows] == [
        ["D", "E", "C"],
        ["C", "C", "C"],
    ]
    assert started == ["D", "B"]
    assert sum("WITH latest_metrics AS" in sql for sql in statements) == 2
    assert sum("SELECT surprise_ema FROM strategies" in sql for sql in statements) <= 10


def test_physics_ranking_preserves_each_complete_candidate(harness_db):
    conn = harness_db
    _strategy(conn, "family-a")
    _strategy(conn, "family-b")
    _candidate(conn, tag="family-a", objective=1.3, violation=0.8, is_feasible=0)
    feasible = _candidate(conn, tag="family-a", objective=2.2, violation=0.005)
    _candidate(conn, tag="family-b", objective=1.2, violation=0.3, is_feasible=0)
    infeasible = _candidate(
        conn, tag="family-b", objective=3.2, violation=0.02, is_feasible=0
    )
    selected = select_candidate_parents(conn, experiment_id=1, k=5)
    assert [
        (p.candidate_id, p.objective, p.violation, p.is_feasible) for p in selected
    ] == [(feasible, 2.2, 0.005, True), (infeasible, 3.2, 0.02, False)]
    assert selected[0].design_hash == f"shape-{feasible}"
    assert selected[0].strategy_sha == "family-a"
    assert selected[0].family == "strategy:family-a"
    assert selected[0].n_field_periods == 3
    assert (
        conn.execute(
            "SELECT candidate_id FROM metrics WHERE id = ?", (selected[0].metrics_id,)
        ).fetchone()[0]
        == feasible
    )


def test_feasible_elongation_then_infeasible_violation_are_lexicographic(harness_db):
    conn = harness_db
    feasible_high = _candidate(conn, tag="a", objective=2.2, violation=0.0)
    feasible_low = _candidate(conn, tag="b", objective=1.9, violation=0.005)
    infeasible_low = _candidate(
        conn, tag="c", objective=4.0, violation=0.02, is_feasible=0
    )
    infeasible_high = _candidate(
        conn, tag="d", objective=1.0, violation=0.3, is_feasible=0
    )
    assert [
        p.candidate_id for p in select_candidate_parents(conn, experiment_id=1, k=4)
    ] == [feasible_low, feasible_high, infeasible_low, infeasible_high]


@pytest.mark.parametrize(
    "invalid",
    [
        {"status": "pending"},
        {"status": "running:worker"},
        {"status": "failed:20261118"},
        {"status": "done:failed"},
        {"status": "done:failed", "raw_json": '{"error": "VMEC failed"}'},
        {"raw_json": '{"error": "solver failed"}'},
        {"raw_json": "not json"},
        {"raw_json": "[]"},
        {"params_json": "not json"},
        {"params_json": "[]"},
        {"objective": None},
        {"objective": float("inf")},
        {"objective": float("nan")},
        {"objective": -1e6},
        {"objective": 0.0},
        {"objective": "missing"},
        {"violation": float("inf")},
        {"violation": -1.0},
        {"violation": "missing"},
        {"is_feasible": 2},
        {"design_hash": ""},
        {"with_metric": False},
        {"problem": "p2"},
    ],
)
def test_failed_missing_or_nonfinite_measurements_are_excluded(harness_db, invalid):
    valid = _candidate(harness_db, tag="valid")
    _candidate(harness_db, tag="invalid", **invalid)
    assert [
        p.candidate_id
        for p in select_candidate_parents(harness_db, experiment_id=1, k=10)
    ] == [valid]


def test_latest_metric_is_authoritative_without_falling_back_to_old_success(harness_db):
    stale = _candidate(harness_db, tag="a")
    current = _candidate(harness_db, tag="b", objective=3.0)
    harness_db.execute(
        """INSERT INTO metrics
        (candidate_id, raw_json, feasibility, objective, is_feasible)
        VALUES (?, '{"error": "latest measurement failed"}', 1.0, NULL, 0)""",
        (stale,),
    )
    assert [
        p.candidate_id
        for p in select_candidate_parents(harness_db, experiment_id=1, k=10)
    ] == [current]


def test_other_experiments_never_supply_candidate_measurements(harness_db):
    other = _other_experiment(harness_db, "const_sha")
    local = _candidate(harness_db, objective=3.0)
    _candidate(harness_db, experiment_id=other, objective=1.1)
    assert [
        p.candidate_id
        for p in select_candidate_parents(harness_db, experiment_id=1, k=10)
    ] == [local]


def test_duplicate_shapes_and_family_representatives_are_deterministic(harness_db):
    first = _candidate(harness_db, tag="a", design_hash="shared", objective=2.0)
    _candidate(harness_db, tag="b", design_hash="shared", objective=2.0)
    alternate = _candidate(harness_db, tag="b", objective=2.1)
    _candidate(harness_db, tag="a", objective=2.2)
    for _ in range(2):
        selected = select_candidate_parents(harness_db, experiment_id=1, k=10)
        assert [p.candidate_id for p in selected] == [first, alternate]
        assert len({p.design_hash for p in selected}) == len(selected)
        assert len({p.family for p in selected}) == len(selected)


def test_untagged_seed_candidates_share_one_conservative_family(harness_db):
    _candidate(harness_db, objective=3.0, lineage_id=0)
    best = _candidate(harness_db, objective=2.0, lineage_id=1)
    _candidate(harness_db, objective=2.5, lineage_id=2)
    selected = select_candidate_parents(harness_db, experiment_id=1, k=10)
    assert len(selected) == 1 and selected[0].candidate_id == best
    assert selected[0].family == "untagged" and selected[0].strategy_sha is None


def test_surprise_breaks_only_equivalent_physics_ties_during_exploitation(harness_db):
    _strategy(harness_db, "low", surprise=0.1)
    _strategy(harness_db, "high", surprise=8.0)
    first = _candidate(harness_db, tag="low", objective=2.0)
    tied_high_surprise = _candidate(harness_db, tag="high", objective=2.0)
    assert [
        p.candidate_id
        for p in select_candidate_parents(
            harness_db, experiment_id=1, k=2, use_surprise=False
        )
    ] == [first, tied_high_surprise]
    assert [
        p.candidate_id
        for p in select_candidate_parents(
            harness_db, experiment_id=1, k=2, use_surprise=True
        )
    ] == [tied_high_surprise, first]
    harness_db.execute(
        "UPDATE metrics SET feasibility = 0.005 WHERE candidate_id = ?",
        (tied_high_surprise,),
    )
    assert [
        p.candidate_id
        for p in select_candidate_parents(
            harness_db, experiment_id=1, k=2, use_surprise=True
        )
    ] == [first, tied_high_surprise]
    harness_db.execute(
        "UPDATE metrics SET objective = 1.9 WHERE candidate_id = ?", (first,)
    )
    assert [
        p.candidate_id
        for p in select_candidate_parents(
            harness_db, experiment_id=1, k=2, use_surprise=True
        )
    ] == [first, tied_high_surprise]


def test_exploration_uses_archived_surprise_with_same_family_representatives(
    harness_db,
):
    _strategy(harness_db, "low", surprise=0.1)
    _strategy(harness_db, "high", surprise=8.0)
    _strategy(harness_db, "infeasible", surprise=1000.0)
    best = _candidate(harness_db, tag="low", objective=1.8)
    alternative = _candidate(harness_db, tag="high", objective=2.2)
    _candidate(harness_db, tag="high", objective=3.2)
    _candidate(
        harness_db, tag="infeasible", objective=1.1, violation=0.02, is_feasible=0
    )
    exploit = select_candidate_parents(
        harness_db, experiment_id=1, k=10, use_surprise=True
    )
    explore = select_candidate_parents(
        harness_db, experiment_id=1, k=10, use_surprise=True, prefer_surprise=True
    )
    assert [p.candidate_id for p in exploit][:2] == [best, alternative]
    assert [p.candidate_id for p in explore] == [alternative, best]
    assert {p.family: p.candidate_id for p in exploit if p.is_feasible} == {
        p.family: p.candidate_id for p in explore
    }
    assert [
        p.candidate_id
        for p in select_candidate_parents(
            harness_db, experiment_id=1, k=10, prefer_surprise=True, use_surprise=False
        )
    ] == [best, alternative]


def test_infeasible_only_exploration_remains_within_measured_candidates(harness_db):
    _strategy(harness_db, "low", surprise=0.1)
    _strategy(harness_db, "high", surprise=8.0)
    best = _candidate(
        harness_db, tag="low", objective=1.8, violation=0.02, is_feasible=0
    )
    alternative = _candidate(
        harness_db, tag="high", objective=2.2, violation=0.2, is_feasible=0
    )
    assert [
        p.candidate_id
        for p in select_candidate_parents(
            harness_db, experiment_id=1, k=10, use_surprise=True, prefer_surprise=True
        )
    ] == [alternative, best]


def test_surprise_slot_falls_back_to_unused_measured_parent(harness_db):
    conn = harness_db
    for tag in ("feasible", "near", "far"):
        _strategy(conn, tag, surprise=0.0)
    feasible = _candidate(conn, tag="feasible", objective=2.2)
    near = _candidate(conn, tag="near", violation=0.02, is_feasible=0)
    far = _candidate(conn, tag="far", violation=0.3, is_feasible=0)

    for use_surprise in (False, True):
        assigned = assign_p1_parents(
            conn, experiment_id=1, cycle_id=0, k=4, use_surprise=use_surprise
        )
        assert [p.candidate_id if p else None for p in assigned] == [
            feasible,
            near,
            far,
            None,
        ]


def test_ancestry_discounts_direct_local_children_only_in_exploration(harness_db):
    conn = harness_db
    candidate_ids = {}
    for tag, objective, surprise, nfp, feasible in (
        ("best-physics", 2.0, 0.0, 3, 1),
        ("control-explore", 4.0, 4.5, 3, 1),
        ("reserved-physics", 3.0, 4.25, 3, 1),
        ("less-explored", 5.0, 3.4, 3, 1),
        ("no-surprise", 5.1, 0.0, 3, 1),
        ("different-nfp", 5.2, 4.0, 4, 1),
        ("infeasible", 1.0, 10.0, 3, 0),
    ):
        _strategy(conn, tag, surprise=surprise)
        candidate_ids[tag] = _candidate(
            conn,
            tag=tag,
            objective=objective,
            nfp=nfp,
            is_feasible=feasible,
            violation=0.0 if feasible else 0.1,
        )
    control_request = ConductorRequest(
        experiment_id=1,
        constellaration_sha="const_sha",
        k=4,
        cycle_id=0,
        archive_config=StrategyArchiveConfig(p1_search_policy="candidate"),
    )
    treatment_request = replace(
        control_request,
        archive_config=replace(
            control_request.archive_config, p1_search_policy="candidate-ancestry"
        ),
    )
    conductor = AlgorithmicConductor(lambda _: 3)
    control = conductor.select(conn, control_request)
    assert [directive.parent_sha for directive in control][:3] == [
        "best-physics",
        "control-explore",
        "reserved-physics",
    ]
    assert conductor.select(conn, treatment_request) == control

    other = _other_experiment(conn, "const_sha")
    for child in ("direct-one", "direct-two", "direct-local", "grandchild"):
        _strategy(conn, child)
    _strategy(conn, "cross-experiment", experiment_id=other)
    conn.executemany(
        "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
        [
            ("control-explore", "direct-one"),
            ("control-explore", "direct-two"),
            ("less-explored", "direct-local"),
            ("direct-local", "grandchild"),
            ("less-explored", "cross-experiment"),
        ],
    )
    assert conductor.select(conn, control_request) == control
    treatment = conductor.select(conn, treatment_request)
    assert treatment[1].parent_sha == "less-explored"
    assert treatment[1].parent_design_hash == f"shape-{candidate_ids['less-explored']}"
    assert [treatment[i] for i in (0, 2, 3)] == [control[i] for i in (0, 2, 3)]


def test_ancestry_prefers_fewer_children_when_surprises_are_zero(harness_db):
    conn = harness_db
    _strategy(conn, "more-children", surprise=0.0)
    _strategy(conn, "less-children", surprise=0.0)
    _strategy(conn, "direct-child")
    first = _candidate(conn, tag="more-children", objective=2.0)
    second = _candidate(conn, tag="less-children", objective=3.0)
    conn.execute("INSERT INTO strategy_edges VALUES ('more-children', 'direct-child')")

    (control,) = assign_p1_parents(
        conn, experiment_id=1, cycle_id=1, k=1, use_surprise=True
    )
    (treatment,) = assign_p1_parents(
        conn, experiment_id=1, cycle_id=1, k=1, use_surprise=True, use_ancestry=True
    )
    assert control is not None and control.candidate_id == first
    assert treatment is not None and treatment.candidate_id == second


@pytest.mark.parametrize("feasible", [True, False])
def test_ancestry_physics_matches_replay_pool_and_average_ranks(harness_db, feasible):
    conn = harness_db
    for tag, metric, surprise, nfp in (
        ("exploit-first", 1, 0.01, 3),
        ("exploit-second", 2, 0.02, 3),
        ("tie-first", 3, 0.2, 3),
        ("tie-second", 3, 1.0, 3),
        ("middle", 4, 0.4, 3),
        ("surprise-winner", 5, 8.0, 3),
        ("last", 6, 0.0, 3),
        ("different-nfp", 2.5, 2.0, 4),
    ):
        _strategy(conn, tag, surprise=surprise)
        _candidate(
            conn,
            tag=tag,
            objective=metric if feasible else 10 - metric,
            violation=(metric / 100 if not feasible else 0.001 * (tag == "tie-second")),
            is_feasible=int(feasible),
            nfp=nfp,
        )
    if feasible:
        _strategy(conn, "opposite-tier", surprise=99.0)
        _candidate(conn, tag="opposite-tier", objective=0.5, is_feasible=0)
    for tag in ("tie-first", "tie-second", "middle"):
        child = f"child-of-{tag}"
        _strategy(conn, child)
        conn.execute("INSERT INTO strategy_edges VALUES (?, ?)", (tag, child))

    request = ConductorRequest(
        experiment_id=1,
        constellaration_sha="const_sha",
        k=4,
        cycle_id=0,
        archive_config=StrategyArchiveConfig(p1_search_policy="candidate-ancestry"),
    )
    conductor = AlgorithmicConductor(lambda _: 3)
    surprise = conductor.select(conn, request)
    physics = conductor.select(
        conn,
        replace(
            request,
            archive_config=replace(
                request.archive_config, p1_search_policy="candidate-ancestry-physics"
            ),
        ),
    )
    assert [leaf.parent_sha for leaf in surprise] == [
        "exploit-first",
        "surprise-winner",
        "exploit-second",
        "novel:3",
    ]
    # The tied pair scores (1 + 0.8) / 2 / 2 = 0.45, ahead of the
    # undiscounted 0.4. The original surprise order breaks their score tie.
    assert physics[1].parent_sha == "tie-second"
    assert physics[1].target_nfp == surprise[1].target_nfp == 3
    assert physics[:1] + physics[2:] == surprise[:1] + surprise[2:]


def test_ancestry_physics_breaks_equal_discounted_scores_by_child_count(harness_db):
    conn = harness_db
    for place in range(1, 5):
        _strategy(conn, f"rank{place}", surprise=4 - place)
        _candidate(conn, tag=f"rank{place}", objective=place)
    _strategy(conn, "first-child")
    _strategy(conn, "second-child")
    conn.executemany(
        "INSERT INTO strategy_edges VALUES (?, ?)",
        [("rank1", "first-child"), ("rank2", "second-child")],
    )
    (parent,) = assign_p1_parents(
        conn,
        experiment_id=1,
        cycle_id=1,
        k=1,
        use_surprise=True,
        ancestry_signal="physics",
    )
    # rank1 scores 1 / 2 and rank3 scores 0.5 / 1.
    assert parent is not None and parent.strategy_sha == "rank3"


def test_missing_nonfinite_or_incompatible_surprise_does_not_replace_measurements(
    harness_db,
):
    other = _other_experiment(harness_db)
    _strategy(harness_db, "other", surprise=1000.0, experiment_id=other)
    _strategy(harness_db, "nonfinite", surprise=float("inf"))
    first = _candidate(harness_db, tag="other")
    second = _candidate(harness_db, tag="nonfinite")
    selected = select_candidate_parents(
        harness_db, experiment_id=1, k=10, use_surprise=True
    )
    assert [p.candidate_id for p in selected] == [first, second]
    assert all(p.surprise is None for p in selected)
    assert selected[0].strategy_sha is None


def test_content_tag_resolves_to_compatible_archive_surprise(harness_db):
    other = _other_experiment(harness_db)
    _strategy(harness_db, "content", experiment_id=other, surprise=900.0)
    _strategy(harness_db, "alias", content_sha="content", surprise=2.5)
    candidate = _candidate(harness_db, tag="content")
    selected = select_candidate_parents(
        harness_db, experiment_id=1, k=1, use_surprise=True
    )
    assert selected[0].candidate_id == candidate
    assert selected[0].strategy_sha == "alias" and selected[0].surprise == 2.5


def test_nfp_domain_filters_before_family_reduction(harness_db):
    _candidate(harness_db, tag="family", objective=1.5, nfp=9)
    allowed = _candidate(harness_db, tag="family", objective=2.0, nfp=3)
    _candidate(harness_db, tag="other", objective=1.7, params_json="{}")
    selected = select_candidate_parents(
        harness_db, experiment_id=1, k=10, target_nfp_domain=(3, 4)
    )
    assert [p.candidate_id for p in selected] == [allowed]
    assert selected[0].n_field_periods == 3
    assert (
        select_candidate_parents(
            harness_db, experiment_id=1, k=10, target_nfp_domain=()
        )
        == ()
    )


@pytest.mark.parametrize("nfp", [None, "3", 0, -1, True, 3.5])
def test_unknown_or_invalid_nfp_is_explicitly_absent(harness_db, nfp):
    _candidate(harness_db, nfp=nfp)
    selected = select_candidate_parents(harness_db, experiment_id=1, k=1)
    assert selected[0].n_field_periods is None


def test_limit_empty_pool_and_read_only_behavior(harness_db):
    assert select_candidate_parents(harness_db, experiment_id=1, k=5) == ()
    first = _candidate(harness_db, tag="a")
    _candidate(harness_db, tag="b")
    harness_db.commit()
    assert select_candidate_parents(harness_db, experiment_id=1, k=0) == ()
    assert [
        p.candidate_id
        for p in select_candidate_parents(harness_db, experiment_id=1, k=1)
    ] == [first]
    assert not harness_db.in_transaction
