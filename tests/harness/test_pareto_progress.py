"""P3 progress uses the official two-objective score and cycle provenance."""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import pytest

from ai_scientist.problem_profiles import get_problem_profile
from constellaration import problems
from harness.governor import (
    _progress_audit,
    _progress_snapshot_at_cycle_boundary,
    _update_harness_cycle_eval_state,
)
from harness.observation import _render_stall_hint, build_state_message
from harness.recorder import ensure_harness_table, record_cycle
from harness.state_reader import query_pareto_hypervolume, read_snapshot


def _add_point(conn, insert, *, length, aspect, cycle_id, feasible=1, status=None):
    candidate_id = insert(
        conn,
        boundary={"r_cos": [[float(cycle_id + aspect)]], "z_sin": [[length]]},
        problem="p3",
        objective=length,
        feasibility=0.005 if feasible else 0.5,
        is_feasible=feasible,
    )
    conn.execute(
        "UPDATE candidates SET cycle_id = ? WHERE id = ?", (cycle_id, candidate_id)
    )
    conn.execute(
        "UPDATE metrics SET raw_json = ? WHERE candidate_id = ?",
        (
            json.dumps({"metrics": {"aspect_ratio": aspect, "lgradB": length}}),
            candidate_id,
        ),
    )
    if status is not None:
        conn.execute(
            "UPDATE candidates SET status = ? WHERE id = ?", (status, candidate_id)
        )
    conn.commit()
    return candidate_id


def _official_metric(length, aspect):
    return SimpleNamespace(
        minimum_normalized_magnetic_gradient_scale_length=length,
        aspect_ratio=aspect,
        qi=1e-5,
        edge_rotational_transform_over_n_field_periods=0.3,
        edge_magnetic_mirror_ratio=0.1,
        flux_compression_in_regions_of_bad_curvature=0.8,
        vacuum_well=0.01,
    )


@pytest.mark.usefixtures("real_constellaration")
def test_compactness_only_improvement_changes_progress_and_official_score(
    harness_db, insert_candidate_with_metric
):
    _add_point(
        harness_db, insert_candidate_with_metric, length=6, aspect=10, cycle_id=0
    )
    before = read_snapshot(harness_db, 1, "p3")
    _add_point(harness_db, insert_candidate_with_metric, length=6, aspect=8, cycle_id=1)
    after = read_snapshot(harness_db, 1, "p3")

    official = problems.MHDStableQIStellarator()
    assert before.progress_value == official._score([_official_metric(6, 10)]) == 70
    assert (
        after.progress_value
        == official._score([_official_metric(6, 10), _official_metric(6, 8)])
        == 84
    )
    assert before.frontier_value == after.frontier_value == 6
    assert _progress_audit(before, after).kind == "frontier_improved"
    assert _progress_audit(before, after).frontier_delta == 14


@pytest.mark.usefixtures("real_constellaration")
def test_hypervolume_matches_official_score_for_tradeoffs_and_reference_bounds(
    harness_db, insert_candidate_with_metric
):
    points = [(6, 10), (8, 12), (5, 8), (6, 10), (10, 21), (-2, 5)]
    for cycle_id, (length, aspect) in enumerate(points):
        _add_point(
            harness_db,
            insert_candidate_with_metric,
            length=length,
            aspect=aspect,
            cycle_id=cycle_id,
        )
    expected = problems.MHDStableQIStellarator()._score(
        [_official_metric(length, aspect) for length, aspect in points]
    )
    assert query_pareto_hypervolume(harness_db, 1) == pytest.approx(expected)


def test_cycle_audit_excludes_later_pending_infeasible_and_other_problem_evidence(
    harness_db, insert_candidate_with_metric
):
    _add_point(
        harness_db, insert_candidate_with_metric, length=6, aspect=10, cycle_id=0
    )
    current = _add_point(
        harness_db, insert_candidate_with_metric, length=6, aspect=8, cycle_id=1
    )
    _add_point(
        harness_db, insert_candidate_with_metric, length=12, aspect=4, cycle_id=2
    )
    _add_point(
        harness_db,
        insert_candidate_with_metric,
        length=15,
        aspect=3,
        cycle_id=1,
        status="pending",
    )
    _add_point(
        harness_db,
        insert_candidate_with_metric,
        length=16,
        aspect=2,
        cycle_id=1,
        feasible=0,
    )
    other = _add_point(
        harness_db, insert_candidate_with_metric, length=17, aspect=1, cycle_id=1
    )
    harness_db.execute("UPDATE candidates SET problem = 'p2' WHERE id = ?", (other,))
    record_cycle(
        harness_db, cycle_id=1, experiment_id=1, snapshot_hash="before", frontier_pre=6
    )
    _update_harness_cycle_eval_state(
        harness_db,
        experiment_id=1,
        problem="p3",
        cycle_id=1,
        candidate_ids=(current,),
        eval_state="completed",
        attribution_completed=True,
    )
    row = harness_db.execute(
        "SELECT frontier_pre, frontier_post, frontier_delta, progress_kind, "
        "progress_metric FROM harness_cycles WHERE cycle_id = 1"
    ).fetchone()
    assert tuple(row) == (70, 84, 14, "frontier_improved", "pareto_hypervolume")
    before = _progress_snapshot_at_cycle_boundary(
        harness_db,
        experiment_id=1,
        problem="p3",
        cycle_id=1,
        include_cycle=False,
    )
    assert before.progress_value == 70


@pytest.mark.parametrize(
    "raw", ["{}", "invalid JSON", '{"metrics":{"aspect_ratio":"unknown"}}']
)
def test_missing_pareto_axis_keeps_scalar_display_but_marks_progress_unknown(
    harness_db, insert_candidate_with_metric, raw
):
    insert_candidate_with_metric(
        harness_db,
        boundary={"r_cos": [[1]]},
        problem="p3",
        objective=6,
        feasibility=0,
        is_feasible=1,
    )
    harness_db.execute("UPDATE metrics SET raw_json = ?", (raw,))
    snapshot = read_snapshot(harness_db, 1, "p3")
    assert snapshot.frontier_value == 6
    assert snapshot.pareto_hypervolume is None
    assert snapshot.progress_value is None
    assert _progress_audit(snapshot, snapshot).kind == "frontier_score_unknown"


def test_state_labels_set_score_separately_from_scalar(
    tmp_path, harness_db, insert_candidate_with_metric
):
    _add_point(harness_db, insert_candidate_with_metric, length=6, aspect=8, cycle_id=0)
    message = build_state_message(
        cycle_id=1,
        snapshot=read_snapshot(harness_db, 1, "p3"),
        run_dir=tmp_path,
        staging_dir=tmp_path / "staging",
        candidates_emitted=0,
        seeds_available=False,
        profile=get_problem_profile("p3"),
        experiment_id=1,
        conn=harness_db,
    )
    assert "official two-objective score; higher is better): 84.0000" in message
    assert "Best feasible lgradB (native): 6.0000 (display scalar only" in message


def test_legacy_scalar_audits_migrate_and_restart_without_reinterpreting_history(
    tmp_path,
):
    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as conn:
        ensure_harness_table(conn)
        for cycle_id in range(3):
            record_cycle(
                conn,
                cycle_id=cycle_id,
                experiment_id=1,
                snapshot_hash="legacy",
                eval_state="completed",
                evaluated_count=1,
                frontier_pre=6,
                frontier_post=6,
                frontier_delta=0,
                progress_kind="frontier_unchanged",
            )
        conn.execute("ALTER TABLE harness_cycles DROP COLUMN progress_metric")

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_harness_table(conn)
        ensure_harness_table(conn)
        rows = conn.execute(
            "SELECT progress_metric, frontier_pre, frontier_post FROM harness_cycles"
        ).fetchall()
        assert [tuple(row) for row in rows] == [("scalar_objective", 6, 6)] * 3
        assert _render_stall_hint(conn, 1, "pareto_hypervolume") == ""
        assert "Stall detected" in _render_stall_hint(conn, 1, "scalar_objective")
        for cycle_id in range(3, 6):
            record_cycle(
                conn,
                cycle_id=cycle_id,
                experiment_id=1,
                snapshot_hash="new",
                eval_state="completed",
                evaluated_count=1,
                frontier_pre=84,
                frontier_post=84,
                frontier_delta=0,
                progress_kind="frontier_unchanged",
                progress_metric="pareto_hypervolume",
            )
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_harness_table(conn)
        assert "Stall detected" in _render_stall_hint(conn, 1, "pareto_hypervolume")
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM harness_cycles WHERE progress_metric = 'scalar_objective'"
            ).fetchone()[0]
            == 3
        )
