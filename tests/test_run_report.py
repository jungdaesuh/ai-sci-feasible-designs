"""Tests for the Sprint 3 Markdown run report."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ai_scientist.memory.schema import configure_writable_connection, init_db
from analysis.run_report import render_markdown_report
from harness.recorder import ensure_harness_table, record_cycle


def _open_run(run_dir: Path) -> sqlite3.Connection:
    run_dir.mkdir()
    db_path = run_dir / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    configure_writable_connection(conn)
    conn.row_factory = sqlite3.Row
    ensure_harness_table(conn)
    return conn


def _insert_experiment(conn: sqlite3.Connection) -> int:
    cursor = conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-05-20T00:00:00Z', '{}', 'g', 'cs-main', NULL)
        """
    )
    assert cursor.lastrowid is not None
    return int(cursor.lastrowid)


def _insert_strategy(
    conn: sqlite3.Connection,
    *,
    sha: str,
    experiment_id: int,
    reward_ema: float,
    surprise_ema: float,
    provenance: str = "agent_authored",
    visits: int = 1,
) -> None:
    conn.execute(
        """
        INSERT INTO strategies
            (sha, experiment_id, summary, kind, provenance,
             reward_ema, surprise_ema, visits, created_at)
        VALUES (?, ?, 's', 'novel', ?, ?, ?, ?, '2026-05-20T00:00:00Z')
        """,
        (sha, experiment_id, provenance, reward_ema, surprise_ema, visits),
    )


def _insert_candidate_metric(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    cycle_id: int,
    feasibility: float,
    is_feasible: int = 0,
) -> None:
    cursor = conn.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             operator_family, model_route, cycle_id)
        VALUES (?, 'p1', '{}', ?, 'done:test', ?, '', 'test', ?)
        """,
        (experiment_id, cycle_id, f"design-{cycle_id}", cycle_id),
    )
    assert cursor.lastrowid is not None
    candidate_id = int(cursor.lastrowid)
    conn.execute(
        """
        INSERT INTO metrics
            (candidate_id, raw_json, feasibility, objective, hv,
             is_feasible, objective_value)
        VALUES (?, ?, ?, 0.0, NULL, ?, ?)
        """,
        (
            candidate_id,
            json.dumps({"metrics": {"max_elongation": 2.0}}),
            feasibility,
            is_feasible,
            1.0 if is_feasible else None,
        ),
    )


def _record_cycle(
    conn: sqlite3.Connection,
    experiment_id: int,
    cycle_id: int,
    *,
    feasible_count: int = 0,
) -> None:
    record_cycle(
        conn,
        cycle_id=cycle_id,
        experiment_id=experiment_id,
        snapshot_hash=f"snapshot-{cycle_id}",
        candidate_count=1,
        evaluated_count=1,
        feasible_count_cycle=feasible_count,
        progress_kind="feasibility_improved",
        feasibility_delta=0.1,
    )


def test_run_report_renders_acceptance_progression_dag_and_baselines(tmp_path):
    current = tmp_path / "current"
    baseline = tmp_path / "baseline"
    conn = _open_run(current)
    baseline_conn = _open_run(baseline)
    try:
        experiment_id = _insert_experiment(conn)
        baseline_experiment_id = _insert_experiment(baseline_conn)
        for idx, sha in enumerate(("root", "child", "grand", "other", "cross")):
            _insert_strategy(
                conn,
                sha=sha,
                experiment_id=experiment_id,
                reward_ema=float(idx + 1),
                surprise_ema=float(idx + 2),
            )
        _insert_strategy(
            conn,
            sha="transfer",
            experiment_id=experiment_id,
            reward_ema=0.5,
            surprise_ema=0.6,
            provenance="transferred_from_exp_1",
            visits=2,
        )
        conn.execute(
            "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES ('root', 'child')"
        )
        conn.execute(
            "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES ('child', 'grand')"
        )
        conn.execute(
            "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES ('root', 'cross')"
        )
        conn.execute(
            "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES ('other', 'cross')"
        )
        _record_cycle(conn, experiment_id, 0)
        _insert_candidate_metric(
            conn,
            experiment_id=experiment_id,
            cycle_id=0,
            feasibility=0.1,
        )
        conn.commit()

        _record_cycle(baseline_conn, baseline_experiment_id, 0)
        _insert_candidate_metric(
            baseline_conn,
            experiment_id=baseline_experiment_id,
            cycle_id=0,
            feasibility=0.5,
        )
        baseline_conn.commit()

        report = render_markdown_report(
            current,
            experiment_id=experiment_id,
            baseline_run_dirs=(baseline,),
        )

        assert "## M1-M7 Acceptance" in report
        assert "| M1 | Strategies authored >= 5 | PASS |" in report
        assert "| M3 | DAG depth >= 2 | PASS |" in report
        assert "| M4 | At least one crossover strategy | PASS |" in report
        assert "## Per-Cycle Progression" in report
        assert "| 0 | 1 | 1 | 0 | 0.1 | - | feasibility_improved |" in report
        assert "## Strategy DAG" in report
        assert "`root` -> `child`" in report
        assert "## Baseline Comparison" in report
        assert "| baseline | 1 | 0.5 | 0 |" in report
    finally:
        conn.close()
        baseline_conn.close()


def test_run_report_scopes_transferred_visits_to_selected_experiment(tmp_path):
    current = tmp_path / "current"
    conn = _open_run(current)
    try:
        experiment_id = _insert_experiment(conn)
        other_experiment_id = _insert_experiment(conn)
        _insert_strategy(
            conn,
            sha="other-transfer",
            experiment_id=other_experiment_id,
            reward_ema=1.0,
            surprise_ema=1.0,
            provenance="transferred_from_exp_1",
            visits=3,
        )
        conn.commit()

        report = render_markdown_report(current, experiment_id=experiment_id)

        assert (
            "| M5 | Transferred strategy influences new authoring | FAIL | "
            "0 transferred strategies cited by new children |"
        ) in report
    finally:
        conn.close()


def test_run_report_counts_transferred_parent_citations_as_influence(tmp_path):
    current = tmp_path / "current"
    conn = _open_run(current)
    try:
        experiment_id = _insert_experiment(conn)
        _insert_strategy(
            conn,
            sha="transfer",
            experiment_id=experiment_id,
            reward_ema=1.0,
            surprise_ema=1.0,
            provenance="transferred_from_exp_1",
            visits=0,
        )
        _insert_strategy(
            conn,
            sha="child",
            experiment_id=experiment_id,
            reward_ema=1.0,
            surprise_ema=1.0,
            provenance="agent_authored",
            visits=0,
        )
        conn.execute(
            "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES ('transfer', 'child')"
        )
        conn.commit()

        report = render_markdown_report(current, experiment_id=experiment_id)

        assert (
            "| M5 | Transferred strategy influences new authoring | PASS | "
            "1 transferred strategies cited by new children |"
        ) in report
    finally:
        conn.close()


def test_run_report_counts_cross_experiment_transferred_parent_citation(tmp_path):
    current = tmp_path / "current"
    conn = _open_run(current)
    try:
        experiment_id = _insert_experiment(conn)
        source_experiment_id = _insert_experiment(conn)
        _insert_strategy(
            conn,
            sha="transfer",
            experiment_id=source_experiment_id,
            reward_ema=1.0,
            surprise_ema=1.0,
            provenance="transferred_from_exp_1",
            visits=0,
        )
        _insert_strategy(
            conn,
            sha="child",
            experiment_id=experiment_id,
            reward_ema=1.0,
            surprise_ema=1.0,
            provenance="agent_authored",
            visits=0,
        )
        conn.execute(
            "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES ('transfer', 'child')"
        )
        conn.commit()

        report = render_markdown_report(current, experiment_id=experiment_id)

        assert (
            "| M5 | Transferred strategy influences new authoring | PASS | "
            "1 transferred strategies cited by new children |"
        ) in report
    finally:
        conn.close()


def test_run_report_requires_feasible_count_to_improve_baseline(tmp_path):
    current = tmp_path / "current"
    baseline = tmp_path / "baseline"
    conn = _open_run(current)
    baseline_conn = _open_run(baseline)
    try:
        experiment_id = _insert_experiment(conn)
        baseline_experiment_id = _insert_experiment(baseline_conn)
        _record_cycle(conn, experiment_id, 0, feasible_count=1)
        _insert_candidate_metric(
            conn,
            experiment_id=experiment_id,
            cycle_id=0,
            feasibility=-0.1,
            is_feasible=1,
        )
        for cycle_id in (0, 1):
            _record_cycle(
                baseline_conn,
                baseline_experiment_id,
                cycle_id,
                feasible_count=1,
            )
            _insert_candidate_metric(
                baseline_conn,
                experiment_id=baseline_experiment_id,
                cycle_id=cycle_id,
                feasibility=-0.1,
                is_feasible=1,
            )
        conn.commit()
        baseline_conn.commit()

        report = render_markdown_report(
            current,
            experiment_id=experiment_id,
            baseline_run_dirs=(baseline,),
        )

        assert (
            "| M7 | Feasibility margin or feasible-count improves vs baseline | FAIL |"
            in report
        )
        assert "feasible_count=1" in report
        assert "baseline_feasible_count=2" in report
    finally:
        conn.close()
        baseline_conn.close()


def test_run_report_counts_feasible_margin_improvement_for_m7(tmp_path):
    current = tmp_path / "current"
    baseline = tmp_path / "baseline"
    conn = _open_run(current)
    baseline_conn = _open_run(baseline)
    try:
        experiment_id = _insert_experiment(conn)
        baseline_experiment_id = _insert_experiment(baseline_conn)
        _record_cycle(conn, experiment_id, 0, feasible_count=1)
        _insert_candidate_metric(
            conn,
            experiment_id=experiment_id,
            cycle_id=0,
            feasibility=-0.2,
            is_feasible=1,
        )
        _record_cycle(baseline_conn, baseline_experiment_id, 0, feasible_count=1)
        _insert_candidate_metric(
            baseline_conn,
            experiment_id=baseline_experiment_id,
            cycle_id=0,
            feasibility=-0.1,
            is_feasible=1,
        )
        conn.commit()
        baseline_conn.commit()

        report = render_markdown_report(
            current,
            experiment_id=experiment_id,
            baseline_run_dirs=(baseline,),
        )

        assert (
            "| M7 | Feasibility margin or feasible-count improves vs baseline | PASS |"
            in report
        )
        assert "best_violation=-0.2" in report
        assert "best_baseline=-0.1" in report
    finally:
        conn.close()
        baseline_conn.close()
