"""Tests for the Sprint 3 state-message stall hint."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ai_scientist.memory.schema import configure_writable_connection, init_db
from ai_scientist.problem_profiles import get_problem_profile
from harness.observation import build_state_message
from harness.recorder import record_cycle
from harness.types import CycleSnapshot


def _open_fresh_db(tmp_path: Path) -> sqlite3.Connection:
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    configure_writable_connection(conn)
    conn.row_factory = sqlite3.Row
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


def _record_progress(
    conn: sqlite3.Connection,
    *,
    cycle_id: int,
    experiment_id: int,
    progress_kind: str,
    frontier_delta: float = 0.0,
    feasibility_delta: float = 0.0,
) -> None:
    record_cycle(
        conn,
        cycle_id=cycle_id,
        experiment_id=experiment_id,
        snapshot_hash=f"snapshot-{cycle_id}",
        progress_kind=progress_kind,
        eval_state="completed",
        evaluated_count=1,
        frontier_delta=frontier_delta,
        feasibility_delta=feasibility_delta,
    )


def _message(conn: sqlite3.Connection, tmp_path: Path, experiment_id: int) -> str:
    return build_state_message(
        cycle_id=4,
        snapshot=CycleSnapshot(
            frontier_value=None,
            pending_count=0,
            running_count=0,
            done_count=0,
            best_feasibility=None,
            feasible_count=0,
        ),
        run_dir=tmp_path,
        staging_dir=tmp_path / "staging",
        candidates_emitted=0,
        seeds_available=False,
        profile=get_problem_profile("p1"),
        experiment_id=experiment_id,
        conn=conn,
        constellaration_sha="cs-main",
    )


def test_state_message_uses_init_db_harness_cycle_invariant(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        experiment_id = _insert_experiment(conn)
        conn.commit()

        msg = build_state_message(
            cycle_id=1,
            snapshot=CycleSnapshot(
                frontier_value=None,
                pending_count=0,
                running_count=0,
                done_count=0,
                best_feasibility=None,
                feasible_count=0,
            ),
            run_dir=tmp_path,
            staging_dir=tmp_path / "staging",
            candidates_emitted=0,
            seeds_available=False,
            profile=get_problem_profile("p1"),
            experiment_id=experiment_id,
            conn=conn,
            constellaration_sha=None,
        )

        assert "Cycle: 1" in msg
        assert "Stall detected" not in msg
    finally:
        conn.close()


def test_three_cycle_stall_renders_novelty_hint(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        experiment_id = _insert_experiment(conn)
        for cycle_id in range(3):
            _record_progress(
                conn,
                cycle_id=cycle_id,
                experiment_id=experiment_id,
                progress_kind="feasibility_unchanged",
            )
        conn.commit()

        msg = _message(conn, tmp_path, experiment_id)

        assert "Stall detected: 3 cycles without improvement" in msg
        assert "parents=[]" in msg
    finally:
        conn.close()


def test_recent_improvement_resets_stall_counter(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        experiment_id = _insert_experiment(conn)
        _record_progress(
            conn,
            cycle_id=0,
            experiment_id=experiment_id,
            progress_kind="feasibility_unchanged",
        )
        _record_progress(
            conn,
            cycle_id=1,
            experiment_id=experiment_id,
            progress_kind="feasibility_unchanged",
        )
        _record_progress(
            conn,
            cycle_id=2,
            experiment_id=experiment_id,
            progress_kind="feasibility_improved",
            feasibility_delta=0.1,
        )
        conn.commit()

        msg = _message(conn, tmp_path, experiment_id)

        assert "Stall detected: 3 cycles without improvement" not in msg
    finally:
        conn.close()


def test_pending_and_unmeasured_cycles_cannot_create_false_stall(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        experiment_id = _insert_experiment(conn)
        _record_progress(
            conn,
            cycle_id=0,
            experiment_id=experiment_id,
            progress_kind="frontier_unchanged",
        )
        for cycle_id, state, measured in [
            (1, "pending", 0),
            (2, "pending", 1),
            (3, "completed", 0),
        ]:
            record_cycle(
                conn,
                cycle_id=cycle_id,
                experiment_id=experiment_id,
                snapshot_hash="pending",
                eval_state=state,
                evaluated_count=measured,
                progress_kind="frontier_unchanged",
            )
        conn.commit()
        assert "Stall detected" not in _message(conn, tmp_path, experiment_id)
    finally:
        conn.close()


def test_unknown_pareto_score_cannot_be_called_a_stall(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        experiment_id = _insert_experiment(conn)
        for cycle_id in range(3):
            _record_progress(
                conn,
                cycle_id=cycle_id,
                experiment_id=experiment_id,
                progress_kind="frontier_score_unknown",
            )
        conn.commit()
        assert "Stall detected" not in _message(conn, tmp_path, experiment_id)
    finally:
        conn.close()
