"""Tests for decoupled VMEC eval supervision."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from threading import Barrier

import pytest

from ai_scientist.memory import hash_payload
from ai_scientist.problem_profiles import get_problem_profile
from harness import governor
from harness.cold_start import stage_cold_start_seeds
from harness.decision_client import FileClient
from harness.distill import report_archive_summaries
from harness.governor import (
    EvalCycleHandle,
    EvalSupervisor,
    EvalWorkerHandle,
    GovernorConfig,
    LeafProcessHandle,
    LeafSpec,
    run_governor,
    run_one_cycle,
)
from harness.recorder import record_cycle
from harness.strategy_config import StrategyArchiveConfig
from harness.types import EnqueueResult

pytestmark = pytest.mark.usefixtures("pinned_seed_source")

_VALID_BOUNDARY = {
    "r_cos": [[0.0, 1.0, 0.0]],
    "z_sin": [[0.0, 0.0, 0.0]],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}


@pytest.fixture
def proposal_strategy(harness_db, archive_strategy) -> str:
    """Make the scripted proposal admissible under the default P1 policy."""
    return archive_strategy(harness_db)


def _proposal_reply(boundary: dict, operator_family: str | None) -> str:
    args = {"filename": "candidate_0.json", "boundary": boundary}
    if operator_family is not None:
        args["operator_family"] = operator_family
    payload = {"name": "write_candidate", "args": args}
    return (
        f"```tool_call\n{json.dumps(payload)}\n```\n"
        '```tool_call\n{"name": "done", "args": {"reason": "submitted"}}\n```'
    )


@dataclass
class _FakeProcess:
    returncode: int | None = None
    terminated: bool = False
    killed: bool = False
    ignore_terminate: bool = False

    def poll(self) -> int | None:
        return self.returncode

    @property
    def exitcode(self) -> int | None:
        return self.returncode

    def is_alive(self) -> bool:
        return self.returncode is None

    def terminate(self) -> None:
        self.terminated = True
        if not self.ignore_terminate:
            self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def join(self, timeout: float | None = None) -> None:
        del timeout

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            raise subprocess.TimeoutExpired(
                cmd="fake-eval-worker",
                timeout=0.0 if timeout is None else timeout,
            )
        return self.returncode


class _NeverResultConn:
    closed = False

    def poll(self, timeout: float = 0.0) -> bool:
        del timeout
        return False

    def recv(self) -> object:
        raise AssertionError("no result is available")

    def close(self) -> None:
        self.closed = True


class _SequenceClient:
    model = "sequence-client"

    def __init__(self, operator_family: str) -> None:
        self.operator_family = operator_family
        self.calls = 0

    def invoke(
        self,
        messages: list[dict],
        *,
        instructions: str | None = None,
        log_label: str | None = None,
    ) -> str:
        del messages, instructions, log_label
        boundary = {
            **_VALID_BOUNDARY,
            "r_cos": [[0.0, 1.0 + 0.01 * self.calls, 0.0]],
        }
        self.calls += 1
        return _proposal_reply(boundary, self.operator_family)


def _db_path(conn: sqlite3.Connection) -> Path:
    return Path(conn.execute("PRAGMA database_list").fetchone()[2])


def _decision_file(path: Path, *, operator_family: str | None = None) -> Path:
    path.write_text(_proposal_reply(_VALID_BOUNDARY, operator_family), encoding="utf-8")
    return path


def _config(tmp_path: Path, db_path: Path, decision_file: Path) -> GovernorConfig:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    stage_cold_start_seeds(run_dir, "p1")
    return GovernorConfig(
        problem="p1",
        db_path=db_path,
        experiment_id=1,
        run_dir=run_dir,
        decision_client=FileClient(decision_file),
        sleep_sec=0.0,
        workers=1,
        strategy_archive=StrategyArchiveConfig(),
    )


def _leaf_spec(tmp_path: Path) -> LeafSpec:
    return LeafSpec(
        problem="p1",
        db_path=tmp_path / "wm.sqlite",
        experiment_id=1,
        run_dir=tmp_path / "run",
        repo_root=tmp_path,
        cycle_id=4,
        lineage_id=2,
        lineage_count=4,
        parent_strategy_sha="parent001",
        target_nfp=5,
        decision_client_kind="file",
        decision_model="file",
        decision_reasoning_effort=None,
        decision_file=tmp_path / "decision.txt",
        llm_log_mode="none",
        activity_trace=False,
        strategy_archive=StrategyArchiveConfig(),
    )


def test_terminate_eval_workers_kills_sigterm_resistant_worker():
    process = _FakeProcess(ignore_terminate=True)
    governor._terminate_eval_workers(
        (EvalWorkerHandle(process=process, log_handle=BytesIO()),)
    )

    assert process.terminated is True
    assert process.killed is True
    assert process.returncode == -9


def test_run_one_cycle_registers_eval_and_returns_before_worker_finishes(
    tmp_path, harness_db, monkeypatch, proposal_strategy
):
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt", operator_family=proposal_strategy),
    )
    fake_process = _FakeProcess()
    fake_log = BytesIO()
    spawn_calls: list[tuple[int, tuple[int, ...]]] = []

    def fake_spawn(
        _config: GovernorConfig,
        *,
        cycle_id: int,
        candidate_ids: tuple[int, ...],
        **_kwargs,
    ) -> tuple[EvalWorkerHandle, ...]:
        spawn_calls.append((cycle_id, candidate_ids))
        return (EvalWorkerHandle(process=fake_process, log_handle=fake_log),)

    monkeypatch.setattr(governor, "_spawn_eval_workers", fake_spawn)
    supervisor = EvalSupervisor(config)

    outcome = run_one_cycle(
        config,
        harness_db,
        get_problem_profile("p1"),
        0,
        "const_sha",
        supervisor,
    )

    assert outcome.eval_awaited is False
    assert supervisor.active_cycle_count == 1
    assert spawn_calls and spawn_calls[0][0] == 0
    row = harness_db.execute(
        "SELECT eval_state, attribution_completed, evaluated_count "
        "FROM harness_cycles WHERE cycle_id = 0"
    ).fetchone()
    assert row["eval_state"] == "pending"
    assert row["attribution_completed"] == 0
    assert row["evaluated_count"] == 0
    status = harness_db.execute("SELECT status FROM candidates").fetchone()["status"]
    assert status == "pending"

    supervisor.close()
    assert fake_process.terminated is True
    assert fake_log.closed is True


def test_cycle_row_is_committed_before_supervised_eval_register_failure(
    tmp_path, harness_db, monkeypatch, proposal_strategy
):
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt", operator_family=proposal_strategy),
    )
    supervisor = EvalSupervisor(config)

    def fail_register(*, cycle_id: int, candidate_ids: tuple[int, ...]) -> None:
        del cycle_id, candidate_ids
        raise RuntimeError("register failed after audit row")

    monkeypatch.setattr(supervisor, "register_cycle", fail_register)

    try:
        run_one_cycle(
            config,
            harness_db,
            get_problem_profile("p1"),
            0,
            "const_sha",
            supervisor,
        )
    except RuntimeError as exc:
        assert str(exc) == "register failed after audit row"
    else:
        raise AssertionError("register failure should surface")

    cycle = harness_db.execute(
        "SELECT eval_state, inserted, attribution_completed "
        "FROM harness_cycles WHERE cycle_id = 0"
    ).fetchone()
    assert cycle["eval_state"] == "pending"
    assert cycle["inserted"] == 1
    assert cycle["attribution_completed"] == 0
    candidate = harness_db.execute(
        "SELECT status, cycle_id FROM candidates ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert candidate["status"] == "pending"
    assert candidate["cycle_id"] == 0


def test_run_governor_starts_next_cycle_while_prior_eval_is_active(
    tmp_path, harness_db, monkeypatch, proposal_strategy
):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    stage_cold_start_seeds(run_dir, "p1")
    config = GovernorConfig(
        problem="p1",
        db_path=_db_path(harness_db),
        experiment_id=1,
        run_dir=run_dir,
        decision_client=_SequenceClient(proposal_strategy),
        sleep_sec=0.0,
        workers=1,
        max_cycles=2,
        strategy_archive=StrategyArchiveConfig(),
    )
    fake_processes: list[_FakeProcess] = []

    def fake_spawn(
        _config: GovernorConfig,
        *,
        cycle_id: int,
        candidate_ids: tuple[int, ...],
        **_kwargs,
    ) -> tuple[EvalWorkerHandle, ...]:
        del candidate_ids
        if cycle_id == 1:
            assert fake_processes[0].poll() is None
        process = _FakeProcess()
        fake_processes.append(process)
        return (EvalWorkerHandle(process=process, log_handle=BytesIO()),)

    monkeypatch.setattr(governor, "_spawn_eval_workers", fake_spawn)
    monkeypatch.setattr(EvalSupervisor, "drain", lambda self, conn: None)

    run_governor(config)

    rows = harness_db.execute(
        "SELECT cycle_id, eval_state FROM harness_cycles ORDER BY cycle_id"
    ).fetchall()
    assert [(row["cycle_id"], row["eval_state"]) for row in rows] == [
        (0, "pending"),
        (1, "pending"),
    ]
    assert len(fake_processes) == 2
    assert all(process.terminated for process in fake_processes)
    assert not (run_dir / "lessons.md").exists()


def _insert_strategy_candidate_with_metric(
    conn: sqlite3.Connection,
    *,
    status: str = "done:20260521T000000",
) -> int:
    design_hash = hash_payload(_VALID_BOUNDARY)
    conn.execute(
        """
        INSERT INTO strategies
            (sha, experiment_id, summary, kind, provenance, created_at)
        VALUES
            ('strat-a', 1, 'test strategy', 'novel', 'agent', '2026-05-21T00:00:00Z')
        """
    )
    cursor = conn.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             operator_family, model_route, cycle_id)
        VALUES
            (1, 'p1', ?, 1, ?, ?, 'strat-a', 'test', 4)
        """,
        (json.dumps(_VALID_BOUNDARY), status, design_hash),
    )
    candidate_row_id = cursor.lastrowid
    assert candidate_row_id is not None
    candidate_id = int(candidate_row_id)
    raw = {
        "metrics": {
            "average_triangularity": 0.1,
            "iota_edge": 0.21,
            "max_elongation": 2.0,
            "aspect_ratio": 6.0,
        },
        "violations": {},
    }
    conn.execute(
        """
        INSERT INTO metrics
            (candidate_id, raw_json, feasibility, objective, hv,
             is_feasible, objective_value)
        VALUES
            (?, ?, 0.0, 2.0, NULL, 1, -2.0)
        """,
        (candidate_id, json.dumps(raw)),
    )
    record_cycle(
        conn,
        cycle_id=4,
        experiment_id=1,
        snapshot_hash="snap",
        candidate_count=1,
        enqueue_result=EnqueueResult(
            inserted=1, skipped=0, candidate_ids=(candidate_id,)
        ),
        eval_state="pending",
        attribution_completed=False,
    )
    conn.commit()
    return candidate_id


def _insert_done_candidate_with_margin(
    conn: sqlite3.Connection,
    *,
    cycle_id: int,
    feasibility: float,
) -> int:
    boundary = {
        **_VALID_BOUNDARY,
        "r_cos": [[0.0, 1.0 + 0.01 * cycle_id, 0.0]],
    }
    design_hash = hash_payload(boundary)
    cursor = conn.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             operator_family, model_route, cycle_id)
        VALUES
            (1, 'p1', ?, ?, 'done:20260521T000000', ?, '', 'test', ?)
        """,
        (json.dumps(boundary), cycle_id, design_hash, cycle_id),
    )
    candidate_row_id = cursor.lastrowid
    assert candidate_row_id is not None
    candidate_id = int(candidate_row_id)
    raw = {
        "metrics": {
            "average_triangularity": 0.1,
            "iota_edge": 0.21,
            "max_elongation": 2.0,
            "aspect_ratio": 6.0,
        },
        "violations": {},
    }
    conn.execute(
        """
        INSERT INTO metrics
            (candidate_id, raw_json, feasibility, objective, hv,
             is_feasible, objective_value)
        VALUES
            (?, ?, ?, 2.0, NULL, 0, -2.0)
        """,
        (candidate_id, json.dumps(raw), feasibility),
    )
    return candidate_id


def test_supervised_completion_records_infeasible_margin_progress(tmp_path, harness_db):
    _insert_done_candidate_with_margin(harness_db, cycle_id=3, feasibility=0.5)
    candidate_id = _insert_done_candidate_with_margin(
        harness_db,
        cycle_id=4,
        feasibility=0.2,
    )
    record_cycle(
        harness_db,
        cycle_id=4,
        experiment_id=1,
        snapshot_hash="snap",
        candidate_count=1,
        enqueue_result=EnqueueResult(
            inserted=1, skipped=0, candidate_ids=(candidate_id,)
        ),
        eval_state="pending",
        attribution_completed=False,
    )
    harness_db.commit()
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt"),
    )
    supervisor = EvalSupervisor(config)

    supervisor.recover_from_db(harness_db)

    row = harness_db.execute(
        """
        SELECT progress_kind, frontier_delta, feasibility_delta, eval_state
        FROM harness_cycles
        WHERE cycle_id = 4
        """
    ).fetchone()
    assert row["eval_state"] == "completed"
    assert row["progress_kind"] == "feasibility_improved"
    assert row["frontier_delta"] == 0.0
    assert abs(float(row["feasibility_delta"]) - 0.3) < 1e-12


def test_recover_finalizes_terminal_cycle_and_does_not_double_attribute(
    tmp_path, harness_db
):
    _insert_strategy_candidate_with_metric(harness_db)
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt"),
    )
    supervisor = EvalSupervisor(config)

    supervisor.recover_from_db(harness_db)
    supervisor.recover_from_db(harness_db)

    strategy = harness_db.execute(
        "SELECT visits, reward_ema, behavior_descriptor_json FROM strategies "
        "WHERE sha = 'strat-a'"
    ).fetchone()
    assert strategy["visits"] == 1
    assert strategy["reward_ema"] == -2.0
    assert strategy["behavior_descriptor_json"] is not None
    cycle = harness_db.execute(
        "SELECT eval_state, attribution_completed, evaluated_count, "
        "feasible_count_cycle, failed_count_cycle "
        "FROM harness_cycles WHERE cycle_id = 4"
    ).fetchone()
    assert cycle["eval_state"] == "completed"
    assert cycle["attribution_completed"] == 1
    assert cycle["evaluated_count"] == 1
    assert cycle["feasible_count_cycle"] == 1
    assert cycle["failed_count_cycle"] == 0


def test_legacy_not_started_cycle_is_not_re_attributed(tmp_path, harness_db):
    _insert_strategy_candidate_with_metric(harness_db)
    harness_db.execute(
        """
        UPDATE harness_cycles
        SET eval_state = 'not_started',
            attribution_completed = 0
        WHERE cycle_id = 4
        """
    )
    harness_db.execute(
        """
        UPDATE strategies
        SET visits = 1,
            reward_ema = -2.0
        WHERE sha = 'strat-a'
        """
    )
    harness_db.commit()
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt"),
    )
    supervisor = EvalSupervisor(config)

    supervisor.poll(harness_db)

    strategy = harness_db.execute(
        "SELECT visits, reward_ema FROM strategies WHERE sha = 'strat-a'"
    ).fetchone()
    assert strategy["visits"] == 1
    assert strategy["reward_ema"] == -2.0
    cycle = harness_db.execute(
        "SELECT eval_state, attribution_completed FROM harness_cycles WHERE cycle_id = 4"
    ).fetchone()
    assert cycle["eval_state"] == "not_started"
    assert cycle["attribution_completed"] == 0


def test_poll_terminates_worker_after_db_completion(tmp_path, harness_db):
    candidate_id = _insert_strategy_candidate_with_metric(harness_db)
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt"),
    )
    fake_process = _FakeProcess()
    fake_log = BytesIO()
    supervisor = EvalSupervisor(config)
    supervisor._active[4] = EvalCycleHandle(
        cycle_id=4,
        candidate_ids=(candidate_id,),
        started_at=0.0,
        timeout_sec=config.eval_timeout_sec,
        workers=(EvalWorkerHandle(process=fake_process, log_handle=fake_log),),
    )

    supervisor.poll(harness_db)

    assert supervisor.active_cycle_count == 0
    assert fake_process.terminated is True
    assert fake_log.closed is True
    cycle = harness_db.execute(
        "SELECT eval_state, attribution_completed FROM harness_cycles WHERE cycle_id = 4"
    ).fetchone()
    assert cycle["eval_state"] == "completed"
    assert cycle["attribution_completed"] == 1


def _insert_unevaluated_sibling(conn: sqlite3.Connection) -> int:
    """Add a same-cycle (4), same-strategy candidate with NO metrics row.

    Keeps ``_count_unfinished`` > 0 so the cycle takes an incomplete terminal
    branch instead of completing.
    """
    cursor = conn.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             operator_family, model_route, cycle_id)
        VALUES
            (1, 'p1', ?, 2, 'pending', 'dh-unevaluated-b', 'strat-a', 'test', 4)
        """,
        (json.dumps(_VALID_BOUNDARY),),
    )
    pending_row_id = cursor.lastrowid
    assert pending_row_id is not None
    conn.commit()
    return int(pending_row_id)


def test_timed_out_cycle_attributes_partial_subset_once(tmp_path, harness_db):
    evaluated_id = _insert_strategy_candidate_with_metric(harness_db)
    pending_id = _insert_unevaluated_sibling(harness_db)
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt"),
    )
    fake_process = _FakeProcess()  # returncode None -> still running, not exited
    fake_log = BytesIO()
    supervisor = EvalSupervisor(config)
    supervisor._active[4] = EvalCycleHandle(
        cycle_id=4,
        candidate_ids=(evaluated_id, pending_id),
        started_at=time.monotonic() - config.eval_timeout_sec - 1.0,
        timeout_sec=config.eval_timeout_sec,
        workers=(EvalWorkerHandle(process=fake_process, log_handle=fake_log),),
    )

    supervisor.poll(harness_db)

    # Timed out with one unevaluated candidate: the evaluated subset is folded.
    strategy = harness_db.execute(
        "SELECT visits, reward_ema, behavior_descriptor_json "
        "FROM strategies WHERE sha = 'strat-a'"
    ).fetchone()
    assert strategy["reward_ema"] == -2.0
    assert strategy["visits"] == 1
    assert strategy["behavior_descriptor_json"] is not None
    cycle = harness_db.execute(
        "SELECT eval_state, attribution_completed FROM harness_cycles WHERE cycle_id = 4"
    ).fetchone()
    assert cycle["eval_state"] == "timed_out"  # incomplete state preserved
    assert cycle["attribution_completed"] == 1  # but folded -> stays out of recovery
    assert supervisor.active_cycle_count == 0
    assert fake_process.terminated is True

    pending_status = harness_db.execute(
        "SELECT status FROM candidates WHERE id = ?", (pending_id,)
    ).fetchone()[0]
    assert pending_status.startswith("failed:eval_timed_out:"), (
        "a partial timed-out cycle must not leave a candidate queued without an owner"
    )

    # Recovery must NOT re-fold the cycle: EMA/visits/feasible_count are not
    # idempotent, so a second attribution would corrupt the archive.
    supervisor.recover_from_db(harness_db)
    strategy_again = harness_db.execute(
        "SELECT visits, reward_ema FROM strategies WHERE sha = 'strat-a'"
    ).fetchone()
    assert strategy_again["reward_ema"] == -2.0
    assert strategy_again["visits"] == 1


def test_worker_exited_incomplete_attributes_partial_subset(tmp_path, harness_db):
    evaluated_id = _insert_strategy_candidate_with_metric(harness_db)
    pending_id = _insert_unevaluated_sibling(harness_db)
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt"),
    )
    fake_process = _FakeProcess(returncode=1)  # exited before draining its batch
    fake_log = BytesIO()
    supervisor = EvalSupervisor(config)
    supervisor._active[4] = EvalCycleHandle(
        cycle_id=4,
        candidate_ids=(evaluated_id, pending_id),
        started_at=0.0,
        timeout_sec=config.eval_timeout_sec,
        workers=(EvalWorkerHandle(process=fake_process, log_handle=fake_log),),
    )

    supervisor.poll(harness_db)

    strategy = harness_db.execute(
        "SELECT visits, reward_ema FROM strategies WHERE sha = 'strat-a'"
    ).fetchone()
    assert strategy["reward_ema"] == -2.0
    assert strategy["visits"] == 1
    cycle = harness_db.execute(
        "SELECT eval_state, attribution_completed FROM harness_cycles WHERE cycle_id = 4"
    ).fetchone()
    assert cycle["eval_state"] == "worker_exited_incomplete"
    assert cycle["attribution_completed"] == 1
    assert supervisor.active_cycle_count == 0
    pending_status = harness_db.execute(
        "SELECT status FROM candidates WHERE id = ?", (pending_id,)
    ).fetchone()[0]
    assert pending_status.startswith("failed:eval_worker_exited_incomplete:")


def test_supervisor_lands_failed_metrics_without_distilling_prose(
    tmp_path,
    harness_db,
):
    candidate_id = _insert_strategy_candidate_with_metric(
        harness_db,
        status="failed:vmec_error",
    )
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt"),
    )
    fake_process = _FakeProcess()
    fake_log = BytesIO()
    supervisor = EvalSupervisor(config)
    supervisor._active[4] = EvalCycleHandle(
        cycle_id=4,
        candidate_ids=(candidate_id,),
        started_at=0.0,
        timeout_sec=config.eval_timeout_sec,
        workers=(EvalWorkerHandle(process=fake_process, log_handle=fake_log),),
    )

    supervisor.poll(harness_db)

    assert supervisor.active_cycle_count == 0
    cycle = harness_db.execute(
        "SELECT evaluated_count, failed_count_cycle "
        "FROM harness_cycles WHERE cycle_id = 4"
    ).fetchone()
    assert cycle["evaluated_count"] == 0
    assert cycle["failed_count_cycle"] == 1
    assert not (config.run_dir / "lessons.md").exists()
    summary = harness_db.execute(
        "SELECT summary_md FROM strategies WHERE sha = 'strat-a'"
    ).fetchone()
    assert summary["summary_md"] is None


def test_recover_respawns_unfinished_running_cycle_without_attribution(
    tmp_path, harness_db, monkeypatch
):
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt"),
    )
    design_hash = hash_payload(_VALID_BOUNDARY)
    cursor = harness_db.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             operator_family, model_route, cycle_id)
        VALUES
            (1, 'p1', ?, 1, 'running:old:20260520T000000', ?, '', 'test', 6)
        """,
        (json.dumps(_VALID_BOUNDARY), design_hash),
    )
    candidate_id = int(cursor.lastrowid)
    record_cycle(
        harness_db,
        cycle_id=6,
        experiment_id=1,
        snapshot_hash="snap",
        candidate_count=1,
        enqueue_result=EnqueueResult(
            inserted=1, skipped=0, candidate_ids=(candidate_id,)
        ),
        eval_state="pending",
        attribution_completed=False,
    )
    harness_db.commit()
    fake_process = _FakeProcess()
    fake_log = BytesIO()

    def fake_spawn(
        _config: GovernorConfig,
        *,
        cycle_id: int,
        candidate_ids: tuple[int, ...],
        **_kwargs,
    ) -> tuple[EvalWorkerHandle, ...]:
        assert cycle_id == 6
        assert candidate_ids == (candidate_id,)
        return (EvalWorkerHandle(process=fake_process, log_handle=fake_log),)

    monkeypatch.setattr(governor, "_spawn_eval_workers", fake_spawn)
    supervisor = EvalSupervisor(config)

    supervisor.recover_from_db(harness_db)

    assert supervisor.active_cycle_count == 1
    cycle = harness_db.execute(
        "SELECT eval_state, attribution_completed, evaluated_count "
        "FROM harness_cycles WHERE cycle_id = 6"
    ).fetchone()
    assert cycle["eval_state"] == "pending"
    assert cycle["attribution_completed"] == 0
    assert cycle["evaluated_count"] == 0

    supervisor.close()
    assert fake_process.terminated is True
    assert fake_log.closed is True


def test_collect_leaf_timeout_terminates_running_leaf(tmp_path):
    spec = _leaf_spec(tmp_path)
    fake_process = _FakeProcess()
    fake_conn = _NeverResultConn()
    handle = LeafProcessHandle(
        spec=spec,
        process=fake_process,
        result_conn=fake_conn,
    )

    results = governor._collect_leaf_process_results((handle,), timeout_sec=0.0)

    assert len(results) == 1
    assert results[0].error_type == "leaf_timeout"
    assert fake_process.terminated is True
    assert fake_conn.closed is True


def test_timeout_terminates_worker_and_closes_log(tmp_path, harness_db, monkeypatch):
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt"),
    )
    config = replace(config, eval_timeout_sec=0.0)
    design_hash = hash_payload(_VALID_BOUNDARY)
    cursor = harness_db.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             operator_family, model_route, cycle_id)
        VALUES
            (1, 'p1', ?, 1, 'pending', ?, '', 'test', 7)
        """,
        (json.dumps(_VALID_BOUNDARY), design_hash),
    )
    candidate_id = int(cursor.lastrowid)
    record_cycle(
        harness_db,
        cycle_id=7,
        experiment_id=1,
        snapshot_hash="snap",
        candidate_count=1,
        enqueue_result=EnqueueResult(
            inserted=1, skipped=0, candidate_ids=(candidate_id,)
        ),
        eval_state="pending",
    )
    harness_db.commit()
    fake_process = _FakeProcess()
    fake_log = BytesIO()

    def fake_spawn(
        _config: GovernorConfig,
        *,
        cycle_id: int,
        candidate_ids: tuple[int, ...],
        **_kwargs,
    ) -> tuple[EvalWorkerHandle, ...]:
        return (EvalWorkerHandle(process=fake_process, log_handle=fake_log),)

    monkeypatch.setattr(governor, "_spawn_eval_workers", fake_spawn)
    supervisor = EvalSupervisor(config)
    supervisor.register_cycle(cycle_id=7, candidate_ids=(candidate_id,))

    supervisor.poll(harness_db)

    assert fake_process.terminated is True
    assert fake_log.closed is True
    assert supervisor.active_cycle_count == 0
    cycle = harness_db.execute(
        "SELECT eval_state, attribution_completed, evaluated_count "
        "FROM harness_cycles WHERE cycle_id = 7"
    ).fetchone()
    assert cycle["eval_state"] == "timed_out"
    # Partial-completion-safe attribution: a timed-out cycle now folds its
    # evaluated subset (empty here) and is marked attributed so recovery does
    # not retry it; eval_state stays "timed_out" for diagnostics.
    assert cycle["attribution_completed"] == 1
    assert cycle["evaluated_count"] == 0


def _abort_one_cycle(tmp_path, harness_db):
    """Insert a running candidate, abort it; return its candidate id."""
    design_hash = hash_payload(_VALID_BOUNDARY)
    cursor = harness_db.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             operator_family, model_route, cycle_id)
        VALUES
            (1, 'p1', ?, 1, 'running:w0:20260601T000000', ?, '', 'test', 6)
        """,
        (json.dumps(_VALID_BOUNDARY), design_hash),
    )
    candidate_id = int(cursor.lastrowid)
    record_cycle(
        harness_db,
        cycle_id=6,
        experiment_id=1,
        snapshot_hash="snap",
        candidate_count=1,
        enqueue_result=EnqueueResult(
            inserted=1, skipped=0, candidate_ids=(candidate_id,)
        ),
        eval_state="pending",
        attribution_completed=False,
    )
    harness_db.commit()
    abort_dir = tmp_path / "abort"
    abort_dir.mkdir()
    config = _config(
        abort_dir, _db_path(harness_db), _decision_file(tmp_path / "d.txt")
    )
    supervisor = EvalSupervisor(config)
    supervisor._active[6] = EvalCycleHandle(
        cycle_id=6,
        candidate_ids=(candidate_id,),
        started_at=time.monotonic(),
        timeout_sec=900.0,
        workers=(EvalWorkerHandle(process=_FakeProcess(), log_handle=BytesIO()),),
    )
    assert supervisor.abort(harness_db, grace_sec=0.1) == 1
    return candidate_id


def test_recover_does_not_resurrect_aborted_by_stop_rows(
    tmp_path, harness_db, monkeypatch
):
    """A fresh supervisor must NOT resurrect operator-aborted rows: no respawn,
    ``_active`` stays empty, and status/eval_state remain ``aborted_by_stop``.

    Pins the guarantee on both independent guards: ``aborted_by_stop`` absent
    from ``_RECOVERABLE_EVAL_STATES`` AND ``_count_unfinished`` not counting
    aborted rows. Reintroducing the load-459 resurrection bug requires
    breaking both; this test fails as soon as either combination resurrects.
    """
    candidate_id = _abort_one_cycle(tmp_path, harness_db)

    spawn_calls: list = []
    monkeypatch.setattr(
        governor,
        "_spawn_eval_workers",
        lambda *a, **k: spawn_calls.append((a, k)) or (),
    )

    recover_dir = tmp_path / "recover"
    recover_dir.mkdir()
    config = _config(
        recover_dir, _db_path(harness_db), _decision_file(tmp_path / "d2.txt")
    )
    fresh = EvalSupervisor(config)
    fresh.recover_from_db(harness_db)

    assert not fresh._active, "aborted cycle must not become active on recover"
    assert spawn_calls == [], "no eval workers may be respawned for aborted rows"
    status = harness_db.execute(
        "SELECT status FROM candidates WHERE id = ?", (candidate_id,)
    ).fetchone()[0]
    assert status.startswith("aborted_by_stop:"), status
    eval_state = harness_db.execute(
        "SELECT eval_state FROM harness_cycles WHERE cycle_id = 6"
    ).fetchone()[0]
    assert eval_state == "aborted_by_stop"


def test_aborted_state_excluded_from_recovery_set():
    """Regression guard A: ``aborted_by_stop`` must never join the
    recoverable set, else recovery re-selects operator-aborted cycles."""
    assert "aborted_by_stop" not in governor._RECOVERABLE_EVAL_STATES


def test_count_unfinished_treats_aborted_by_stop_as_finished(harness_db):
    """Regression guard B: aborted rows must not count as unfinished, else
    recovery would re-register the cycle and respawn workers."""
    design_hash = hash_payload(_VALID_BOUNDARY)
    cursor = harness_db.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             operator_family, model_route, cycle_id)
        VALUES
            (1, 'p1', ?, 1, 'aborted_by_stop:20260601T000000', ?, '', 'test', 6)
        """,
        (json.dumps(_VALID_BOUNDARY), design_hash),
    )
    candidate_id = int(cursor.lastrowid)
    harness_db.commit()
    unfinished, total = governor._count_unfinished(harness_db, (candidate_id,))
    assert (unfinished, total) == (0, 1)


@pytest.mark.parametrize(
    "failure_stage",
    [
        "attribute_rewards",
        "populate_behavior_descriptors",
        "apply_cycle_surprises",
        "_update_harness_cycle_eval_state",
        "commit",
    ],
)
def test_interrupted_attribution_restarts_with_exactly_one_measured_visit(
    tmp_path, harness_db, monkeypatch, failure_stage
):
    candidate_id = _insert_strategy_candidate_with_metric(harness_db)
    config = _config(
        tmp_path, _db_path(harness_db), _decision_file(tmp_path / "decision.txt")
    )

    async def prepare_surprises(*_args, **_kwargs):
        return (("strat-a", 1.25),)

    monkeypatch.setattr(governor, "prepare_cycle_surprises", prepare_surprises)
    original = getattr(
        governor, failure_stage if failure_stage != "commit" else "attribute_rewards"
    )

    def interrupt_after_write(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("interrupted attribution")

    if failure_stage == "commit":
        harness_db.set_authorizer(
            lambda action, arg1, *_rest: (
                sqlite3.SQLITE_DENY
                if action == sqlite3.SQLITE_TRANSACTION and arg1 == "COMMIT"
                else sqlite3.SQLITE_OK
            )
        )
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            EvalSupervisor(config)._finalize_incomplete_cycle(
                harness_db, 4, (candidate_id,), eval_state="completed"
            )
        harness_db.set_authorizer(None)
    else:
        monkeypatch.setattr(governor, failure_stage, interrupt_after_write)
        with pytest.raises(RuntimeError, match="interrupted attribution"):
            EvalSupervisor(config)._finalize_incomplete_cycle(
                harness_db, 4, (candidate_id,), eval_state="completed"
            )

    reopened = sqlite3.connect(config.db_path)
    reopened.row_factory = sqlite3.Row
    try:
        strategy = reopened.execute(
            "SELECT visits, feasible_count, reward_ema, surprise_ema "
            "FROM strategies WHERE sha = 'strat-a'"
        ).fetchone()
        assert tuple(strategy) == (0, 0, None, None), (
            "an interrupted fold must not leave durable counters without its marker"
        )
        marker = reopened.execute(
            "SELECT attribution_completed FROM harness_cycles WHERE cycle_id = 4"
        ).fetchone()[0]
        assert marker == 0

        if failure_stage != "commit":
            monkeypatch.setattr(governor, failure_stage, original)
        restarted = EvalSupervisor(config)
        restarted.recover_from_db(reopened)
        restarted.recover_from_db(reopened)
        strategy = reopened.execute(
            "SELECT visits, feasible_count, reward_ema, surprise_ema "
            "FROM strategies WHERE sha = 'strat-a'"
        ).fetchone()
        assert tuple(strategy) == (1, 1, -2.0, 1.25), (
            "recovery must fold one measured result exactly once at every write boundary"
        )
    finally:
        reopened.close()


def test_restart_attributes_once_and_leaves_prose_to_explicit_reporting(
    tmp_path, harness_db
):
    _insert_strategy_candidate_with_metric(harness_db)
    config = _config(
        tmp_path, _db_path(harness_db), _decision_file(tmp_path / "decision.txt")
    )
    EvalSupervisor(config).recover_from_db(harness_db)
    harness_db.close()

    reopened = sqlite3.connect(config.db_path)
    reopened.row_factory = sqlite3.Row
    try:
        EvalSupervisor(config).recover_from_db(reopened)
        row = reopened.execute(
            "SELECT visits, feasible_count, summary_md, summary_evidence_version, "
            "summary_at_version FROM strategies WHERE sha = 'strat-a'"
        ).fetchone()
        assert row["visits"] == row["feasible_count"] == 1
        assert row["summary_md"] is None
        assert not (config.run_dir / "lessons.md").exists()
        assert report_archive_summaries(
            reopened, config.experiment_id, config.decision_client
        )
        reported = reopened.execute(
            "SELECT visits, feasible_count, summary_md, summary_evidence_version, "
            "summary_at_version FROM strategies WHERE sha = 'strat-a'"
        ).fetchone()
        assert reported["visits"] == reported["feasible_count"] == 1
        assert reported["summary_md"]
        assert reported["summary_at_version"] == reported["summary_evidence_version"]
    finally:
        reopened.close()


def test_concurrent_finalizers_fold_cycle_evidence_once(
    tmp_path, harness_db, monkeypatch
):
    candidate_id = _insert_strategy_candidate_with_metric(harness_db)
    config = _config(
        tmp_path, _db_path(harness_db), _decision_file(tmp_path / "decision.txt")
    )
    ready = Barrier(2)

    async def prepare_surprises(*_args, **_kwargs):
        ready.wait(timeout=5.0)
        return (("strat-a", 1.25),)

    monkeypatch.setattr(governor, "prepare_cycle_surprises", prepare_surprises)

    def finalize_from_independent_process_connection():
        with sqlite3.connect(config.db_path) as conn:
            conn.row_factory = sqlite3.Row
            EvalSupervisor(config)._finalize_incomplete_cycle(
                conn, 4, (candidate_id,), eval_state="completed"
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(finalize_from_independent_process_connection) for _ in range(2)
        ]
        for future in futures:
            future.result(timeout=10.0)
    strategy = harness_db.execute(
        "SELECT visits, feasible_count, reward_ema, surprise_ema FROM strategies"
    ).fetchone()
    assert tuple(strategy) == (1, 1, -2.0, 1.25)


@pytest.mark.parametrize(
    "policy", ["archive", "candidate", "candidate-ancestry", "candidate-no-surprise"]
)
def test_p1_no_surprise_arm_skips_elicitation_without_changing_measured_reward(
    tmp_path, harness_db, monkeypatch, policy
):
    _insert_strategy_candidate_with_metric(harness_db)
    harness_db.execute("UPDATE strategies SET surprise_ema = 2.5")
    harness_db.commit()
    config = _config(
        tmp_path, _db_path(harness_db), _decision_file(tmp_path / "decision.txt")
    )
    config = replace(
        config,
        strategy_archive=replace(config.strategy_archive, p1_search_policy=policy),
    )
    elicited: list[int] = []

    async def prepare_surprises(*_args, **_kwargs):
        elicited.append(1)
        return (("strat-a", 1.25),)

    monkeypatch.setattr(governor, "prepare_cycle_surprises", prepare_surprises)
    if policy == "candidate-no-surprise":
        monkeypatch.setattr(
            governor,
            "_build_guide_llm",
            lambda *_args: pytest.fail(
                "no-surprise must not construct an elicitation client"
            ),
        )
        monkeypatch.setattr(
            governor,
            "apply_cycle_surprises",
            lambda *_args: pytest.fail(
                "no-surprise must not apply cached surprise updates"
            ),
        )
    EvalSupervisor(config).recover_from_db(harness_db)
    evidence = harness_db.execute(
        "SELECT visits, feasible_count, reward_ema, surprise_ema FROM strategies"
    ).fetchone()
    assert tuple(evidence[:3]) == (1, 1, -2.0)
    if policy == "candidate-no-surprise":
        assert elicited == []
        assert evidence["surprise_ema"] == 2.5
    else:
        assert elicited == [1]
        assert evidence["surprise_ema"] == 1.875


@pytest.mark.parametrize("strictness", ["strict", "relaxed"])
def test_candidate_leaf_directive_names_concrete_parent_without_strategy_label(
    tmp_path, strictness
):
    spec = _leaf_spec(tmp_path)
    spec = replace(
        spec,
        parent_strategy_sha="candidate:41",
        strategy_archive=replace(
            spec.strategy_archive,
            p1_search_policy="candidate",
            prompt_strictness=strictness,
        ),
    )
    directive = governor._leaf_nfp_directive_text(spec)
    assert "assigned parent: candidate:41" in directive
    assert "assigned parent strategy" not in directive


def test_archive_model_calls_leave_sqlite_writer_available(
    tmp_path, harness_db, monkeypatch
):
    _insert_strategy_candidate_with_metric(harness_db)
    config = _config(
        tmp_path, _db_path(harness_db), _decision_file(tmp_path / "decision.txt")
    )
    checked: list[str] = []

    def check_writer(phase):
        with sqlite3.connect(config.db_path, timeout=0.0) as writer:
            writer.execute("BEGIN IMMEDIATE")
            writer.rollback()
        checked.append(phase)

    class GuideClient:
        async def feasibility_bucket(self, prompt):
            check_writer("surprise")
            return "gt_50" if "Evidence:" in prompt else "lt_10"

    class SummaryClient:
        model = "summary-fixture"

        def invoke(self, *_args, **_kwargs):
            check_writer("summary")
            return "A measured feasible candidate supports this strategy."

    monkeypatch.setattr(governor, "_build_guide_llm", lambda _config: GuideClient())
    config = replace(config, decision_client=SummaryClient())
    EvalSupervisor(config).recover_from_db(harness_db)
    assert checked == ["surprise"] * 10
    assert report_archive_summaries(
        harness_db, config.experiment_id, config.decision_client
    )
    assert checked[-1] == "summary"
    assert (
        harness_db.execute(
            "SELECT surprise_ema FROM strategies WHERE sha = 'strat-a'"
        ).fetchone()[0]
        > 0.0
    )


def test_capacity_wait_observes_stop_before_another_poll(
    tmp_path, harness_db, monkeypatch
):
    config = _config(
        tmp_path, _db_path(harness_db), _decision_file(tmp_path / "decision.txt")
    )
    supervisor = EvalSupervisor(config)
    supervisor._active[4] = EvalCycleHandle(
        cycle_id=4,
        candidate_ids=(),
        started_at=time.monotonic(),
        timeout_sec=900.0,
        workers=(),
    )
    polls: list[int] = []
    sleeps: list[float] = []
    monkeypatch.setattr(supervisor, "poll", lambda conn: polls.append(1))

    def request_stop(seconds):
        sleeps.append(seconds)
        assert len(sleeps) == 1, "capacity wait ignored STOP and slept again"
        (config.run_dir / "STOP").touch()

    monkeypatch.setattr(governor.time, "sleep", request_stop)
    supervisor.wait_for_capacity(harness_db, max_active_cycles=1)
    assert len(polls) == len(sleeps) == 1


@pytest.mark.parametrize("supervised", [False, True])
def test_stop_during_model_reply_dispatches_no_tools_or_workers(
    tmp_path, harness_db, monkeypatch, supervised, proposal_strategy
):
    config = _config(
        tmp_path, _db_path(harness_db), _decision_file(tmp_path / "decision.txt")
    )

    class StopDuringReplyClient(_SequenceClient):
        def invoke(self, *args, **kwargs):
            (config.run_dir / "STOP").touch()
            return super().invoke(*args, **kwargs)

    client = StopDuringReplyClient(proposal_strategy)
    config = replace(config, decision_client=client)
    spawned: list = []
    monkeypatch.setattr(
        governor, "_spawn_eval_workers", lambda *a, **k: spawned.append(1) or ()
    )
    supervisor = EvalSupervisor(config) if supervised else None
    outcome = run_one_cycle(
        config, harness_db, get_problem_profile("p1"), 0, "const_sha", supervisor
    )
    assert client.calls == 1
    assert spawned == []
    assert outcome.stop.should_stop and outcome.stop.reason == "stop_file"
    assert harness_db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0


@pytest.mark.parametrize("supervised", [False, True])
def test_stop_after_generation_closes_pending_candidates_without_worker_spawn(
    tmp_path, harness_db, monkeypatch, supervised, proposal_strategy
):
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt", operator_family=proposal_strategy),
    )
    original = governor.record_cycle

    def stop_after_record(*args, **kwargs):
        original(*args, **kwargs)
        (config.run_dir / "STOP").touch()

    spawned: list = []
    monkeypatch.setattr(governor, "record_cycle", stop_after_record)
    monkeypatch.setattr(
        governor, "_spawn_eval_workers", lambda *a, **k: spawned.append(1) or ()
    )
    supervisor = EvalSupervisor(config) if supervised else None
    outcome = run_one_cycle(
        config, harness_db, get_problem_profile("p1"), 0, "const_sha", supervisor
    )
    assert spawned == []
    assert outcome.stop.should_stop
    status = harness_db.execute("SELECT status FROM candidates").fetchone()[0]
    assert status.startswith("aborted_by_stop:")
    cycle = harness_db.execute(
        "SELECT eval_state, attribution_completed FROM harness_cycles"
    ).fetchone()
    assert tuple(cycle) == ("aborted_by_stop", 1)


def test_blocking_cycle_commits_recovery_record_before_worker_handoff(
    tmp_path, harness_db, monkeypatch, proposal_strategy
):
    config = _config(
        tmp_path,
        _db_path(harness_db),
        _decision_file(tmp_path / "decision.txt", operator_family=proposal_strategy),
    )

    def fail_handoff(*_args, **_kwargs):
        with sqlite3.connect(config.db_path) as observer:
            row = observer.execute(
                "SELECT eval_state, inserted, attribution_completed FROM harness_cycles"
            ).fetchone()
            assert row == ("pending", 1, 0)
        raise RuntimeError("blocking handoff interrupted")

    monkeypatch.setattr(governor, "_await_cycle_evaluations", fail_handoff)
    with pytest.raises(RuntimeError, match="blocking handoff interrupted"):
        run_one_cycle(config, harness_db, get_problem_profile("p1"), 0, "const_sha")

    spawned: list[tuple[int, tuple[int, ...]]] = []

    def fake_spawn(_config, *, cycle_id, candidate_ids, **_kwargs):
        spawned.append((cycle_id, candidate_ids))
        return (EvalWorkerHandle(process=_FakeProcess(), log_handle=BytesIO()),)

    monkeypatch.setattr(governor, "_spawn_eval_workers", fake_spawn)
    restarted = EvalSupervisor(config)
    restarted.recover_from_db(harness_db)
    assert len(spawned) == 1 and spawned[0][0] == 0
    assert restarted.active_cycle_count == 1
    restarted.close()


def test_legacy_attributed_partial_cycle_closes_pending_without_replaying_evidence(
    tmp_path, harness_db, monkeypatch
):
    _insert_strategy_candidate_with_metric(harness_db)
    pending_id = _insert_unevaluated_sibling(harness_db)
    config = _config(
        tmp_path, _db_path(harness_db), _decision_file(tmp_path / "decision.txt")
    )
    harness_db.execute(
        "UPDATE harness_cycles SET eval_state = 'timed_out', attribution_completed = 1"
    )
    harness_db.execute("UPDATE strategies SET visits = 1, feasible_count = 1")
    harness_db.commit()
    spawned: list = []
    monkeypatch.setattr(
        governor, "_spawn_eval_workers", lambda *a, **k: spawned.append(1) or ()
    )
    restarted = EvalSupervisor(config)
    restarted.recover_from_db(harness_db)
    restarted.recover_from_db(harness_db)
    status = harness_db.execute(
        "SELECT status FROM candidates WHERE id = ?", (pending_id,)
    ).fetchone()[0]
    assert status == "failed:eval_timed_out:legacy_recovery"
    strategy = harness_db.execute(
        "SELECT visits, feasible_count FROM strategies"
    ).fetchone()
    assert tuple(strategy) == (1, 1)
    assert spawned == []


def test_legacy_recovery_preserves_unverified_running_claim(
    tmp_path, harness_db, caplog
):
    _insert_strategy_candidate_with_metric(harness_db)
    pending_id = _insert_unevaluated_sibling(harness_db)
    claim = "running:external-worker:20261118T000000"
    harness_db.execute(
        "UPDATE candidates SET status = ? WHERE id = ?", (claim, pending_id)
    )
    harness_db.execute(
        "UPDATE harness_cycles SET eval_state = 'timed_out', attribution_completed = 1"
    )
    harness_db.commit()
    config = _config(
        tmp_path, _db_path(harness_db), _decision_file(tmp_path / "decision.txt")
    )
    EvalSupervisor(config).recover_from_db(harness_db)
    status = harness_db.execute(
        "SELECT status FROM candidates WHERE id = ?", (pending_id,)
    ).fetchone()[0]
    assert status == claim
    assert "ownership is unverified" in caplog.text


def test_stop_during_parallel_planning_prevents_leaf_spawn(
    tmp_path, harness_db, monkeypatch
):
    config = _config(
        tmp_path, _db_path(harness_db), _decision_file(tmp_path / "decision.txt")
    )
    config = replace(
        config,
        workers=2,
        strategy_archive=replace(config.strategy_archive, parallel_lineages_k=2),
    )
    original = governor.AlgorithmicConductor.select

    def stop_after_plan(self, conn, request):
        plan = original(self, conn, request)
        (config.run_dir / "STOP").touch()
        return plan

    monkeypatch.setattr(governor.AlgorithmicConductor, "select", stop_after_plan)
    monkeypatch.setattr(
        governor,
        "_start_leaf_process",
        lambda *a, **k: pytest.fail("STOP must prevent leaf process creation"),
    )
    results = governor._run_parallel_leaves(
        config, harness_db, cycle_id=0, constellaration_sha="const_sha"
    )
    assert results == ()


def test_stop_after_first_worker_spawn_prevents_remaining_workers(
    tmp_path, harness_db, monkeypatch
):
    config = _config(
        tmp_path, _db_path(harness_db), _decision_file(tmp_path / "decision.txt")
    )
    config = replace(config, workers=2)
    spawned: list[int] = []

    def spawn_and_stop(*_args, **_kwargs):
        spawned.append(1)
        (config.run_dir / "STOP").touch()
        return _FakeProcess()

    monkeypatch.setattr(governor.subprocess, "Popen", spawn_and_stop)
    workers = governor._spawn_eval_workers(config, cycle_id=0, candidate_ids=(1, 2))
    assert len(spawned) == len(workers) == 1
    governor._terminate_eval_workers(workers)
    governor._close_eval_worker_logs(workers)


@pytest.mark.parametrize(
    "failure_at", ["first_registry", "second_registry", "second_launch"]
)
def test_partial_eval_startup_settles_every_started_worker_and_closes_logs(
    tmp_path, harness_db, monkeypatch, failure_at
):
    config = replace(
        _config(tmp_path, _db_path(harness_db), _decision_file(tmp_path / "d.txt")),
        workers=2,
    )
    registry = governor.ProcessRegistry(config.run_dir)
    original_spawn = subprocess.Popen
    original_register = registry.register_child
    spawned = []
    logs = []
    registrations = 0

    def spawn(*args, **kwargs):
        logs.append(kwargs["stdout"])
        if failure_at == "second_launch" and len(logs) == 2:
            raise OSError("synthetic launch failure")
        process = original_spawn(*args, **kwargs)
        spawned.append(process)
        return process

    def register(**kwargs):
        nonlocal registrations
        registrations += 1
        if registrations == (1 if failure_at == "first_registry" else 2):
            if failure_at != "second_launch":
                raise OSError("synthetic registry failure")
        return original_register(**kwargs)

    monkeypatch.setattr(governor.subprocess, "Popen", spawn)
    monkeypatch.setattr(registry, "register_child", register)
    monkeypatch.setattr(
        governor,
        "_build_eval_worker_cmd",
        lambda *args: [governor.sys.executable, "-c", "import time; time.sleep(30)"],
    )
    supervisor = EvalSupervisor(config, registry=registry)
    try:
        with pytest.raises(OSError, match="synthetic"):
            supervisor.register_cycle(cycle_id=0, candidate_ids=(1, 2))
        assert supervisor.active_cycle_count == 0
        expected_started = 1 if failure_at in {"first_registry", "second_launch"} else 2
        assert len(spawned) == expected_started
        assert all(process.returncode is not None for process in spawned)
        assert all(handle.closed for handle in logs)
        assert not registry._snapshot.children
    finally:
        for process in spawned:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=3)


@pytest.mark.parametrize("cleanup", ["close", "abort", "twice"])
def test_exited_eval_leader_stays_unreaped_until_group_settlement(
    tmp_path, harness_db, monkeypatch, cleanup
):
    config = _config(tmp_path, _db_path(harness_db), _decision_file(tmp_path / "d.txt"))
    monkeypatch.setattr(
        governor,
        "_build_eval_worker_cmd",
        lambda *args: [governor.sys.executable, "-c", "pass"],
    )
    supervisor = EvalSupervisor(config)
    assert supervisor.register_cycle(cycle_id=0, candidate_ids=(1,))
    worker = supervisor._active[0].workers[0]
    assert governor._wait_for_leaf_exit(worker.process.pid, 3)
    signals = []

    def record_signal(pid, signum):
        # Raises ChildProcessError if any earlier observation already reaped it.
        governor.os.waitid(
            governor.os.P_PID,
            pid,
            governor.os.WEXITED | governor.os.WNOHANG | governor.os.WNOWAIT,
        )
        signals.append((pid, signum))

    monkeypatch.setattr(governor.os, "killpg", record_signal)
    assert governor._eval_worker_exited(worker)
    assert worker.process.returncode is None
    if cleanup == "abort":
        record_cycle(
            harness_db,
            cycle_id=0,
            experiment_id=1,
            snapshot_hash="snap",
            candidate_count=1,
            enqueue_result=EnqueueResult(inserted=1, skipped=0, candidate_ids=(1,)),
            eval_state="pending",
            attribution_completed=False,
        )
        harness_db.commit()
        supervisor.abort(harness_db, grace_sec=0)
    elif cleanup == "twice":
        governor._terminate_eval_workers((worker,))
        supervisor.close()
    else:
        supervisor.close()
    assert signals == [(worker.process.pid, governor.signal.SIGKILL)]
    assert worker.process.returncode == 0
    assert worker.log_handle.closed
    supervisor.close()
    assert len(signals) == 1


def test_reaped_eval_worker_never_receives_numeric_group_signal(tmp_path, monkeypatch):
    process = subprocess.Popen(
        [governor.sys.executable, "-c", "pass"], start_new_session=True
    )
    assert process.wait(timeout=3) == 0
    worker = EvalWorkerHandle(process, BytesIO())
    monkeypatch.setattr(
        governor.os,
        "killpg",
        lambda *args: pytest.fail("reaped worker no longer owns its process-group ID"),
    )
    governor._terminate_eval_workers((worker,))
    governor._terminate_eval_workers((worker,))
    assert worker.settled


def test_eval_cleanup_failure_does_not_skip_sibling_groups(tmp_path, monkeypatch):
    processes = [
        subprocess.Popen(
            [governor.sys.executable, "-c", "pass"], start_new_session=True
        )
        for _ in range(2)
    ]
    workers = tuple(EvalWorkerHandle(process, BytesIO()) for process in processes)
    original_killpg = governor.os.killpg
    for process in processes:
        assert governor._wait_for_leaf_exit(process.pid, 3)

    def fail_first(pid, signum):
        if pid == processes[0].pid:
            raise PermissionError("synthetic settlement failure")
        return original_killpg(pid, signum)

    monkeypatch.setattr(governor.os, "killpg", fail_first)
    try:
        with pytest.raises(PermissionError, match="synthetic settlement failure"):
            governor._terminate_eval_workers(workers)
        assert not workers[0].settled
        assert processes[0].returncode is None
        assert workers[1].settled and processes[1].returncode == 0
    finally:
        monkeypatch.setattr(governor.os, "killpg", original_killpg)
        governor._terminate_eval_workers(workers)
        governor._close_eval_worker_logs(workers)
