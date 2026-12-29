"""Tests for process-leaf IPC contracts."""

from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
import pickle
import signal
import sqlite3
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ai_scientist.memory.schema import configure_writable_connection, init_db
from ai_scientist.problem_profiles import get_problem_profile
from harness import governor
from harness.auth import AuthRefreshError
from harness.cold_start import stage_cold_start_seeds
from harness.compaction import compact
from harness.conductor import LineageDirective
from harness.decision_client import CodexConnectError, FileClient, TransientAPIError
from harness.governor import (
    GovernorConfig,
    LeafProcessHandle,
    LeafResult,
    LeafSpec,
    run_cycle_leaf_process,
    run_one_cycle,
)
from harness.process_registry import ProcessRegistry, load_registry_snapshot
from harness.recorder import ensure_harness_table
from harness.strategy_config import StrategyArchiveConfig
from harness.turn_loop import CycleResult

pytestmark = pytest.mark.usefixtures("pinned_seed_source")

_VALID_BOUNDARY = {
    "r_cos": [[0.0, 1.0, 0.0]],
    "z_sin": [[0.0, 0.0, 0.0]],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}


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


def test_leaf_spec_is_pickleable_and_path_only(tmp_path):
    spec = _leaf_spec(tmp_path)

    round_tripped = pickle.loads(pickle.dumps(spec))

    assert round_tripped == spec
    assert round_tripped.decision_client_kind == "file"
    assert round_tripped.decision_file == tmp_path / "decision.txt"


def test_leaf_result_failure_is_pickleable(tmp_path):
    result = LeafResult(
        lineage_id=1,
        parent_strategy_sha="parent001",
        staging_dir=tmp_path / "run" / "cycle_0004_l1_staging",
        turn_count=0,
        token_usage=0,
        error_type="RuntimeError",
        terminal_reason="leaf failed before promote",
        stop_run=False,
        stop_reason=None,
    )

    round_tripped = pickle.loads(pickle.dumps(result))

    assert round_tripped == result
    assert round_tripped.error_type == "RuntimeError"
    assert round_tripped.stop_run is False


def _init_db_with_experiment(path: Path) -> None:
    init_db(path)
    conn = sqlite3.connect(str(path))
    configure_writable_connection(conn)
    try:
        conn.execute(
            """
            INSERT INTO experiments
                (started_at, config_json, git_sha, constellaration_sha, notes)
            VALUES ('2026-05-20T00:00:00Z', '{}', 'g', 'cs-main', NULL)
            """
        )
        conn.commit()
    finally:
        conn.close()


def _decision_file(path: Path, *, operator_family: str | None = None) -> Path:
    candidate_args = {"filename": "candidate_0.json", "boundary": _VALID_BOUNDARY}
    if operator_family is not None:
        candidate_args["operator_family"] = operator_family
    path.write_text(
        "```tool_call\n"
        + json.dumps({"name": "write_candidate", "args": candidate_args})
        + "\n```\n"
        '```tool_call\n{"name": "done", "args": {"reason": "leaf complete"}}\n```',
        encoding="utf-8",
    )
    return path


def test_run_cycle_leaf_process_writes_to_own_staging_dir(tmp_path):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    decision_file = tmp_path / "decision.txt"
    _decision_file(decision_file)
    spec = _leaf_spec(tmp_path)
    spec = replace(
        spec,
        db_path=db_path,
        run_dir=run_dir,
        decision_file=decision_file,
    )

    result = run_cycle_leaf_process(spec)

    assert result.error_type is None
    assert result.terminal_reason == "leaf complete"
    assert result.stop_run is False
    assert result.stop_reason is None
    assert result.staging_dir == run_dir / "cycle_0004_l2_staging"
    assert (result.staging_dir / "candidate_0.json").is_file()


def test_run_cycle_leaf_process_injects_target_nfp(tmp_path, monkeypatch):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    captured_messages: list[str] = []

    def fake_run_cycle(session, *args, **kwargs):
        del args, kwargs
        captured_messages.append(str(session.messages[1]["content"]))
        return CycleResult(
            candidates=[],
            notes=None,
            done_reason="leaf complete",
            stop_run=False,
            stop_reason=None,
            turn_count=1,
            token_usage=0,
        )

    monkeypatch.setattr(governor, "run_cycle", fake_run_cycle)
    spec = replace(
        _leaf_spec(tmp_path),
        db_path=db_path,
        run_dir=run_dir,
        target_nfp=4,
        decision_file=tmp_path / "unused-decision.txt",
    )

    result = run_cycle_leaf_process(spec)

    assert result.error_type is None
    assert captured_messages
    assert "Hard diversity contract" in captured_messages[0]
    assert "n_field_periods=4" in captured_messages[0]


def test_run_cycle_leaf_process_injects_conductor_directive(tmp_path, monkeypatch):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    captured_messages: list[str] = []

    def fake_run_cycle(session, *args, **kwargs):
        del args, kwargs
        captured_messages.append(str(session.messages[1]["content"]))
        return CycleResult(
            candidates=[],
            notes=None,
            done_reason="leaf complete",
            stop_run=False,
            stop_reason=None,
            turn_count=1,
            token_usage=0,
        )

    monkeypatch.setattr(governor, "run_cycle", fake_run_cycle)
    spec = replace(
        _leaf_spec(tmp_path),
        db_path=db_path,
        run_dir=run_dir,
        operator="explore",
        directive="probe NFP=5 iota blockers",
        decision_file=tmp_path / "unused-decision.txt",
    )

    result = run_cycle_leaf_process(spec)

    assert result.error_type is None
    assert captured_messages
    assert "Conductor operator: explore." in captured_messages[0]
    assert "Conductor directive: probe NFP=5 iota blockers" in captured_messages[0]


def test_run_cycle_leaf_process_returns_failed_leaf_result(tmp_path):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    spec = _leaf_spec(tmp_path)
    spec = replace(
        spec,
        db_path=db_path,
        run_dir=run_dir,
        decision_file=tmp_path / "missing-decision.txt",
    )

    result = run_cycle_leaf_process(spec)

    assert result.error_type is not None
    assert result.error_type.startswith("llm_invoke_failed:")
    assert result.stop_run is False
    assert result.staging_dir == run_dir / "cycle_0004_l2_staging"


def _parallel_config(
    tmp_path: Path,
    *,
    db_path: Path,
    run_dir: Path,
    decision_file: Path,
    k: int,
) -> GovernorConfig:
    return GovernorConfig(
        problem="p1",
        db_path=db_path,
        experiment_id=1,
        run_dir=run_dir,
        decision_client=FileClient(decision_file),
        workers=0,
        strategy_archive=StrategyArchiveConfig(
            parallel_lineages_k=k,
        ),
    )


def test_run_one_cycle_parallel_lineages_promotes_leaf_union(
    tmp_path, archive_strategy
):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    ensure_harness_table(conn)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    stage_cold_start_seeds(run_dir, "p1")
    strategy_sha = archive_strategy(conn)
    decision_file = _decision_file(
        tmp_path / "decision.txt", operator_family=strategy_sha
    )
    config = _parallel_config(
        tmp_path,
        db_path=db_path,
        run_dir=run_dir,
        decision_file=decision_file,
        k=2,
    )
    try:
        outcome = run_one_cycle(
            config,
            conn,
            get_problem_profile("p1"),
            0,
            "cs-main",
        )

        assert outcome.error_type is None
        rows = conn.execute("SELECT operator_family FROM candidates").fetchall()
        assert [row["operator_family"] for row in rows] == [strategy_sha]
        cycle = conn.execute(
            "SELECT candidate_count FROM harness_cycles WHERE cycle_id = 0"
        ).fetchone()
        assert cycle["candidate_count"] == 2
        assert not (run_dir / "cycle_0000_l0_staging").exists()
        assert not (run_dir / "cycle_0000_l1_staging").exists()
    finally:
        conn.close()


def test_run_one_cycle_parallel_lineages_preserves_leaf_stop_run(
    tmp_path,
    monkeypatch,
):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    ensure_harness_table(conn)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    stage_cold_start_seeds(run_dir, "p1")
    decision_file = _decision_file(tmp_path / "decision.txt")
    leaf_staging_0 = run_dir / "cycle_0000_l0_staging"
    leaf_staging_1 = run_dir / "cycle_0000_l1_staging"
    leaf_staging_0.mkdir()
    leaf_staging_1.mkdir()
    config = _parallel_config(
        tmp_path,
        db_path=db_path,
        run_dir=run_dir,
        decision_file=decision_file,
        k=2,
    )
    stop_reason = "frontier converged"
    leaf_results = (
        LeafResult(
            lineage_id=0,
            parent_strategy_sha="novel:0",
            staging_dir=leaf_staging_0,
            turn_count=1,
            token_usage=10,
            error_type=None,
            terminal_reason="done",
            stop_run=False,
            stop_reason=None,
        ),
        LeafResult(
            lineage_id=1,
            parent_strategy_sha="novel:1",
            staging_dir=leaf_staging_1,
            turn_count=1,
            token_usage=10,
            error_type=None,
            terminal_reason=stop_reason,
            stop_run=True,
            stop_reason=stop_reason,
        ),
    )
    (run_dir / "STOP").write_text(stop_reason, encoding="utf-8")

    monkeypatch.setattr(
        governor,
        "_run_parallel_leaves",
        lambda *args, **kwargs: leaf_results,
    )

    try:
        outcome = run_one_cycle(
            config,
            conn,
            get_problem_profile("p1"),
            0,
            "cs-main",
        )

        assert outcome.stop.should_stop is True
        assert outcome.stop.reason == f"agent_stop_run:{stop_reason}"
        cycle = conn.execute(
            "SELECT stop_decision, stop_reason FROM harness_cycles WHERE cycle_id = 0"
        ).fetchone()
        assert cycle["stop_decision"] == 1
        assert cycle["stop_reason"] == f"agent_stop_run:{stop_reason}"
    finally:
        conn.close()


def test_run_one_cycle_validation_failure_records_trim_counts(tmp_path, monkeypatch):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    ensure_harness_table(conn)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    stage_cold_start_seeds(run_dir, "p1")
    decision_file = _decision_file(tmp_path / "decision.txt")
    leaf_staging_0 = run_dir / "cycle_0000_l0_staging"
    leaf_staging_1 = run_dir / "cycle_0000_l1_staging"
    leaf_staging_0.mkdir()
    leaf_staging_1.mkdir()
    (leaf_staging_0 / "candidate_0.json").write_text(
        json.dumps({"bad": True}),
        encoding="utf-8",
    )
    (leaf_staging_0 / "candidate_1.json").write_text(
        json.dumps(_VALID_BOUNDARY),
        encoding="utf-8",
    )
    (leaf_staging_1 / "candidate_0.json").write_text(
        json.dumps(_VALID_BOUNDARY),
        encoding="utf-8",
    )
    (leaf_staging_1 / "candidate_1.json").write_text(
        json.dumps(_VALID_BOUNDARY),
        encoding="utf-8",
    )
    config = replace(
        _parallel_config(
            tmp_path,
            db_path=db_path,
            run_dir=run_dir,
            decision_file=decision_file,
            k=2,
        ),
        strategy_archive=StrategyArchiveConfig(
            parallel_lineages_k=2,
            max_candidates_per_cycle_per_lineage=1,
        ),
    )
    leaf_results = (
        LeafResult(
            lineage_id=0,
            parent_strategy_sha="novel:0",
            staging_dir=leaf_staging_0,
            turn_count=1,
            token_usage=10,
            error_type=None,
            terminal_reason="done",
            stop_run=False,
            stop_reason=None,
        ),
        LeafResult(
            lineage_id=1,
            parent_strategy_sha="novel:1",
            staging_dir=leaf_staging_1,
            turn_count=1,
            token_usage=10,
            error_type=None,
            terminal_reason="done",
            stop_run=False,
            stop_reason=None,
        ),
    )

    monkeypatch.setattr(
        governor,
        "_run_parallel_leaves",
        lambda *args, **kwargs: leaf_results,
    )

    try:
        outcome = run_one_cycle(
            config,
            conn,
            get_problem_profile("p1"),
            0,
            "cs-main",
        )

        assert outcome.error_type == "candidate_validation_failed"
        cycle = conn.execute(
            "SELECT candidate_count, skipped, skipped_invalid_count, "
            "skipped_trim_count, lineage_trim_counts_json, error_type "
            "FROM harness_cycles WHERE cycle_id = 0"
        ).fetchone()
        assert cycle["candidate_count"] == 4
        assert cycle["skipped"] == 4
        assert cycle["skipped_invalid_count"] == 2
        assert cycle["skipped_trim_count"] == 2
        assert cycle["lineage_trim_counts_json"] == '{"0": 1, "1": 1}'
        assert cycle["error_type"] == "candidate_validation_failed"
    finally:
        conn.close()


class _FinishedProcess:
    exitcode = 0

    def is_alive(self) -> bool:
        return False

    def terminate(self) -> None:
        raise AssertionError("finished fake process should not terminate")

    def kill(self) -> None:
        raise AssertionError("finished fake process should not be killed")

    def join(self, timeout: float | None = None) -> None:
        del timeout


class _LeafResultConn:
    def __init__(self, result: LeafResult | BaseException) -> None:
        self._result = result
        self.closed = False

    def poll(self, timeout: float = 0.0) -> bool:
        del timeout
        return True

    def recv(self) -> object:
        if isinstance(self._result, BaseException):
            raise self._result
        return self._result

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    "cap, bounded, expected_ids",
    [
        (None, False, [0, 1, 2, 3]),
        (1, False, [0, 1, 2, 3]),
        (1, True, [1]),
        (0, True, []),
    ],
)
def test_run_parallel_leaves_starts_configured_process_count(
    tmp_path, monkeypatch, cap, bounded, expected_ids
):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    decision_file = _decision_file(tmp_path / "decision.txt")
    started: list[LeafSpec] = []

    def fake_start(spec: LeafSpec, **_kwargs) -> LeafProcessHandle:
        started.append(spec)
        result = LeafResult(
            lineage_id=spec.lineage_id,
            parent_strategy_sha=spec.parent_strategy_sha,
            staging_dir=run_dir / f"cycle_0000_l{spec.lineage_id}_staging",
            turn_count=1,
            token_usage=10,
            error_type=None,
            terminal_reason="ok",
            stop_run=False,
            stop_reason=None,
        )
        return LeafProcessHandle(
            spec=spec,
            process=_FinishedProcess(),
            result_conn=_LeafResultConn(result),
        )

    monkeypatch.setattr(governor, "_start_leaf_process", fake_start)
    config = _parallel_config(
        tmp_path,
        db_path=db_path,
        run_dir=run_dir,
        decision_file=decision_file,
        k=4,
    )
    config = replace(
        config,
        qualified_design_inputs=cap is not None,
        max_promoted_per_cycle=cap,
        bounded_proposal_width=bounded,
    )
    try:
        results = governor._run_parallel_leaves(
            config,
            conn,
            cycle_id=1,
            constellaration_sha="cs-main",
        )

        assert [spec.lineage_id for spec in started] == expected_ids
        assert [spec.target_nfp for spec in started] == [
            3 + lid for lid in expected_ids
        ]
        decision = conn.execute(
            "SELECT conductor, fallback, nfp_entropy FROM conductor_decisions"
        ).fetchone()
        assert decision["conductor"] == "algorithmic"
        assert decision["fallback"] == 0
        assert decision["nfp_entropy"] == 2.0
        assert len(results) == len(expected_ids)
        assert all(result.error_type is None for result in results)
    finally:
        conn.close()


@pytest.mark.parametrize(
    ("policy", "shadow", "signal_shadow"),
    [
        ("candidate", "candidate-no-surprise", None),
        ("candidate-ancestry", "candidate", "candidate-ancestry-physics"),
        ("candidate-ancestry-physics", "candidate", "candidate-ancestry"),
    ],
)
@pytest.mark.parametrize("caller_transaction", [False, True])
def test_qualified_candidate_shadow_uses_full_plan_before_bounded_launch(
    tmp_path, monkeypatch, policy, shadow, signal_shadow, caller_transaction
):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = _parallel_config(
        tmp_path,
        db_path=db_path,
        run_dir=run_dir,
        decision_file=_decision_file(tmp_path / "decision.txt"),
        k=4,
    )
    config = replace(
        config,
        qualified_design_inputs=True,
        bounded_proposal_width=True,
        max_promoted_per_cycle=1,
        strategy_archive=replace(config.strategy_archive, p1_search_policy=policy),
    )
    calls = []
    planner = MagicMock()

    def select(conn, request):
        calls.append(
            (request.archive_config.p1_search_policy, request.k, conn.total_changes)
        )
        assert conn.execute("SELECT notes FROM experiments").fetchone()[0] is None
        if len(calls) == 1 and not caller_transaction:
            with sqlite3.connect(db_path) as writer:
                writer.execute("UPDATE experiments SET notes = 'concurrent write'")
        return tuple(
            LineageDirective(f"{calls[-1][0]}:{lid}", 3, "algorithmic")
            for lid in range(request.k)
        )

    planner.select.side_effect = select
    monkeypatch.setattr(governor, "AlgorithmicConductor", lambda _: planner)
    started = []
    record = governor.record_conductor_decision

    def record_decision(conn, **kwargs):
        assert conn.in_transaction is caller_transaction
        record(conn, **kwargs)

    monkeypatch.setattr(governor, "record_conductor_decision", record_decision)

    def start(spec, **_kwargs):
        started.append((spec.lineage_id, spec.parent_strategy_sha))
        raise RuntimeError("stubbed launch failure")

    monkeypatch.setattr(governor, "_start_leaf_process", start)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if caller_transaction:
            conn.execute("BEGIN")
        results = governor._run_parallel_leaves(
            config, conn, cycle_id=1, constellaration_sha="cs-main"
        )
        row = conn.execute("SELECT * FROM conductor_decisions").fetchone()
        assert conn.execute("SELECT notes FROM experiments").fetchone()[0] == (
            None if caller_transaction else "concurrent write"
        )
    expected_policies = [policy, shadow]
    if signal_shadow is not None:
        expected_policies.append(signal_shadow)
    assert calls == [(pick, 4, 0) for pick in expected_policies]
    assert started == [(1, f"{policy}:1")]
    assert len(results) == 1
    assert len(json.loads(row["chosen_plan_json"])) == 4
    assert len(json.loads(row["shadow_plan_json"])) == 4
    assert row["chosen_plan_json"] != row["shadow_plan_json"]
    if signal_shadow is None:
        assert row["signal_shadow_plan_json"] is None
    else:
        signal_plan = json.loads(row["signal_shadow_plan_json"])
        assert [leaf["parent_sha"] for leaf in signal_plan] == [
            f"{signal_shadow}:{lid}" for lid in range(4)
        ]


def test_run_parallel_leaves_keeps_successes_when_one_leaf_ipc_fails(
    tmp_path,
    monkeypatch,
):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    decision_file = _decision_file(tmp_path / "decision.txt")

    def fake_start(spec: LeafSpec, **_kwargs) -> LeafProcessHandle:
        if spec.lineage_id == 2:
            payload: LeafResult | BaseException = RuntimeError("pipe failed")
        else:
            payload = LeafResult(
                lineage_id=spec.lineage_id,
                parent_strategy_sha=spec.parent_strategy_sha,
                staging_dir=run_dir / f"cycle_0000_l{spec.lineage_id}_staging",
                turn_count=1,
                token_usage=10,
                error_type=None,
                terminal_reason="ok",
                stop_run=False,
                stop_reason=None,
            )
        return LeafProcessHandle(
            spec=spec,
            process=_FinishedProcess(),
            result_conn=_LeafResultConn(payload),
        )

    monkeypatch.setattr(governor, "_start_leaf_process", fake_start)
    config = _parallel_config(
        tmp_path,
        db_path=db_path,
        run_dir=run_dir,
        decision_file=decision_file,
        k=4,
    )
    try:
        results = governor._run_parallel_leaves(
            config,
            conn,
            cycle_id=0,
            constellaration_sha="cs-main",
        )

        failures = [result for result in results if result.error_type is not None]
        successes = [result for result in results if result.error_type is None]
        assert len(successes) == 3
        assert len(failures) == 1
        assert failures[0].lineage_id == 2
        assert failures[0].error_type == "RuntimeError"
    finally:
        conn.close()


@pytest.mark.skipif(mp.get_start_method() != "fork", reason="requires fork inheritance")
def test_leaf_timeout_does_not_create_campaign_stop(tmp_path, monkeypatch):
    spec = _leaf_spec(tmp_path)
    spec.run_dir.mkdir()
    healthy = replace(spec, lineage_id=0)
    crashed = replace(spec, lineage_id=1)
    ready = mp.Event()

    def synthetic_leaf(leaf_spec: LeafSpec) -> LeafResult:
        if leaf_spec.lineage_id == spec.lineage_id:
            ready.set()
            time.sleep(10)
            raise AssertionError("leaf should have been terminated")
        if leaf_spec.lineage_id == crashed.lineage_id:
            raise SystemExit(7)
        return LeafResult(
            lineage_id=leaf_spec.lineage_id,
            parent_strategy_sha=leaf_spec.parent_strategy_sha,
            staging_dir=governor._leaf_staging_dir(leaf_spec),
            turn_count=1,
            token_usage=10,
            error_type=None,
            terminal_reason="done",
            stop_run=False,
            stop_reason=None,
        )

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    monkeypatch.setattr(governor, "_shutdown_requested", False)
    governor._install_governor_signal_handlers(spec.run_dir)
    monkeypatch.setattr(governor, "run_cycle_leaf_process", synthetic_leaf)
    handles = []
    try:
        for leaf_spec in (healthy, crashed, spec):
            handles.append(governor._start_leaf_process(leaf_spec, defer_run=True))
        for handle in handles:
            governor._release_leaf_process(handle)
        assert ready.wait(timeout=5)
        results = governor._collect_leaf_process_results(
            tuple(handles), timeout_sec=0.5, run_dir=spec.run_dir
        )
        assert [(result.lineage_id, result.error_type) for result in results] == [
            (healthy.lineage_id, None),
            (crashed.lineage_id, "leaf_process_exit"),
            (spec.lineage_id, "leaf_timeout"),
        ]
        assert "exitcode=7" in (results[1].terminal_reason or "")
        assert not (spec.run_dir / "STOP").exists()
        assert all(not handle.process.is_alive() for handle in handles)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        for handle in handles:
            if handle.process.is_alive():
                governor._terminate_leaf_process(handle)
            handle.result_conn.close()


@pytest.mark.skipif(mp.get_start_method() != "fork", reason="child inherits test hook")
def test_leaf_timeout_reaps_child_before_its_process_group_exists(
    tmp_path, monkeypatch
):
    spec = _leaf_spec(tmp_path)
    spec.run_dir.mkdir()
    before_setsid = mp.Event()

    def delayed_setsid():
        before_setsid.set()
        time.sleep(20)

    monkeypatch.setattr(governor.os, "setsid", delayed_setsid)
    handle = governor._start_leaf_process(spec)
    try:
        assert before_setsid.wait(timeout=5)
        (result,) = governor._collect_leaf_process_results((handle,), timeout_sec=0.0)
        assert result.error_type == "leaf_timeout"
        assert handle.process.exitcode == -signal.SIGKILL
        assert not (spec.run_dir / "STOP").exists()
    finally:
        if handle.process.is_alive():
            handle.process.kill()
            handle.process.join(timeout=5)
        handle.result_conn.close()


@pytest.mark.parametrize("leaf_error", [None, "synthetic_failure", "crash"])
@pytest.mark.skipif(mp.get_start_method() != "fork", reason="child inherits test hook")
def test_collect_signals_owned_leaf_group_before_reaping(
    tmp_path, monkeypatch, leaf_error
):
    spec = _leaf_spec(tmp_path)
    spec.run_dir.mkdir()

    def synthetic_leaf(leaf_spec):
        if leaf_error == "crash":
            raise SystemExit(7)
        return replace(
            governor._leaf_failure_result(
                leaf_spec, error_type="synthetic_failure", terminal_reason="fixture"
            ),
            error_type=leaf_error,
        )

    signals = []

    def record_signal(pid, signum):
        status = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        signals.append((pid, signum, status is not None))

    monkeypatch.setattr(governor, "run_cycle_leaf_process", synthetic_leaf)
    monkeypatch.setattr(governor.os, "killpg", record_signal)
    handle = governor._start_leaf_process(spec)
    assert governor._wait_for_leaf_exit(handle.process.pid, 2.0)
    (result,) = governor._collect_leaf_process_results((handle,), timeout_sec=2.0)

    expected_error = "leaf_process_exit" if leaf_error == "crash" else leaf_error
    assert result.error_type == expected_error
    assert signals == [(handle.process.pid, signal.SIGKILL, True)]
    governor._terminate_leaf_process(handle)
    assert len(signals) == 1
    assert not handle.process.is_alive()


@pytest.mark.skipif(mp.get_start_method() != "fork", reason="child inherits test hook")
def test_leaf_cleanup_failure_does_not_skip_other_groups(tmp_path, monkeypatch):
    spec = _leaf_spec(tmp_path)
    spec.run_dir.mkdir()
    registry = ProcessRegistry(spec.run_dir)
    entered_work = mp.Event()

    def synthetic_leaf(leaf_spec):
        entered_work.set()
        return replace(
            governor._leaf_failure_result(
                leaf_spec, error_type="fixture", terminal_reason="fixture"
            ),
            error_type=None,
        )

    monkeypatch.setattr(governor, "run_cycle_leaf_process", synthetic_leaf)
    handles = tuple(
        governor._start_leaf_process(
            replace(spec, lineage_id=lineage_id), registry=registry, defer_run=True
        )
        for lineage_id in (0, 1)
    )

    def record_signal(pid, signum):
        if pid == handles[0].process.pid and signum == signal.SIGKILL:
            raise PermissionError("synthetic settlement failure")

    monkeypatch.setattr(governor.os, "killpg", record_signal)
    try:
        assert not entered_work.wait(timeout=0.1)
        for handle in handles:
            governor._release_leaf_process(handle)
        for handle in handles:
            assert governor._wait_for_leaf_exit(handle.process.pid, 2.0)
        results = governor._collect_leaf_process_results(
            handles, timeout_sec=2.0, registry=registry
        )
        assert [result.error_type for result in results] == [
            "leaf_cleanup_failed",
            None,
        ]
        assert "synthetic settlement failure" in (results[0].terminal_reason or "")
        snapshot = load_registry_snapshot(spec.run_dir)
        assert snapshot is not None
        assert [record["pid"] for record in snapshot["leaves"]] == [
            handles[0].process.pid
        ]
        assert not handles[1].process.is_alive()
    finally:
        for handle in handles:
            handle.process.join(timeout=2.0)


@pytest.mark.parametrize(
    ("start_method", "portable", "reap_early"),
    [("spawn", False, False), ("forkserver", True, False), ("spawn", True, True)],
)
def test_spawned_leaf_settlement(
    tmp_path, monkeypatch, start_method, portable, reap_early
):
    spec = _leaf_spec(tmp_path)
    spec.run_dir.mkdir()
    assert spec.decision_file is not None
    _decision_file(spec.decision_file)
    _init_db_with_experiment(spec.db_path)
    waitid = getattr(os, "waitid", None)
    monkeypatch.setattr(governor.mp, "get_start_method", lambda: start_method)
    if portable:
        monkeypatch.delattr(governor.os, "waitid", raising=False)
    signals = []

    def record_signal(pid, signum):
        if waitid is not None:
            waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        signals.append((pid, signum))

    monkeypatch.setattr(governor.os, "killpg", record_signal)
    handle = governor._start_leaf_process(spec)
    assert isinstance(handle.process, governor._OwnedLeafProcess)
    try:
        assert handle.process.wait_for_exit(15.0)
        if reap_early:
            handle.process.join()
        (result,) = governor._collect_leaf_process_results((handle,), timeout_sec=2.0)
        if reap_early:
            assert result.error_type == "leaf_cleanup_failed"
            assert not signals
        else:
            assert result.error_type is None
            assert result.terminal_reason == "leaf complete"
            assert signals == [(handle.process.pid, signal.SIGKILL)]
        assert handle.process.exitcode == 0
    finally:
        handle.process.kill()
        handle.process.join(timeout=5.0)
        handle.result_conn.close()


@pytest.mark.skipif(mp.get_start_method() != "fork", reason="child inherits test hook")
def test_unreleased_leaf_exits_when_governor_disappears(tmp_path, monkeypatch):
    spec = _leaf_spec(tmp_path)
    spec.run_dir.mkdir()
    lost_parent = mp.Event()
    owner_pid = os.getpid()
    monkeypatch.setattr(
        governor.os, "getppid", lambda: 1 if lost_parent.is_set() else owner_pid
    )
    handles = tuple(
        governor._start_leaf_process(replace(spec, lineage_id=lineage), defer_run=True)
        for lineage in (0, 1)
    )
    try:
        lost_parent.set()
        # Keep both parent endpoints open, as a sibling fork would do.
        for handle in handles:
            assert isinstance(handle.process, governor._OwnedLeafProcess)
            assert handle.process.wait_for_exit(2.0)
            handle.process.join()
            assert handle.process.exitcode == 0
    finally:
        for handle in handles:
            governor._terminate_leaf_process(handle)
            handle.result_conn.close()


@pytest.fixture
def offline_parallel_cycle(tmp_path, archive_strategy):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    run_dir = tmp_path / "run"
    stage_cold_start_seeds(run_dir, "p1")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    ensure_harness_table(conn)
    try:
        strategy_sha = archive_strategy(conn)
        config = _parallel_config(
            tmp_path,
            db_path=db_path,
            run_dir=run_dir,
            decision_file=_decision_file(
                tmp_path / "decision.txt", operator_family=strategy_sha
            ),
            k=4,
        )
        yield config, conn
    finally:
        conn.close()


@pytest.mark.skipif(
    mp.get_start_method() != "fork", reason="child inherits test client"
)
@pytest.mark.parametrize("failed_lineages", [(0, 1, 2, 3), (0, 2)])
def test_parallel_outage_records_transcripts_and_requires_all_transient(
    offline_parallel_cycle, monkeypatch, failed_lineages
):
    config, conn = offline_parallel_cycle

    class OfflineClient:
        def __init__(self, fails: bool) -> None:
            self.fails = fails
            self.calls = 0

        def invoke(self, messages, **kwargs) -> str:
            self.calls += 1
            if self.calls == 1:
                return (
                    '```tool_call\n{"name":"list_files","args":{"glob":"seeds/*"}}\n```'
                )
            if self.fails:
                raise CodexConnectError("synthetic provider outage")
            return '```tool_call\n{"name":"done","args":{"reason":"no candidate"}}\n```'

    monkeypatch.setattr(
        governor,
        "_build_leaf_decision_client",
        lambda spec: OfflineClient(spec.lineage_id in failed_lineages),
    )
    outcome = run_one_cycle(config, conn, get_problem_profile("p1"), 0, "cs-main")
    cycle = conn.execute(
        "SELECT observation, error_type, candidate_count FROM harness_cycles "
        "WHERE cycle_id = 0"
    ).fetchone()
    all_failed = len(failed_lineages) == 4
    expected_error = (
        "all_parallel_leaves_failed" if all_failed else "partial_parallel_leaves_failed"
    )
    assert outcome.error_type == cycle["error_type"] == expected_error
    assert outcome.error_class is (TransientAPIError if all_failed else None)
    assert cycle["candidate_count"] == 0
    observation = json.loads(cycle["observation"])
    assert len(observation) == 4
    for lineage in failed_lineages:
        assert observation[lineage]["error_type"] == "CodexConnectError"
        assert observation[lineage]["turn_count"] == 1
        assert observation[lineage]["retryable_transient"]
        session_path = (
            config.run_dir / "sessions" / f"cycle_0000_l{lineage}_session.json"
        )
        session = json.loads(session_path.read_text(encoding="utf-8"))
        assert session["error_type"] == "CodexConnectError"
        assert session["turn_count"] == 1
        assert any(
            entry["role"] == "assistant" and "list_files" in entry["content"]
            for entry in session["messages"]
        )


def test_oauth_failure_checkpoints_are_scoped_to_cycle_and_leaf(
    offline_parallel_cycle, monkeypatch
):
    config, _ = offline_parallel_cycle

    class OfflineAuthClient:
        def invoke(self, messages, **kwargs) -> str:
            raise AuthRefreshError("synthetic OAuth refresh failure")

    monkeypatch.setattr(
        governor, "_build_leaf_decision_client", lambda spec: OfflineAuthClient()
    )
    for cycle_id, lineage_id in ((0, 0), (0, 1), (1, 0)):
        spec = governor._build_leaf_spec(
            config,
            cycle_id=cycle_id,
            constellaration_sha="cs-main",
            lineage_id=lineage_id,
            lineage_count=4,
            parent_strategy_sha="novel",
        )
        result = run_cycle_leaf_process(spec)
        assert result.error_type == "oauth_refresh_failed"
        assert not result.retryable_transient

    checkpoints = sorted(
        path.name for path in (config.run_dir / "sessions").glob("*_partial.json")
    )
    assert checkpoints == [
        "cycle_0000_l0_turn_0000_partial.json",
        "cycle_0000_l1_turn_0000_partial.json",
        "cycle_0001_l0_turn_0000_partial.json",
    ]


@pytest.mark.skipif(
    mp.get_start_method() != "fork", reason="child inherits test client"
)
def test_leaf_registry_start_failure_keeps_siblings_and_queue(
    offline_parallel_cycle, monkeypatch
):
    config, conn = offline_parallel_cycle
    registry = ProcessRegistry(config.run_dir)
    flush = registry._flush_locked
    context = mp.get_context("fork")
    process_factory = context.Process
    processes = []

    def fail_one_registration():
        if any(
            child.label == "cycle_0_l1"
            for child in registry._snapshot.children.values()
        ):
            raise OSError("synthetic registry failure")
        flush()

    def start_recording_process(*args, **kwargs):
        process = process_factory(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(registry, "_flush_locked", fail_one_registration)
    monkeypatch.setattr(context, "Process", start_recording_process)
    supervisor = governor.EvalSupervisor(config, registry=registry)
    try:
        outcome = run_one_cycle(
            config, conn, get_problem_profile("p1"), 0, "cs-main", supervisor
        )
        cycle = conn.execute(
            "SELECT observation, error_type, candidate_count FROM harness_cycles "
            "WHERE cycle_id = 0"
        ).fetchone()
        assert (
            outcome.error_type
            == cycle["error_type"]
            == "partial_parallel_leaves_failed"
        )
        observation = json.loads(cycle["observation"])
        assert [item["error_type"] for item in observation] == [
            None,
            "leaf_start_failed",
            None,
            None,
        ]
        assert "synthetic registry failure" in observation[1]["terminal_reason"]
        assert cycle["candidate_count"] == 3
        assert conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 1
        assert not (config.run_dir / "cycle_0000_l0_staging").exists()
        assert not (config.run_dir / "STOP").exists()
        assert len(processes) == 4
        assert all(not process.is_alive() for process in processes)
        registry_snapshot = load_registry_snapshot(config.run_dir)
        assert registry_snapshot is not None
        assert not registry_snapshot["leaves"]
    finally:
        supervisor.close()
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


class _SpawnedProcess:
    returncode = None

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        self.returncode = 0
        return self.returncode


def _preferred_lineage_from_cmd(cmd: list[str]) -> str | None:
    if "--preferred-lineage" not in cmd:
        return None
    idx = cmd.index("--preferred-lineage")
    return cmd[idx + 1]


def test_eval_worker_cmd_soft_affinity_only_for_parallel_lineages(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    decision_file = _decision_file(tmp_path / "decision.txt")

    parallel_config = _parallel_config(
        tmp_path,
        db_path=tmp_path / "wm.sqlite",
        run_dir=run_dir,
        decision_file=decision_file,
        k=4,
    )
    parallel_config = replace(parallel_config, workers=4)
    parallel_cmd = governor._build_eval_worker_cmd(parallel_config, (1, 2), 5)
    assert _preferred_lineage_from_cmd(parallel_cmd) == "1"

    single_config = replace(
        parallel_config,
        workers=1,
        strategy_archive=StrategyArchiveConfig(
            parallel_lineages_k=1,
        ),
    )
    single_cmd = governor._build_eval_worker_cmd(single_config, (1, 2), 0)
    assert _preferred_lineage_from_cmd(single_cmd) is None


def test_spawn_eval_workers_assigns_distinct_preferred_lineages(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    decision_file = _decision_file(tmp_path / "decision.txt")
    config = _parallel_config(
        tmp_path,
        db_path=tmp_path / "wm.sqlite",
        run_dir=run_dir,
        decision_file=decision_file,
        k=4,
    )
    config = replace(config, workers=4)
    captured_cmds: list[list[str]] = []

    def fake_popen(cmd, stdout, stderr, **_kwargs):
        del stdout, stderr
        captured_cmds.append(cmd)
        return _SpawnedProcess()

    monkeypatch.setattr(governor.subprocess, "Popen", fake_popen)

    handles = governor._spawn_eval_workers(
        config,
        cycle_id=0,
        candidate_ids=(1, 2, 3, 4),
    )

    try:
        assert len(handles) == 4
        assert [_preferred_lineage_from_cmd(cmd) for cmd in captured_cmds] == [
            "0",
            "1",
            "2",
            "3",
        ]
    finally:
        governor._close_eval_worker_logs(handles)


def test_spawn_eval_workers_preserves_sparse_lineage_affinity(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    decision_file = _decision_file(tmp_path / "decision.txt")
    config = _parallel_config(
        tmp_path,
        db_path=tmp_path / "wm.sqlite",
        run_dir=run_dir,
        decision_file=decision_file,
        k=4,
    )
    config = replace(config, workers=4)
    captured_cmds: list[list[str]] = []

    def fake_popen(cmd, stdout, stderr, **_kwargs):
        del stdout, stderr
        captured_cmds.append(cmd)
        return _SpawnedProcess()

    monkeypatch.setattr(governor.subprocess, "Popen", fake_popen)

    handles = governor._spawn_eval_workers(
        config,
        cycle_id=0,
        candidate_ids=(10,),
    )

    try:
        assert len(handles) == 4
        assert [_preferred_lineage_from_cmd(cmd) for cmd in captured_cmds] == [
            "0",
            "1",
            "2",
            "3",
        ]
    finally:
        governor._close_eval_worker_logs(handles)


def test_leaf_nfp_directive_strict_is_byte_identical(tmp_path):
    """Regression guard: strict steering (the default) must reproduce the
    exact hard-contract wording that live P6-pre behavior emitted."""
    spec = _leaf_spec(tmp_path)
    assert spec.strategy_archive.prompt_strictness == "strict"
    expected = (
        "You are leaf 2 of 4; "
        "assigned parent strategy: parent001. "
        "Hard diversity contract: write every candidate in this leaf "
        "with n_field_periods=5. "
        "If the assigned parent uses another NFP, treat it as context "
        "and author a new approach in the target NFP family."
    )
    assert governor._leaf_nfp_directive_text(spec) == expected


def test_leaf_nfp_directive_relaxed_mentions_deviation_convention(tmp_path):
    """Relaxed steering frames the NFP as a default and asks the leaf to flag
    deviations via the load-bearing DEVIATION: done(reason) prefix."""
    spec = replace(
        _leaf_spec(tmp_path),
        strategy_archive=StrategyArchiveConfig(prompt_strictness="relaxed"),
    )
    text = governor._leaf_nfp_directive_text(spec)
    assert "Hard diversity contract" not in text
    assert "Default target: n_field_periods=5" in text
    assert "DEVIATION: <why>" in text


def test_extract_directive_deviation_parses_prefixed_reason():
    assert (
        governor._extract_directive_deviation("DEVIATION: NFP=5 starved, tried NFP=3")
        == "NFP=5 starved, tried NFP=3"
    )


def test_extract_directive_deviation_ignores_unprefixed_reason():
    assert governor._extract_directive_deviation("emitted 4 candidates") is None
    assert governor._extract_directive_deviation(None) is None


def test_extract_directive_deviation_empty_after_prefix_is_none():
    assert governor._extract_directive_deviation("DEVIATION:") is None
    assert governor._extract_directive_deviation("  DEVIATION:   ") is None


def test_target_nfp_for_parallel_leaf_defaults_to_historical_domain():
    assert [governor._target_nfp_for_parallel_leaf(i) for i in range(5)] == [
        3,
        4,
        5,
        6,
        3,
    ]


def test_target_nfp_for_parallel_leaf_respects_custom_domain():
    domain = (2, 7)
    assert [governor._target_nfp_for_parallel_leaf(i, domain) for i in range(4)] == [
        2,
        7,
        2,
        7,
    ]


@pytest.mark.parametrize("supervised", [False, True])
def test_parallel_completion_commits_audit_with_leaf_probe_and_deviation(
    tmp_path, monkeypatch, supervised
):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    ensure_harness_table(conn)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    stage_cold_start_seeds(run_dir, "p1")
    config = replace(
        _parallel_config(
            tmp_path,
            db_path=db_path,
            run_dir=run_dir,
            decision_file=_decision_file(tmp_path / "decision.txt"),
            k=2,
        ),
        workers=2 if supervised else 0,
    )
    leaf_results = []
    for lineage_id in range(2):
        staging_dir = run_dir / f"cycle_0004_l{lineage_id}_staging"
        staging_dir.mkdir()
        boundary = {**_VALID_BOUNDARY, "n_field_periods": lineage_id + 3}
        (staging_dir / "candidate_0.json").write_text(json.dumps(boundary))
        leaf_results.append(
            LeafResult(
                lineage_id=lineage_id,
                parent_strategy_sha=f"novel:{lineage_id}",
                staging_dir=staging_dir,
                turn_count=1,
                token_usage=10,
                error_type=None,
                terminal_reason="done",
                stop_run=False,
                stop_reason=None,
                eval_probe_count=lineage_id + 2,
                directive_deviation=f"deviation {lineage_id}",
            )
        )
    monkeypatch.setattr(
        governor, "_run_parallel_leaves", lambda *a, **kw: tuple(leaf_results)
    )
    supervisor = MagicMock() if supervised else None

    def register_after_commit(*, cycle_id, candidate_ids):
        # Registration may fail after ownership transfer; another connection
        # must already see both the pending audit and committed candidates.
        with sqlite3.connect(db_path) as observer:
            audit = observer.execute(
                "SELECT eval_state, attribution_completed, eval_probe_count, "
                "directive_deviation FROM harness_cycles WHERE cycle_id = ?",
                (cycle_id,),
            ).fetchone()
            assert audit == ("pending", 0, 5, "deviation 0; deviation 1")
            assert len(candidate_ids) == 2
            assert (
                observer.execute(
                    "SELECT COUNT(*) FROM candidates WHERE cycle_id = ?", (cycle_id,)
                ).fetchone()[0]
                == 2
            )
        assert all(not leaf.staging_dir.exists() for leaf in leaf_results)
        raise RuntimeError("supervisor registration failed")

    if supervisor is not None:
        supervisor.register_cycle.side_effect = register_after_commit
    try:
        if supervised:
            with pytest.raises(RuntimeError, match="supervisor registration failed"):
                run_one_cycle(
                    config,
                    conn,
                    get_problem_profile("p1"),
                    4,
                    "cs-main",
                    eval_supervisor=supervisor,
                )
        else:
            outcome = run_one_cycle(
                config, conn, get_problem_profile("p1"), 4, "cs-main"
            )
            assert outcome.error_type is None
            assert outcome.error_class is None
            assert outcome.eval_awaited is False
            audit = conn.execute(
                "SELECT eval_state, attribution_completed, eval_probe_count, "
                "directive_deviation FROM harness_cycles WHERE cycle_id = 4"
            ).fetchone()
            assert tuple(audit) == ("not_started", 1, 5, "deviation 0; deviation 1")
            assert all(not leaf.staging_dir.exists() for leaf in leaf_results)
    finally:
        conn.close()


@pytest.mark.parametrize("leaf_runner", [False, True])
def test_cycle_session_refresh_preserves_workspace_and_seed_policy(
    tmp_path, monkeypatch, leaf_runner
):
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    decision_file = _decision_file(tmp_path / "decision.txt")
    captured_states = []

    def build_state(**kwargs):
        captured_states.append(kwargs)
        return f"emitted={kwargs['candidates_emitted']}"

    monkeypatch.setattr(governor, "build_state_message", build_state)
    monkeypatch.setattr(
        governor, "_seeds_present", lambda run_dir: bool(captured_states)
    )
    monkeypatch.setattr(governor, "stage_cold_start_seeds", lambda *args: None)

    def run_turns(session, *args, refresh_state, **kwargs):
        assert session.ctx.workspace_dir == (
            run_dir / "workspace" / "lineage_2"
            if leaf_runner
            else run_dir / "workspace"
        )
        assert session.ctx.workspace_dir.is_dir()
        assert session.messages[0]["role"] == "system"
        assert session.messages[1]["role"] == "user"
        session.ctx.candidates_written.append(
            session.ctx.staging_dir / "candidate.json"
        )
        refreshed = refresh_state()
        assert "emitted=1" in refreshed
        if leaf_runner:
            assert "n_field_periods=5" in refreshed
        else:
            assert "Hard diversity contract" not in refreshed
        return CycleResult(
            candidates=[],
            notes=None,
            done_reason="done",
            stop_run=False,
            stop_reason=None,
            turn_count=1,
            token_usage=0,
        )

    monkeypatch.setattr(governor, "run_cycle", run_turns)
    if leaf_runner:
        result = run_cycle_leaf_process(
            replace(_leaf_spec(tmp_path), decision_file=decision_file)
        )
        assert result.error_type is None
    else:
        config = replace(
            _parallel_config(
                tmp_path,
                db_path=db_path,
                run_dir=run_dir,
                decision_file=decision_file,
                k=1,
            ),
            repo_root=tmp_path,
        )
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            configure_writable_connection(conn)
            ensure_harness_table(conn)
            outcome = run_one_cycle(
                config, conn, get_problem_profile("p1"), 4, "cs-main"
            )
            assert outcome.error_type is None
    assert len(captured_states) == 2
    assert [state["candidates_emitted"] for state in captured_states] == [0, 1]
    assert [state["seeds_available"] for state in captured_states] == [False, False]


@pytest.mark.parametrize("leaf_runner", [False, True])
def test_cycle_refresh_retains_only_latest_observation_after_compaction(
    tmp_path, monkeypatch, leaf_runner
):
    """Discarded state text must not survive outside the compacted session."""
    db_path = tmp_path / "wm.sqlite"
    _init_db_with_experiment(db_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    decision_file = _decision_file(tmp_path / "decision.txt")
    refresh_count = 0
    retained_state_bytes = 0
    final_state = ""

    def build_state(**kwargs):
        nonlocal refresh_count
        refresh_count += 1
        # Distinct realistic-size observations prevent shared-string caching.
        return f"## State\nrefresh={refresh_count}\n" + "x" * (64 * 1024)

    monkeypatch.setattr(governor, "build_state_message", build_state)
    monkeypatch.setattr(governor, "stage_cold_start_seeds", lambda *args: None)

    def run_turns(session, *args, refresh_state, **kwargs):
        nonlocal retained_state_bytes, final_state
        tracemalloc.start()
        try:
            before_bytes = tracemalloc.get_traced_memory()[0]
            for refresh_index in range(128):
                session.messages.append(
                    {"role": "assistant", "content": f"turn={refresh_index}"}
                )
                session.messages = compact(
                    session.messages, lambda messages: "earlier turns", preserve_turns=1
                )
                final_state = refresh_state()
                session.messages.append({"role": "user", "content": final_state})
            gc.collect()
            retained_state_bytes = tracemalloc.get_traced_memory()[0] - before_bytes
        finally:
            tracemalloc.stop()
        assert len(session.messages) < 135
        return CycleResult(
            candidates=[],
            notes=None,
            done_reason="compacted",
            stop_run=False,
            stop_reason=None,
            turn_count=128,
            token_usage=0,
        )

    monkeypatch.setattr(governor, "run_cycle", run_turns)
    if leaf_runner:
        result = run_cycle_leaf_process(
            replace(_leaf_spec(tmp_path), decision_file=decision_file)
        )
        assert result.error_type is None
    else:
        config = replace(
            _parallel_config(
                tmp_path,
                db_path=db_path,
                run_dir=run_dir,
                decision_file=decision_file,
                k=1,
            ),
            repo_root=tmp_path,
        )
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            configure_writable_connection(conn)
            ensure_harness_table(conn)
            outcome = run_one_cycle(
                config, conn, get_problem_profile("p1"), 4, "cs-main"
            )
            assert outcome.error_type is None
            observation = conn.execute(
                "SELECT observation FROM harness_cycles WHERE cycle_id = 4"
            ).fetchone()[0]
            assert observation == final_state
            assert "refresh=129\n" in observation
    assert refresh_count == 129
    assert retained_state_bytes < 1024 * 1024, (
        "Compaction discarded old observations, but governor retained "
        f"{retained_state_bytes} bytes after 128 refreshes"
    )
