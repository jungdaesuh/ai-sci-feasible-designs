"""P0 merge-gate tests: signal-safe shutdown, process-group reaping, ALM caps.

Covers HARNESS_RELIABILITY_PATCH_PLAN Phase P0:
- SIGTERM/SIGINT handler writes STOP + sets the shutdown flag (nothing else).
- atexit net killpgs registered children as a last resort.
- ``_compute_alm_max_workers`` never returns ``cpu_count()`` blowup values.
- Tool-boundary clamp bounds leaf-supplied ``num_workers``.
- STOP mid-leaf-collection aborts within the SLA instead of waiting a cycle.
- ``EvalSupervisor.abort()`` force-stops workers and marks rows
  ``aborted_by_stop`` (distinct from VMEC failure / timeout statuses).
- killpg on a registered child reaps its *grandchildren* — the incident shape
  (leaf → ALM forkserver pool) that orphaned 14 workers at load 459.
"""

from __future__ import annotations

import atexit
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

from ai_scientist.memory import hash_payload
from harness.decision_client import FileClient
import harness.governor as governor
from harness.governor import (
    EvalCycleHandle,
    EvalSupervisor,
    EvalWorkerHandle,
    GovernorConfig,
    LeafProcessHandle,
    LeafSpec,
)
from harness.process_registry import ProcessRegistry, _pid_alive
from harness.recorder import record_cycle
from harness.strategy_config import StrategyArchiveConfig
from harness.tools import ToolContext, _refine_with_alm_ngopt
from harness.types import EnqueueResult

_VALID_BOUNDARY = {
    "r_cos": [[0.0, 1.0, 0.0]],
    "z_sin": [[0.0, 0.0, 0.0]],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}


@dataclass
class _FakeProcess:
    returncode: int | None = None
    terminated: bool = False
    killed: bool = False

    def poll(self) -> int | None:
        return self.returncode

    @property
    def exitcode(self) -> int | None:
        return self.returncode

    def is_alive(self) -> bool:
        return self.returncode is None

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def join(self, timeout: float | None = None) -> None:
        del timeout

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        assert self.returncode is not None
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


def _config(tmp_path: Path, db_path: Path) -> GovernorConfig:
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    decision_file = tmp_path / "decision.txt"
    decision_file.write_text("noop", encoding="utf-8")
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
        decision_context_window_tokens=None,
    )


class TestGovernorSignalHandlers:
    def _roundtrip(self, tmp_path: Path, signum: int) -> None:
        old_term = signal.getsignal(signal.SIGTERM)
        old_int = signal.getsignal(signal.SIGINT)
        try:
            governor._shutdown_requested = False
            governor._install_governor_signal_handlers(tmp_path)
            signal.raise_signal(signum)
            assert (tmp_path / "STOP").exists(), "handler must write the STOP file"
            assert governor._shutdown_requested is True
        finally:
            signal.signal(signal.SIGTERM, old_term)
            signal.signal(signal.SIGINT, old_int)
            governor._shutdown_requested = False

    def test_sigterm_writes_stop_and_sets_flag(self, tmp_path):
        self._roundtrip(tmp_path, signal.SIGTERM)

    def test_sigint_writes_stop_and_sets_flag(self, tmp_path):
        self._roundtrip(tmp_path, signal.SIGINT)


class TestAtexitNet:
    def test_atexit_cleanup_killpgs_registered_children(self, monkeypatch):
        registered: list[object] = []
        monkeypatch.setattr(atexit, "register", registered.append)

        @dataclass
        class _FakeRegistry:
            calls: list[float] = field(default_factory=list)

            def killpg_all_children(self, *, grace_sec: float) -> dict[str, int]:
                self.calls.append(grace_sec)
                return {
                    "skipped_already_dead": 0,
                    "skipped_signature_mismatch": 0,
                    "sigterm_sent": 0,
                    "sigkill_sent": 0,
                }

        fake = _FakeRegistry()
        try:
            governor._install_governor_atexit(fake)  # type: ignore[arg-type]
            assert len(registered) == 1, "exactly one atexit hook"
            registered[0]()  # type: ignore[operator]
            assert fake.calls, "cleanup must killpg the registry's children"
        finally:
            governor._atexit_registry = None


class TestComputeAlmMaxWorkers:
    def test_full_machine_single_leaf(self, monkeypatch):
        monkeypatch.setattr("os.cpu_count", lambda: 14)
        assert (
            governor._compute_alm_max_workers(eval_worker_count=0, active_leaf_count=1)
            == 14
        )

    def test_eval_workers_reduce_budget_split_across_leaves(self, monkeypatch):
        monkeypatch.setattr("os.cpu_count", lambda: 14)
        # 14 cores - 10 eval workers = 4, split across 4 leaves -> 1 each.
        assert (
            governor._compute_alm_max_workers(eval_worker_count=10, active_leaf_count=4)
            == 1
        )

    def test_never_below_one_even_when_oversubscribed(self, monkeypatch):
        monkeypatch.setattr("os.cpu_count", lambda: 14)
        assert (
            governor._compute_alm_max_workers(eval_worker_count=14, active_leaf_count=4)
            == 1
        )

    def test_k_leaves_cannot_multiply_to_cpu_blowup(self, monkeypatch):
        # The incident math: k=4 leaves x min(cpu,48)=14 was 56 procs on 14
        # cores. With the cap, 4 leaves share the free budget instead.
        monkeypatch.setattr("os.cpu_count", lambda: 14)
        per_leaf = governor._compute_alm_max_workers(
            eval_worker_count=0, active_leaf_count=4
        )
        assert per_leaf * 4 <= 14

    def test_zero_leaves_treated_as_one(self, monkeypatch):
        monkeypatch.setattr("os.cpu_count", lambda: 14)
        assert (
            governor._compute_alm_max_workers(eval_worker_count=0, active_leaf_count=0)
            == 14
        )


class TestToolBoundaryClamp:
    def _ctx(self, tmp_path: Path, cap: int | None) -> ToolContext:
        staging = tmp_path / "staging"
        staging.mkdir(exist_ok=True)
        return ToolContext(
            run_dir=tmp_path,
            staging_dir=staging,
            db_path=tmp_path / "wm.sqlite",
            alm_max_workers=cap,
        )

    def _captured_num_workers(
        self, monkeypatch, tmp_path: Path, *, cap: int | None, requested: int | None
    ) -> int | None:
        captured: list[int | None] = []

        def fake_refine(*, num_workers: int | None = None, **kwargs) -> dict:
            del kwargs
            captured.append(num_workers)
            return {"ok": True}

        monkeypatch.setattr("harness.alm_refine.refine_with_alm_ngopt", fake_refine)
        args: dict = {"boundary_sha": "abc123"}
        if requested is not None:
            args["num_workers"] = requested
        _refine_with_alm_ngopt(args, self._ctx(tmp_path, cap))
        assert len(captured) == 1
        return captured[0]

    def test_default_is_clamped_to_cap(self, monkeypatch, tmp_path):
        assert (
            self._captured_num_workers(monkeypatch, tmp_path, cap=2, requested=None)
            == 2
        )

    def test_oversized_request_is_clamped_to_cap(self, monkeypatch, tmp_path):
        assert (
            self._captured_num_workers(monkeypatch, tmp_path, cap=2, requested=99) == 2
        )

    def test_smaller_request_is_preserved(self, monkeypatch, tmp_path):
        assert (
            self._captured_num_workers(monkeypatch, tmp_path, cap=2, requested=1) == 1
        )

    def test_no_cap_passes_request_through(self, monkeypatch, tmp_path):
        assert (
            self._captured_num_workers(monkeypatch, tmp_path, cap=None, requested=None)
            is None
        )


class TestStopSlaDuringLeafCollection:
    def test_stop_aborts_live_leaves_within_sla(self, tmp_path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "STOP").touch()
        fake_process = _FakeProcess()
        handle = LeafProcessHandle(
            spec=_leaf_spec(tmp_path),
            process=fake_process,
            result_conn=_NeverResultConn(),
        )

        started = time.monotonic()
        results = governor._collect_leaf_process_results(
            (handle,),
            timeout_sec=30.0,
            run_dir=run_dir,
            stop_poll_sec=0.05,
        )
        elapsed = time.monotonic() - started

        assert elapsed < 5.0, f"STOP must abort in seconds, took {elapsed:.1f}s"
        assert results[0].error_type == "leaf_aborted_by_stop"
        assert fake_process.terminated is True


class TestEvalSupervisorAbort:
    def test_abort_force_stops_workers_and_marks_rows(self, tmp_path, harness_db):
        db_path = Path(harness_db.execute("PRAGMA database_list").fetchone()[2])
        config = _config(tmp_path, db_path)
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

        fake_process = _FakeProcess()
        supervisor = EvalSupervisor(config)
        supervisor._active[6] = EvalCycleHandle(
            cycle_id=6,
            candidate_ids=(candidate_id,),
            started_at=time.monotonic(),
            timeout_sec=900.0,
            workers=(EvalWorkerHandle(process=fake_process, log_handle=BytesIO()),),
        )

        aborted = supervisor.abort(harness_db, grace_sec=0.1)

        assert aborted == 1
        assert fake_process.terminated is True
        assert not supervisor._active, "abort must clear active handles"
        status = harness_db.execute(
            "SELECT status FROM candidates WHERE id = ?", (candidate_id,)
        ).fetchone()[0]
        assert status.startswith("aborted_by_stop:"), status
        eval_state = harness_db.execute(
            "SELECT eval_state FROM harness_cycles WHERE cycle_id = 6"
        ).fetchone()[0]
        assert eval_state == "aborted_by_stop"


class TestKillpgReapsGrandchildren:
    def test_registered_child_group_kill_reaps_grandchild(self, tmp_path):
        """Incident replay in miniature: leaf (setsid) spawns a pool child;

        killpg on the registered leaf pgid must reap BOTH — the exact shape
        that orphaned the 14 ALM forkserver workers when only the parent was
        signalled.
        """
        child_code = (
            "import os, subprocess, sys, time\n"
            "os.setsid()\n"
            "p = subprocess.Popen("
            "[sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "print(p.pid, flush=True)\n"
            "time.sleep(60)\n"
        )
        child = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert child.stdout is not None
            grandchild_pid = int(child.stdout.readline().strip())
            assert _pid_alive(child.pid)
            assert _pid_alive(grandchild_pid)

            registry = ProcessRegistry(tmp_path)
            registry.register_child(
                kind="leaf",
                pid=child.pid,
                pgid=child.pid,
                cmd=(sys.executable,),
                label="incident-replay",
            )
            # Short grace: the SIGTERM'd child lingers as a zombie (unreaped
            # until our wait() below), and zombies look alive to the
            # kill-0 probe, so the grace loop runs its full length.
            outcomes = registry.killpg_all_children(grace_sec=1.0)

            assert outcomes["sigterm_sent"] >= 1
            child.wait(timeout=10)
            deadline = time.monotonic() + 10.0
            while _pid_alive(grandchild_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not _pid_alive(grandchild_pid), (
                "grandchild survived killpg — the load-459 leak shape"
            )
        finally:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(child.pid, sig)
                except (ProcessLookupError, PermissionError):
                    pass


class TestAbortGroupSignals:
    """Execution-verified regressions for the ``abort()`` group-signal fixes.

    Both were live-confirmed defects: abort's grace phase TERMed only the
    leader (descendants got no graceful window), and its final killpg was
    gated on ``poll() is None`` so an already-exited leader left grandchildren
    orphaned — the load-459 shape.
    """

    def _supervisor_with(self, tmp_path, harness_db, leader) -> EvalSupervisor:
        db_path = Path(harness_db.execute("PRAGMA database_list").fetchone()[2])
        supervisor = EvalSupervisor(_config(tmp_path, db_path))
        supervisor._active[6] = EvalCycleHandle(
            cycle_id=6,
            candidate_ids=(),
            started_at=time.monotonic(),
            timeout_sec=900.0,
            workers=(EvalWorkerHandle(process=leader, log_handle=BytesIO()),),
        )
        return supervisor

    def _killpg_cleanup(self, pid: int) -> None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

    def test_abort_reaps_grandchildren_when_leader_already_exited(
        self, tmp_path, harness_db
    ):
        code = (
            "import subprocess, sys\n"
            "p = subprocess.Popen("
            "[sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            "print(p.pid, flush=True)\n"
        )
        leader = subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            assert leader.stdout is not None
            grandchild_pid = int(leader.stdout.readline().strip())
            assert governor._wait_for_leaf_exit(leader.pid, 10)
            assert leader.returncode is None  # reserve its group ID until abort
            assert _pid_alive(grandchild_pid)

            supervisor = self._supervisor_with(tmp_path, harness_db, leader)
            supervisor.abort(harness_db, grace_sec=0.2)

            deadline = time.monotonic() + 5.0
            while _pid_alive(grandchild_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not _pid_alive(grandchild_pid), (
                "abort() left a grandchild alive after the leader exited — "
                "the load-459 orphan shape"
            )
        finally:
            if leader.returncode is None:
                self._killpg_cleanup(leader.pid)
                leader.wait(timeout=5)

    def test_abort_sends_group_sigterm_during_grace(self, tmp_path, harness_db):
        gc_marker = tmp_path / "grandchild_term.txt"
        gc_script = tmp_path / "gc.py"
        gc_script.write_text(
            "import signal, sys, time\n"
            f"MARKER = {str(gc_marker)!r}\n"
            "def h(signum, frame):\n"
            "    open(MARKER, 'w').write('term')\n"
            "    sys.exit(0)\n"
            "signal.signal(signal.SIGTERM, h)\n"
            "print('ready', flush=True)\n"
            "time.sleep(120)\n",
            encoding="utf-8",
        )
        leader_code = (
            "import subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, {str(gc_script)!r}],"
            " stdout=subprocess.PIPE, text=True)\n"
            "p.stdout.readline()\n"  # grandchild handler installed
            "print('up', flush=True)\n"
            "time.sleep(120)\n"
        )
        leader = subprocess.Popen(
            [sys.executable, "-c", leader_code],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            assert leader.stdout is not None
            assert leader.stdout.readline().strip() == "up"

            supervisor = self._supervisor_with(tmp_path, harness_db, leader)
            supervisor.abort(harness_db, grace_sec=3.0)

            assert gc_marker.exists(), (
                "grandchild never received the graceful group SIGTERM during "
                "abort's grace window"
            )
        finally:
            if leader.returncode is None:
                self._killpg_cleanup(leader.pid)
                leader.wait(timeout=5)
