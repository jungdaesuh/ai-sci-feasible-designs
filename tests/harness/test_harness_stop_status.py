"""Tests for operator status/stop utilities and snapshot teardown.

Deterministic and offline: spawns real short-lived sleeper subprocesses in
their own sessions to exercise pgid teardown, but never touches VMEC or the
network.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

from harness.process_registry import (
    ProcessRegistry,
    _pid_alive,
    killpg_snapshot_children,
    live_registered_pids,
    load_registry_snapshot,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SLEEPER_ARGV = [sys.executable, "-c", "import time; time.sleep(60)"]


def _spawn_sleeper() -> subprocess.Popen[bytes]:
    return subprocess.Popen(_SLEEPER_ARGV, start_new_session=True)


def _wait_dead(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


def _import_script(name: str) -> ModuleType:
    if str(_REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    return importlib.import_module(name)


def test_registry_round_trip(tmp_path: Path) -> None:
    registry = ProcessRegistry(tmp_path)
    registry.register_governor(cmd=("python", "-m", "harness"))
    procs = [_spawn_sleeper(), _spawn_sleeper()]
    try:
        registry.register_child(
            kind="eval_worker", pid=procs[0].pid, cmd=_SLEEPER_ARGV, label="w0"
        )
        registry.register_child(
            kind="leaf", pid=procs[1].pid, cmd=_SLEEPER_ARGV, label="leaf0"
        )
        payload = load_registry_snapshot(tmp_path)
        assert payload is not None
        assert payload["schema_version"] == 1
        assert payload["governor"]["pid"] == registry.governor().pid  # type: ignore[index,union-attr]
        assert len(payload["eval_workers"]) == 1  # type: ignore[arg-type]
        assert len(payload["leaves"]) == 1  # type: ignore[arg-type]
        assert payload["alm_pools"] == []
        assert payload["eval_workers"][0]["label"] == "w0"  # type: ignore[index]
    finally:
        for proc in procs:
            proc.terminate()
            proc.wait(timeout=10)


def test_registry_liveness_ignores_stale_pid_record(tmp_path: Path) -> None:
    registry = ProcessRegistry(tmp_path)
    with _spawn_sleeper() as proc:
        try:
            registry.register_child(kind="eval_worker", pid=proc.pid, cmd=_SLEEPER_ARGV)
            path = tmp_path / "processes.json"
            payload = json.loads(path.read_text())
            payload["eval_workers"][0]["started_at"] -= 60
            path.write_text(json.dumps(payload))
            assert live_registered_pids(tmp_path) == []
            assert proc.poll() is None
        finally:
            proc.terminate()


def test_killpg_snapshot_children_kills_group(tmp_path: Path) -> None:
    registry = ProcessRegistry(tmp_path)
    proc = _spawn_sleeper()
    registry.register_child(
        kind="eval_worker", pid=proc.pid, cmd=_SLEEPER_ARGV, label="victim"
    )
    payload = load_registry_snapshot(tmp_path)
    assert payload is not None
    outcomes = killpg_snapshot_children(payload, grace_sec=5.0)
    assert outcomes["sigterm_sent"] >= 1
    # The test process is the sleeper's parent, so the signalled process lingers
    # as an unreaped zombie until we wait() on it. Reaping confirms it was
    # terminated by signal (negative returncode).
    returncode = proc.wait(timeout=10)
    assert returncode < 0
    assert _wait_dead(proc.pid)


def test_killpg_snapshot_skips_signature_mismatch(tmp_path: Path) -> None:
    registry = ProcessRegistry(tmp_path)
    proc = _spawn_sleeper()
    try:
        registry.register_child(
            kind="leaf",
            pid=proc.pid,
            cmd=("definitely-not-python-xyz", "--foo"),
            label="mismatch",
        )
        payload = load_registry_snapshot(tmp_path)
        assert payload is not None
        outcomes = killpg_snapshot_children(payload, grace_sec=2.0)
        assert outcomes["skipped_signature_mismatch"] == 1
        assert outcomes["sigterm_sent"] == 0
        assert _pid_alive(proc.pid)
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_harness_stop_graceful_writes_stop(tmp_path: Path) -> None:
    (tmp_path / "wm.sqlite").touch()  # mark as a real run dir
    stop_mod = _import_script("harness_stop")
    rc = stop_mod.main([str(tmp_path), "--graceful"])
    assert rc == 0
    assert (tmp_path / "STOP").is_file()


def test_harness_stop_refuses_dir_without_run_markers(tmp_path: Path) -> None:
    """A directory lacking wm.sqlite/processes.json must be refused unwritten.

    Live incident: an empty shell variable made ``harness_stop.py ""
    --graceful`` write a STOP file into the repo root. The script writes
    based on an operator-supplied path, so the path must prove it is a run
    dir before anything is written.
    """
    stop_mod = _import_script("harness_stop")
    rc = stop_mod.main([str(tmp_path), "--graceful"])
    assert rc == 2
    assert not (tmp_path / "STOP").exists(), "must not write into a non-run dir"


def test_harness_stop_refuses_nonexistent_dir(tmp_path: Path) -> None:
    stop_mod = _import_script("harness_stop")
    missing = tmp_path / "does_not_exist"
    rc = stop_mod.main([str(missing), "--abort"])
    assert rc == 2
    assert not missing.exists(), "refusal must not create the directory"


def test_harness_stop_abort_all_dead_exits_zero(tmp_path: Path) -> None:
    registry = ProcessRegistry(tmp_path)
    proc = _spawn_sleeper()
    pid = proc.pid
    registry.register_child(
        kind="eval_worker", pid=pid, cmd=_SLEEPER_ARGV, label="gone"
    )
    proc.terminate()
    proc.wait(timeout=10)
    assert _wait_dead(pid)

    stop_mod = _import_script("harness_stop")
    rc = stop_mod.main([str(tmp_path), "--abort"])
    assert rc == 0
    assert (tmp_path / "STOP").is_file()


def test_harness_status_runs_without_db(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Register a governor so the governor section is rendered, but no DB.
    registry = ProcessRegistry(tmp_path)
    registry.register_governor(cmd=("python", "-m", "harness"))
    status_mod = _import_script("harness_status")
    rc = status_mod.main([str(tmp_path)])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "governor:" in captured.lower()
    assert "database: MISSING" in captured
