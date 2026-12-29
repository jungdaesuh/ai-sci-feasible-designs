"""Restart checks must observe surviving work without signalling it."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from harness import process_registry


@pytest.mark.skipif(sys.platform != "linux", reason="isolated Linux subreaper")
@pytest.mark.parametrize("reap_leader", [False, True])
def test_restart_detects_descendant_after_leader_exit(tmp_path, reap_leader):
    # Keep subreaper ownership isolated from pytest's other child processes.
    probe = r'''
import ctypes
import os
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from harness.process_registry import (
    ProcessRegistry, live_registered_pids, wait_for_child_exit,
)

assert ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0
code = """
import os, sys, time
assert sys.stdin.readline()
pid = os.fork()
if pid == 0:
    time.sleep(30)
    os._exit(0)
print(pid, flush=True)
"""
leader = subprocess.Popen([sys.executable, '-c', code], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, start_new_session=True)
descendant = None
try:
    run_dir = Path(sys.argv[1])
    ProcessRegistry(run_dir).register_child(kind='eval_worker', pid=leader.pid,
                                          cmd=leader.args)
    original = (run_dir / 'processes.json').read_bytes()
    leader.stdin.write('start\n')
    leader.stdin.flush()
    descendant = int(leader.stdout.readline())
    assert wait_for_child_exit(leader.pid, 3)
    if sys.argv[2] == 'True':
        leader.wait(timeout=3)
    live = live_registered_pids(run_dir)
    assert descendant in live, f'surviving descendant missing: {live}'
    # A liveness query must not deliver even signal zero, or reap any process.
    with patch('os.kill', side_effect=AssertionError('liveness sent a signal')), \
         patch('os.killpg', side_effect=AssertionError('liveness sent a group signal')):
        live = live_registered_pids(run_dir)
    assert descendant in live, f'surviving descendant missing: {live}'
    assert (run_dir / 'processes.json').read_bytes() == original
    os.kill(descendant, signal.SIGKILL)
    assert wait_for_child_exit(descendant, 3)
    assert live_registered_pids(run_dir) == [], 'zombie-only group blocks restart'
    os.waitpid(descendant, 0)
    descendant = None
    leader.wait(timeout=3)
    assert live_registered_pids(run_dir) == [], 'dead group blocks restart'
finally:
    try:
        os.killpg(leader.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    leader.wait(timeout=3)
    if descendant is not None:
        os.waitpid(descendant, 0)
'''
    result = subprocess.run(
        [sys.executable, "-c", probe, str(tmp_path), str(reap_leader)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _saved_registry(tmp_path: Path, *, pid=101, pgid=101):
    # Schema 1 persisted before this repair, with no additional identity fields.
    (tmp_path / "processes.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "governor": None,
                "eval_workers": [{"pid": pid, "pgid": pgid, "started_at": 1000.0}],
                "leaves": [],
                "alm_pools": [],
            }
        )
    )


@pytest.mark.parametrize("leader_state", ["S", "Z"])
def test_restart_ignores_reused_group_leader(tmp_path, monkeypatch, leader_state):
    _saved_registry(tmp_path)
    rows = {101: (101, leader_state, 1020.0), 102: (101, "S", 1021.0)}
    monkeypatch.setattr(process_registry, "_process_table", lambda: rows)
    assert process_registry.live_registered_pids(tmp_path) == []


def test_governor_does_not_claim_other_shell_group_members(tmp_path, monkeypatch):
    (tmp_path / "processes.json").write_text(
        json.dumps(
            {
                "governor": {"pid": 101, "pgid": 99, "started_at": 1000.0},
            }
        )
    )
    monkeypatch.setattr(
        process_registry,
        "_process_table",
        lambda: {
            101: (99, "Z", 999.0),
            102: (99, "S", 999.0),
        },
    )
    assert process_registry.live_registered_pids(tmp_path) == []


def test_nonleader_child_does_not_claim_shared_shell_group(tmp_path, monkeypatch):
    _saved_registry(tmp_path, pgid=99)
    monkeypatch.setattr(
        process_registry,
        "_process_table",
        lambda: {
            99: (99, "S", 900.0),
            101: (99, "Z", 999.0),
            102: (99, "S", 1001.0),
        },
    )
    assert process_registry.live_registered_pids(tmp_path) == []


def test_unavailable_process_table_conservatively_blocks_restart(tmp_path, monkeypatch):
    _saved_registry(tmp_path)
    monkeypatch.setattr(process_registry, "_process_table", lambda: None)
    assert process_registry.live_registered_pids(tmp_path) == [101]


@pytest.mark.parametrize("returncode,stdout", [(1, ""), (0, ""), (0, "partial row")])
def test_failed_or_incomplete_ps_cannot_admit_restart(
    tmp_path, monkeypatch, returncode, stdout
):
    _saved_registry(tmp_path)
    monkeypatch.setattr(
        process_registry.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], returncode=returncode, stdout=stdout
        ),
    )
    assert process_registry.live_registered_pids(tmp_path) == [101]
