"""Operator stop utility for a harness run directory.

Usage:
    python scripts/harness_stop.py RUN_DIR --graceful
    python scripts/harness_stop.py RUN_DIR --abort

--graceful writes RUN_DIR/STOP and returns; the governor stops at its next
cycle boundary. --abort additionally tears down the recorded process tree
(children via pgid, then the governor itself via SIGTERM) using the registry
snapshot as SSOT.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from harness.process_registry import (  # noqa: E402
    GovernorRecord,
    _pid_alive,
    _signature_matches,
    killpg_snapshot_children,
    load_registry_snapshot,
)

_STOP_FILENAME = "STOP"
_ABORT_WAIT_SEC = 15.0


def _write_stop(run_dir: Path) -> Path:
    stop_path = run_dir / _STOP_FILENAME
    stop_path.touch()
    return stop_path


def _governor_from_payload(payload: dict[str, object]) -> GovernorRecord | None:
    governor = payload.get("governor")
    if not isinstance(governor, dict):
        return None
    return GovernorRecord(
        pid=int(governor["pid"]),
        pgid=int(governor["pgid"]),
        started_at=float(governor.get("started_at", 0.0)),
        cmd=tuple(str(token) for token in governor.get("cmd", ())),
    )


def _recorded_pids(payload: dict[str, object]) -> list[int]:
    pids: list[int] = []
    for key in ("eval_workers", "leaves", "alm_pools"):
        entries = payload.get(key, [])
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, dict):
                pids.append(int(entry["pid"]))
    return pids


def _abort(run_dir: Path) -> int:
    _write_stop(run_dir)
    print(f"wrote STOP file: {run_dir / _STOP_FILENAME}")

    try:
        payload = load_registry_snapshot(run_dir)
    except ValueError as exc:
        print(f"abort: registry snapshot is corrupt: {exc}", file=sys.stderr)
        return 2
    if payload is None:
        print(
            "abort: no processes.json found — cannot tear down process tree",
            file=sys.stderr,
        )
        return 2

    outcomes = killpg_snapshot_children(payload)
    print("child teardown outcomes:")
    for key in sorted(outcomes):
        print(f"  {key}: {outcomes[key]}")

    governor = _governor_from_payload(payload)
    governor_pid: int | None = None
    if governor is not None and _pid_alive(governor.pid):
        if _signature_matches_governor(governor):
            os.kill(governor.pid, signal.SIGTERM)
            governor_pid = governor.pid
            print(f"sent SIGTERM to governor pid={governor.pid}")
        else:
            print(
                f"governor pid={governor.pid} signature mismatch — not signaling "
                "(pid likely reused)"
            )

    watch = _recorded_pids(payload)
    if governor_pid is not None:
        watch.append(governor_pid)

    deadline = time.monotonic() + _ABORT_WAIT_SEC
    while time.monotonic() < deadline:
        survivors = [pid for pid in watch if _pid_alive(pid)]
        if not survivors:
            break
        time.sleep(0.1)

    survivors = [pid for pid in watch if _pid_alive(pid)]
    if survivors:
        print(f"abort: survivors still alive after {_ABORT_WAIT_SEC:.0f}s: {survivors}")
        return 1
    print("abort: all recorded processes terminated")
    return 0


def _signature_matches_governor(governor: GovernorRecord) -> bool:
    """Reuse the child signature check by adapting the governor record."""
    from harness.process_registry import ChildRecord

    proxy = ChildRecord(
        kind="leaf",
        pid=governor.pid,
        pgid=governor.pgid,
        cmd=governor.cmd,
        started_at=governor.started_at,
    )
    return _signature_matches(proxy)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Run directory to stop")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--graceful",
        action="store_true",
        help="Write STOP; governor stops at next cycle boundary",
    )
    mode.add_argument(
        "--abort",
        action="store_true",
        help="Write STOP and forcibly tear down the process tree",
    )
    args = parser.parse_args(argv)
    run_dir: Path = args.run_dir

    # Operator-input validation: this script WRITES into run_dir, and a typo
    # or empty shell variable would land a STOP file in an arbitrary
    # directory (live incident: `harness_stop.py "" --graceful` wrote STOP
    # into the repo root). Only act on something that looks like a run dir.
    if not run_dir.is_dir() or not (
        (run_dir / "wm.sqlite").exists() or (run_dir / "processes.json").exists()
    ):
        print(
            f"refusing to act: {run_dir!s} is not a harness run directory "
            "(expected wm.sqlite or processes.json)",
            file=sys.stderr,
        )
        return 2

    if args.graceful:
        stop_path = _write_stop(run_dir)
        print(f"graceful stop requested: wrote {stop_path}")
        return 0
    return _abort(run_dir)


if __name__ == "__main__":
    raise SystemExit(main())
