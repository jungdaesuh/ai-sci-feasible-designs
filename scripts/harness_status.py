"""Operator status utility for a harness run directory.

Usage:
    python scripts/harness_status.py RUN_DIR

Reports the process registry (governor + children liveness), registry file
freshness, DB counts, and STOP-file presence. Always exits 0 — status is
informational and must never mask a real failure as a script error.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from harness.process_registry import load_registry_snapshot  # noqa: E402

_DB_FILENAME = "wm.sqlite"
_STOP_FILENAME = "STOP"
_FINITE_VMEC_CEILING = 1e30


@dataclass(frozen=True)
class ProcessRow:
    pid: int
    ppid: int
    pgid: int
    command: str


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _fmt_alive(pid: int) -> str:
    return "ALIVE" if _alive(pid) else "DEAD"


def _process_rows() -> tuple[ProcessRow, ...]:
    result = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,pgid=,command="],
        check=False,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    if result.returncode != 0:
        return ()
    rows: list[ProcessRow] = []
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) != 4:
            continue
        rows.append(
            ProcessRow(
                pid=int(parts[0]),
                ppid=int(parts[1]),
                pgid=int(parts[2]),
                command=parts[3],
            )
        )
    return tuple(rows)


def _group_members(process_rows: tuple[ProcessRow, ...], *, pgid: int, pid: int) -> str:
    members = [
        row
        for row in process_rows
        if row.pgid == pgid and row.pid != pid and _alive(row.pid)
    ]
    if not members:
        return "descendants=[]"
    compact = ", ".join(f"{row.pid}:{row.command[:80]}" for row in members)
    return f"descendants=[{compact}]"


def _report_processes(run_dir: Path, out: list[str]) -> None:
    try:
        payload = load_registry_snapshot(run_dir)
    except ValueError as exc:
        out.append(f"registry file: CORRUPT ({exc})")
        return
    if payload is None:
        out.append("registry file: MISSING (processes.json not found)")
        return
    process_rows = _process_rows()

    updated_at = payload.get("updated_at")
    if isinstance(updated_at, (int, float)):
        age = max(0.0, time.time() - float(updated_at))
        out.append(f"registry file: present (updated {age:.1f}s ago)")
    else:
        out.append("registry file: present (updated_at unknown)")

    governor = payload.get("governor")
    if isinstance(governor, dict):
        pid = int(governor["pid"])
        out.append(
            f"governor: pid={pid} pgid={governor.get('pgid')} "
            f"started_at={governor.get('started_at')} {_fmt_alive(pid)}"
        )
    else:
        out.append("governor: (none recorded)")

    for key in ("eval_workers", "leaves", "alm_pools"):
        entries = payload.get(key, [])
        entries = entries if isinstance(entries, list) else []
        out.append(f"{key}: {len(entries)} recorded")
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            pid = int(entry["pid"])
            pgid = int(entry["pgid"])
            out.append(
                f"  pid={pid} pgid={pgid} "
                f"label={entry.get('label', '')!r} {_fmt_alive(pid)} "
                f"{_group_members(process_rows, pgid=pgid, pid=pid)}"
            )


def _scalar(conn: sqlite3.Connection, sql: str) -> object:
    return conn.execute(sql).fetchone()[0]


def _scalar_int(conn: sqlite3.Connection, sql: str) -> int:
    value = conn.execute(sql).fetchone()[0]
    return int(value) if value is not None else 0


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone()
    return row is not None


def _report_db(run_dir: Path, out: list[str]) -> None:
    db_path = run_dir / _DB_FILENAME
    if not db_path.is_file():
        out.append(f"database: MISSING ({_DB_FILENAME} not found)")
        return
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        total = _scalar(conn, "SELECT COUNT(*) FROM candidates")
        evaluated = _scalar_int(conn, "SELECT COUNT(*) FROM metrics")
        feasible = _scalar(conn, "SELECT COALESCE(SUM(is_feasible), 0) FROM metrics")
        finite_vmec = _scalar_int(
            conn,
            "SELECT COUNT(*) FROM metrics "
            "WHERE feasibility IS NOT NULL "
            f"AND feasibility < {_FINITE_VMEC_CEILING}",
        )
        inf_failure = evaluated - finite_vmec
        best_finite = _scalar(
            conn,
            "SELECT MIN(feasibility) FROM metrics "
            "WHERE feasibility IS NOT NULL "
            f"AND feasibility < {_FINITE_VMEC_CEILING}",
        )
        out.append(f"database: present ({db_path})")
        out.append(f"  total candidates:     {total}")
        out.append(f"  evaluated (metrics):  {evaluated}")
        out.append(f"  feasible_count:       {feasible}")
        out.append(f"  finite_vmec_count:    {finite_vmec}")
        out.append(f"  inf_failure_count:    {inf_failure}")
        out.append(f"  best_finite_violation:{best_finite}")
        if _table_exists(conn, "harness_cycles"):
            last_cycle = _scalar(conn, "SELECT MAX(cycle_id) FROM harness_cycles")
            out.append(f"  last cycle_id:        {last_cycle}")
        else:
            out.append("  last cycle_id:        (no harness_cycles table)")
    finally:
        conn.close()


def _report_stop(run_dir: Path, out: list[str]) -> None:
    present = (run_dir / _STOP_FILENAME).is_file()
    out.append(f"STOP file: {'PRESENT' if present else 'absent'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Run directory to inspect")
    args = parser.parse_args(argv)
    run_dir: Path = args.run_dir

    out: list[str] = [f"=== harness status: {run_dir} ==="]
    _report_processes(run_dir, out)
    _report_db(run_dir, out)
    _report_stop(run_dir, out)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
