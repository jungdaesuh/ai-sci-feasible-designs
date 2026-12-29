"""SSOT for governor-owned child process tracking and pgid-scoped teardown.

Records the governor PID/pgid plus every spawned eval-worker / leaf / ALM
process (pid, pgid, started_at, cmd) into ``RUN_DIR/processes.json`` and
provides ``killpg``-based teardown helpers that validate the live process
signature (cmd / start time) before sending signals — closing the pid/pgid
reuse race.

Concurrency: the registry is owned by the governor process only. Writes are
serialized through a ``threading.Lock`` and committed atomically with a
tempfile + ``os.replace`` so external tooling (``scripts/harness_status.py``,
``scripts/harness_stop.py``) always reads a consistent snapshot. Other
governor-owned threads (eval supervisor, leaf collector) may call
register/unregister concurrently.

POSIX-only by design (uses ``os.killpg`` / ``os.getpgid``). Callers under
Windows must take a different teardown path.
"""

from __future__ import annotations

import json
import logging
import os
import select
import signal
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Final, Iterable, Literal

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


ChildKind = Literal["eval_worker", "leaf", "alm_pool"]
_CHILD_KINDS: Final[tuple[ChildKind, ...]] = ("eval_worker", "leaf", "alm_pool")

REGISTRY_FILENAME: Final[str] = "processes.json"

# Bounded grace between SIGTERM and SIGKILL on group teardown.
_DEFAULT_GRACE_SEC: Final[float] = 10.0


@dataclass(frozen=True)
class ChildRecord:
    """One spawned child: pid, pgid (== pid for session leaders), cmd, started_at."""

    kind: ChildKind
    pid: int
    pgid: int
    cmd: tuple[str, ...]
    started_at: float
    label: str = ""


@dataclass(frozen=True)
class GovernorRecord:
    pid: int
    pgid: int
    started_at: float
    cmd: tuple[str, ...]


@dataclass
class _RegistrySnapshot:
    """In-memory representation written to ``processes.json``."""

    governor: GovernorRecord | None = None
    children: dict[str, ChildRecord] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        # Group children by kind for the on-disk shape the plan specifies.
        by_kind: dict[str, list[dict[str, object]]] = {
            kind: [] for kind in _CHILD_KINDS
        }
        for record in sorted(self.children.values(), key=lambda r: (r.kind, r.pid)):
            by_kind[record.kind].append(
                {
                    "pid": record.pid,
                    "pgid": record.pgid,
                    "cmd": list(record.cmd),
                    "started_at": record.started_at,
                    "label": record.label,
                }
            )
        payload: dict[str, object] = {
            "governor": (None if self.governor is None else asdict(self.governor)),
            "eval_workers": by_kind["eval_worker"],
            "leaves": by_kind["leaf"],
            "alm_pools": by_kind["alm_pool"],
            "updated_at": time.time(),
            "schema_version": 1,
        }
        if payload["governor"] is not None:
            # Tuple → list for JSON.
            payload["governor"]["cmd"] = list(self.governor.cmd)  # type: ignore[union-attr,index]
        return payload


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class ProcessRegistry:
    """File-backed SSOT for the governor process tree.

    Thread-safe; one instance per governor process.
    """

    def __init__(self, run_dir: Path) -> None:
        self._path = run_dir / REGISTRY_FILENAME
        self._tmp_path = run_dir / f".{REGISTRY_FILENAME}.tmp"
        self._lock = threading.Lock()
        self._snapshot = _RegistrySnapshot()
        self._next_child_id = 0
        run_dir.mkdir(parents=True, exist_ok=True)

    # ----- governor registration ------------------------------------------------

    def register_governor(self, *, cmd: Iterable[str]) -> None:
        pid = os.getpid()
        pgid = os.getpgid(pid)
        record = GovernorRecord(
            pid=pid,
            pgid=pgid,
            started_at=time.time(),
            cmd=tuple(cmd),
        )
        with self._lock:
            self._snapshot.governor = record
            self._flush_locked()

    # ----- child registration ---------------------------------------------------

    def register_child(
        self,
        *,
        kind: ChildKind,
        pid: int,
        pgid: int | None = None,
        cmd: Iterable[str] = (),
        label: str = "",
    ) -> str:
        """Record a spawned child. Returns a stable child id for later unregister."""
        if kind not in _CHILD_KINDS:
            raise ValueError(f"unknown kind: {kind}")
        if pid <= 0:
            raise ValueError(f"pid must be positive; got {pid}")
        if pgid is None:
            try:
                pgid = os.getpgid(pid)
            except ProcessLookupError:
                # Process exited between spawn and registration — record pid as
                # its own pgid (best-effort) and continue.
                pgid = pid
        record = ChildRecord(
            kind=kind,
            pid=int(pid),
            pgid=int(pgid),
            cmd=tuple(cmd),
            started_at=time.time(),
            label=label,
        )
        with self._lock:
            child_id = f"{kind}:{self._next_child_id}"
            self._next_child_id += 1
            self._snapshot.children[child_id] = record
            try:
                self._flush_locked()
            except OSError:
                del self._snapshot.children[child_id]
                raise
        return child_id

    def unregister_child(self, child_id: str) -> None:
        with self._lock:
            self._snapshot.children.pop(child_id, None)
            self._flush_locked()

    def governor(self) -> GovernorRecord | None:
        with self._lock:
            return self._snapshot.governor

    # ----- teardown helpers -----------------------------------------------------

    def killpg_all_children(
        self,
        *,
        grace_sec: float = _DEFAULT_GRACE_SEC,
    ) -> dict[str, int]:
        """SIGTERM every recorded child pgid, then SIGKILL stragglers.

        Validates each child's live ``cmd`` signature before sending signals to
        close the pid/pgid reuse race (see ``_signature_matches``). Returns a
        ``{outcome: count}`` summary suitable for logging.
        """
        with self._lock:
            children = tuple(self._snapshot.children.values())
        return _killpg_children(children, grace_sec=grace_sec)

    # ----- internals ------------------------------------------------------------

    def _flush_locked(self) -> None:
        payload = self._snapshot.to_json()
        text = json.dumps(payload, indent=2, sort_keys=True)
        # Atomic write to avoid readers (status/stop tools) seeing torn JSON.
        self._tmp_path.write_text(text, encoding="utf-8")
        os.replace(self._tmp_path, self._path)


# ---------------------------------------------------------------------------
# Module helpers
# ---------------------------------------------------------------------------


def wait_for_child_exit(pid: int, timeout: float) -> bool:
    """Observe an owned child's exit while its unreaped PID anchors the group."""
    if not hasattr(os, "waitid"):
        with select.kqueue() as queue:
            event = select.kevent(
                pid,
                filter=select.KQ_FILTER_PROC,
                flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                fflags=select.KQ_NOTE_EXIT,
            )
            try:
                return bool(queue.control([event], 1, timeout))
            except ProcessLookupError:
                # The caller still owns the child. A short-lived process can
                # exit before its kernel event registration.
                return True
    deadline = time.monotonic() + timeout
    while True:
        if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.05, remaining))


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists but is owned by another user.
        return True
    return True


def _signature_matches(child: ChildRecord) -> bool:
    """Verify the live process still matches the recorded pid signature.

    Best-effort cross-platform: on macOS/Linux ``ps -p <pid> -o command=``
    returns the full command line; we compare the recorded cmd[0] basename to
    the live one. Where available, ``ps -o lstart=`` also rejects a process
    that started after this record was written, which catches pid reuse.
    """
    if not child.cmd:
        return True
    try:
        result = subprocess.run(
            ["ps", "-p", str(child.pid), "-o", "command="],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        # Fail OPEN: if the ps probe itself is unavailable, accept the match
        # and allow the kill. Over-killing our own recorded child is strictly
        # better than abandoning it (the registry exists to prevent orphans);
        # the pid was recorded by us and screened by _pid_alive moments ago.
        return True
    if result.returncode != 0:
        # ps returns non-zero if the process is gone — caller's _pid_alive
        # already screened that case, so treat as mismatch defensively.
        return False
    live_cmd = result.stdout.strip()
    if not live_cmd:
        return False
    _, live_started_at = _process_state_and_start(child.pid)
    if _started_after_registration(child.started_at, live_started_at):
        return False
    recorded_basename = os.path.basename(child.cmd[0])
    # Match either the full first token or just the basename.
    first_token = live_cmd.split()[0] if live_cmd.split() else ""
    return (
        live_cmd.startswith(child.cmd[0])
        or os.path.basename(first_token) == recorded_basename
    )


def _process_state_and_start(pid: int) -> tuple[str, float | None]:
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat=", "-o", "lstart="],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.0,
            env={**os.environ, "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return "", None
    if result.returncode != 0:
        return "", None
    state, _, started = result.stdout.strip().partition(" ")
    try:
        parsed = datetime.strptime(started.strip(), "%a %b %d %H:%M:%S %Y")
    except ValueError:
        return state, None
    return state, time.mktime(parsed.timetuple())


def _started_after_registration(registered: float, actual: float | None) -> bool:
    # Allow for the clock and timestamp precision of the saved registry and ps.
    return registered > 0.0 and actual is not None and actual > registered + 5.0


def _children_from_payload(payload: dict[str, object]) -> tuple[ChildRecord, ...]:
    """Reconstruct ``ChildRecord`` objects from a loaded ``processes.json``."""
    list_keys: tuple[tuple[str, ChildKind], ...] = (
        ("eval_workers", "eval_worker"),
        ("leaves", "leaf"),
        ("alm_pools", "alm_pool"),
    )
    records: list[ChildRecord] = []
    for key, kind in list_keys:
        entries = payload.get(key, [])
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            records.append(
                ChildRecord(
                    kind=kind,
                    pid=int(entry["pid"]),
                    pgid=int(entry["pgid"]),
                    cmd=tuple(str(token) for token in entry.get("cmd", ())),
                    started_at=float(entry.get("started_at", 0.0)),
                    label=str(entry.get("label", "")),
                )
            )
    return tuple(records)


def killpg_snapshot_children(
    payload: dict[str, object],
    *,
    grace_sec: float = _DEFAULT_GRACE_SEC,
) -> dict[str, int]:
    """Out-of-process teardown of recorded children from a loaded snapshot.

    Reconstructs child records from the ``eval_workers`` / ``leaves`` /
    ``alm_pools`` lists, validates each live pid's ``cmd`` signature, SIGTERMs
    each pgid, waits a bounded grace, then SIGKILLs stragglers. Never signals
    the governor's own pgid (the ``governor`` entry is informational). Returns
    the same ``{outcome: count}`` summary shape as
    :meth:`ProcessRegistry.killpg_all_children`.
    """
    return _killpg_children(_children_from_payload(payload), grace_sec=grace_sec)


def _killpg_children(
    children: Iterable[ChildRecord],
    *,
    grace_sec: float,
) -> dict[str, int]:
    """Shared SIGTERM → bounded-grace → SIGKILL teardown over child records.

    Single source of truth for the group-kill sequence used by both the
    in-process :meth:`ProcessRegistry.killpg_all_children` and the
    out-of-process :func:`killpg_snapshot_children`; a future change to the
    teardown semantics lands once, here.
    """
    outcomes: dict[str, int] = {
        "skipped_already_dead": 0,
        "skipped_signature_mismatch": 0,
        "sigterm_sent": 0,
        "sigkill_sent": 0,
    }
    live: list[ChildRecord] = []
    for child in children:
        if not _pid_alive(child.pid):
            outcomes["skipped_already_dead"] += 1
            continue
        if not _signature_matches(child):
            outcomes["skipped_signature_mismatch"] += 1
            log.warning(
                "registry: skipping kill of pid=%d pgid=%d (cmd signature "
                "mismatch — pid likely reused)",
                child.pid,
                child.pgid,
            )
            continue
        try:
            os.killpg(child.pgid, signal.SIGTERM)
            outcomes["sigterm_sent"] += 1
            live.append(child)
        except (ProcessLookupError, PermissionError):
            # EPERM: the pgid contains only zombies (unreaped but dead —
            # ``os.kill(pid, 0)`` still "succeeds" on zombies) or was
            # reused by another user. Either way there is nothing of ours
            # left to signal.
            outcomes["skipped_already_dead"] += 1
    if not live:
        return outcomes
    # Bounded wait for graceful exit.
    deadline = time.monotonic() + max(0.0, grace_sec)
    while time.monotonic() < deadline:
        live = [c for c in live if _pid_alive(c.pid)]
        if not live:
            return outcomes
        time.sleep(0.1)
    for child in live:
        if not _pid_alive(child.pid):
            continue
        try:
            os.killpg(child.pgid, signal.SIGKILL)
            outcomes["sigkill_sent"] += 1
        except (ProcessLookupError, PermissionError):
            # Same zombie-only / reused-pgid case as the SIGTERM branch;
            # crashing the atexit net here would abandon remaining
            # children, which is strictly worse than skipping.
            pass
    return outcomes


def load_registry_snapshot(run_dir: Path) -> dict[str, object] | None:
    """Read ``RUN_DIR/processes.json`` for external tooling.

    Returns ``None`` if the file is missing; raises ``ValueError`` on torn /
    invalid JSON (atomic writes should make this unreachable in practice).
    """
    path = run_dir / REGISTRY_FILENAME
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"corrupt {REGISTRY_FILENAME}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"corrupt {REGISTRY_FILENAME}: expected object")
    return payload


def _process_table() -> dict[int, tuple[int, str, float]] | None:
    """Read PID → (group, state, start time), or None when observation fails."""
    try:
        result = subprocess.run(
            ["ps", "-A", "-o", "pid=", "-o", "pgid=", "-o", "stat=", "-o", "lstart="],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.0,
            env={**os.environ, "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    processes = {}
    for line in result.stdout.splitlines():
        try:
            pid, pgid, state, started = line.split(maxsplit=3)
            parsed = datetime.strptime(started, "%a %b %d %H:%M:%S %Y")
            processes[int(pid)] = (int(pgid), state, time.mktime(parsed.timetuple()))
        except ValueError:
            # A partial/unreadable table cannot establish that the run is idle.
            return None
    return processes or None


def live_registered_pids(run_dir: Path) -> list[int]:
    """Find executing recorded PIDs and members of their child process groups.

    Never signals or reaps. Reused child/group leaders invalidate that record;
    unavailable process observation conservatively returns recorded PIDs.
    Only children recorded as group leaders own their whole group; other
    children and governors may share a shell group and are checked by PID.
    """
    payload = load_registry_snapshot(run_dir)
    if payload is None:
        return []
    children = _children_from_payload(payload)
    records = [
        (child.pid, child.started_at, child.pgid if child.pgid == child.pid else None)
        for child in children
    ]
    governor = payload.get("governor")
    if isinstance(governor, dict):
        records.insert(
            0,
            (
                int(governor["pid"]),
                float(governor.get("started_at", 0)),
                None,
            ),
        )
    if not records:
        return []
    processes = _process_table()
    if processes is None:
        return sorted({pid for pid, _, _ in records if pid > 0})
    live: set[int] = set()
    for pid, registered_at, pgid in records:
        if pid <= 0:
            continue
        # A live or zombie leader anchors group identity. If its PID was reused,
        # none of the group's current members belong to the saved invocation.
        if pid in processes and _started_after_registration(
            registered_at, processes[pid][2]
        ):
            continue
        for observed_pid, (group, state, _) in processes.items():
            if observed_pid == pid or (pgid is not None and pgid > 0 and group == pgid):
                if not state.startswith(("Z", "X")):
                    live.add(observed_pid)
    return sorted(live)
