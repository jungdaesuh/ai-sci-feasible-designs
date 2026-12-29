"""Build the bwrap argv for the Linux sandbox path.

KISS: read-only bind of host root + writable bind of the canonicalized
staging dir + ``--unshare-net`` (drops network) + ``--unshare-pid``
(process tree isolation). Readable roots are not enumerated — we bind
the entire host filesystem read-only which is bwrap's idiomatic pattern
(Codex CLI's ``bwrap.rs`` does the same).

``/tmp`` is intentionally NOT remounted as a tmpfs. ``--ro-bind / /``
makes the host ``/tmp`` read-only inside the sandbox, which keeps
behaviour parity with macOS Seatbelt's explicit deny on ``/tmp`` writes
— writes to ``/tmp/foo`` from user code raise ``EROFS`` rather than
silently succeeding to an ephemeral tmpfs. ``tempfile``-based writes
are routed to ``$TMPDIR`` (set by the dispatcher to the staging dir).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

BWRAP_EXECUTABLE = "bwrap"
BWRAP_DENY_NETWORK_FLAG = "--unshare-net"
BWRAP_READ_ONLY_ROOT_BIND: tuple[str, str, str] = ("--ro-bind", "/", "/")
BWRAP_MINIMAL_DEV_MOUNT: tuple[str, str] = ("--dev", "/dev")


def describe_bwrap_policy() -> str:
    """Human-readable Linux policy summary derived from executable constants."""
    return (
        "Linux bwrap (read-only host root, persistent writes to staging only, "
        f"/tmp read-only via {' '.join(BWRAP_READ_ONLY_ROOT_BIND)}, "
        f"minimal /dev via {' '.join(BWRAP_MINIMAL_DEV_MOUNT)}, "
        f"{BWRAP_DENY_NETWORK_FLAG})"
    )


def _canonical(path: Path) -> str:
    return str(Path(path).resolve(strict=False))


def build_bwrap_argv(
    *,
    staging_dir: Path,
    cwd: Path,
    command: Iterable[str],
) -> list[str]:
    """Return the ``bwrap ... -- <command>`` argv.

    The host root is bind-mounted read-only; the canonicalized staging
    dir is bind-mounted writable in-place; network is unshared; child
    receives a minimal /dev with /dev/null
    writable. Readable roots come for free via the read-only host bind.
    """
    staging_resolved = _canonical(staging_dir)
    cwd_resolved = _canonical(cwd)
    argv: list[str] = [
        BWRAP_EXECUTABLE,
        "--die-with-parent",
        "--unshare-user",
        "--unshare-ipc",
        "--unshare-pid",
        "--unshare-uts",
        "--unshare-cgroup-try",
        BWRAP_DENY_NETWORK_FLAG,
        *BWRAP_READ_ONLY_ROOT_BIND,
        *BWRAP_MINIMAL_DEV_MOUNT,
        "--proc",
        "/proc",
        "--bind",
        staging_resolved,
        staging_resolved,
        "--chdir",
        cwd_resolved,
        "--",
    ]
    argv.extend(command)
    return argv
