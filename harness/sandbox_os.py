"""OS-native sandbox dispatcher.

Replaces ``harness.sandbox._SANDBOX_WRAPPER_TEMPLATE`` (the in-process
monkey-patch wrapper that broke when user code imported libraries which
do legitimate filesystem work during import — :mod:`dill` opening
``/dev/null`` r+b, :mod:`huggingface_hub` mkdir'ing ``~/.cache``).

Implementation:
  * **macOS:** ``/usr/bin/sandbox-exec -f <policy> -- <python> <script>``.
    Closed-by-default Seatbelt policy with writable staging only.
  * **Linux:** ``bwrap --ro-bind / / --bind <staging> <staging>
    --unshare-net -- <python> <script>``.

The platform is selected at dispatch time. Tests run the leg that matches
the host OS — there is no cross-platform abstraction layer.
"""

from __future__ import annotations

import os
import platform
import signal
import subprocess
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from harness.sandbox_policy.bwrap_args import BWRAP_EXECUTABLE, build_bwrap_argv
from harness.sandbox_policy.seatbelt_template import render_seatbelt_policy

MACOS_PATH_TO_SEATBELT_EXECUTABLE = "/usr/bin/sandbox-exec"


class SandboxOSError(RuntimeError):
    """The OS layer could not start the sandboxed subprocess."""


class UnsupportedSandboxPlatform(SandboxOSError):
    """Host platform is neither Darwin nor Linux."""


@dataclass(frozen=True)
class SandboxOSResult:
    """Outputs of one OS-sandboxed subprocess run."""

    returncode: int
    stdout: bytes
    stderr: bytes


def is_darwin() -> bool:
    return platform.system() == "Darwin"


def is_linux() -> bool:
    return platform.system() == "Linux"


def run_under_sandbox(
    *,
    command: list[str],
    staging_dir: Path,
    readable_roots: Iterable[Path],
    cwd: Path,
    env: Mapping[str, str],
    timeout: float,
) -> SandboxOSResult:
    """Run ``command`` inside the OS-native sandbox.

    The kernel confines:
      * writes to ``staging_dir`` only (and its canonical realpath),
      * reads to the platform defaults plus ``readable_roots`` (macOS)
        or the full host root read-only (Linux),
      * network: denied (no allow rule on macOS; ``--unshare-net`` on Linux).

    Raises:
        UnsupportedSandboxPlatform: host is neither Darwin nor Linux.
        SandboxOSError: required helper (sandbox-exec / bwrap) missing.
        subprocess.TimeoutExpired: child exceeded ``timeout`` seconds.
    """
    if is_darwin():
        return _run_under_seatbelt(
            command=command,
            staging_dir=staging_dir,
            readable_roots=readable_roots,
            cwd=cwd,
            env=env,
            timeout=timeout,
        )
    if is_linux():
        return _run_under_bwrap(
            command=command,
            staging_dir=staging_dir,
            cwd=cwd,
            env=env,
            timeout=timeout,
        )
    raise UnsupportedSandboxPlatform(
        f"OS-native sandbox not implemented for {platform.system()!r}"
    )


def _run_under_seatbelt(
    *,
    command: list[str],
    staging_dir: Path,
    readable_roots: Iterable[Path],
    cwd: Path,
    env: Mapping[str, str],
    timeout: float,
) -> SandboxOSResult:
    if not Path(MACOS_PATH_TO_SEATBELT_EXECUTABLE).is_file():
        raise SandboxOSError(
            f"missing {MACOS_PATH_TO_SEATBELT_EXECUTABLE} — Seatbelt unavailable"
        )
    policy = render_seatbelt_policy(
        staging_dir=staging_dir,
        readable_roots=list(readable_roots),
    )
    # The policy file lives inside the staging tree so it is co-deleted on
    # cleanup and never persists across calls.
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".sbpl",
        dir=str(staging_dir),
        delete=False,
        encoding="utf-8",
    ) as fp:
        fp.write(policy)
        policy_path = Path(fp.name)
    argv = [
        MACOS_PATH_TO_SEATBELT_EXECUTABLE,
        "-f",
        str(policy_path),
        "--",
        *command,
    ]
    # Run sandbox-exec + its grandchild python in a fresh process group so
    # that ``subprocess.TimeoutExpired`` can kill the entire tree. Without
    # this, ``subprocess.run`` SIGKILLs only sandbox-exec on timeout and
    # the user's Python grandchild is orphaned to launchd. Linux gets the
    # same guarantee from bwrap's ``--die-with-parent`` flag; Seatbelt has
    # no analogue.
    with subprocess.Popen(
        argv,
        cwd=str(cwd),
        env=dict(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            stdout, stderr = proc.communicate()
            raise
    return SandboxOSResult(
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _run_under_bwrap(
    *,
    command: list[str],
    staging_dir: Path,
    cwd: Path,
    env: Mapping[str, str],
    timeout: float,
) -> SandboxOSResult:
    argv = build_bwrap_argv(
        staging_dir=staging_dir,
        cwd=cwd,
        command=command,
    )
    try:
        completed = subprocess.run(
            argv,
            env=dict(env),
            timeout=timeout,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SandboxOSError(
            f"missing {BWRAP_EXECUTABLE!r} — install via `apt install bubblewrap`"
        ) from exc
    return SandboxOSResult(
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )
