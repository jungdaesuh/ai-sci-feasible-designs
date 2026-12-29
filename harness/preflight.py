"""Startup preflight checks for long-running harness governors."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx

from harness.auth import AuthRefreshError, load_codex_credentials
from harness.decision_client import (
    CodexAuthError,
    DecisionClient,
    OpenAICodexClient,
    SakanaFuguClient,
    unwrap_decision_client,
)

_MIN_FREE_BYTES: Final[int] = 1_000_000_000
_MAX_LOAD_PER_CPU: Final[float] = 8.0
_PHYSICS_ENV_TOKEN: Final[str] = ".venv-physics"


@dataclass(frozen=True)
class PreflightIssue:
    check: str
    message: str


class StartupPreflightError(RuntimeError):
    """Raised when one or more startup preflight checks fail."""

    def __init__(self, issues: tuple[PreflightIssue, ...]) -> None:
        self.issues = issues
        detail = "; ".join(f"{issue.check}: {issue.message}" for issue in issues)
        super().__init__(f"harness startup preflight failed: {detail}")


def run_startup_preflight(
    *,
    run_dir: Path,
    decision_client: DecisionClient,
) -> None:
    """Fail fast on local conditions that make overnight runs unsafe."""
    issues = (
        *_disk_issues(run_dir),
        *_load_issues(),
        *_orphan_python_issues(),
        *_auth_issues(decision_client),
    )
    if issues:
        raise StartupPreflightError(issues)


def _disk_issues(run_dir: Path) -> tuple[PreflightIssue, ...]:
    target = run_dir if run_dir.exists() else run_dir.parent
    usage = shutil.disk_usage(target)
    if usage.free >= _MIN_FREE_BYTES:
        return ()
    return (
        PreflightIssue(
            "disk",
            f"free bytes {usage.free} below required {_MIN_FREE_BYTES} at {target}",
        ),
    )


def _load_issues() -> tuple[PreflightIssue, ...]:
    load1 = os.getloadavg()[0]
    cpu_count = max(1, int(os.cpu_count() or 1))
    ceiling = cpu_count * _MAX_LOAD_PER_CPU
    if load1 <= ceiling:
        return ()
    return (
        PreflightIssue(
            "load",
            f"1-minute load {load1:.2f} exceeds ceiling {ceiling:.2f}",
        ),
    )


def _orphan_python_issues() -> tuple[PreflightIssue, ...]:
    result = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,command="],
        check=False,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    if result.returncode != 0:
        return (PreflightIssue("orphan_processes", "ps command failed"),)
    offenders: list[str] = []
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        pid_text, ppid_text, command = parts
        if int(pid_text) == os.getpid() or int(ppid_text) > 1:
            continue
        if _PHYSICS_ENV_TOKEN in command and "python" in command:
            offenders.append(f"pid={pid_text} ppid={ppid_text} cmd={command}")
    if not offenders:
        return ()
    return (
        PreflightIssue(
            "orphan_processes",
            "orphan .venv-physics python process(es): " + "; ".join(offenders),
        ),
    )


def _auth_issues(client: DecisionClient) -> tuple[PreflightIssue, ...]:
    unwrapped = unwrap_decision_client(client)
    if isinstance(unwrapped, SakanaFuguClient):
        env_name = getattr(unwrapped, "_api_key_env")
        if os.environ.get(env_name):
            return ()
        return (PreflightIssue("sakana_auth", f"{env_name} is not set"),)
    if isinstance(unwrapped, OpenAICodexClient):
        if unwrapped.broker_socket is not None:
            try:
                unwrapped.broker_preflight()
            except (AuthRefreshError, CodexAuthError) as exc:
                return (PreflightIssue("codex_auth", str(exc)),)
            except (OSError, ValueError, httpx.HTTPError):
                return (PreflightIssue("model_broker", "broker preflight failed"),)
            return ()
        auth_file = getattr(unwrapped, "_auth_file")
        try:
            load_codex_credentials(auth_file)
        except (OSError, ValueError) as exc:
            return (PreflightIssue("codex_auth", str(exc)),)
    return ()
