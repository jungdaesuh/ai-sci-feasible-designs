"""Tests for governor startup preflight checks."""

from __future__ import annotations

import json
import subprocess
from collections import namedtuple
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from harness.decision_client import FileClient, OpenAICodexClient, SakanaFuguClient
from harness.preflight import StartupPreflightError, run_startup_preflight

DiskUsage = namedtuple("DiskUsage", ("total", "used", "free"))


def _script_client(tmp_path: Path) -> FileClient:
    script = tmp_path / "reply.txt"
    script.write_text("ok", encoding="utf-8")
    return FileClient(script)


def _clear_machine_checks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "harness.preflight.shutil.disk_usage",
        lambda _: DiskUsage(total=10_000, used=1_000, free=5_000_000_000),
    )
    monkeypatch.setattr("harness.preflight.os.getloadavg", lambda: (0.1, 0.1, 0.1))
    monkeypatch.setattr("harness.preflight.os.cpu_count", lambda: 8)
    monkeypatch.setattr(
        "harness.preflight.subprocess.run",
        lambda *_, **__: subprocess.CompletedProcess(
            args=["ps"],
            returncode=0,
            stdout="",
            stderr="",
        ),
    )


def test_preflight_passes_for_file_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_machine_checks(monkeypatch, tmp_path)

    run_startup_preflight(
        run_dir=tmp_path / "run",
        decision_client=_script_client(tmp_path),
    )


def test_preflight_fails_low_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_machine_checks(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "harness.preflight.shutil.disk_usage",
        lambda _: DiskUsage(total=10_000, used=9_000, free=1),
    )

    with pytest.raises(StartupPreflightError, match="disk"):
        run_startup_preflight(
            run_dir=tmp_path / "run",
            decision_client=_script_client(tmp_path),
        )


def test_preflight_fails_high_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_machine_checks(monkeypatch, tmp_path)
    monkeypatch.setattr("harness.preflight.os.getloadavg", lambda: (999.0, 0.1, 0.1))

    with pytest.raises(StartupPreflightError, match="load"):
        run_startup_preflight(
            run_dir=tmp_path / "run",
            decision_client=_script_client(tmp_path),
        )


def test_preflight_fails_orphan_physics_python(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_machine_checks(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "harness.preflight.subprocess.run",
        lambda *_, **__: subprocess.CompletedProcess(
            args=["ps"],
            returncode=0,
            stdout="123 1 /repo/.venv-physics/bin/python runaway.py\n",
            stderr="",
        ),
    )

    with pytest.raises(StartupPreflightError, match="orphan"):
        run_startup_preflight(
            run_dir=tmp_path / "run",
            decision_client=_script_client(tmp_path),
        )


def test_preflight_fails_missing_sakana_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_machine_checks(monkeypatch, tmp_path)
    monkeypatch.delenv("SAKANA_API_KEY", raising=False)

    with pytest.raises(StartupPreflightError, match="SAKANA_API_KEY"):
        run_startup_preflight(
            run_dir=tmp_path / "run",
            decision_client=SakanaFuguClient(_http_client=MagicMock(spec=httpx.Client)),
        )


def test_preflight_accepts_codex_auth_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_machine_checks(monkeypatch, tmp_path)
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                "access_token": "token",
                "refresh_token": "refresh",
                "expires_at": 9_999_999_999,
                "account_id": "",
            }
        ),
        encoding="utf-8",
    )

    run_startup_preflight(
        run_dir=tmp_path / "run",
        decision_client=OpenAICodexClient(
            auth_file=auth_file,
            _http_client=MagicMock(spec=httpx.Client),
        ),
    )
