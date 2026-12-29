"""Append-only human activity trace for harness runs."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from threading import Lock
from typing import Final

ACTIVITY_TRACE_FILENAME: Final = "activity_trace.md"
_TRACE_LOCK: Final = Lock()


def append_activity(run_dir: Path, title: str, lines: Iterable[str] = ()) -> None:
    """Append one ASCII activity block to ``run_dir/activity_trace.md``."""
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_path = run_dir / ACTIVITY_TRACE_FILENAME
    with _TRACE_LOCK, trace_path.open("a", encoding="utf-8") as handle:
        handle.write(f"- {title}\n")
        for line in lines:
            handle.write(f"  -> {line}\n")
        handle.flush()
