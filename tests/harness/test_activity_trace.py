"""Tests for harness.activity_trace."""

from __future__ import annotations

from harness.activity_trace import ACTIVITY_TRACE_FILENAME, append_activity


def test_append_activity_writes_ascii_trace_blocks(tmp_path):
    run_dir = tmp_path / "run"

    append_activity(run_dir, "Ran governor", ("problem=p3", "max_cycles=1"))
    append_activity(run_dir, "Governor exited")

    trace = (run_dir / ACTIVITY_TRACE_FILENAME).read_text(encoding="utf-8")
    assert trace == (
        "- Ran governor\n  -> problem=p3\n  -> max_cycles=1\n- Governor exited\n"
    )
