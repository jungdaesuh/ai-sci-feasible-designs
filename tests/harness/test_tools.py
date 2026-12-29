"""Tests for the multi-turn agent's tool surface."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from harness.conductor import LineageDirective, record_conductor_decision
from harness.sandbox import SandboxResult
from harness.tools import (
    ToolCall,
    ToolContext,
    dispatch,
    is_terminal,
)
from harness.types import CandidateBundle


def _ctx(tmp_path: Path, *, with_db: bool = True) -> ToolContext:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    staging = run_dir / "staging"
    staging.mkdir()
    db = run_dir / "wm.sqlite"
    if with_db:
        conn = sqlite3.connect(db)
        conn.execute(
            "CREATE TABLE metrics (id INTEGER, feasibility REAL, objective REAL)"
        )
        conn.executemany(
            "INSERT INTO metrics VALUES (?, ?, ?)",
            [(1, 0.5, 1.2), (2, 0.3, 1.4), (3, 0.7, 1.1)],
        )
        conn.commit()
        conn.close()
    return ToolContext(run_dir=run_dir, staging_dir=staging, db_path=db)


def _call(name: str, **args) -> ToolCall:
    return ToolCall(id="c-test", name=name, args=args)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


class TestDispatcher:
    def test_unknown_tool(self, tmp_path):
        result = dispatch(_call("nonexistent"), _ctx(tmp_path))
        assert result.ok is False
        assert "unknown tool" in result.payload["error"]

    def test_is_terminal(self):
        assert is_terminal("done")
        assert is_terminal("stop_run")
        assert not is_terminal("query_db")
        assert not is_terminal("write_candidate")


# ---------------------------------------------------------------------------
# query_db
# ---------------------------------------------------------------------------


class TestQueryDb:
    def test_select_returns_rows(self, tmp_path):
        result = dispatch(
            _call("query_db", sql="SELECT id, feasibility FROM metrics ORDER BY id"),
            _ctx(tmp_path),
        )
        assert result.ok
        assert result.payload["columns"] == ["id", "feasibility"]
        assert result.payload["rows"] == [[1, 0.5], [2, 0.3], [3, 0.7]]

    def test_select_with_explicit_limit(self, tmp_path):
        result = dispatch(
            _call("query_db", sql="SELECT id FROM metrics LIMIT 2"),
            _ctx(tmp_path),
        )
        assert result.ok
        assert len(result.payload["rows"]) == 2

    def test_with_cte_allowed(self, tmp_path):
        result = dispatch(
            _call("query_db", sql="WITH t AS (SELECT id FROM metrics) SELECT * FROM t"),
            _ctx(tmp_path),
        )
        assert result.ok

    def test_explain_allowed(self, tmp_path):
        result = dispatch(
            _call("query_db", sql="EXPLAIN SELECT id FROM metrics"),
            _ctx(tmp_path),
        )
        assert result.ok

    def test_insert_rejected(self, tmp_path):
        result = dispatch(
            _call("query_db", sql="INSERT INTO metrics VALUES (4, 0.1, 1.0)"),
            _ctx(tmp_path),
        )
        assert result.ok is False
        assert "SELECT" in result.payload["error"]

    def test_update_rejected(self, tmp_path):
        result = dispatch(
            _call("query_db", sql="UPDATE metrics SET feasibility=0"),
            _ctx(tmp_path),
        )
        assert result.ok is False

    def test_drop_rejected(self, tmp_path):
        result = dispatch(
            _call("query_db", sql="DROP TABLE metrics"),
            _ctx(tmp_path),
        )
        assert result.ok is False

    def test_pragma_rejected(self, tmp_path):
        result = dispatch(
            _call("query_db", sql="PRAGMA writable_schema = ON"),
            _ctx(tmp_path),
        )
        assert result.ok is False

    def test_attach_rejected(self, tmp_path):
        result = dispatch(
            _call("query_db", sql="ATTACH DATABASE '/tmp/x' AS evil"),
            _ctx(tmp_path),
        )
        assert result.ok is False

    def test_eval_rejected(self, tmp_path):
        result = dispatch(
            _call("query_db", sql="SELECT eval('DROP TABLE metrics')"),
            _ctx(tmp_path),
        )
        assert result.ok is False

    def test_multistatement_rejected(self, tmp_path):
        result = dispatch(
            _call("query_db", sql="SELECT 1; DROP TABLE metrics"),
            _ctx(tmp_path),
        )
        assert result.ok is False

    def test_cte_with_dml_rejected(self, tmp_path):
        result = dispatch(
            _call(
                "query_db",
                sql="WITH x AS (SELECT id FROM metrics) UPDATE metrics SET feasibility=0",
            ),
            _ctx(tmp_path),
        )
        assert result.ok is False

    def test_empty_sql_rejected(self, tmp_path):
        result = dispatch(_call("query_db", sql=""), _ctx(tmp_path))
        assert result.ok is False
        assert "required" in result.payload["error"]

    def test_default_limit_injected(self, tmp_path):
        # Insert >1000 rows; verify default limit caps result
        ctx = _ctx(tmp_path)
        conn = sqlite3.connect(ctx.db_path)
        conn.executemany(
            "INSERT INTO metrics VALUES (?, ?, ?)",
            [(i, 0.0, 0.0) for i in range(2000)],
        )
        conn.commit()
        conn.close()
        result = dispatch(_call("query_db", sql="SELECT id FROM metrics"), ctx)
        assert result.ok
        assert len(result.payload["rows"]) == 1000

    def test_qualified_query_masks_only_unrun_plans(self, tmp_path, harness_db):
        record_conductor_decision(
            harness_db,
            cycle_id=0,
            experiment_id=1,
            plan=(LineageDirective("chosen", 3, "exploit"),),
            shadow_plan=(LineageDirective("baseline", 3, "exploit"),),
            signal_shadow_plan=(LineageDirective("other-signal", 3, "exploit"),),
            latency_ms=0,
        )
        harness_db.commit()
        db_path = Path(harness_db.execute("PRAGMA database_list").fetchone()[2])
        ctx = ToolContext(
            run_dir=tmp_path,
            staging_dir=tmp_path,
            db_path=db_path,
            experiment_id=1,
            qualified_design_inputs=True,
        )
        result = dispatch(
            _call("query_db", sql="SELECT * FROM conductor_decisions"), ctx
        )
        assert result.ok
        row = dict(
            zip(result.payload["columns"], result.payload["rows"][0], strict=True)
        )
        assert json.loads(row["chosen_plan_json"])[0]["parent_sha"] == "chosen"
        assert row["shadow_plan_json"] is row["signal_shadow_plan_json"] is None
        result = dispatch(
            _call(
                "query_db",
                sql='WITH d AS (SELECT "signal_shadow_plan_json" AS s '
                "FROM conductor_decisions) SELECT s FROM d WHERE s IS NOT NULL",
            ),
            ctx,
        )
        assert result.ok and result.payload["rows"] == []
        row = harness_db.execute(
            "SELECT shadow_plan_json, signal_shadow_plan_json FROM conductor_decisions"
        ).fetchone()
        assert [json.loads(value)[0]["parent_sha"] for value in row] == [
            "baseline",
            "other-signal",
        ]


# ---------------------------------------------------------------------------
# read_file / list_files
# ---------------------------------------------------------------------------


class TestReadFile:
    def test_reads_file_under_run_dir(self, tmp_path):
        ctx = _ctx(tmp_path)
        (ctx.run_dir / "notes.md").write_text("hello")
        result = dispatch(_call("read_file", path="notes.md"), ctx)
        assert result.ok
        assert result.payload["text"] == "hello"

    def test_rejects_path_escape(self, tmp_path):
        ctx = _ctx(tmp_path)
        outside = tmp_path / "secret.txt"
        outside.write_text("nope")
        result = dispatch(_call("read_file", path="../secret.txt"), ctx)
        assert result.ok is False
        assert "escape" in result.payload["error"].lower()

    def test_rejects_symlink_to_outside(self, tmp_path):
        ctx = _ctx(tmp_path)
        outside = tmp_path / "secret.txt"
        outside.write_text("nope")
        link = ctx.run_dir / "link.txt"
        os.symlink(outside, link)
        # Symlink resolves outside RUN_DIR, so escape check rejects it.
        result = dispatch(_call("read_file", path="link.txt"), ctx)
        assert result.ok is False

    def test_size_cap(self, tmp_path):
        ctx = _ctx(tmp_path)
        (ctx.run_dir / "big.txt").write_bytes(b"x" * (300 * 1024))
        result = dispatch(_call("read_file", path="big.txt"), ctx)
        assert result.ok is False
        assert "exceeds" in result.payload["error"].lower()


class TestListFiles:
    def test_lists_matching_files(self, tmp_path):
        ctx = _ctx(tmp_path)
        (ctx.run_dir / "a.json").write_text("{}")
        (ctx.run_dir / "b.json").write_text("{}")
        (ctx.run_dir / "c.txt").write_text("x")
        result = dispatch(_call("list_files", glob="*.json"), ctx)
        assert result.ok
        assert sorted(result.payload["paths"]) == ["a.json", "b.json"]

    def test_rejects_absolute_glob(self, tmp_path):
        ctx = _ctx(tmp_path)
        result = dispatch(_call("list_files", glob="/tmp/*"), ctx)
        assert result.ok is False

    def test_drops_symlinks(self, tmp_path):
        ctx = _ctx(tmp_path)
        outside = tmp_path / "secret.txt"
        outside.write_text("nope")
        os.symlink(outside, ctx.run_dir / "link.txt")
        (ctx.run_dir / "real.txt").write_text("x")
        result = dispatch(_call("list_files", glob="*.txt"), ctx)
        assert result.ok
        assert "real.txt" in result.payload["paths"]
        assert "link.txt" not in result.payload["paths"]


# ---------------------------------------------------------------------------
# write_candidate / write_notes
# ---------------------------------------------------------------------------


class TestWriteCandidate:
    def test_writes_canonicalized_boundary(self, tmp_path):
        ctx = _ctx(tmp_path)
        boundary = {
            "r_cos": [[1.0, 2.0, 3.0, 4.0, 5.0]],
            "z_sin": [[1.0, 2.0, 3.0, 4.0, 5.0]],
            "n_field_periods": 3,
            "is_stellarator_symmetric": True,
        }
        result = dispatch(
            _call("write_candidate", filename="candidate_0.json", boundary=boundary),
            ctx,
        )
        assert result.ok
        target = ctx.staging_dir / "candidate_0.json"
        assert target.exists()
        written = json.loads(target.read_text())
        # Stellarator-symmetry zeros enforced
        assert written["r_cos"][0][:2] == [0.0, 0.0]
        assert written["z_sin"][0][:3] == [0.0, 0.0, 0.0]
        assert ctx.candidates_written == [target]

    def test_rejects_bad_filename(self, tmp_path):
        ctx = _ctx(tmp_path)
        result = dispatch(
            _call("write_candidate", filename="evil.json", boundary={}),
            ctx,
        )
        assert result.ok is False
        assert "candidate_<n>.json" in result.payload["error"]

    def test_rejects_non_dict_boundary(self, tmp_path):
        ctx = _ctx(tmp_path)
        result = dispatch(
            _call(
                "write_candidate", filename="candidate_0.json", boundary="not a dict"
            ),
            ctx,
        )
        assert result.ok is False


class TestRunPythonRegisters:
    """Regression: run_python must append every candidate it persists to
    ``ctx.candidates_written`` so the cycle session sees them (B1)."""

    def test_run_python_appends_to_candidates_written(self, tmp_path):
        ctx = _ctx(tmp_path)
        code = (
            "import json\n"
            "from pathlib import Path\n"
            "boundary = {\n"
            '    "r_cos": [[0.0, 1.0, 0.0]],\n'
            '    "z_sin": [[0.0, 0.0, 0.0]],\n'
            '    "n_field_periods": 3,\n'
            '    "is_stellarator_symmetric": True,\n'
            "}\n"
            'Path("candidate_0.json").write_text(json.dumps(boundary))\n'
        )
        result = dispatch(_call("run_python", code=code), ctx)
        assert result.ok, result.payload
        assert result.payload["candidates_written"] == ["candidate_0.json"]
        # Critical assertion — without B1 fix, this list is empty.
        assert len(ctx.candidates_written) == 1
        assert ctx.candidates_written[0] == ctx.staging_dir / "candidate_0.json"
        assert ctx.candidates_written[0].is_file()


class TestRunPythonStdout:
    """run_python surfaces the script's stdout back to the agent (P1)."""

    def test_run_python_returns_stdout(self, tmp_path):
        ctx = _ctx(tmp_path)
        result = dispatch(
            _call("run_python", code='print("HELLO_FROM_SANDBOX")\n'),
            ctx,
        )
        assert result.ok, result.payload
        assert "HELLO_FROM_SANDBOX" in result.payload["stdout"]

    def test_run_python_empty_stdout_is_empty_string(self, tmp_path):
        ctx = _ctx(tmp_path)
        result = dispatch(_call("run_python", code="x = 1 + 1\n"), ctx)
        assert result.ok, result.payload
        assert result.payload["stdout"] == ""


class TestWriteNotes:
    def test_writes_notes(self, tmp_path):
        ctx = _ctx(tmp_path)
        result = dispatch(
            _call("write_notes", content="my hypothesis: X"),
            ctx,
        )
        assert result.ok
        assert ctx.notes_content == "my hypothesis: X"
        assert (ctx.run_dir / "notes.md").read_text() == "my hypothesis: X"

    def test_write_notes_persists_to_run_dir(self, tmp_path):
        """C3 fix: notes are agent scratchpad — they must persist
        immediately to run_dir/notes.md regardless of cycle outcome.
        Previously they went to staging/notes.md and were dropped on
        any error path or zero-candidate cycle."""
        ctx = _ctx(tmp_path)
        result = dispatch(
            _call("write_notes", content="agent-scratch\n"),
            ctx,
        )
        assert result.ok
        # Persisted to RUN_DIR, not staging
        assert (ctx.run_dir / "notes.md").read_text() == "agent-scratch\n"
        assert not (ctx.staging_dir / "notes.md").exists()

    def test_under_256kb_cap_accepted(self, tmp_path):
        """The notes cap was raised 64KB -> 256KB (P5); 70KB now fits."""
        ctx = _ctx(tmp_path)
        result = dispatch(
            _call("write_notes", content="x" * (70 * 1024)),
            ctx,
        )
        assert result.ok

    def test_size_cap(self, tmp_path):
        ctx = _ctx(tmp_path)
        result = dispatch(
            _call("write_notes", content="x" * (300 * 1024)),
            ctx,
        )
        assert result.ok is False


class TestWriteFile:
    """write_file persists a file into the agent's cross-cycle workspace (P5)."""

    def _ctx_with_workspace(self, tmp_path) -> ToolContext:
        ctx = _ctx(tmp_path)
        ctx.workspace_dir = ctx.run_dir / "workspace"
        ctx.workspace_dir.mkdir()
        return ctx

    def test_writes_file_into_workspace(self, tmp_path):
        ctx = self._ctx_with_workspace(tmp_path)
        result = dispatch(
            _call("write_file", path="helpers/surrogate.py", content="x = 1\n"),
            ctx,
        )
        assert result.ok, result.payload
        assert result.payload["path"] == "helpers/surrogate.py"
        assert ctx.workspace_dir is not None
        target = ctx.workspace_dir / "helpers" / "surrogate.py"
        assert target.read_text() == "x = 1\n"

    def test_rejects_missing_workspace(self, tmp_path):
        ctx = _ctx(tmp_path)  # workspace_dir stays None
        result = dispatch(
            _call("write_file", path="foo.txt", content="x"),
            ctx,
        )
        assert result.ok is False
        assert "workspace" in result.payload["error"].lower()

    def test_rejects_path_escape(self, tmp_path):
        ctx = self._ctx_with_workspace(tmp_path)
        result = dispatch(
            _call("write_file", path="../../etc/evil", content="x"),
            ctx,
        )
        assert result.ok is False
        assert "escape" in result.payload["error"].lower()

    def test_rejects_over_1mb(self, tmp_path):
        ctx = self._ctx_with_workspace(tmp_path)
        result = dispatch(
            _call("write_file", path="big.bin", content="x" * (1_048_576 + 1)),
            ctx,
        )
        assert result.ok is False
        assert "exceeds" in result.payload["error"].lower()

    def test_run_python_reads_back_written_file(self, tmp_path):
        """write_file -> run_python round-trip proves the tool threads
        ``ctx.workspace_dir`` into the sandbox copy-in."""
        ctx = self._ctx_with_workspace(tmp_path)
        written = dispatch(
            _call("write_file", path="data.txt", content="PAYLOAD"),
            ctx,
        )
        assert written.ok, written.payload
        result = dispatch(
            _call(
                "run_python",
                code=(
                    "from pathlib import Path\n"
                    "print(f\"GOT={Path('workspace/data.txt').read_text()}\")\n"
                ),
            ),
            ctx,
        )
        assert result.ok, result.payload
        assert "GOT=PAYLOAD" in result.payload["stdout"]


# ---------------------------------------------------------------------------
# Terminal calls
# ---------------------------------------------------------------------------


class TestDoneStop:
    def test_done_sets_flag(self, tmp_path):
        ctx = _ctx(tmp_path)
        result = dispatch(_call("done", reason="emitted 8 candidates"), ctx)
        assert result.ok
        assert ctx.done is True
        assert ctx.stop_run is False
        assert ctx.done_reason == "emitted 8 candidates"

    def test_stop_run_writes_stop_file(self, tmp_path):
        ctx = _ctx(tmp_path)
        result = dispatch(_call("stop_run", reason="goal achieved"), ctx)
        assert result.ok
        assert ctx.done is True
        assert ctx.stop_run is True
        assert (ctx.run_dir / "STOP").exists()
        assert "goal achieved" in (ctx.run_dir / "STOP").read_text()


def test_mixed_candidate_writers_preserve_contents_and_attribution(
    tmp_path, monkeypatch
):
    ctx = _ctx(tmp_path)

    def boundary(value):
        return {
            "r_cos": [[0.0, 1.0, value]],
            "z_sin": [[0.0, 0.0, 0.0]],
            "n_field_periods": 3,
            "is_stellarator_symmetric": True,
        }

    def result(values, tags):
        return SandboxResult(
            candidates=[
                CandidateBundle.of(
                    boundary=boundary(value),
                    metadata={"source_file": f"candidate_{i}.json"},
                )
                for i, value in enumerate(values)
            ],
            strategy_files=[],
            operator_family_assignments={
                f"candidate_{i}.json": tag for i, tag in tags.items()
            },
            stdout_tail="",
        )

    outputs = iter([result([0.1, 0.2], {0: "first", 1: "second"}), result([0.3], {})])
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed", lambda *a, **kw: next(outputs)
    )
    first = dispatch(_call("run_python", code="pass"), ctx)
    second = dispatch(_call("run_python", code="pass"), ctx)
    assert first.ok and second.ok
    assert first.payload["candidates_written"] == [
        "candidate_0.json",
        "candidate_1.json",
    ]
    assert second.payload["candidates_written"] == ["candidate_2.json"]
    assert [
        json.loads(p.read_text())["r_cos"][0][2] for p in ctx.candidates_written
    ] == [0.1, 0.2, 0.3]
    assert (ctx.staging_dir / "candidate_0.operator_family").read_text() == "first"
    assert (ctx.staging_dir / "candidate_1.operator_family").read_text() == "second"
    assert not (ctx.staging_dir / "candidate_2.operator_family").exists()

    # Explicit names are intentional edits, and must invalidate old attribution.
    edit = dispatch(
        _call("write_candidate", filename="candidate_1.json", boundary=boundary(0.4)),
        ctx,
    )
    assert edit.ok
    assert len(ctx.candidates_written) == 3
    assert json.loads(ctx.candidates_written[1].read_text())["r_cos"][0][2] == 0.4
    assert not (ctx.staging_dir / "candidate_1.operator_family").exists()


def test_run_python_skips_sparse_named_candidates_and_orphan_sidecars(
    tmp_path, monkeypatch
):
    ctx = _ctx(tmp_path)
    boundary = {
        "r_cos": [[1.0]],
        "z_sin": [[0.0]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
    named = dispatch(
        _call("write_candidate", filename="candidate_1.json", boundary=boundary), ctx
    )
    assert named.ok
    (ctx.staging_dir / "candidate_0.operator_family").write_text("reserved")
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed",
        lambda *a, **kw: SandboxResult(
            candidates=[
                CandidateBundle.of(
                    boundary=boundary, metadata={"source_file": "candidate_0.json"}
                )
            ],
            strategy_files=[],
            operator_family_assignments={},
            stdout_tail="",
        ),
    )
    generated = dispatch(_call("run_python", code="pass"), ctx)
    assert generated.ok
    assert generated.payload["candidates_written"] == ["candidate_2.json"]
    assert (ctx.staging_dir / "candidate_0.operator_family").read_text() == "reserved"
    assert not (ctx.staging_dir / "candidate_2.operator_family").exists()


def test_run_python_without_source_metadata_writes_untagged_candidate(
    tmp_path, monkeypatch
):
    ctx = _ctx(tmp_path)
    boundary = {
        "r_cos": [[1.0]],
        "z_sin": [[0.0]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed",
        lambda *a, **kw: SandboxResult(
            candidates=[CandidateBundle.of(boundary, {})],
            strategy_files=[],
            operator_family_assignments={},
            stdout_tail="",
        ),
    )
    result = dispatch(_call("run_python", code="pass"), ctx)
    assert result.ok, result.payload
    assert result.payload["candidates_written"] == ["candidate_0.json"]
    assert json.loads(ctx.candidates_written[0].read_text()) == boundary
    assert not ctx.candidates_written[0].with_suffix(".operator_family").exists()
