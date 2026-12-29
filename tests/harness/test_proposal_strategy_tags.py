"""Recoverable strategy admission before publishing a proposal batch."""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import replace

import pytest

from ai_scientist.memory.schema import init_db
from harness.promote import compute_strategy_sha
from harness.sandbox import SandboxResult
from harness.strategy_config import StrategyArchiveConfig
from harness.tools import ToolCall, ToolContext, dispatch
from harness.types import CandidateBundle

BOUNDARY = {
    "r_cos": [[1.0]],
    "z_sin": [[0.0]],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}
MARKDOWN = (
    "---\nsummary: Narrow the cross section\nparents: []\n---\nA test rationale.\n"
)


def context(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    staging = run / "staging"
    staging.mkdir()
    db = run / "wm.sqlite"
    init_db(db)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO experiments (started_at, config_json, git_sha, constellaration_sha) "
            "VALUES ('fixture', ?, 'fixture', 'solver')",
            (json.dumps({"problem": "p1"}),),
        )
    ctx = ToolContext(
        run_dir=run,
        staging_dir=staging,
        db_path=db,
        experiment_id=1,
        strategy_archive=StrategyArchiveConfig(),
        require_strategy_tags=True,
    )
    return ctx


def output(tags, files=()):
    return SandboxResult(
        candidates=[
            CandidateBundle.of(BOUNDARY, {"source_file": f"candidate_{i}.json"})
            for i in range(len(tags))
        ],
        strategy_files=list(files),
        operator_family_assignments={
            f"candidate_{i}.json": tag for i, tag in enumerate(tags) if tag is not None
        },
        stdout_tail="",
    )


def run(ctx):
    return dispatch(ToolCall("test", "run_python", {"code": "pass"}), ctx)


def test_batch_rejection_is_atomic_and_retryable(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    sha = compute_strategy_sha(MARKDOWN)
    outputs = iter(
        [
            output([sha, None], [(f"{sha}.md", MARKDOWN)]),
            output([sha, sha], [(f"{sha}.md", MARKDOWN)]),
        ]
    )
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed", lambda *a, **kw: next(outputs)
    )
    rejected = run(ctx)
    assert not rejected.ok
    assert rejected.payload["proposal_tag_rejected"] is True
    assert "candidate_1.json" in rejected.payload["error"]
    assert "operator_family" in rejected.payload["error"]
    assert "retry" in rejected.payload["error"].lower()
    assert not ctx.candidates_written
    assert not list(ctx.staging_dir.glob("candidate_*"))
    assert not (ctx.staging_dir / "strategies").exists()
    assert run(ctx).ok
    assert len(ctx.candidates_written) == 2


@pytest.mark.parametrize(
    "markdown",
    ["missing frontmatter", MARKDOWN.replace("parents: []", "parents: [missing]")],
)
def test_local_strategy_must_survive_archive_sweep(tmp_path, monkeypatch, markdown):
    ctx = context(tmp_path)
    sha = compute_strategy_sha(markdown)
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed",
        lambda *a, **kw: output([sha], [(f"{sha}.md", markdown)]),
    )
    result = run(ctx)
    assert not result.ok
    assert not ctx.candidates_written


def test_prior_staging_strategy_can_be_reused(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    sha = compute_strategy_sha(MARKDOWN)
    directory = ctx.staging_dir / "strategies"
    directory.mkdir()
    (directory / f"{sha}.md").write_text(MARKDOWN)
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed", lambda *a, **kw: output([sha])
    )
    assert run(ctx).ok


def test_bad_batch_preserves_prior_staging_and_never_invents_identity(
    tmp_path, monkeypatch
):
    ctx = context(tmp_path)
    sha = compute_strategy_sha(MARKDOWN)
    outputs = iter(
        [
            output([sha], [(f"{sha}.md", MARKDOWN)]),
            output(["invented"]),
            SandboxResult(
                candidates=[CandidateBundle.of(BOUNDARY, {})],
                strategy_files=[],
                operator_family_assignments={},
                stdout_tail="",
            ),
        ]
    )
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed", lambda *a, **kw: next(outputs)
    )
    assert run(ctx).ok
    previous = {
        path.relative_to(ctx.staging_dir): path.read_bytes()
        for path in ctx.staging_dir.rglob("*")
        if path.is_file()
    }
    for _ in range(2):
        result = run(ctx)
        assert not result.ok
        assert result.payload["proposal_tag_rejected"] is True
        assert {
            path.relative_to(ctx.staging_dir): path.read_bytes()
            for path in ctx.staging_dir.rglob("*")
            if path.is_file()
        } == previous
    assert len(ctx.candidates_written) == 1


@pytest.mark.parametrize("compatible", [True, False])
def test_archive_strategy_requires_compatible_runtime(
    tmp_path, monkeypatch, compatible
):
    ctx = context(tmp_path)
    with sqlite3.connect(ctx.db_path) as conn:
        conn.execute(
            "INSERT INTO experiments (started_at, config_json, git_sha, constellaration_sha) VALUES ('fixture', ?, 'fixture', ?)",
            (json.dumps({"problem": "p1"}), "solver" if compatible else "other-solver"),
        )
        conn.execute(
            "INSERT INTO strategies (sha, experiment_id, summary, kind, provenance, created_at) VALUES ('archived', 2, 'fixture', 'novel', 'agent_authored', 'fixture')"
        )
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed", lambda *a, **kw: output(["archived"])
    )
    result = run(ctx)
    assert result.ok == compatible
    assert bool(ctx.candidates_written) == compatible


def test_bad_tag_does_not_record_qualified_receipt(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    ctx.qualified_design_inputs = True
    parent = "a" * 64

    @contextmanager
    def parents(*args):
        yield ctx.staging_dir

    monkeypatch.setattr("harness.tools._proposal_parent_inputs", parents)
    candidate = CandidateBundle.of(
        BOUNDARY, {"source_file": "candidate_0.json", "parent_design_hashes": [parent]}
    )
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed",
        lambda *a, **kw: SandboxResult(
            candidates=[candidate],
            strategy_files=[],
            operator_family_assignments={},
            stdout_tail="",
        ),
    )
    result = dispatch(
        ToolCall(
            "test", "run_python", {"code": "pass", "parent_design_hashes": [parent]}
        ),
        ctx,
    )
    assert not result.ok
    assert not (ctx.run_dir / "qualified_proposals").exists()
    assert not ctx.candidates_written


@pytest.mark.parametrize("field", ["enabled", "promote_strategies_post_cycle"])
def test_local_tags_require_strategy_sweep(tmp_path, monkeypatch, field):
    ctx = context(tmp_path)
    ctx.strategy_archive = replace(StrategyArchiveConfig(), **{field: False})
    sha = compute_strategy_sha(MARKDOWN)
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed",
        lambda *a, **kw: output([sha], [(f"{sha}.md", MARKDOWN)]),
    )
    result = run(ctx)
    assert not result.ok
    assert not ctx.candidates_written


def test_read_only_archive_requires_reusing_the_saved_tag(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    ctx.strategy_archive = StrategyArchiveConfig(promote_strategies_post_cycle=False)
    sha = compute_strategy_sha(MARKDOWN)
    with sqlite3.connect(ctx.db_path) as conn:
        conn.execute(
            "INSERT INTO strategies (sha, experiment_id, summary, kind, provenance, created_at) "
            "VALUES (?, 1, 'saved strategy', 'novel', 'agent_authored', 'fixture')",
            (sha,),
        )
    declaration = [(f"{sha}.md", MARKDOWN)]
    outputs = iter([output([sha], declaration), output([sha]), output([], declaration)])
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed", lambda *a, **kw: next(outputs)
    )
    assert not run(ctx).ok
    assert run(ctx).ok
    assert not run(ctx).ok
    assert len(ctx.candidates_written) == 1
    assert not (ctx.staging_dir / "strategies").exists()


@pytest.mark.parametrize(
    "tool", ["write_candidate", "refine_with_alm_ngopt", "write_file"]
)
def test_qualified_input_rejection_keeps_precedence(tmp_path, tool):
    ctx = context(tmp_path)
    ctx.qualified_design_inputs = True
    result = dispatch(ToolCall("test", tool, {}), ctx)
    assert not result.ok
    assert "unavailable in a qualified design trial" in result.payload["error"]
    assert "proposal_tag_rejected" not in result.payload


def test_direct_write_validates_tag_before_replacing_candidate(tmp_path):
    ctx = context(tmp_path)
    sha = compute_strategy_sha(MARKDOWN)
    strategies = ctx.staging_dir / "strategies"
    strategies.mkdir()
    (strategies / f"{sha}.md").write_text(MARKDOWN)
    args = {"filename": "candidate_0.json", "boundary": BOUNDARY}
    assert dispatch(
        ToolCall("test", "write_candidate", {**args, "operator_family": sha}), ctx
    ).ok
    (candidate,) = ctx.candidates_written
    previous = candidate.read_bytes()
    for edit in ({}, {"operator_family": "unknown"}, {"operator_family": []}):
        result = dispatch(
            ToolCall(
                "test",
                "write_candidate",
                {
                    **args,
                    "boundary": {**BOUNDARY, "n_field_periods": 4},
                    **edit,
                },
            ),
            ctx,
        )
        assert not result.ok and result.payload["proposal_tag_rejected"]
        assert candidate.read_bytes() == previous
        assert candidate.with_suffix(".operator_family").read_text() == sha


def test_refiner_cannot_spend_evaluations_without_strategy_authoring(tmp_path):
    ctx = context(tmp_path)
    ctx.strategy_archive = StrategyArchiveConfig(promote_strategies_post_cycle=False)
    result = dispatch(
        ToolCall("test", "refine_with_alm_ngopt", {"boundary_sha": "saved"}), ctx
    )
    assert not result.ok and result.payload["proposal_tag_rejected"]
    assert not any(ctx.alm_refine_calls.values())
    assert not ctx.candidates_written
