from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest

from ai_scientist.memory.schema import configure_writable_connection, init_db
from harness.archive_proxima import compatible_strategy_sha
from harness.beliefs import FeasibilityBucket
from harness.distill import _lineage_summary_facts, _strategy_summary_facts
from harness.governor import import_priors_from_compatible_run_dbs
from harness.promote import (
    _summarize_vmec_results,
    attribute_rewards,
    compute_strategy_sha,
    prepare_cycle_surprises,
    promote_atomic,
    sweep_strategies,
)
from harness.sandbox import _collect_and_validate
from harness.strategy_evidence import (
    collect_cycle_candidate_measurements,
    collect_cycle_strategy_evidence,
)
from harness.strategy_selection import select_lineages_for_parallel
from harness.tools import ToolCall, ToolContext, dispatch

_TEXT = "---\nsummary: shared strategy\nparents: []\n---\nExact rationale.\n"


def _experiment(conn: sqlite3.Connection, revision: str) -> int:
    cursor = conn.execute(
        """INSERT INTO experiments
        (started_at, config_json, git_sha, constellaration_sha)
        VALUES ('2026-11-18', '{}', 'git', ?)""",
        (revision,),
    )
    assert cursor.lastrowid is not None
    return int(cursor.lastrowid)


def _strategy(
    conn: sqlite3.Connection, staging: Path, experiment_id: int, text: str = _TEXT
) -> str:
    directory = staging / "strategies"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{compute_strategy_sha(text)}.md").write_text(text)
    return sweep_strategies(conn, staging, experiment_id).inserted[0]


def _candidate(
    conn: sqlite3.Connection,
    experiment_id: int,
    sha: str,
    *,
    objective: float | None = 10.0,
    feasible: bool = True,
    measured: bool = True,
    cycle: int = 1,
) -> int:
    cursor = conn.execute(
        """INSERT INTO candidates
        (experiment_id, problem, params_json, seed, status, design_hash,
         operator_family, cycle_id)
        VALUES (?, 'p2', '{}', 0, 'pending', 'hash', ?, ?)""",
        (experiment_id, sha, cycle),
    )
    assert cursor.lastrowid is not None
    candidate_id = int(cursor.lastrowid)
    if measured:
        conn.execute(
            """INSERT INTO metrics
            (candidate_id, raw_json, feasibility, objective, is_feasible,
             objective_value) VALUES (?, '{}', ?, ?, ?, ?)""",
            (candidate_id, 0.0 if feasible else 1.0, objective, feasible, objective),
        )
    return candidate_id


def test_identical_text_learns_and_selects_independently(harness_db, tmp_path):
    conn = harness_db
    other = _experiment(conn, "solver-b")
    first = _strategy(conn, tmp_path / "a", 1)
    second = _strategy(conn, tmp_path / "b", other)
    assert first == compute_strategy_sha(_TEXT)
    assert len(second) == 12 and int(second, 16) >= 0 and second != first
    assert compatible_strategy_sha(conn, first, "solver-b") == second
    _candidate(conn, 1, first, objective=10.0)
    _candidate(conn, other, first, objective=2.0)
    attribute_rewards(conn, 1, 1)
    attribute_rewards(conn, 1, other)
    assert tuple(
        conn.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (first,)
        ).fetchone()
    ) == (10.0, 1)
    assert tuple(
        conn.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (second,)
        ).fetchone()
    ) == (2.0, 1)
    for experiment_id, revision, expected in (
        (1, "const_sha", first),
        (other, "solver-b", second),
    ):
        assert select_lineages_for_parallel(
            conn, experiment_id=experiment_id, constellaration_sha=revision, k=1
        ) == [expected]
        facts = _strategy_summary_facts(conn, expected)
        assert facts.candidate_count == 1
        assert facts.best_objective == (10.0 if experiment_id == 1 else 2.0)


def test_second_solver_child_resolves_content_parent(harness_db, tmp_path):
    conn = harness_db
    other = _experiment(conn, "solver-b")
    content = _strategy(conn, tmp_path / "a", 1)
    alias = _strategy(conn, tmp_path / "b", other)
    text = f'---\nsummary: child\nparents: ["{content}"]\n---\nChild.\n'
    child = _strategy(conn, tmp_path / "child", other, text)
    assert tuple(
        conn.execute("SELECT parent_sha, child_sha FROM strategy_edges").fetchone()
    ) == (alias, child)


def test_second_solver_roundtrip_through_sidecar_tools_and_promotion(
    harness_db, tmp_path, monkeypatch
):
    conn = harness_db
    other = _experiment(conn, "solver-b")
    _strategy(conn, tmp_path / "a", 1)
    run_dir = tmp_path / "run"
    alias = _strategy(conn, run_dir, other)
    _candidate(conn, other, alias, objective=2.0)
    attribute_rewards(conn, 1, other)
    selected = select_lineages_for_parallel(
        conn, experiment_id=other, constellaration_sha="solver-b", k=1
    )[0]
    assert selected == alias

    wrapper = tmp_path / "sandbox"
    staging = wrapper / "staging"
    parents = staging / "parents"
    parents.mkdir(parents=True)
    before = set(wrapper.rglob("*"))
    (staging / "strategies").mkdir()
    text = f'---\nsummary: child\nparents: ["{selected}"]\n---\nChild.\n'
    (staging / "strategies" / "authored.md").write_text(text)
    boundary = {
        "r_cos": [[0.0, 1.0, 0.0]],
        "z_sin": [[0.0, 0.0, 0.0]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
    (staging / "candidate_0.json").write_text(json.dumps(boundary))
    (staging / "candidate_0.operator_family").write_text("authored")
    result = _collect_and_validate(
        staging, parents, {}, wrapper, before, 1, stdout_tail=""
    )
    monkeypatch.setattr(
        "harness.tools.execute_sandboxed", lambda *args, **kwargs: result
    )
    cycle_staging = run_dir / "staging"
    cycle_staging.mkdir()
    ctx = ToolContext(
        run_dir=run_dir,
        staging_dir=cycle_staging,
        db_path=Path(conn.execute("PRAGMA database_list").fetchone()[2]),
        constellaration_sha="solver-b",
    )
    tool = dispatch(
        ToolCall(id="script", name="run_python", args={"code": "pass"}), ctx
    )
    assert tool.ok
    promoted = promote_atomic(
        conn=conn,
        staging_dir=cycle_staging,
        run_dir=run_dir,
        experiment_id=other,
        problem="p2",
        cycle_id=2,
        model="test",
    )
    assert promoted.sweep_inserted == (compute_strategy_sha(text),)
    candidate = promoted.inserted_ids[0]
    conn.execute(
        """INSERT INTO metrics
        (candidate_id, raw_json, feasibility, objective, is_feasible, objective_value)
        VALUES (?, '{}', 0, 3, 1, 3)""",
        (candidate,),
    )
    attribute_rewards(conn, 2, other)
    conn.commit()
    expanded = dispatch(
        ToolCall(id="expand", name="expand_strategy", args={"sha": alias}), ctx
    )
    assert expanded.ok and compute_strategy_sha(text) in expanded.payload["markdown"]
    assert (
        conn.execute(
            "SELECT parent_sha FROM strategy_edges WHERE child_sha = ?",
            (compute_strategy_sha(text),),
        ).fetchone()[0]
        == alias
    )


def test_incompatible_parent_without_local_strategy_is_rejected(harness_db, tmp_path):
    conn = harness_db
    other = _experiment(conn, "solver-b")
    parent = _strategy(conn, tmp_path / "a", 1)
    staging = tmp_path / "child"
    (staging / "strategies").mkdir(parents=True)
    (staging / "strategies" / "child.md").write_text(
        f'---\nsummary: child\nparents: ["{parent}"]\n---\nChild.\n'
    )
    result = sweep_strategies(conn, staging, other)
    assert not result.inserted
    assert "compatible archive" in result.skipped[0][1]
    _candidate(conn, other, parent)
    attribute_rewards(conn, 1, other)
    assert conn.execute("SELECT visits FROM strategies").fetchone()[0] == 0


def test_selection_checks_experiment_solver_identity(harness_db):
    with pytest.raises(ValueError, match="experiment's solver"):
        select_lineages_for_parallel(
            harness_db, experiment_id=1, constellaration_sha="other-solver", k=1
        )


class _Guide:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def feasibility_bucket(self, prompt: str) -> FeasibilityBucket:
        self.prompts.append(prompt)
        return "lt_10" if len(self.prompts) % 2 else "gt_50"


def test_partial_cycle_uses_evaluated_subset_and_exact_alias_rationale(
    harness_db, tmp_path
):
    conn = harness_db
    other = _experiment(conn, "solver-b")
    content = _strategy(conn, tmp_path / "a", 1)
    run_dir = tmp_path / "b"
    alias = _strategy(conn, run_dir, other)
    _candidate(conn, other, content, objective=2.0)
    _candidate(conn, other, content, measured=False)
    conn.commit()
    guide = _Guide()
    prepared = asyncio.run(
        prepare_cycle_surprises(
            conn, 1, other, guide, repo_root=tmp_path, run_dir=run_dir, n_samples=1
        )
    )
    assert not conn.in_transaction
    assert prepared[0][0] == alias and prepared[0][1] > 0
    assert _TEXT in guide.prompts[0]
    assert "feasible: 1/1 evaluated" in guide.prompts[1]
    assert "awaiting results: 1" in guide.prompts[1]
    attribute_rewards(conn, 1, other)
    evidence = collect_cycle_strategy_evidence(conn, experiment_id=other, cycle_id=1)
    assert len(evidence) == 1 and evidence[0].feasible_count == 1
    facts = _lineage_summary_facts(conn, "solver-b", alias)
    assert facts.feasible_hits == 1 and facts.feasible_misses == 0
    _candidate(conn, other, alias, measured=False, cycle=2)
    conn.commit()
    pending = asyncio.run(
        prepare_cycle_surprises(
            conn, 2, other, guide, repo_root=tmp_path, run_dir=run_dir, n_samples=1
        )
    )
    assert pending == () and len(guide.prompts) == 2
    attribute_rewards(conn, 2, other)
    assert (
        conn.execute(
            "SELECT visits FROM strategies WHERE sha = ?", (alias,)
        ).fetchone()[0]
        == 1
    )


def test_failed_measured_result_is_a_miss_and_pending_is_unknown(harness_db, tmp_path):
    sha = _strategy(harness_db, tmp_path / "run", 1)
    _candidate(harness_db, 1, sha, objective=None, feasible=False)
    _candidate(harness_db, 1, sha, measured=False)
    attribute_rewards(harness_db, 1, 1)
    facts = _lineage_summary_facts(harness_db, "const_sha", sha)
    assert facts.feasible_hits == 0 and facts.feasible_misses == 1
    assert "feasible: 0/1 evaluated" in _summarize_vmec_results(
        sha,
        1,
        collect_cycle_candidate_measurements(harness_db, experiment_id=1, cycle_id=1),
    )
    assert harness_db.execute("SELECT visits FROM strategies").fetchone()[0] == 1


def test_summaries_exclude_historical_incompatible_candidate_tags(harness_db, tmp_path):
    conn = harness_db
    other = _experiment(conn, "solver-b")
    sha = _strategy(conn, tmp_path / "run", 1)
    _candidate(conn, 1, sha, objective=10.0)
    _candidate(conn, other, sha, objective=99.0, feasible=False)
    _candidate(conn, 1, sha, measured=False)
    strategy = _strategy_summary_facts(conn, sha)
    lineage = _lineage_summary_facts(conn, "const_sha", sha)
    assert strategy.candidate_count == 2 and strategy.best_objective == 10.0
    assert lineage.feasible_hits == 1 and lineage.feasible_misses == 0


def _open_db(path: Path) -> sqlite3.Connection:
    init_db(path)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    return conn


@pytest.mark.parametrize("first_revision", ["solver-a", "solver-b"])
def test_cross_database_import_rekeys_content_and_edges_in_either_order(
    tmp_path, first_revision
):
    other_revision = "solver-b" if first_revision == "solver-a" else "solver-a"
    local = _open_db(tmp_path / "local.sqlite")
    source = _open_db(tmp_path / "source.sqlite")
    try:
        local_exp = _experiment(local, first_revision)
        source_exp = _experiment(source, other_revision)
        first = _strategy(local, tmp_path / "local", local_exp)
        shared = _strategy(source, tmp_path / "source", source_exp)
        child = _strategy(
            source,
            tmp_path / "child",
            source_exp,
            f'---\nsummary: child\nparents: ["{shared}"]\n---\nChild.\n',
        )
        _candidate(source, source_exp, shared, objective=2.0)
        attribute_rewards(source, 1, source_exp)
        source.execute(
            """UPDATE strategies SET summary_md = ?, summary_at_version = 0
            WHERE sha = ?""",
            (f"[strategy:{child}] [strategy:{shared}] child prose", child),
        )
        local.commit()
        source.commit()
        result = import_priors_from_compatible_run_dbs(
            local, str(tmp_path / "source.sqlite"), other_revision
        )
        assert result.strategies == 2 and result.edges == 1
        alias = compatible_strategy_sha(local, shared, other_revision)
        assert alias is not None and alias != first
        assert tuple(
            local.execute("SELECT parent_sha, child_sha FROM strategy_edges").fetchone()
        ) == (alias, child)
        assert (
            local.execute(
                "SELECT reward_ema FROM strategies WHERE sha = ?", (alias,)
            ).fetchone()[0]
            == 2.0
        )
        assert (
            source.execute(
                "SELECT summary_md FROM strategies WHERE sha = ?", (child,)
            ).fetchone()[0]
            is not None
        )
        assert (
            local.execute(
                "SELECT summary_md FROM strategies WHERE sha = ?", (child,)
            ).fetchone()[0]
            is None
        )
        local.commit()
        # The source uses the opposite first key. Importing back resolves content,
        # so a scoped key never becomes a duplicate of its own portable text.
        repeat = import_priors_from_compatible_run_dbs(
            source, str(tmp_path / "local.sqlite"), other_revision
        )
        assert repeat.strategies == 0
        assert source.execute("SELECT COUNT(*) FROM strategies").fetchone()[0] == 2
    finally:
        local.close()
        source.close()


def test_additive_schema_upgrade_preserves_existing_strategy_key(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = _open_db(path)
    eid = _experiment(conn, "solver-a")
    sha = _strategy(conn, tmp_path / "run", eid)
    conn.commit()
    conn.execute("ALTER TABLE strategies DROP COLUMN content_sha")
    conn.close()
    init_db(path)
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("SELECT sha, content_sha FROM strategies").fetchone() == (
            sha,
            None,
        )
        assert compatible_strategy_sha(conn, sha, "solver-a") == sha
    finally:
        conn.close()


def test_cycle_attribution_uses_latest_measurement_per_candidate(harness_db, tmp_path):
    conn = harness_db
    sha = _strategy(conn, tmp_path / "run", 1)
    candidate = _candidate(conn, 1, sha, objective=99.0)
    conn.execute(
        """INSERT INTO metrics
        (candidate_id, raw_json, feasibility, objective, is_feasible, objective_value)
        VALUES (?, '{"error":"latest failure"}', 2, NULL, 0, NULL)""",
        (candidate,),
    )
    _candidate(conn, 1, sha, measured=False)
    evidence = collect_cycle_strategy_evidence(conn, experiment_id=1, cycle_id=1)
    assert len(evidence) == 1
    assert evidence[0].best_objective is None
    assert evidence[0].feasible_count == 0
    assert evidence[0].best_feasibility_distance == 2.0
    summary = _summarize_vmec_results(
        sha, 1, collect_cycle_candidate_measurements(conn, experiment_id=1, cycle_id=1)
    )
    assert "candidates emitted: 2" in summary
    assert "feasible: 0/1 evaluated" in summary
    assert "awaiting results: 1" in summary
    assert "latest failure" in summary
    attribute_rewards(conn, 1, 1)
    assert tuple(
        conn.execute("SELECT reward_ema, visits FROM strategies").fetchone()
    ) == (None, 1)


def test_explicit_problem_excludes_foreign_candidates_without_rebinding(
    harness_db, tmp_path
):
    conn = harness_db
    conn.execute('UPDATE experiments SET config_json = \'{"problem":"p2"}\'')
    sha = _strategy(conn, tmp_path / "run", 1)
    _candidate(conn, 1, sha, objective=2.0)
    excluded = _candidate(conn, 1, sha, objective=98.0)
    conn.execute("UPDATE candidates SET problem = 'p1' WHERE id = ?", (excluded,))
    foreign = _candidate(conn, 1, "foreign-content", objective=99.0)
    conn.execute("UPDATE candidates SET problem = 'p1' WHERE id = ?", (foreign,))
    attribute_rewards(conn, 1, 1)
    assert conn.execute("SELECT reward_ema FROM strategies").fetchone()[0] == 2.0
    assert (
        conn.execute(
            "SELECT operator_family FROM candidates WHERE id = ?", (foreign,)
        ).fetchone()[0]
        == "foreign-content"
    )
    assert "candidates emitted: 1" in _summarize_vmec_results(
        sha, 1, collect_cycle_candidate_measurements(conn, experiment_id=1, cycle_id=1)
    )


def test_mixed_legacy_experiment_has_no_measurement_authority(harness_db, tmp_path):
    conn = harness_db
    sha = _strategy(conn, tmp_path / "run", 1)
    _candidate(conn, 1, sha)
    foreign = _candidate(conn, 1, sha, cycle=2)
    conn.execute("UPDATE candidates SET problem = 'p1' WHERE id = ?", (foreign,))
    assert collect_cycle_strategy_evidence(conn, experiment_id=1, cycle_id=1) == ()
    guide = _Guide()
    assert (
        asyncio.run(
            prepare_cycle_surprises(
                conn, 1, 1, guide, repo_root=tmp_path, run_dir=tmp_path, n_samples=1
            )
        )
        == ()
    )
    attribute_rewards(conn, 1, 1)
    assert conn.execute("SELECT visits FROM strategies").fetchone()[0] == 0
    assert not guide.prompts
    explicit = collect_cycle_strategy_evidence(
        conn, experiment_id=1, cycle_id=1, problem="p2"
    )
    assert len(explicit) == 1 and explicit[0].best_objective == 10.0
    attribute_rewards(conn, 1, 1, problem="p2")
    assert conn.execute("SELECT visits FROM strategies").fetchone()[0] == 1


def test_latest_success_replaces_failure_in_reward_and_surprise(harness_db, tmp_path):
    conn = harness_db
    sha = _strategy(conn, tmp_path / "run", 1)
    candidate = _candidate(conn, 1, sha, objective=None, feasible=False)
    conn.execute('UPDATE metrics SET raw_json = \'{"error":"stale failure"}\'')
    conn.execute(
        """INSERT INTO metrics
        (candidate_id, raw_json, feasibility, objective, is_feasible, objective_value)
        VALUES (?, '{"violations":{"qi":0.25}}', 0, 3, 1, 3)""",
        (candidate,),
    )
    evidence = collect_cycle_strategy_evidence(conn, experiment_id=1, cycle_id=1)[0]
    assert evidence.best_objective == 3.0
    assert evidence.feasible_count == 1
    assert evidence.constraint_overshoots["qi"].n_violating == 1
    guide = _Guide()
    prepared = asyncio.run(
        prepare_cycle_surprises(
            conn, 1, 1, guide, repo_root=tmp_path, run_dir=tmp_path, n_samples=1
        )
    )
    assert len(prepared) == 1
    assert "feasible: 1/1 evaluated" in guide.prompts[1]
    assert "mean objective_value=3.0000" in guide.prompts[1]
    assert "stale failure" not in guide.prompts[1]
    attribute_rewards(conn, 1, 1)
    assert tuple(
        conn.execute("SELECT reward_ema, feasible_count FROM strategies").fetchone()
    ) == (3.0, 1)


def test_caller_problem_prevents_legacy_foreign_only_inference(harness_db, tmp_path):
    conn = harness_db
    sha = _strategy(conn, tmp_path / "run", 1)
    _candidate(conn, 1, sha)
    assert (
        collect_cycle_strategy_evidence(conn, experiment_id=1, cycle_id=1, problem="p1")
        == ()
    )
    attribute_rewards(conn, 1, 1, problem="p1")
    assert conn.execute("SELECT visits FROM strategies").fetchone()[0] == 0
    guide = _Guide()
    assert (
        asyncio.run(
            prepare_cycle_surprises(
                conn,
                1,
                1,
                guide,
                repo_root=tmp_path,
                run_dir=tmp_path,
                n_samples=1,
                problem="p1",
            )
        )
        == ()
    )
    assert not guide.prompts


def test_conflicting_problem_authorities_are_rejected(harness_db):
    harness_db.execute('UPDATE experiments SET config_json = \'{"problem":"p2"}\'')
    with pytest.raises(ValueError, match="evidence problem differs"):
        collect_cycle_strategy_evidence(
            harness_db, experiment_id=1, cycle_id=1, problem="p1"
        )
