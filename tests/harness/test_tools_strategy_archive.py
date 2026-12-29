from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from ai_scientist.memory.schema import configure_writable_connection, init_db
from harness.archive_proxima import experiment_compatibility
from harness.tools import ToolCall, ToolContext, dispatch


def _call(name: str, **args) -> ToolCall:
    return ToolCall(id="c-test", name=name, args=args)


def _ctx(tmp_path: Path, *, prior_runs_glob: str | None = None) -> ToolContext:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    staging = run_dir / "staging"
    staging.mkdir()
    db = run_dir / "wm.sqlite"
    init_db(db)
    return ToolContext(
        run_dir=run_dir,
        staging_dir=staging,
        db_path=db,
        prior_runs_glob=prior_runs_glob,
    )


def _seed_strategy(ctx: ToolContext) -> None:
    conn = sqlite3.connect(ctx.db_path)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    try:
        exp = conn.execute(
            """
            INSERT INTO experiments
                (started_at, config_json, git_sha, constellaration_sha, notes)
            VALUES ('2026-05-21T00:00:00Z', '{}', 'git', 'cs-main', NULL)
            """
        )
        assert exp.lastrowid is not None
        experiment_id = int(exp.lastrowid)
        for sha, summary in (
            ("parent001", "parent summary"),
            ("strategy001", "child summary"),
            ("child001", "child node"),
        ):
            conn.execute(
                """
                INSERT INTO strategies
                    (sha, experiment_id, summary, kind, provenance,
                     summary_md, visits, created_at)
                VALUES (?, ?, ?, 'novel', 'agent_authored', ?, 1,
                        '2026-05-21T00:00:00Z')
                """,
                (sha, experiment_id, summary, f"[strategy:{sha}]\n{summary} prose"),
            )
        conn.execute(
            "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
            ("parent001", "strategy001"),
        )
        conn.execute(
            "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
            ("strategy001", "child001"),
        )
        candidate = conn.execute(
            """
            INSERT INTO candidates
                (experiment_id, problem, params_json, seed, status, design_hash,
                 operator_family, cycle_id)
            VALUES (?, 'p1', ?, 0, 'evaluated', 'hash', 'strategy001', 0)
            """,
            (experiment_id, json.dumps({"n_field_periods": 3})),
        )
        assert candidate.lastrowid is not None
        conn.execute(
            """
            INSERT INTO metrics
                (candidate_id, raw_json, feasibility, objective,
                 is_feasible, objective_value)
            VALUES (?, ?, 0.2, 1.0, 0, -1.0)
            """,
            (
                int(candidate.lastrowid),
                json.dumps({"metrics": {"max_elongation": 2.25}}),
            ),
        )
        conn.execute(
            """
            INSERT INTO strategy_lineage_summaries
                (constellaration_sha, root_sha, summary_md, member_count,
                 best_violation, terminal_state, generated_at, evidence_version)
            VALUES ('cs-main', 'parent001',
                    '[strategy:parent001] [strategy:strategy001] lineage plateaued on coils',
                    2, 0.2, 'terminal_quiet',
                    '2026-05-21T00:00:00Z', 2)
            """
        )
        conn.execute(
            """
            INSERT INTO strategy_search_docs
                (doc_key, kind, constellaration_sha, sha, summary)
            VALUES
                ('strategy:cs-main:strategy001', 'strategy', 'cs-main',
                 'strategy001', 'compact ellipse refinement improved elongation'),
                ('lineage:cs-main:parent001', 'lineage', 'cs-main',
                 'parent001', 'lineage plateaued on coils')
            """
        )
        conn.commit()
    finally:
        conn.close()


def _extend_chain(
    ctx: ToolContext, parent_sha: str, child_shas: tuple[str, ...]
) -> None:
    conn = sqlite3.connect(ctx.db_path)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    try:
        experiment_id = int(
            conn.execute(
                "SELECT id FROM experiments ORDER BY id DESC LIMIT 1"
            ).fetchone()["id"]
        )
        previous = parent_sha
        for sha in child_shas:
            conn.execute(
                """
                INSERT INTO strategies
                    (sha, experiment_id, summary, kind, provenance,
                     visits, created_at)
                VALUES (?, ?, ?, 'novel', 'agent_authored', 0,
                        '2026-05-21T00:00:00Z')
                """,
                (sha, experiment_id, f"summary {sha}"),
            )
            conn.execute(
                "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
                (previous, sha),
            )
            previous = sha
        conn.commit()
    finally:
        conn.close()


def test_expand_strategy_returns_markdown_for_existing_sha(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    _seed_strategy(ctx)

    result = dispatch(_call("expand_strategy", sha="strategy001"), ctx)

    assert result.ok
    markdown = result.payload["markdown"]
    assert "## Strategy strategy001" in markdown
    assert "parent001: parent summary" in markdown
    assert "child001: child node" in markdown
    assert "candidate_id=" in markdown
    assert "constellaration_sha=cs-main" in markdown


def test_expand_strategy_returns_clean_missing_sha_error(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)

    _seed_strategy(ctx)
    result = dispatch(_call("expand_strategy", sha="missing"), ctx)

    assert not result.ok
    assert "strategy not found: missing" in result.payload["error"]


def test_list_recent_lessons_returns_deduped_run_documents(tmp_path: Path) -> None:
    for idx in range(3):
        run_dir = tmp_path / f"prior-{idx}"
        run_dir.mkdir()
        (run_dir / "wm.sqlite").write_text("")
        lessons = run_dir / "lessons.md"
        lessons.write_text(f"# Lessons {idx}\n\nL01. lesson {idx}", encoding="utf-8")
        os.utime(lessons, ns=(idx + 1, idx + 1))
    ctx = _ctx(tmp_path, prior_runs_glob=str(tmp_path / "prior-*" / "wm.sqlite"))

    result = dispatch(_call("list_recent_lessons", n=3), ctx)

    assert result.ok
    markdown = result.payload["markdown"]
    assert "prior-2" in markdown
    assert "prior-1" in markdown
    assert "prior-0" in markdown


def test_list_recent_lessons_empty_glob_is_explicit(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, prior_runs_glob=str(tmp_path / "missing-*" / "wm.sqlite"))

    result = dispatch(_call("list_recent_lessons"), ctx)

    assert result.ok
    assert result.payload["markdown"] == "No prior lessons found."


def test_search_archive_returns_ranked_summary_hits(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    _seed_strategy(ctx)

    result = dispatch(_call("search_archive", query="compact", k=5), ctx)

    assert result.ok
    markdown = result.payload["markdown"]
    assert "strategy strategy001" in markdown
    assert "rank=" in markdown


def test_search_archive_empty_index_is_explicit(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    ctx.constellaration_sha = "cs-main"

    result = dispatch(_call("search_archive", query="compact", k=5), ctx)

    assert result.ok
    assert result.payload["markdown"] == "No archive search results."


def test_search_archive_limits_only_scoped_eligible_documents(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    ctx.experiment_id = 1
    with sqlite3.connect(ctx.db_path) as conn:
        conn.executemany(
            """INSERT INTO experiments(started_at,config_json,git_sha,constellaration_sha)
               VALUES ('today', ?, 'git', 'cs-main')""",
            [(json.dumps({"problem": problem}),) for problem in ("p3", "p2")],
        )
        conn.executemany(
            """INSERT INTO strategies(sha,experiment_id,summary,kind,provenance,created_at)
               VALUES (?, ?, 'strategy', 'novel', 'agent_authored', 'today')""",
            [("eligible", 1), ("mixed", 1), ("foreign", 2)],
        )
        conn.execute(
            """INSERT INTO candidates(experiment_id,problem,params_json,seed,status,
                                        design_hash,operator_family)
               VALUES (2, 'p2', '{}', 0, 'done:today', 'foreign-design', 'mixed')"""
        )
        scope = experiment_compatibility(conn, 1)
        docs = [
            ("lineage", "cs-main", "eligible", "compact obsolete evidence"),
            ("strategy", scope, "mixed", "compact"),
            ("lineage", scope, "mixed", "compact"),
            ("strategy", scope, "eligible", "compact verified strategy summary"),
            ("lineage", scope, "eligible", "compact verified lineage summary"),
        ]
        conn.executemany(
            """INSERT INTO strategy_search_docs(doc_key,kind,constellaration_sha,sha,summary)
               VALUES (?, ?, ?, ?, ?)""",
            [
                (f"{kind}:{key}:{sha}", kind, key, sha, text)
                for kind, key, sha, text in docs
            ],
        )
    result = dispatch(_call("search_archive", query="compact", k=2), ctx)
    assert result.ok
    markdown = result.payload["markdown"]
    assert "strategy eligible" in markdown and "lineage eligible" in markdown
    assert "obsolete" not in markdown and "mixed" not in markdown


def test_expand_lineage_returns_summary_and_depth_bounded_tree(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    _seed_strategy(ctx)

    result = dispatch(_call("expand_lineage", root_sha="parent001", depth=2), ctx)

    assert result.ok
    markdown = result.payload["markdown"]
    assert "## Lineage parent001" in markdown
    assert "lineage plateaued on coils" in markdown
    assert "strategy001" in markdown
    assert "child001" in markdown


def test_expand_lineage_four_deep_tree_returns_depth_four(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    _seed_strategy(ctx)
    _extend_chain(ctx, "child001", ("deep002", "deep003"))

    result = dispatch(_call("expand_lineage", root_sha="parent001", depth=4), ctx)

    assert result.ok
    markdown = result.payload["markdown"]
    assert "deep002" in markdown
    assert "deep003" in markdown


def test_trace_back_returns_parent_chain_for_strategy(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    _seed_strategy(ctx)

    result = dispatch(_call("trace_back", sha="child001"), ctx)

    assert result.ok
    markdown = result.payload["markdown"]
    assert "depth=0 child001" in markdown
    assert "depth=1 strategy001" in markdown
    assert "depth=2 parent001" in markdown


def test_trace_back_six_deep_chain_returns_all_levels(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    _seed_strategy(ctx)
    _extend_chain(ctx, "child001", ("deep002", "deep003", "deep004"))

    result = dispatch(_call("trace_back", sha="deep004"), ctx)

    assert result.ok
    markdown = result.payload["markdown"]
    for depth, sha in enumerate(
        ("deep004", "deep003", "deep002", "child001", "strategy001", "parent001")
    ):
        assert f"depth={depth} {sha}" in markdown


def test_trace_back_orphan_returns_single_row(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    _seed_strategy(ctx)

    result = dispatch(_call("trace_back", sha="parent001"), ctx)

    assert result.ok
    markdown = result.payload["markdown"]
    assert "depth=0 parent001" in markdown
    assert "depth=1" not in markdown


def test_drilldowns_resolve_the_active_solver_and_filter_legacy_candidates(
    tmp_path: Path,
) -> None:
    ctx = _ctx(tmp_path)
    _seed_strategy(ctx)
    with sqlite3.connect(ctx.db_path) as conn:
        conn.execute(
            "INSERT INTO experiments (id, started_at, config_json, git_sha, constellaration_sha) "
            "VALUES (2, 'now', '{}', 'git', 'other-solver')"
        )
        conn.execute(
            "INSERT INTO strategies (sha, content_sha, experiment_id, summary, kind, provenance, created_at) "
            "VALUES ('local-alias', 'strategy001', 2, 'second solver evidence', 'novel', 'agent_authored', 'now')"
        )
        conn.execute(
            "INSERT INTO candidates (experiment_id, problem, seed, params_json, status, design_hash, operator_family) "
            "VALUES (2, 'p1', 0, '{}', 'evaluated', 'other-design', 'strategy001')"
        )
        # Old databases can contain edges between incompatible solver versions.
        conn.executemany(
            "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
            [("parent001", "local-alias"), ("local-alias", "child001")],
        )
    ctx.constellaration_sha = "cs-main"
    first = dispatch(_call("expand_strategy", sha="strategy001"), ctx)
    assert first.ok and first.payload["markdown"].count("candidate_id=") == 1
    (ctx.run_dir / "strategies").mkdir()
    (ctx.run_dir / "strategies/strategy001.md").write_text("original rationale")
    ctx.constellaration_sha = "other-solver"
    assert (
        "strategies/strategy001.md"
        in dispatch(_call("expand_strategy", sha="local-alias"), ctx).payload[
            "markdown"
        ]
    )
    for tool, arg in (
        ("expand_strategy", "sha"),
        ("expand_lineage", "root_sha"),
        ("trace_back", "sha"),
    ):
        response = dispatch(_call(tool, **{arg: "strategy001"}), ctx)
        assert response.ok and "second solver evidence" in response.payload["markdown"]
        assert "child summary" not in response.payload["markdown"]
        assert "parent001" not in response.payload["markdown"]
        assert "child001" not in response.payload["markdown"]
        assert not dispatch(_call(tool, **{arg: "parent001"}), ctx).ok
