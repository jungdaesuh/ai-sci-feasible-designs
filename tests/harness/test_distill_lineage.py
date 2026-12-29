from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from ai_scientist.memory.schema import configure_writable_connection, init_db
from harness.distill import (
    _lineage_summary_facts,
    _render_strategy_summary,
    _strategy_summary_facts,
    _upsert_search_doc,
    report_archive_summaries,
    summarize_lineage,
    summarize_strategy,
)
from harness.governor import EvalSupervisor, GovernorConfig
from harness.recorder import record_cycle
from harness.tools import ToolCall, ToolContext, dispatch


class FakeSummaryLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls = 0

    def invoke(
        self,
        messages: list[dict[str, str]],
        *,
        instructions: str | None = None,
        log_label: str | None = None,
    ) -> str:
        del messages, instructions, log_label
        self.calls += 1
        return self.response


def _open_db(tmp_path: Path) -> sqlite3.Connection:
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    return conn


def _seed_lineage(conn: sqlite3.Connection, *, active: bool = False) -> int:
    exp = conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-05-21T00:00:00Z', '{}', 'git', 'cs-main', NULL)
        """
    )
    assert exp.lastrowid is not None
    experiment_id = int(exp.lastrowid)
    shas = ("root001", "child001", "child002", "child003")
    for sha in shas:
        conn.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 summary_evidence_version, created_at)
            VALUES (?, ?, ?, 'novel', 'agent_authored', 1,
                    '2026-05-21T00:00:00Z')
            """,
            (sha, experiment_id, f"summary {sha}"),
        )
    for parent, child in zip(shas, shas[1:]):
        conn.execute(
            "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
            (parent, child),
        )
    for cycle_id in range(4):
        record_cycle(
            conn,
            cycle_id=cycle_id,
            experiment_id=experiment_id,
            snapshot_hash=f"snapshot{cycle_id}",
        )
    member_cycle = 3 if active else 0
    for sha in shas:
        candidate = conn.execute(
            """
            INSERT INTO candidates
                (experiment_id, problem, params_json, seed, status, design_hash,
                 operator_family, cycle_id)
            VALUES (?, 'p1', ?, 0, 'evaluated', 'hash', ?, ?)
            """,
            (experiment_id, json.dumps({"n_field_periods": 3}), sha, member_cycle),
        )
        assert candidate.lastrowid is not None
        conn.execute(
            """
            INSERT INTO metrics
                (candidate_id, raw_json, feasibility, objective,
                 is_feasible, objective_value)
            VALUES (?, ?, 0.25, 1.0, 0, -1.0)
            """,
            (
                int(candidate.lastrowid),
                json.dumps({"metrics": {"max_elongation": 2.5}}),
            ),
        )
    conn.commit()
    return experiment_id


def _seed_diamond_lineage(conn: sqlite3.Connection) -> int:
    exp = conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-05-21T00:00:00Z', '{}', 'git', 'cs-main', NULL)
        """
    )
    assert exp.lastrowid is not None
    experiment_id = int(exp.lastrowid)
    shas = ("root001", "left001", "right001", "join001")
    for sha in shas:
        conn.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 summary_evidence_version, created_at)
            VALUES (?, ?, ?, 'novel', 'agent_authored', 1,
                    '2026-05-21T00:00:00Z')
            """,
            (sha, experiment_id, f"summary {sha}"),
        )
    for parent, child in (
        ("root001", "left001"),
        ("root001", "right001"),
        ("left001", "join001"),
        ("right001", "join001"),
    ):
        conn.execute(
            "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
            (parent, child),
        )
    for cycle_id in range(4):
        record_cycle(
            conn,
            cycle_id=cycle_id,
            experiment_id=experiment_id,
            snapshot_hash=f"snapshot{cycle_id}",
        )
    for sha in shas:
        candidate = conn.execute(
            """
            INSERT INTO candidates
                (experiment_id, problem, params_json, seed, status, design_hash,
                 operator_family, cycle_id)
            VALUES (?, 'p1', ?, 0, 'evaluated', 'hash', ?, 0)
            """,
            (experiment_id, json.dumps({"n_field_periods": 3}), sha),
        )
        assert candidate.lastrowid is not None
        conn.execute(
            """
            INSERT INTO metrics
                (candidate_id, raw_json, feasibility, objective,
                 is_feasible, objective_value)
            VALUES (?, ?, 0.25, 1.0, 0, -1.0)
            """,
            (
                int(candidate.lastrowid),
                json.dumps({"metrics": {"max_elongation": 2.5}}),
            ),
        )
    conn.commit()
    return experiment_id


def test_summarize_lineage_generates_terminal_lineage_with_member_citations(
    tmp_path: Path,
) -> None:
    conn = _open_db(tmp_path)
    try:
        _seed_lineage(conn)
        llm = FakeSummaryLLM("This lineage plateaued after compact refinements.")

        summary = summarize_lineage(conn, "cs-main", "root001", llm)
        second = summarize_lineage(conn, "cs-main", "root001", llm)

        assert summary is not None
        assert second == summary
        for sha in ("root001", "child001", "child002", "child003"):
            assert f"[strategy:{sha}]" in summary
        assert "member_count=4" in summary
        assert llm.calls == 1
        assert (
            conn.execute(
                """
            SELECT COUNT(*) FROM strategy_lineage_summaries
            WHERE constellaration_sha='cs-main' AND root_sha='root001'
            """
            ).fetchone()[0]
            == 1
        )
        assert (
            conn.execute(
                """
            SELECT COUNT(*) FROM strategy_search_docs
            WHERE doc_key='lineage:cs-main:root001'
            """
            ).fetchone()[0]
            == 1
        )
    finally:
        conn.close()


def test_summarize_lineage_skips_recently_active_lineage(tmp_path: Path) -> None:
    conn = _open_db(tmp_path)
    try:
        _seed_lineage(conn, active=True)
        llm = FakeSummaryLLM("Should not be used.")

        summary = summarize_lineage(conn, "cs-main", "root001", llm)

        assert summary is None
        assert llm.calls == 0
        assert (
            conn.execute("SELECT COUNT(*) FROM strategy_lineage_summaries").fetchone()[
                0
            ]
            == 0
        )
    finally:
        conn.close()


def test_summarize_lineage_dedupes_diamond_dag_members(tmp_path: Path) -> None:
    conn = _open_db(tmp_path)
    try:
        _seed_diamond_lineage(conn)
        llm = FakeSummaryLLM("Diamond lineage converged through a join node.")

        summary = summarize_lineage(conn, "cs-main", "root001", llm)

        assert summary is not None
        assert "member_count=4" in summary
        assert summary.count("[strategy:join001]") == 1
        row = conn.execute(
            """
            SELECT member_count, evidence_version
            FROM strategy_lineage_summaries
            WHERE constellaration_sha='cs-main' AND root_sha='root001'
            """
        ).fetchone()
        assert row["member_count"] == 4
        assert row["evidence_version"] == 8
    finally:
        conn.close()


def test_cached_lineage_repairs_legacy_search_document(tmp_path: Path) -> None:
    conn = _open_db(tmp_path)
    try:
        experiment_id = _seed_lineage(conn)
        conn.execute(
            "UPDATE experiments SET config_json=? WHERE id=?",
            (json.dumps({"problem": "p1"}), experiment_id),
        )
        llm = FakeSummaryLLM("A searchable ellipticity lineage.")
        compat_key = "cs-main|problem:p1"
        summary = summarize_lineage(conn, compat_key, "root001", llm)
        conn.execute("DELETE FROM strategy_search_docs")
        assert summary is not None
        _upsert_search_doc(
            conn,
            kind="lineage",
            constellaration_sha="cs-main",
            sha="root001",
            summary=summary,
        )
        conn.commit()

        assert summarize_lineage(conn, compat_key, "root001", llm) == summary
        changes = conn.total_changes
        assert summarize_lineage(conn, compat_key, "root001", llm) == summary
        assert conn.total_changes == changes
        assert llm.calls == 1
        rows = conn.execute(
            "SELECT summary FROM strategy_search_docs "
            "WHERE kind='lineage' AND constellaration_sha=?",
            (compat_key,),
        ).fetchall()
        assert [row[0] for row in rows] == [summary]
    finally:
        conn.close()


def test_startup_repairs_legacy_strategy_search_without_model_calls(
    tmp_path: Path,
) -> None:
    conn = _open_db(tmp_path)
    try:
        experiment_id = _seed_lineage(conn, active=True)
        conn.execute(
            "UPDATE experiments SET config_json=? WHERE id=?",
            (json.dumps({"problem": "p1"}), experiment_id),
        )
        conn.execute(
            "UPDATE strategies SET summary_md='Measured ellipticity strategy', "
            "summary_at_version=summary_evidence_version, visits=1, reward_ema=-2.1"
        )
        other = conn.execute(
            "INSERT INTO experiments(started_at,config_json,git_sha,constellaration_sha) "
            "VALUES ('today', ?, 'git', 'cs-main')",
            (json.dumps({"problem": "p2"}),),
        ).lastrowid
        conn.execute(
            "INSERT INTO strategies(sha,experiment_id,summary,summary_md,kind,"
            "provenance,created_at) VALUES ('foreign', ?, 'foreign', "
            "'ellipticity foreign', 'novel', 'agent_authored', 'today')",
            (other,),
        )
        # A P1-owned strategy with P2 evidence must not enter the repaired index.
        conn.execute(
            "INSERT INTO candidates(experiment_id,problem,params_json,seed,status,"
            "design_hash,operator_family,cycle_id) "
            "VALUES (?, 'p2', '{}', 0, 'evaluated', 'mixed', 'child003', 0)",
            (other,),
        )
        conn.execute("UPDATE harness_cycles SET attribution_completed=1")
        for sha in ("root001", "child001", "child002", "child003", "foreign"):
            _upsert_search_doc(
                conn,
                kind="strategy",
                constellaration_sha="cs-main",
                sha=sha,
                summary=f"ellipticity {sha}",
            )
        conn.commit()
        before = [
            tuple(row) for row in conn.execute("SELECT * FROM strategies ORDER BY sha")
        ]
        conn.close()
        conn = sqlite3.connect(tmp_path / "wm.sqlite")
        conn.row_factory = sqlite3.Row
        configure_writable_connection(conn)
        llm = FakeSummaryLLM("Unexpected model call.")
        config = GovernorConfig(
            problem="p1",
            db_path=tmp_path / "wm.sqlite",
            experiment_id=experiment_id,
            run_dir=tmp_path,
            decision_client=llm,
        )
        ctx = ToolContext(
            run_dir=tmp_path,
            staging_dir=tmp_path,
            db_path=config.db_path,
            experiment_id=experiment_id,
            problem="p1",
            constellaration_sha="cs-main",
        )
        call = ToolCall(
            id="upgrade",
            name="search_archive",
            args={"query": "ellipticity", "k": 10},
        )
        assert "No archive search results" in dispatch(call, ctx).payload["markdown"]
        for attempt in range(2):
            changes = conn.total_changes
            EvalSupervisor(config).recover_from_db(conn)
            if attempt == 1:
                assert conn.total_changes == changes
        assert llm.calls == 0
        assert [
            tuple(row) for row in conn.execute("SELECT * FROM strategies ORDER BY sha")
        ] == before
        docs = conn.execute(
            "SELECT sha FROM strategy_search_docs "
            "WHERE constellaration_sha='cs-main|problem:p1' ORDER BY sha"
        ).fetchall()
        assert [row[0] for row in docs] == ["child001", "child002", "root001"]
        result = dispatch(call, ctx).payload["markdown"]
        assert "root001" in result
        assert "foreign" not in result
        assert "child003" not in result
    finally:
        conn.close()


def test_explicit_archive_report_scopes_problem_and_history(tmp_path: Path) -> None:
    conn = _open_db(tmp_path)
    try:
        experiment_id = _seed_lineage(conn)
        conn.execute(
            "UPDATE experiments SET config_json=? WHERE id=?",
            (json.dumps({"problem": "p3"}), experiment_id),
        )
        other = conn.execute(
            "INSERT INTO experiments(started_at,config_json,git_sha,constellaration_sha) VALUES ('today', ?, 'git', 'cs-main')",
            (json.dumps({"problem": "p2"}),),
        ).lastrowid
        assert other is not None
        conn.execute(
            "INSERT INTO strategies(sha,experiment_id,summary,kind,provenance,created_at) VALUES ('foreign', ?, 'foreign-only', 'novel', 'agent_authored', 'today')",
            (other,),
        )
        conn.execute(
            "INSERT INTO strategy_edges(parent_sha,child_sha) VALUES ('foreign','root001')"
        )
        conn.execute(
            "UPDATE strategies SET content_sha='root-content' WHERE sha='root001'"
        )
        conn.execute(
            "UPDATE candidates SET operator_family='root-content' WHERE operator_family='root001'"
        )
        record_cycle(conn, cycle_id=999, experiment_id=other, snapshot_hash="foreign")
        conn.execute(
            "UPDATE harness_cycles SET attribution_completed=1 WHERE experiment_id=?",
            (experiment_id,),
        )
        conn.commit()
        llm = FakeSummaryLLM("Scoped teaching prose.")
        summaries = report_archive_summaries(conn, experiment_id, llm)
        assert len(summaries) == 5
        calls = llm.calls
        assert report_archive_summaries(conn, experiment_id, llm) == summaries
        assert llm.calls == calls
        rows = conn.execute(
            "SELECT root_sha,constellaration_sha,summary_md FROM strategy_lineage_summaries"
        ).fetchall()
        assert len(rows) == 1
        assert rows[0]["root_sha"] == "root001"
        facts = _lineage_summary_facts(conn, "cs-main|problem:p3", "root001")
        assert facts.max_archive_cycle == 3
        assert facts.member_count == 4
        assert rows[0]["constellaration_sha"] == "cs-main|problem:p3"
        assert "foreign" not in rows[0]["summary_md"]
        assert (
            conn.execute(
                "SELECT summary_md FROM strategies WHERE sha='foreign'"
            ).fetchone()[0]
            is None
        )
        assert (
            conn.execute(
                "SELECT summary_md FROM strategies WHERE sha='root001'"
            ).fetchone()[0]
            is not None
        )
    finally:
        conn.close()


@pytest.mark.parametrize("foreign_input", ["alias", "edge", "both", "none"])
def test_startup_withholds_ambiguous_solver_wide_summary(
    tmp_path: Path, foreign_input: str
) -> None:
    conn = _open_db(tmp_path)
    try:
        experiments = {}
        for problem in ("p2", "p3"):
            experiments[problem] = conn.execute(
                "INSERT INTO experiments(started_at,config_json,git_sha,constellaration_sha) "
                "VALUES ('today', ?, 'git', 'solver')",
                (json.dumps({"problem": problem}),),
            ).lastrowid
        for sha, problem, content in (
            ("p3-alias", "p3", "shared-content"),
            ("shared-content", "p2", "shared-content"),
        ):
            conn.execute(
                "INSERT INTO strategies(sha,content_sha,experiment_id,summary,kind,"
                "provenance,summary_evidence_version,summary_at_version,created_at) "
                "VALUES (?, ?, ?, 'ellipticity', 'novel', 'agent_authored', 1, 1, 'today')",
                (sha, content, experiments[problem]),
            )
        for sha, problem, objective in (
            ("p3-alias", "p3", -2.1),
            ("shared-content", "p2", 999.0),
        ):
            if problem == "p2" and foreign_input not in ("alias", "both"):
                continue
            candidate = conn.execute(
                "INSERT INTO candidates(experiment_id,problem,params_json,seed,status,"
                "design_hash,operator_family,cycle_id) "
                "VALUES (?, ?, '{}', 0, 'evaluated', ?, ?, 0)",
                (experiments[problem], problem, sha, sha),
            ).lastrowid
            conn.execute(
                "INSERT INTO metrics(candidate_id,raw_json,feasibility,objective,"
                "is_feasible,objective_value) VALUES (?, '{}', 0, ?, 1, ?)",
                (candidate, objective, objective),
            )
        if foreign_input in ("edge", "both"):
            conn.execute(
                "INSERT INTO strategy_edges(parent_sha,child_sha) "
                "VALUES ('shared-content','p3-alias')"
            )
        # Faithfully render the old solver-wide facts: content aliases shared
        # metrics across problems, and same-solver parents entered citations.
        facts = _strategy_summary_facts(conn, "p3-alias")
        historical = replace(
            facts,
            candidate_count=2 if foreign_input in ("alias", "both") else 1,
            best_objective=999.0 if foreign_input in ("alias", "both") else -2.1,
            parent_shas=("shared-content",)
            if foreign_input in ("edge", "both")
            else (),
        )
        summary = _render_strategy_summary(historical, "Saved ellipticity prose.")
        conn.execute(
            "UPDATE strategies SET summary_md=? WHERE sha='p3-alias'", (summary,)
        )
        _upsert_search_doc(
            conn,
            kind="strategy",
            constellaration_sha="solver",
            sha="p3-alias",
            summary=summary,
        )
        conn.commit()
        llm = FakeSummaryLLM("Unexpected model call.")
        config = GovernorConfig(
            problem="p3",
            db_path=tmp_path / "wm.sqlite",
            experiment_id=experiments["p3"],
            run_dir=tmp_path,
            decision_client=llm,
        )
        for _ in range(2):
            EvalSupervisor(config).recover_from_db(conn)
        restored = conn.execute(
            "SELECT summary FROM strategy_search_docs "
            "WHERE sha='p3-alias' AND constellaration_sha='solver|problem:p3'"
        ).fetchall()
        assert [row[0] for row in restored] == (
            [summary] if foreign_input == "none" else []
        )
        assert llm.calls == 0
        assert (
            conn.execute(
                "SELECT summary_md FROM strategies WHERE sha='p3-alias'"
            ).fetchone()[0]
            == summary
        )
        assert (
            conn.execute(
                "SELECT summary FROM strategy_search_docs WHERE doc_key='strategy:solver:p3-alias'"
            ).fetchone()[0]
            == summary
        )
        # The guard belongs only to startup restoration. Current scoped writer
        # output remains indexable even when foreign aliases/edges still exist.
        conn.execute("UPDATE strategies SET summary_at_version=0 WHERE sha='p3-alias'")
        scoped_summary = summarize_strategy(
            conn, "p3-alias", FakeSummaryLLM("Scoped ellipticity prose.")
        )
        assert "best_objective=-2.1" in scoped_summary
        assert "[strategy:shared-content]" not in scoped_summary
        assert (
            conn.execute(
                "SELECT summary FROM strategy_search_docs "
                "WHERE doc_key='strategy:solver|problem:p3:p3-alias'"
            ).fetchone()[0]
            == scoped_summary
        )
    finally:
        conn.close()
