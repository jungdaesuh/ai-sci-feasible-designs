from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from pathlib import Path

import pytest

from ai_scientist.memory.schema import configure_writable_connection, init_db
from harness.beliefs import FeasibilityBucket
from harness.decision_client import OpenAICodexClient, RateLimitedDecisionClient
from harness.distill import summarize_strategy
from harness.promote import attribute_rewards, attribute_surprise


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


class FakeGuideLLM:
    def __init__(self, buckets: list[FeasibilityBucket]) -> None:
        self._buckets = buckets
        self._index = 0

    async def feasibility_bucket(self, prompt: str) -> FeasibilityBucket:
        del prompt
        bucket = self._buckets[self._index]
        self._index += 1
        return bucket


def _open_db(tmp_path: Path) -> sqlite3.Connection:
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    return conn


def _insert_experiment(conn: sqlite3.Connection) -> int:
    cursor = conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-05-21T00:00:00Z', '{}', 'git', 'cs-main', NULL)
        """
    )
    assert cursor.lastrowid is not None
    return int(cursor.lastrowid)


def _insert_strategy(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    sha: str = "strategy001",
) -> None:
    conn.execute(
        """
        INSERT INTO strategies
            (sha, experiment_id, summary, kind, provenance, created_at)
        VALUES (?, ?, 'short summary', 'novel', 'agent_authored',
                '2026-05-21T00:00:00Z')
        """,
        (sha, experiment_id),
    )


def _insert_candidate(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    sha: str = "strategy001",
    cycle_id: int = 0,
    with_metric: bool = True,
) -> int:
    cursor = conn.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             operator_family, cycle_id)
        VALUES (?, 'p1', ?, 0, 'evaluated', 'hash', ?, ?)
        """,
        (
            experiment_id,
            json.dumps({"n_field_periods": 3}),
            sha,
            cycle_id,
        ),
    )
    assert cursor.lastrowid is not None
    candidate_id = int(cursor.lastrowid)
    if with_metric:
        conn.execute(
            """
            INSERT INTO metrics
                (candidate_id, raw_json, feasibility, objective,
                 is_feasible, objective_value)
            VALUES (?, ?, 0.25, 1.0, 0, -1.0)
            """,
            (
                candidate_id,
                json.dumps({"metrics": {"max_elongation": 2.5}, "error": None}),
            ),
        )
    return candidate_id


def test_strategy_summary_regenerates_only_when_evidence_changes(tmp_path: Path):
    conn = _open_db(tmp_path)
    try:
        experiment_id = _insert_experiment(conn)
        _insert_strategy(conn, experiment_id=experiment_id)
        _insert_candidate(conn, experiment_id=experiment_id)
        llm = FakeSummaryLLM("A productive refinement family." * 40)

        first = summarize_strategy(conn, "strategy001", llm)
        second = summarize_strategy(conn, "strategy001", llm)

        assert first == second
        assert llm.calls == 1
        assert "[strategy:strategy001]" in first
        assert "candidates=1" in first
        assert len(first.splitlines()[1]) <= 500
    finally:
        conn.close()


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_CODEX_SMOKE") != "1",
    reason="set RUN_LIVE_CODEX_SMOKE=1 to hit the real Codex decision client",
)
def test_live_codex_summarize_strategy_smoke(tmp_path: Path) -> None:
    conn = _open_db(tmp_path)
    try:
        experiment_id = _insert_experiment(conn)
        _insert_strategy(conn, experiment_id=experiment_id, sha="live001")
        client = RateLimitedDecisionClient(
            OpenAICodexClient(
                llm_log_mode="files",
                run_dir=tmp_path / "run",
            ),
            max_concurrent=1,
        )
        try:
            summary = summarize_strategy(conn, "live001", client)
        finally:
            client.close()

        assert "[strategy:live001]" in summary
        assert "candidates=0" in summary
        lines = summary.splitlines()
        assert len(lines) == 2
        assert len(lines[1]) <= 500
    finally:
        conn.close()


def test_summary_evidence_version_bumps_on_reward_visit_and_surprise(
    tmp_path: Path,
) -> None:
    conn = _open_db(tmp_path)
    try:
        experiment_id = _insert_experiment(conn)
        _insert_strategy(conn, experiment_id=experiment_id)
        _insert_candidate(conn, experiment_id=experiment_id, cycle_id=0)
        _insert_candidate(
            conn,
            experiment_id=experiment_id,
            cycle_id=1,
            with_metric=False,
        )
        conn.commit()

        attribute_rewards(conn, cycle_id=0, experiment_id=experiment_id)
        version_after_reward = int(
            conn.execute(
                "SELECT summary_evidence_version FROM strategies "
                "WHERE sha='strategy001'"
            ).fetchone()[0]
        )
        attribute_rewards(conn, cycle_id=1, experiment_id=experiment_id)
        version_after_visit = int(
            conn.execute(
                "SELECT summary_evidence_version FROM strategies "
                "WHERE sha='strategy001'"
            ).fetchone()[0]
        )
        asyncio.run(
            attribute_surprise(
                conn,
                cycle_id=0,
                experiment_id=experiment_id,
                guide_llm=FakeGuideLLM(["lt_10", "gt_50"]),
                repo_root=tmp_path,
                run_dir=tmp_path,
                n_samples=1,
            )
        )
        version_after_surprise = int(
            conn.execute(
                "SELECT summary_evidence_version FROM strategies "
                "WHERE sha='strategy001'"
            ).fetchone()[0]
        )

        assert version_after_reward == 1
        # Pending candidates carry no observed evidence or visit yet.
        assert version_after_visit == 1
        assert version_after_surprise == 2
    finally:
        conn.close()


def test_current_strategy_summary_is_indexed_on_no_regeneration_path(
    tmp_path: Path,
) -> None:
    conn = _open_db(tmp_path)
    try:
        experiment_id = _insert_experiment(conn)
        _insert_strategy(conn, experiment_id=experiment_id)
        conn.execute(
            """
            UPDATE strategies
            SET summary_md = '[strategy:strategy001] compact existing summary',
                summary_evidence_version = 2,
                summary_at_version = 2
            WHERE sha = 'strategy001'
            """
        )
        conn.commit()
        llm = FakeSummaryLLM("Should not be called.")

        summary = summarize_strategy(conn, "strategy001", llm)
        conn.commit()

        assert "compact existing summary" in summary
        assert llm.calls == 0
        row = conn.execute(
            """
            SELECT summary
            FROM strategy_search_docs
            WHERE doc_key = 'strategy:cs-main:strategy001'
            """
        ).fetchone()
        assert row is not None
        assert "compact existing summary" in row["summary"]
    finally:
        conn.close()
