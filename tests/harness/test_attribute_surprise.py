"""Tests for ``harness.promote.attribute_surprise`` (W2).

Covers the async Bayesian-surprise pipeline:

  * Skips strategies that emitted no candidates this cycle.
  * Calls the guide LLM for each strategy with at least one candidate.
  * Updates ``strategies.surprise_ema`` via :func:`_update_running_mean`
    (Welford on first observation, EMA thereafter).
  * Falls back to ``strategies.summary`` text when the rationale file
    is absent on disk (typical for transferred-prior rows whose source
    run's filesystem is gone).
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from pathlib import Path

import pytest

from ai_scientist.memory.schema import configure_writable_connection, init_db
from harness.beliefs import FeasibilityBucket
from harness.promote import attribute_surprise


def _open_fresh_db(tmp_path: Path) -> sqlite3.Connection:
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    configure_writable_connection(conn)
    conn.row_factory = sqlite3.Row
    return conn


def _insert_experiment(conn: sqlite3.Connection, sha: str = "cs-main") -> int:
    cur = conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-05-20T00:00:00Z', '{}', 'g', ?, NULL)
        """,
        (sha,),
    )
    eid = cur.lastrowid
    assert eid is not None
    return int(eid)


def _insert_strategy(
    conn: sqlite3.Connection,
    *,
    sha: str,
    experiment_id: int,
    summary: str = "summary",
    reward_ema: float | None = None,
    surprise_ema: float | None = None,
    visits: int = 0,
) -> None:
    conn.execute(
        """
        INSERT INTO strategies
            (sha, experiment_id, summary, kind, provenance,
             reward_ema, surprise_ema, visits, created_at)
        VALUES (?, ?, ?, 'novel', 'agent_authored',
                ?, ?, ?, '2026-05-20T00:00:00Z')
        """,
        (sha, experiment_id, summary, reward_ema, surprise_ema, visits),
    )


def _insert_candidate(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    operator_family: str,
    seed: int,
    objective_value: float | None,
    is_feasible: int = 0,
    error: str | None = None,
    cycle_id: int | None = None,
) -> int:
    if cycle_id is None:
        # Legacy default mirrors the seed = cycle*1000 + index scheme.
        cycle_id = seed // 1000
    cursor = conn.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             lineage_parent_hashes_json, novelty_score, operator_family,
             model_route, cycle_id)
        VALUES (?, 'p1', '{}', ?, 'done:t', ?, '[]', NULL, ?, 'test', ?)
        """,
        (experiment_id, seed, f"hash-{seed}", operator_family, cycle_id),
    )
    cid = int(cursor.lastrowid)  # type: ignore[arg-type]
    raw: dict = {"metrics": {}}
    if error is not None:
        raw["error"] = error
    conn.execute(
        """
        INSERT INTO metrics
            (candidate_id, raw_json, feasibility, objective, hv,
             is_feasible, objective_value)
        VALUES (?, ?, 0.0, ?, NULL, ?, ?)
        """,
        (cid, json.dumps(raw), objective_value, is_feasible, objective_value),
    )
    return cid


class _ConstantGuideLLM:
    """Deterministic guide LLM that returns a fixed answer.

    Tracks every call's prompt so tests can assert which prompts were
    issued and in what order.
    """

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def feasibility_bucket(self, prompt: str) -> FeasibilityBucket:
        self.calls.append(prompt)
        return "10_50"


class _AlternatingGuideLLM:
    """Flips bucket membership prior→posterior so the surprise gate fires.

    Returning ``lt_10`` for the prior block and ``gt_50`` for the posterior
    block guarantees the graded surprise gate sees a real bucket shift.
    """

    def __init__(self, n_samples: int) -> None:
        self.n_samples = n_samples
        self.call_count = 0

    async def feasibility_bucket(self, prompt: str) -> FeasibilityBucket:
        self.call_count += 1
        return "gt_50" if "Evidence:" in prompt else "lt_10"


class TestAttributeSurprise:
    def test_calls_guide_llm_for_each_strategy_in_cycle(self, tmp_path):
        """One surprise computation per distinct strategy emitted this cycle.

        Two strategies each emit one candidate at cycle 0 (seeds 0 and
        1). The guide LLM should be called ``2 * n_samples`` times PER
        strategy → 2 strategies × 2 × 5 = 20 calls with n=5.
        """
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            _insert_strategy(conn, sha="strategy_aa", experiment_id=eid)
            _insert_strategy(conn, sha="strategy_bb", experiment_id=eid)
            _insert_candidate(
                conn,
                experiment_id=eid,
                operator_family="strategy_aa",
                seed=0,
                objective_value=1.0,
            )
            _insert_candidate(
                conn,
                experiment_id=eid,
                operator_family="strategy_bb",
                seed=1,
                objective_value=2.0,
            )
            conn.commit()

            guide = _ConstantGuideLLM()
            asyncio.run(
                attribute_surprise(
                    conn,
                    cycle_id=0,
                    experiment_id=eid,
                    guide_llm=guide,
                    repo_root=tmp_path,
                    run_dir=tmp_path,
                    n_samples=5,
                )
            )
            conn.commit()

            assert len(guide.calls) == 2 * 5 * 2
        finally:
            conn.close()

    def test_logs_success_counts(self, tmp_path, caplog):
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            _insert_strategy(conn, sha="strategy_log", experiment_id=eid)
            _insert_candidate(
                conn,
                experiment_id=eid,
                operator_family="strategy_log",
                seed=0,
                objective_value=1.0,
            )
            conn.commit()
            caplog.set_level(logging.INFO, logger="harness.promote")

            asyncio.run(
                attribute_surprise(
                    conn,
                    cycle_id=0,
                    experiment_id=eid,
                    guide_llm=_ConstantGuideLLM(),
                    repo_root=tmp_path,
                    run_dir=tmp_path,
                    n_samples=1,
                )
            )
            conn.commit()

            assert (
                "attribute_surprise: cycle=0 computed=1 failed=0 strategies=1"
                in caplog.text
            )
        finally:
            conn.close()

    def test_updates_surprise_ema_via_running_mean(self, tmp_path):
        """First observation sets ``surprise_ema`` directly (Welford).

        With the alternating guide the bucket gate fires and the
        Dirichlet KL returns > 0. Since this is the first surprise
        observation (``surprise_ema IS NULL``), the helper stores the
        new value directly without halving.
        """
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            _insert_strategy(
                conn,
                sha="strategy_xy",
                experiment_id=eid,
                # visits=0 + surprise_ema=NULL → Welford path
                visits=0,
                surprise_ema=None,
            )
            _insert_candidate(
                conn,
                experiment_id=eid,
                operator_family="strategy_xy",
                seed=0,
                objective_value=0.5,
            )
            conn.commit()

            guide = _AlternatingGuideLLM(n_samples=5)
            asyncio.run(
                attribute_surprise(
                    conn,
                    cycle_id=0,
                    experiment_id=eid,
                    guide_llm=guide,
                    repo_root=tmp_path,
                    run_dir=tmp_path,
                    n_samples=5,
                )
            )
            conn.commit()

            row = conn.execute(
                "SELECT surprise_ema FROM strategies WHERE sha = ?",
                ("strategy_xy",),
            ).fetchone()
            # surprise_ema is now > 0 — the bucket gate fired and KL
            # was non-zero. Welford means the stored value equals the
            # raw observation (no halving with prior 0).
            assert row["surprise_ema"] is not None
            assert row["surprise_ema"] == pytest.approx(2.5751746674277003, abs=1e-12)
        finally:
            conn.close()

    def test_existing_surprise_uses_default_ema_without_incrementing_visits(
        self, tmp_path
    ):
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            _insert_strategy(
                conn,
                sha="prior_ema",
                experiment_id=eid,
                visits=3,
                surprise_ema=2.0,
            )
            _insert_candidate(
                conn,
                experiment_id=eid,
                operator_family="prior_ema",
                seed=0,
                objective_value=0.5,
            )
            asyncio.run(
                attribute_surprise(
                    conn,
                    cycle_id=0,
                    experiment_id=eid,
                    guide_llm=_AlternatingGuideLLM(n_samples=5),
                    repo_root=tmp_path,
                    run_dir=tmp_path,
                )
            )
            row = conn.execute(
                "SELECT surprise_ema, visits FROM strategies WHERE sha = 'prior_ema'"
            ).fetchone()
            assert row["surprise_ema"] == pytest.approx(2.28758733371385, abs=1e-12)
            assert row["visits"] == 3
        finally:
            conn.close()

    def test_skips_strategies_with_no_candidates_this_cycle(self, tmp_path):
        """Strategy that exists in DB but emitted nothing this cycle is silent.

        A transferred-prior strategy authored last cycle but not used
        this cycle has ``operator_family != ''`` rows in the DB but
        none in the seed-band of THIS cycle. The surprise pipeline
        must NOT touch it (no LLM call, no EMA update).
        """
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            _insert_strategy(conn, sha="active____1", experiment_id=eid)
            _insert_strategy(conn, sha="dormant___1", experiment_id=eid)
            # Active strategy emits at cycle 5 (seed 5000)
            _insert_candidate(
                conn,
                experiment_id=eid,
                operator_family="active____1",
                seed=5000,
                objective_value=0.7,
            )
            # Dormant strategy emitted at cycle 1 (seed 1000) — far away
            _insert_candidate(
                conn,
                experiment_id=eid,
                operator_family="dormant___1",
                seed=1000,
                objective_value=0.5,
            )
            conn.commit()

            guide = _ConstantGuideLLM()
            asyncio.run(
                attribute_surprise(
                    conn,
                    cycle_id=5,
                    experiment_id=eid,
                    guide_llm=guide,
                    repo_root=tmp_path,
                    run_dir=tmp_path,
                    n_samples=5,
                )
            )
            conn.commit()

            # Only the active strategy's prompts (2 × 5 = 10 calls).
            assert len(guide.calls) == 10
            # Dormant strategy's surprise_ema untouched (still NULL).
            row = conn.execute(
                "SELECT surprise_ema FROM strategies WHERE sha = ?",
                ("dormant___1",),
            ).fetchone()
            assert row["surprise_ema"] is None
        finally:
            conn.close()

    def test_handles_strategy_md_missing_via_summary_fallback(self, tmp_path):
        """Missing rationale file → fall back to ``strategies.summary``.

        Transferred-prior rows from a deleted run have a SHA but no
        rationale ``.md`` on disk. The pipeline must still produce a
        meaningful guide prompt by substituting the row's summary text.
        """
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            _insert_strategy(
                conn,
                sha="missingmd01",
                experiment_id=eid,
                summary="this summary text is the fallback",
            )
            _insert_candidate(
                conn,
                experiment_id=eid,
                operator_family="missingmd01",
                seed=0,
                objective_value=0.4,
            )
            conn.commit()

            # NB: no strategies/missingmd01.md anywhere — neither in
            # run_dir nor in library.
            guide = _ConstantGuideLLM()
            asyncio.run(
                attribute_surprise(
                    conn,
                    cycle_id=0,
                    experiment_id=eid,
                    guide_llm=guide,
                    repo_root=tmp_path,
                    run_dir=tmp_path,
                    n_samples=5,
                )
            )
            conn.commit()
            # Fallback text appears somewhere in the prompt.
            assert any(
                "this summary text is the fallback" in call for call in guide.calls
            )
        finally:
            conn.close()

    def test_attribute_surprise_skips_strategy_when_guide_llm_raises(self, tmp_path):
        """M3 fix: a single guide-LLM failure must not crash the
        gather — ``return_exceptions=True`` is wired so the surviving
        strategies' EMAs still update while the failing strategy's row
        is left untouched.

        Setup: two strategies each emit one candidate in cycle 0. A
        guide LLM is wired to raise on every call so the surprise
        computation for both strategies returns an exception. The
        promote helper must NOT propagate that exception out of
        ``attribute_surprise``; both strategies' ``surprise_ema`` stays
        NULL after the call.
        """
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            _insert_strategy(conn, sha="goodstrat001", experiment_id=eid)
            _insert_strategy(conn, sha="goodstrat002", experiment_id=eid)
            _insert_candidate(
                conn,
                experiment_id=eid,
                operator_family="goodstrat001",
                seed=0,
                objective_value=0.5,
            )
            _insert_candidate(
                conn,
                experiment_id=eid,
                operator_family="goodstrat002",
                seed=1,
                objective_value=0.6,
            )
            conn.commit()

            class _AlwaysRaisesGuide:
                async def feasibility_bucket(self, prompt: str) -> FeasibilityBucket:
                    raise RuntimeError("transport failure")

            # No exception propagates — the failure is logged + skipped
            # per strategy inside the gather.
            asyncio.run(
                attribute_surprise(
                    conn,
                    cycle_id=0,
                    experiment_id=eid,
                    guide_llm=_AlwaysRaisesGuide(),
                    repo_root=tmp_path,
                    run_dir=tmp_path,
                    n_samples=2,
                )
            )
            conn.commit()

            # Both rows still NULL because the only attempted observation
            # raised; Welford-with-update is bypassed on the exception path.
            rows = conn.execute(
                "SELECT surprise_ema FROM strategies "
                "WHERE sha IN ('goodstrat001', 'goodstrat002')"
            ).fetchall()
            assert all(row["surprise_ema"] is None for row in rows)
        finally:
            conn.close()

    def test_no_op_when_no_strategies_emitted(self, tmp_path):
        """Cycle with no operator_family-tagged candidates → no LLM calls."""
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn)
            # Candidate with empty operator_family (untagged) — gets ignored.
            _insert_candidate(
                conn,
                experiment_id=eid,
                operator_family="",
                seed=0,
                objective_value=0.1,
            )
            conn.commit()

            guide = _ConstantGuideLLM()
            asyncio.run(
                attribute_surprise(
                    conn,
                    cycle_id=0,
                    experiment_id=eid,
                    guide_llm=guide,
                    repo_root=tmp_path,
                    run_dir=tmp_path,
                    n_samples=5,
                )
            )
            conn.commit()
            assert guide.calls == []
        finally:
            conn.close()
