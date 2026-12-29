"""Algorithmic parallel planning and historical decision audit tests."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from ai_scientist.memory.schema import configure_writable_connection, init_db
from harness.conductor import (
    AlgorithmicConductor,
    ConductorRequest,
    LineageDirective,
    ensure_conductor_decisions_table,
    record_conductor_decision,
)
from harness.strategy_config import StrategyArchiveConfig
from harness.strategy_selection import select_lineages_for_parallel


def _open_db(tmp_path: Path) -> sqlite3.Connection:
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-05-28T00:00:00Z', '{}', 'g', 'cs-main', NULL)
        """
    )
    conn.commit()
    return conn


def _request(tmp_path: Path, *, k: int = 2) -> ConductorRequest:
    return ConductorRequest(
        experiment_id=1,
        constellaration_sha="cs-main",
        k=k,
        cycle_id=7,
        archive_config=StrategyArchiveConfig(
            parallel_lineages_k=k,
        ),
    )


def _target_nfp(lineage_id: int) -> int:
    return (3, 4, 5, 6)[lineage_id % 4]


def test_algorithmic_conductor_matches_existing_selector(tmp_path):
    conn = _open_db(tmp_path)
    request = _request(tmp_path, k=3)
    try:
        selected = select_lineages_for_parallel(
            conn,
            experiment_id=request.experiment_id,
            constellaration_sha=request.constellaration_sha,
            k=request.k,
        )
        plan = AlgorithmicConductor(_target_nfp).select(conn, request)

        assert [directive.parent_sha for directive in plan] == selected
        assert [directive.target_nfp for directive in plan] == [3, 4, 5]
        assert all(directive.operator == "algorithmic" for directive in plan)
    finally:
        conn.close()


def test_candidate_conductor_carries_geometry_and_reserves_exploration(tmp_path):
    conn = _open_db(tmp_path)
    try:
        for i in range(4):
            cursor = conn.execute(
                """INSERT INTO candidates (
                    experiment_id, problem, params_json, seed, status, design_hash,
                    operator_family) VALUES (1,'p1',?,0,'done:test',?,?)""",
                (json.dumps({"n_field_periods": 5}), f"shape-{i}", f"family-{i}"),
            )
            conn.execute(
                """INSERT INTO metrics(candidate_id, raw_json, feasibility, objective,
                    is_feasible) VALUES (?, '{}', 0, ?, 1)""",
                (cursor.lastrowid, 2.0 + i),
            )
        request = _request(tmp_path, k=4)
        request = replace(
            request,
            cycle_id=0,
            archive_config=replace(
                request.archive_config, p1_search_policy="candidate"
            ),
        )
        assignments = AlgorithmicConductor(_target_nfp).select(conn, request)
        for i, assignment in enumerate(assignments[:3]):
            assert assignment.directive is not None
            assert f"shape-{i}" in assignment.directive
            assert assignment.parent_design_hash == f"shape-{i}"
            assert assignment.target_nfp == 5
        assert assignments[3].operator == "novel"
        assert assignments[3].parent_design_hash is None
        assert assignments[3].directive is not None
        assert "new P1 design family" in assignments[3].directive
        conductor = AlgorithmicConductor(_target_nfp)
        assert [
            conductor.select(conn, replace(request, cycle_id=cycle))[3].target_nfp
            for cycle in range(3)
        ] == [3, 4, 6]
    finally:
        conn.close()


def test_surprise_changes_a_measured_parent_on_the_same_snapshot(tmp_path):
    conn = _open_db(tmp_path)
    try:
        for index, surprise in enumerate((0.0, 0.0, 0.5)):
            strategy = f"strategy-{index}"
            conn.execute(
                """INSERT INTO strategies (sha, experiment_id, summary, kind,
                    provenance, surprise_ema, created_at)
                    VALUES (?, 1, 'test', 'novel', 'agent_authored', ?,
                            '2026-05-28T00:00:00Z')""",
                (strategy, surprise),
            )
            parent = conn.execute(
                """INSERT INTO candidates (experiment_id, problem, params_json,
                    seed, status, design_hash, operator_family)
                    VALUES (1, 'p1', '{"n_field_periods": 3}', 0, 'done:test', ?, ?)""",
                (f"shape-{index}", strategy),
            )
            conn.execute(
                """INSERT INTO metrics (candidate_id, raw_json, feasibility,
                    objective, is_feasible) VALUES (?, '{}', 0, ?, 1)""",
                (parent.lastrowid, 2.0 + index),
            )
        request = replace(_request(tmp_path, k=4), cycle_id=0)
        conductor = AlgorithmicConductor(_target_nfp)
        with_surprise = conductor.select(
            conn,
            replace(
                request,
                archive_config=replace(
                    request.archive_config, p1_search_policy="candidate"
                ),
            ),
        )
        without_surprise = conductor.select(
            conn,
            replace(
                request,
                archive_config=replace(
                    request.archive_config, p1_search_policy="candidate-no-surprise"
                ),
            ),
        )
        assert [leaf.parent_design_hash for leaf in with_surprise] == [
            "shape-0",
            "shape-2",
            "shape-1",
            None,
        ]
        assert [leaf.parent_design_hash for leaf in without_surprise] == [
            "shape-0",
            "shape-1",
            "shape-2",
            None,
        ]
    finally:
        conn.close()


def test_algorithmic_conductor_uses_custom_field_period_domain(tmp_path):
    conn = _open_db(tmp_path)
    request = _request(tmp_path, k=2)
    domain = (7, 8)
    request = replace(
        request,
        archive_config=replace(request.archive_config, target_nfp_domain=domain),
    )
    try:
        plan = AlgorithmicConductor(domain.__getitem__).select(conn, request)
        assert [directive.target_nfp for directive in plan] == [7, 8]
    finally:
        conn.close()


def test_algorithmic_audit_preserves_historical_fugu_records_on_reopen(tmp_path):
    conn = _open_db(tmp_path)
    plan = AlgorithmicConductor(_target_nfp).select(conn, _request(tmp_path))
    # Reopen an audit table created before cross-signal shadows were added.
    ensure_conductor_decisions_table(conn)
    conn.execute("ALTER TABLE conductor_decisions DROP COLUMN signal_shadow_plan_json")
    conn.execute(
        """INSERT INTO conductor_decisions
            (cycle_id, experiment_id, conductor, chosen_plan_json,
             shadow_plan_json, fallback, fallback_reason, nfp_entropy,
             total_tokens, latency_ms)
        VALUES (0, 1, 'fugu', '[]', '[]', 1, 'historical fallback', 0, 123, 50)"""
    )
    conn.commit()
    before = tuple(conn.execute("SELECT * FROM conductor_decisions").fetchone())
    conn.close()

    with sqlite3.connect(tmp_path / "wm.sqlite") as reopened:
        reopened.row_factory = sqlite3.Row
        record_conductor_decision(
            reopened,
            cycle_id=1,
            experiment_id=1,
            plan=plan,
            latency_ms=0,
        )
        rows = reopened.execute(
            "SELECT * FROM conductor_decisions ORDER BY id"
        ).fetchall()
        assert tuple(rows[0]) == (*before, None)
        assert rows[1]["conductor"] == "algorithmic"
        assert json.loads(rows[1]["chosen_plan_json"]) == json.loads(
            rows[1]["shadow_plan_json"]
        )
        assert rows[1]["fallback"] == 0
        assert rows[1]["fallback_reason"] is None
        assert rows[1]["signal_shadow_plan_json"] is None


@pytest.fixture
def legacy_audit(tmp_path: Path) -> Path:
    path = tmp_path / "audit.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        ensure_conductor_decisions_table(conn)
        conn.execute(
            "ALTER TABLE conductor_decisions DROP COLUMN signal_shadow_plan_json"
        )
    return path


@pytest.mark.parametrize("journal_mode", ["delete", "wal"])
def test_two_writers_upgrade_legacy_audit_and_record_both_decisions(
    legacy_audit, journal_mode
):
    with closing(sqlite3.connect(legacy_audit)) as conn:
        mode = conn.execute(f"PRAGMA journal_mode={journal_mode}").fetchone()
        assert mode == (journal_mode,)
    writers = Barrier(2, timeout=5)

    class ConcurrentWriters(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            cursor = super().execute(sql, parameters)
            # Force both unprotected readers to observe the same legacy schema.
            # A serialized writer must never wait here for its blocked peer.
            if "table_info" in sql and not self.in_transaction:
                writers.wait()
            return cursor

    def record(experiment_id):
        with closing(sqlite3.connect(legacy_audit, factory=ConcurrentWriters)) as conn:
            writers.wait()
            record_conductor_decision(
                conn, cycle_id=0, experiment_id=experiment_id, plan=(), latency_ms=0
            )
            assert not conn.in_transaction

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(record, (1, 2)))
    with closing(sqlite3.connect(legacy_audit)) as reopened:
        assert reopened.execute(
            "SELECT experiment_id, signal_shadow_plan_json FROM conductor_decisions "
            "ORDER BY experiment_id"
        ).fetchall() == [(1, None), (2, None)]


def test_decision_and_upgrade_follow_caller_rollback(legacy_audit):
    with closing(sqlite3.connect(legacy_audit)) as conn:
        conn.execute("BEGIN")
        record_conductor_decision(
            conn, cycle_id=0, experiment_id=1, plan=(), latency_ms=0
        )
        assert conn.in_transaction
        assert conn.execute("SELECT id FROM conductor_decisions").fetchall() == [(1,)]
        conn.rollback()
        assert conn.execute("SELECT id FROM conductor_decisions").fetchall() == []
        assert "signal_shadow_plan_json" not in {
            row[1] for row in conn.execute("PRAGMA table_info(conductor_decisions)")
        }


@pytest.mark.parametrize("outer_transaction", [False, True])
def test_failed_decision_rolls_back_only_audit_changes(legacy_audit, outer_transaction):
    with closing(sqlite3.connect(legacy_audit)) as conn:
        conn.execute(
            "CREATE TRIGGER reject_decision BEFORE INSERT ON conductor_decisions "
            "BEGIN SELECT RAISE(ABORT, 'rejected'); END"
        )
        if outer_transaction:
            conn.execute("CREATE TABLE pending (id INTEGER)")
            conn.execute("INSERT INTO pending VALUES (1)")
        with pytest.raises(sqlite3.IntegrityError, match="rejected"):
            record_conductor_decision(
                conn, cycle_id=0, experiment_id=1, plan=(), latency_ms=0
            )
        assert conn.in_transaction is outer_transaction
        if outer_transaction:
            assert conn.execute("SELECT id FROM pending").fetchall() == [(1,)]
        assert "signal_shadow_plan_json" not in {
            row[1] for row in conn.execute("PRAGMA table_info(conductor_decisions)")
        }


def test_audit_saves_separate_shadow_and_concrete_parent_hash(tmp_path):
    conn = _open_db(tmp_path)
    try:
        record_conductor_decision(
            conn,
            cycle_id=1,
            experiment_id=1,
            plan=(
                LineageDirective("strategy", 3, "exploit", parent_design_hash="shape"),
            ),
            shadow_plan=(LineageDirective("shadow-strategy", 5, "algorithmic"),),
            latency_ms=0,
        )
        row = conn.execute(
            "SELECT chosen_plan_json, shadow_plan_json FROM conductor_decisions"
        ).fetchone()
        assert json.loads(row["chosen_plan_json"]) == [
            {
                "parent_sha": "strategy",
                "parent_design_hash": "shape",
                "target_nfp": 3,
                "operator": "exploit",
                "directive": None,
            }
        ]
        assert json.loads(row["shadow_plan_json"]) == [
            {
                "parent_sha": "shadow-strategy",
                "target_nfp": 5,
                "operator": "algorithmic",
                "directive": None,
            }
        ]
    finally:
        conn.close()
