"""Tests for diversity-aware Strategy Archive lineage selection."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ai_scientist.memory.schema import configure_writable_connection, init_db
from harness.strategy_selection import select_lineages_for_parallel


def _open_fresh_db(tmp_path: Path) -> sqlite3.Connection:
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    configure_writable_connection(conn)
    conn.row_factory = sqlite3.Row
    return conn


def _insert_experiment(conn: sqlite3.Connection, sha: str = "cs-main") -> int:
    cursor = conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-05-20T00:00:00Z', '{}', 'g', ?, NULL)
        """,
        (sha,),
    )
    assert cursor.lastrowid is not None
    return int(cursor.lastrowid)


def _insert_strategy(
    conn: sqlite3.Connection,
    *,
    sha: str,
    experiment_id: int,
    reward_ema: float,
    visits: int,
    feasibility_distance_ema: float | None = None,
    feasible_count: int = 0,
    descriptor: dict[str, int | str] | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO strategies
            (sha, experiment_id, summary, kind, provenance,
             reward_ema, feasibility_distance_ema, feasible_count,
             surprise_ema, visits, behavior_descriptor_json,
             created_at)
        VALUES (?, ?, 's', 'novel', 'agent_authored',
                ?, ?, ?, 0.0, ?, ?, '2026-05-20T00:00:00Z')
        """,
        (
            sha,
            experiment_id,
            reward_ema,
            feasibility_distance_ema,
            feasible_count,
            visits,
            None if descriptor is None else json.dumps(descriptor, sort_keys=True),
        ),
    )


def _descriptor(nfp: int, aspect_band: str = "7p0_10p0") -> dict[str, int | str]:
    return {
        "nfp": nfp,
        "aspect_band": aspect_band,
        "triangularity_sign": 1,
        "iota_band": "0p20_0p30",
        "elongation_band": "2p5_4p0",
    }


def test_empty_archive_fills_with_novel_tokens(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        eid = _insert_experiment(conn)
        assert select_lineages_for_parallel(
            conn,
            experiment_id=eid,
            constellaration_sha="cs-main",
            k=3,
        ) == ["novel:0", "novel:1", "novel:2"]
    finally:
        conn.close()


def test_no_descriptors_falls_back_to_pure_uct_order(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        eid = _insert_experiment(conn)
        _insert_strategy(
            conn,
            sha="lowreward001",
            experiment_id=eid,
            reward_ema=0.1,
            visits=10,
        )
        _insert_strategy(
            conn,
            sha="highreward01",
            experiment_id=eid,
            reward_ema=0.9,
            visits=10,
        )
        selected = select_lineages_for_parallel(
            conn,
            experiment_id=eid,
            constellaration_sha="cs-main",
            k=1,
        )
        assert selected == ["highreward01"]
    finally:
        conn.close()


def test_diversity_bonus_selects_across_nfp_families(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        eid = _insert_experiment(conn)
        for idx in range(3):
            _insert_strategy(
                conn,
                sha=f"nfp3strategy{idx}",
                experiment_id=eid,
                reward_ema=0.8,
                visits=10,
                descriptor=_descriptor(3),
            )
        _insert_strategy(
            conn,
            sha="nfp5strategy0",
            experiment_id=eid,
            reward_ema=0.8,
            visits=10,
            descriptor=_descriptor(5),
        )

        selected = select_lineages_for_parallel(
            conn,
            experiment_id=eid,
            constellaration_sha="cs-main",
            k=2,
        )

        selected_nfps = {
            json.loads(
                conn.execute(
                    "SELECT behavior_descriptor_json FROM strategies WHERE sha = ?",
                    (sha,),
                ).fetchone()["behavior_descriptor_json"]
            )["nfp"]
            for sha in selected
        }
        assert selected_nfps == {3, 5}
    finally:
        conn.close()


def test_default_policy_prefers_reward_when_descriptors_are_balanced(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        eid = _insert_experiment(conn)
        _insert_strategy(
            conn,
            sha="novelbutlow1",
            experiment_id=eid,
            reward_ema=0.1,
            visits=10,
            descriptor=_descriptor(5),
        )
        _insert_strategy(
            conn,
            sha="rewardwinner",
            experiment_id=eid,
            reward_ema=0.9,
            visits=10,
            descriptor=_descriptor(3),
        )

        selected = select_lineages_for_parallel(
            conn,
            experiment_id=eid,
            constellaration_sha="cs-main",
            k=1,
        )

        assert selected == ["rewardwinner"]
    finally:
        conn.close()


def test_feasibility_pressure_selects_closest_strategy_when_no_feasible(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        eid = _insert_experiment(conn)
        _insert_strategy(
            conn,
            sha="lowobjective1",
            experiment_id=eid,
            reward_ema=0.1,
            feasibility_distance_ema=0.05,
            visits=10,
        )
        _insert_strategy(
            conn,
            sha="highobjective",
            experiment_id=eid,
            reward_ema=0.9,
            feasibility_distance_ema=1.00,
            visits=10,
        )

        selected = select_lineages_for_parallel(
            conn,
            experiment_id=eid,
            constellaration_sha="cs-main",
            k=1,
        )

        assert selected == ["lowobjective1"]
    finally:
        conn.close()


def test_feasibility_pressure_prefers_feasible_strategy_count(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        eid = _insert_experiment(conn)
        _insert_strategy(
            conn,
            sha="feasiblewins",
            experiment_id=eid,
            reward_ema=0.1,
            feasible_count=2,
            visits=10,
        )
        _insert_strategy(
            conn,
            sha="infeasreward",
            experiment_id=eid,
            reward_ema=0.9,
            feasible_count=0,
            visits=10,
        )

        selected = select_lineages_for_parallel(
            conn,
            experiment_id=eid,
            constellaration_sha="cs-main",
            k=1,
        )

        assert selected == ["feasiblewins"]
    finally:
        conn.close()
