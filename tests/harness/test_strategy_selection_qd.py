"""MAP-Elites quality-diversity tests for strategy selection."""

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


def _insert_experiment(conn: sqlite3.Connection) -> int:
    cursor = conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-05-20T00:00:00Z', '{}', 'g', 'cs-main', NULL)
        """
    )
    assert cursor.lastrowid is not None
    return int(cursor.lastrowid)


def _descriptor(
    *,
    nfp: int,
    aspect_band: str,
    elongation_band: str,
    triangularity_sign: int,
) -> dict[str, int | str]:
    return {
        "nfp": nfp,
        "aspect_band": aspect_band,
        "elongation_band": elongation_band,
        "triangularity_sign": triangularity_sign,
        "iota_band": "0p20_0p30",
    }


def _insert_strategy(
    conn: sqlite3.Connection,
    *,
    sha: str,
    experiment_id: int,
    reward_ema: float,
    surprise_ema: float = 0.0,
    descriptor: dict[str, int | str],
) -> None:
    conn.execute(
        """
        INSERT INTO strategies
            (sha, experiment_id, summary, kind, provenance,
             reward_ema, surprise_ema, visits, behavior_descriptor_json,
             created_at)
        VALUES (?, ?, 's', 'novel', 'agent_authored',
                ?, ?, 10, ?, '2026-05-20T00:00:00Z')
        """,
        (
            sha,
            experiment_id,
            reward_ema,
            surprise_ema,
            json.dumps(descriptor, sort_keys=True),
        ),
    )


def test_map_elites_prefers_one_elite_from_each_descriptor_cell(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        experiment_id = _insert_experiment(conn)
        shared_cell = _descriptor(
            nfp=3,
            aspect_band="lt_7p0",
            elongation_band="lt_2p5",
            triangularity_sign=-1,
        )
        _insert_strategy(
            conn,
            sha="cell_a_best1",
            experiment_id=experiment_id,
            reward_ema=1.0,
            descriptor=shared_cell,
        )
        _insert_strategy(
            conn,
            sha="cell_a_worse",
            experiment_id=experiment_id,
            reward_ema=0.1,
            descriptor=shared_cell,
        )
        for idx, descriptor in enumerate(
            (
                _descriptor(
                    nfp=3,
                    aspect_band="7p0_10p0",
                    elongation_band="lt_2p5",
                    triangularity_sign=-1,
                ),
                _descriptor(
                    nfp=5,
                    aspect_band="7p0_10p0",
                    elongation_band="2p5_4p0",
                    triangularity_sign=1,
                ),
                _descriptor(
                    nfp=5,
                    aspect_band="gte_10p0",
                    elongation_band="gte_4p0",
                    triangularity_sign=1,
                ),
            )
        ):
            _insert_strategy(
                conn,
                sha=f"cell_{idx}_elite",
                experiment_id=experiment_id,
                reward_ema=0.2 + idx * 0.1,
                descriptor=descriptor,
            )
        conn.commit()

        selected = select_lineages_for_parallel(
            conn,
            experiment_id=experiment_id,
            constellaration_sha="cs-main",
            k=4,
        )

        assert "cell_a_worse" not in selected
        selected_cells = {
            tuple(
                json.loads(
                    conn.execute(
                        "SELECT behavior_descriptor_json FROM strategies WHERE sha = ?",
                        (sha,),
                    ).fetchone()["behavior_descriptor_json"]
                )[key]
                for key in (
                    "nfp",
                    "aspect_band",
                    "elongation_band",
                    "triangularity_sign",
                )
            )
            for sha in selected
        }
        assert len(selected_cells) == 4
    finally:
        conn.close()


def test_map_elites_considers_only_cell_elites_before_same_cell_duplicates(
    tmp_path,
):
    conn = _open_fresh_db(tmp_path)
    try:
        experiment_id = _insert_experiment(conn)
        cell_a = _descriptor(
            nfp=3,
            aspect_band="lt_7p0",
            elongation_band="lt_2p5",
            triangularity_sign=-1,
        )
        cell_b = _descriptor(
            nfp=5,
            aspect_band="7p0_10p0",
            elongation_band="2p5_4p0",
            triangularity_sign=1,
        )
        _insert_strategy(
            conn,
            sha="a_elite",
            experiment_id=experiment_id,
            reward_ema=1.0,
            surprise_ema=0.0,
            descriptor=cell_a,
        )
        _insert_strategy(
            conn,
            sha="a_nonelite",
            experiment_id=experiment_id,
            reward_ema=0.0,
            surprise_ema=10.0,
            descriptor=cell_a,
        )
        _insert_strategy(
            conn,
            sha="b_elite",
            experiment_id=experiment_id,
            reward_ema=0.5,
            surprise_ema=0.0,
            descriptor=cell_b,
        )
        conn.commit()

        selected = select_lineages_for_parallel(
            conn,
            experiment_id=experiment_id,
            constellaration_sha="cs-main",
            k=2,
        )

        assert selected == ["a_elite", "b_elite"]
    finally:
        conn.close()


def test_map_elites_keeps_distinct_iota_bands_in_separate_cells(tmp_path):
    conn = _open_fresh_db(tmp_path)
    try:
        experiment_id = _insert_experiment(conn)
        low_iota = _descriptor(
            nfp=3,
            aspect_band="lt_7p0",
            elongation_band="lt_2p5",
            triangularity_sign=-1,
        )
        high_iota = {
            **low_iota,
            "iota_band": "gte_0p30",
        }
        weak_other_cell = _descriptor(
            nfp=5,
            aspect_band="gte_10p0",
            elongation_band="gte_4p0",
            triangularity_sign=1,
        )
        _insert_strategy(
            conn,
            sha="low_iota",
            experiment_id=experiment_id,
            reward_ema=1.0,
            descriptor=low_iota,
        )
        _insert_strategy(
            conn,
            sha="high_iota",
            experiment_id=experiment_id,
            reward_ema=0.9,
            descriptor=high_iota,
        )
        _insert_strategy(
            conn,
            sha="weak_other_cell",
            experiment_id=experiment_id,
            reward_ema=0.1,
            descriptor=weak_other_cell,
        )
        conn.commit()

        selected = select_lineages_for_parallel(
            conn,
            experiment_id=experiment_id,
            constellaration_sha="cs-main",
            k=2,
        )

        assert selected == ["low_iota", "high_iota"]
    finally:
        conn.close()
