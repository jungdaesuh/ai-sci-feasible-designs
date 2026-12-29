"""Archive scores remain scoped to the benchmark problem."""

import json
import sqlite3
import subprocess
import sys

import pytest

from harness.archive_proxima import (
    compatible_strategy_sha,
    compatible_neighbors,
    experiment_compatibility,
    strategy_archive_sha,
)
from harness.governor import import_priors_from_compatible_run_dbs
from harness.strategy_selection import select_lineages_for_parallel


def test_archive_lookup_preserves_active_compatibility_query(harness_db):
    key = experiment_compatibility(harness_db, 1)
    rows = harness_db.execute(
        "SELECT archive_compatibility(constellaration_sha, config_json) "
        "FROM experiments CROSS JOIN (VALUES (1), (2), (3)) WHERE id=1"
    )
    assert rows.fetchone()[0] == key
    assert compatible_strategy_sha(harness_db, "missing", key) is None
    assert experiment_compatibility(harness_db, 1) == key
    assert [row[0] for row in rows] == [key, key]


@pytest.mark.parametrize("bounded", [False, True])
def test_cross_problem_archive_ranking(tmp_path, bounded, real_constellaration):
    keys = {}
    for problem in ("p1", "p2", "p3"):
        db = tmp_path / f"{problem}.sqlite"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.p3_init_run",
                "--problem",
                problem,
                "--db",
                str(db),
                "--run-root",
                str(tmp_path / "runs"),
            ],
            check=True,
            capture_output=True,
        )
        with sqlite3.connect(db) as conn:
            config, keys[problem] = conn.execute(
                "SELECT config_json, constellaration_sha FROM experiments"
            ).fetchone()
            assert json.loads(config)["problem"] == problem
            conn.execute(
                """INSERT INTO strategies
                   (sha,content_sha,experiment_id,summary,kind,provenance,reward_ema,
                   feasibility_distance_ema,visits,feasible_count,created_at)
                   VALUES (?,?,1,?,'novel','agent_authored',?,0,1,1,'today')""",
                (
                    problem,
                    problem,
                    f"Measured only for {problem}",
                    {"p1": -2, "p2": 8, "p3": 3}[problem],
                ),
            )
    print("fresh solver keys", keys)
    assert keys["p2"] == keys["p3"] and keys["p1"] != keys["p2"]
    with sqlite3.connect(tmp_path / "p3.sqlite") as conn:
        conn.row_factory = sqlite3.Row
        imported = import_priors_from_compatible_run_dbs(
            conn, str(tmp_path / "p2.sqlite"), keys["p3"], k=8 if bounded else None
        )
        selected = select_lineages_for_parallel(
            conn, experiment_id=1, constellaration_sha=keys["p3"], k=1
        )
        print("P3 imported P2 strategies", imported.strategies, "P3 chose", selected)
        assert imported.strategies == 0 and selected == ["p3"]
        # Same-problem evidence still imports and remains selectable.
        with sqlite3.connect(tmp_path / "p2.sqlite") as source:
            source.execute(
                "UPDATE experiments SET config_json=?", (json.dumps({"problem": "p3"}),)
            )
        imported = import_priors_from_compatible_run_dbs(
            conn, str(tmp_path / "p2.sqlite"), keys["p3"], k=8 if bounded else None
        )
        assert imported.strategies == 1
        assert select_lineages_for_parallel(
            conn, experiment_id=1, constellaration_sha=keys["p3"], k=1
        ) == ["p2"]
        conn.execute(
            "INSERT INTO strategy_edges(parent_sha, child_sha) VALUES ('p3', 'p2')"
        )
        assert compatible_neighbors(
            conn, "p3", experiment_compatibility(conn, 1), direction="children"
        )
        conn.execute(
            "INSERT INTO experiments(started_at, config_json, git_sha, constellaration_sha) VALUES ('today', ?, 'test', ?)",
            (json.dumps({"problem": "p2"}), keys["p3"]),
        )
        other_id = conn.execute("SELECT MAX(id) FROM experiments").fetchone()[0]
        other_key = experiment_compatibility(conn, other_id)
        assert compatible_strategy_sha(conn, "p3", other_key) is None
        assert strategy_archive_sha(conn, "p3", other_key) != "p3"

        conn.execute(
            "INSERT INTO candidates(experiment_id, problem, params_json, seed, status, design_hash, operator_family) "
            "VALUES (?, 'p2', '{}', 0, 'done:today', 'mixed', 'p3')",
            (other_id,),
        )
        assert (
            compatible_strategy_sha(conn, "p3", experiment_compatibility(conn, 1))
            is None
        )
