"""Shared fixtures for harness tests.

Provides the SQLite world-model and candidate-row helpers, a local pinned
source for cycle integration tests, and a guard against live seed downloads.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_scientist.memory import hash_payload
from ai_scientist.memory.schema import init_db
from analysis.scripts import hf_source
from harness.promote import sweep_strategies
from harness.recorder import ensure_harness_table


@pytest.fixture()
def harness_db(tmp_path):
    """SQLite DB with full schema + harness_cycles table seeded with one experiment."""
    db_path = tmp_path / "test_harness.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES
            ('2026-01-01T00:00:00+00:00', '{}', 'test_sha', 'const_sha', NULL)
        """
    )
    conn.commit()
    ensure_harness_table(conn)
    yield conn
    conn.close()


@pytest.fixture
def archive_strategy(tmp_path: Path) -> Callable[[sqlite3.Connection], str]:
    """Publish a compatible proposal strategy in the test's experiment."""

    def archive(conn: sqlite3.Connection) -> str:
        staging_dir = tmp_path / "strategy_fixture"
        strategy_dir = staging_dir / "strategies"
        strategy_dir.mkdir(parents=True)
        (strategy_dir / "fixture.md").write_text(
            "---\nsummary: Synthetic proposal fixture\nparents: []\n---\n",
            encoding="utf-8",
        )
        (strategy_sha,) = sweep_strategies(conn, staging_dir, 1).inserted
        conn.commit()
        return strategy_sha

    return archive


def _insert_candidate_with_metric(
    conn: sqlite3.Connection,
    *,
    experiment_id: int = 1,
    problem: str = "p2",
    boundary: dict,
    feasibility: float,
    is_feasible: int,
    objective: float | None,
    violations: dict[str, float] | None = None,
) -> int:
    """Insert a candidate + metric row, returning candidate_id.

    ``objective=None`` models a failed evaluation: the candidate completed
    (status='done:…') but VMEC could not produce a metric. Both
    ``objective`` and ``objective_value`` are written NULL — matching
    the production schema (REAL, nullable) and what workers persist.
    """
    design_hash = hash_payload(boundary)
    cursor = conn.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status,
             design_hash, operator_family, model_route)
        VALUES (?, ?, ?, 1, ?, ?, 'test', 'test')
        """,
        (
            experiment_id,
            problem,
            json.dumps(boundary),
            f"done:{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}",
            design_hash,
        ),
    )
    candidate_id = cursor.lastrowid
    assert candidate_id is not None

    raw: dict = {"metrics": {"lgradB": objective, "aspect_ratio": 8.0}}
    if violations is not None:
        raw["violations"] = violations

    obj_val: float | None
    if objective is None:
        obj_val = None
    else:
        obj_val = -objective if problem == "p1" else objective

    conn.execute(
        """
        INSERT INTO metrics
            (candidate_id, raw_json, feasibility, objective, hv,
             is_feasible, objective_value)
        VALUES (?, ?, ?, ?, NULL, ?, ?)
        """,
        (candidate_id, json.dumps(raw), feasibility, objective, is_feasible, obj_val),
    )
    conn.commit()
    return int(candidate_id)


@pytest.fixture()
def insert_candidate_with_metric():
    """Return the candidate-insert helper as a callable."""
    return _insert_candidate_with_metric


@pytest.fixture(autouse=True)
def prevent_seed_downloads(monkeypatch):
    """Harness tests must supply source fixtures rather than acquire live HF data."""

    def unexpected_download(*args, **kwargs):
        pytest.fail("Unexpected seed download; provide a local source fixture")

    monkeypatch.setattr(hf_source, "_download", unexpected_download)


@pytest.fixture
def pinned_seed_source(tmp_path: Path, monkeypatch):
    """Pin two distinct train rows; ranking can select a different row ordinal."""
    root = tmp_path / "hf-source"
    directory = root / hf_source.REVISION
    directory.mkdir(parents=True)
    path = directory / "train-00000-of-00003.parquet"
    boundaries = [
        {
            "r_cos": [[1.0, 0.0], [0.1 + index * 0.01, 0.05]],
            "z_sin": [[0.0, 0.0], [0.0, 0.1]],
            "n_field_periods": 5 + 2 * index,
            "is_stellarator_symmetric": True,
        }
        for index in range(2)
    ]
    rows = [
        {
            "boundary.json": json.dumps(boundary),
            "metrics.aspect_ratio": 6.0 + index * 0.1,
            "metrics.qi": 0.00001,
            "metrics.vacuum_well": 0.01,
            "metrics.max_elongation": 3.0,
            "metrics.minimum_normalized_magnetic_gradient_scale_length": 7.0 + index,
            "metrics.flux_compression_in_regions_of_bad_curvature": 0.5,
            "metrics.edge_rotational_transform_over_n_field_periods": 0.35,
            "metrics.edge_magnetic_mirror_ratio": 0.1,
            "metrics.average_triangularity": -0.6,
        }
        for index, boundary in enumerate(boundaries)
    ]
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=1)
    shard = hf_source.Shard(
        "data/" + path.name, path.stat().st_size, hf_source._hash(path)
    )
    monkeypatch.setattr(hf_source, "SHARDS", (shard,))
    monkeypatch.setenv("HARNESS_HF_SOURCE_DIR", str(root))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return path, boundaries
