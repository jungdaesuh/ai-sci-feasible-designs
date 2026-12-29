"""Tests for ``harness.promote`` strategy sweep + reward attribution.

W1B slice of STRATEGY_ARCHIVE_PLAN.md. Covers:

  * ``sweep_strategies`` — frontmatter parsing, idempotency, edge
    creation, skip-and-log on malformed YAML, FK guard on parents.
  * ``compute_strategy_sha`` — content-only hashing semantics.
  * ``attribute_rewards`` — Welford-then-EMA semantics, visit
    increment, untagged-candidate exclusion.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import pytest

from harness.archive_proxima import strategy_archive_sha
from harness.promote import (
    SweepResult,
    _update_running_mean,
    attribute_rewards,
    compute_strategy_sha,
    populate_behavior_descriptors,
    sweep_strategies,
)
from harness.strategy_config import StrategyArchiveConfig
from harness.tools import ToolContext, ToolError, validate_proposal_strategy_tags

# A boundary just well-formed enough for candidates rows we insert
# directly via SQL — we don't go through ``promote_atomic`` here.
_VALID_BOUNDARY = {
    "r_cos": [[0.0, 1.0, 0.0]],
    "z_sin": [[0.0, 0.0, 0.0]],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}


def _staging(tmp_path: Path) -> Path:
    s = tmp_path / "cycle_0001_staging"
    s.mkdir(parents=True, exist_ok=True)
    return s


def _strategies_dir(staging_dir: Path) -> Path:
    d = staging_dir / "strategies"
    d.mkdir(exist_ok=True)
    return d


def _write_strategy(
    strategies_dir: Path,
    name: str,
    *,
    summary: str = "rotating ellipse, low aspect",
    parents: list[str] | None = None,
    kind: str | None = None,
    body: str = "rationale body\n",
) -> Path:
    """Write a well-formed strategy markdown into ``strategies_dir``."""
    parents = parents if parents is not None else []
    parents_yaml = "[" + ", ".join(f'"{p}"' for p in parents) + "]"
    lines = [
        "---",
        f'summary: "{summary}"',
        f"parents: {parents_yaml}",
    ]
    if kind is not None:
        lines.append(f'kind: "{kind}"')
    lines.append("---")
    text = "\n".join(lines) + "\n" + body
    path = strategies_dir / name
    path.write_text(text, encoding="utf-8")
    return path


def _insert_candidate_with_metric(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    operator_family: str,
    seed: int,
    objective_value: float | None,
    feasibility: float = 0.0,
    is_feasible: int = 0,
    raw_json: dict | None = None,
    cycle_id: int | None = None,
) -> int:
    """Insert a candidate + metric row, returning the candidate id.

    Mirrors the production INSERT shape used by ``enqueue_candidate``,
    with the strategy SHA carried in ``operator_family``. When
    ``cycle_id`` is omitted it defaults to ``seed // 1000`` (the
    legacy mapping in ``promote_atomic`` — keeps existing tests
    deterministic after the M4 schema migration).
    """
    if cycle_id is None:
        cycle_id = seed // 1000
    cursor = conn.execute(
        """
        INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status,
             design_hash, lineage_parent_hashes_json, novelty_score,
             operator_family, model_route, cycle_id)
        VALUES (?, 'p1', ?, ?, 'pending', ?, '[]', NULL, ?, 'test', ?)
        """,
        (
            experiment_id,
            json.dumps(_VALID_BOUNDARY),
            seed,
            f"hash-{seed}",
            operator_family,
            cycle_id,
        ),
    )
    last = cursor.lastrowid
    assert last is not None
    candidate_id = int(last)
    conn.execute(
        """
        INSERT INTO metrics
            (candidate_id, raw_json, feasibility, objective, hv,
             is_feasible, objective_value)
        VALUES (?, ?, ?, ?, NULL, ?, ?)
        """,
        (
            candidate_id,
            json.dumps({} if raw_json is None else raw_json),
            feasibility,
            objective_value,
            is_feasible,
            objective_value,
        ),
    )
    return candidate_id


class TestSweepStrategies:
    def test_sweep_returns_empty_when_no_strategies_dir(self, tmp_path, harness_db):
        s = _staging(tmp_path)
        result = sweep_strategies(harness_db, s, experiment_id=1)
        assert result == SweepResult(inserted=(), skipped=())

    def test_sweep_inserts_valid_root_strategy(self, tmp_path, harness_db):
        s = _staging(tmp_path)
        d = _strategies_dir(s)
        _write_strategy(d, "a.md", summary="root strategy", parents=[])

        result = sweep_strategies(harness_db, s, experiment_id=1)

        assert len(result.inserted) == 1
        assert result.skipped == ()
        sha = result.inserted[0]
        row = harness_db.execute(
            "SELECT sha, summary, kind, provenance, reward_ema, surprise_ema, visits "
            "FROM strategies WHERE sha = ?",
            (sha,),
        ).fetchone()
        assert row is not None
        assert row[0] == sha
        assert row[1] == "root strategy"
        assert row[2] == "novel"  # inferred from empty parents
        assert row[3] == "agent_authored"
        assert row[4] is None  # reward_ema NULL until first observation
        assert row[5] is None  # surprise_ema NULL until first observation
        assert row[6] == 0  # visits

    def test_sweep_strategies_inserts_valid_entries_and_edges_with_parents(
        self, tmp_path, harness_db
    ):
        s = _staging(tmp_path)
        d = _strategies_dir(s)
        _write_strategy(d, "a.md", summary="parent A", parents=[])
        _write_strategy(d, "b.md", summary="parent B", parents=[])

        first = sweep_strategies(harness_db, s, experiment_id=1)
        assert len(first.inserted) == 2
        parent_a, parent_b = first.inserted

        # Second sweep adds a crossover child referencing both parents.
        d2 = _strategies_dir(_staging(tmp_path / "cycle2"))
        _write_strategy(
            d2,
            "c.md",
            summary="crossover child",
            parents=[parent_a, parent_b],
        )
        result = sweep_strategies(
            harness_db, _staging(tmp_path / "cycle2"), experiment_id=1
        )
        assert len(result.inserted) == 1
        child_sha = result.inserted[0]

        child_row = harness_db.execute(
            "SELECT kind FROM strategies WHERE sha = ?", (child_sha,)
        ).fetchone()
        assert child_row[0] == "crossover"

        edges = harness_db.execute(
            "SELECT parent_sha, child_sha FROM strategy_edges "
            "WHERE child_sha = ? ORDER BY parent_sha",
            (child_sha,),
        ).fetchall()
        assert {(r[0], r[1]) for r in edges} == {
            (parent_a, child_sha),
            (parent_b, child_sha),
        }

    def test_sweep_strategies_creates_dag_edges_for_multi_parent(
        self, tmp_path, harness_db
    ):
        s = _staging(tmp_path)
        d = _strategies_dir(s)
        _write_strategy(d, "p1.md", summary="parent 1", parents=[])
        _write_strategy(d, "p2.md", summary="parent 2", parents=[])
        _write_strategy(d, "p3.md", summary="parent 3", parents=[])
        first = sweep_strategies(harness_db, s, experiment_id=1)
        p_a, p_b, p_c = first.inserted

        s2 = _staging(tmp_path / "c2")
        d2 = _strategies_dir(s2)
        _write_strategy(d2, "child.md", parents=[p_a, p_b, p_c])
        result = sweep_strategies(harness_db, s2, experiment_id=1)
        child = result.inserted[0]

        rows = harness_db.execute(
            "SELECT parent_sha FROM strategy_edges WHERE child_sha = ? "
            "ORDER BY parent_sha",
            (child,),
        ).fetchall()
        assert {r[0] for r in rows} == {p_a, p_b, p_c}

    def test_sweep_strategies_is_idempotent(self, tmp_path, harness_db):
        s = _staging(tmp_path)
        d = _strategies_dir(s)
        _write_strategy(d, "a.md", summary="root", parents=[])
        first = sweep_strategies(harness_db, s, experiment_id=1)
        second = sweep_strategies(harness_db, s, experiment_id=1)
        assert len(first.inserted) == 1
        # Same SHA second time: not re-inserted, not in skipped (idempotent
        # silent skip distinct from frontmatter failure skip).
        assert second.inserted == ()
        assert second.skipped == ()
        count = harness_db.execute(
            "SELECT COUNT(*) FROM strategies WHERE sha = ?", (first.inserted[0],)
        ).fetchone()[0]
        assert count == 1

    def test_sweep_strategies_skips_malformed_yaml_without_blocking_valid_files(
        self, tmp_path, harness_db
    ):
        s = _staging(tmp_path)
        d = _strategies_dir(s)
        # File 1: malformed (no closing fence)
        (d / "broken.md").write_text("---\nsummary: missing close\n", encoding="utf-8")
        # File 2: malformed (no opening fence)
        (d / "no_open.md").write_text("plain markdown\n", encoding="utf-8")
        # File 3: malformed (YAML is a list, not a mapping)
        (d / "list_frontmatter.md").write_text(
            "---\n- a\n- b\n---\nbody\n", encoding="utf-8"
        )
        # File 4: malformed (missing required 'summary')
        (d / "no_summary.md").write_text(
            "---\nparents: []\n---\nbody\n", encoding="utf-8"
        )
        # File 5: valid
        _write_strategy(d, "valid.md", summary="valid one", parents=[])

        result = sweep_strategies(harness_db, s, experiment_id=1)

        assert len(result.inserted) == 1
        skipped_names = sorted(name for name, _ in result.skipped)
        assert skipped_names == [
            "broken.md",
            "list_frontmatter.md",
            "no_open.md",
            "no_summary.md",
        ]
        # All skip reasons start with "frontmatter:"
        assert all(reason.startswith("frontmatter:") for _, reason in result.skipped)

    def test_sweep_strategies_skipped_files_do_not_roll_back_valid_inserts(
        self, tmp_path, harness_db
    ):
        s = _staging(tmp_path)
        d = _strategies_dir(s)
        (d / "broken.md").write_text("not frontmatter\n", encoding="utf-8")
        _write_strategy(d, "ok.md", summary="ok", parents=[])
        result = sweep_strategies(harness_db, s, experiment_id=1)
        assert len(result.inserted) == 1
        # Valid row persisted; broken file logged.
        assert (
            harness_db.execute(
                "SELECT COUNT(*) FROM strategies WHERE sha = ?", (result.inserted[0],)
            ).fetchone()[0]
            == 1
        )

    def test_sweep_explicit_kind_overrides_inference(self, tmp_path, harness_db):
        s = _staging(tmp_path)
        d = _strategies_dir(s)
        # Empty parents would infer 'novel', but explicit 'library' wins.
        _write_strategy(
            d, "lib.md", summary="library entry", parents=[], kind="library"
        )
        result = sweep_strategies(harness_db, s, experiment_id=1)
        sha = result.inserted[0]
        row = harness_db.execute(
            "SELECT kind FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()
        assert row[0] == "library"

    def test_sweep_infers_mutate_for_single_parent(self, tmp_path, harness_db):
        s = _staging(tmp_path)
        d = _strategies_dir(s)
        _write_strategy(d, "root.md", parents=[])
        first = sweep_strategies(harness_db, s, experiment_id=1)
        parent = first.inserted[0]

        s2 = _staging(tmp_path / "c2")
        d2 = _strategies_dir(s2)
        _write_strategy(d2, "child.md", parents=[parent])
        result = sweep_strategies(harness_db, s2, experiment_id=1)

        row = harness_db.execute(
            "SELECT kind FROM strategies WHERE sha = ?", (result.inserted[0],)
        ).fetchone()
        assert row[0] == "mutate"

    def test_sweep_strategies_skips_strategy_with_missing_parent_sha(
        self, tmp_path, harness_db
    ):
        """C2 fix: an unknown parent SHA must NOT raise an FK
        ``IntegrityError`` that would roll back the whole cycle's
        candidate INSERTs. Instead the per-file skip-and-log path engages
        for the bad strategy while other valid strategies in the same
        sweep still commit."""
        s = _staging(tmp_path)
        d = _strategies_dir(s)
        _write_strategy(d, "ok.md", summary="ok valid", parents=[])
        _write_strategy(
            d,
            "bad.md",
            summary="parent does not exist",
            parents=["deadbeefdead"],
        )
        result = sweep_strategies(harness_db, s, experiment_id=1)

        # The valid root strategy commits; the bad-parent strategy is
        # skipped with a frontmatter-error log message.
        assert len(result.inserted) == 1
        skipped_names = sorted(name for name, _ in result.skipped)
        assert skipped_names == ["bad.md"]
        assert "parent sha" in result.skipped[0][1]

        # No bad strategy_edges leaked into the DB.
        edge_count = harness_db.execute(
            "SELECT COUNT(*) FROM strategy_edges WHERE parent_sha = 'deadbeefdead'"
        ).fetchone()[0]
        assert edge_count == 0

    def test_sweep_allows_parent_authored_earlier_in_same_sweep(
        self, tmp_path, harness_db
    ):
        """C2 fix: a parent inserted earlier in the same sweep is
        legal — the validator considers ``inserted_this_sweep`` SHAs as
        already known even before commit. Mirrors the rare-but-legal
        ``run_python`` call that emits A + child-of-A together.

        Lexically the parent file MUST sort before the child file for
        :func:`sweep_strategies` to insert the parent first; ``a_parent``
        precedes ``b_child``.
        """
        s = _staging(tmp_path)
        d = _strategies_dir(s)
        parent_path = _write_strategy(d, "a_parent.md", summary="parent", parents=[])
        # Compute parent SHA the way the sweep will: content-only.
        parent_text = parent_path.read_text(encoding="utf-8")
        parent_sha = compute_strategy_sha(parent_text)
        _write_strategy(d, "b_child.md", summary="child", parents=[parent_sha])

        result = sweep_strategies(harness_db, s, experiment_id=1)
        assert len(result.inserted) == 2
        assert result.skipped == ()

        # Edge: parent → child
        edge = harness_db.execute(
            "SELECT parent_sha, child_sha FROM strategy_edges"
        ).fetchone()
        assert edge[0] == parent_sha

    def test_sweep_preserves_transferred_parent_visit_on_fresh_child_citation(
        self, tmp_path, harness_db
    ):
        harness_db.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 reward_ema, surprise_ema, visits, created_at)
            VALUES ('parent000001', 1, 'transferred', 'novel',
                    'transferred_from_exp_2', 0.1, NULL, 0,
                    '2026-01-01T00:00:00+00:00')
            """
        )
        s = _staging(tmp_path)
        d = _strategies_dir(s)
        _write_strategy(d, "child.md", parents=["parent000001"])

        result = sweep_strategies(harness_db, s, experiment_id=1)

        assert len(result.inserted) == 1
        row = harness_db.execute(
            "SELECT visits FROM strategies WHERE sha = 'parent000001'"
        ).fetchone()
        assert row["visits"] == 0

    def test_sweep_runs_in_caller_transaction(self, tmp_path, harness_db):
        """sweep_strategies does NOT commit — caller controls the txn."""
        s = _staging(tmp_path)
        d = _strategies_dir(s)
        _write_strategy(d, "a.md", parents=[])

        # Run sweep but DO NOT commit; open a fresh read-only connection
        # and confirm the strategy is not yet durably visible.
        sweep_strategies(harness_db, s, experiment_id=1)
        db_path = next(
            iter(
                p
                for p in harness_db.execute("PRAGMA database_list").fetchall()
                if p[1] == "main"
            )
        )[2]
        ro = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            uncommitted = ro.execute("SELECT COUNT(*) FROM strategies").fetchone()[0]
        finally:
            ro.close()
        # Uncommitted writes are not visible to a separate connection.
        assert uncommitted == 0
        harness_db.commit()
        # After commit, it is visible.
        ro = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            committed = ro.execute("SELECT COUNT(*) FROM strategies").fetchone()[0]
        finally:
            ro.close()
        assert committed == 1


class TestComputeStrategySha:
    def test_content_hash_preserves_existing_strategy_identity(self):
        """Keep content-only strategy references stable across archive runs."""
        text = '---\nsummary: "x"\nparents: []\n---\nbody\n'
        assert compute_strategy_sha(text) == "8410d1b4eeda"

    def test_different_content_yields_different_sha(self):
        assert compute_strategy_sha("body a") != compute_strategy_sha("body b")

    def test_frontmatter_edit_changes_sha(self):
        """N5 fix: editing ``parents:`` in the YAML frontmatter must produce
        a new SHA (so DAG edits never silently overwrite history)."""
        without = '---\nsummary: "x"\nparents: []\n---\nbody\n'
        with_parent = '---\nsummary: "x"\nparents: ["abc123def456"]\n---\nbody\n'
        assert compute_strategy_sha(without) != compute_strategy_sha(with_parent)

    def test_sha_is_12_hex_chars(self):
        sha = compute_strategy_sha("body")
        assert len(sha) == 12
        assert all(c in "0123456789abcdef" for c in sha)


class TestAttributeRewards:
    def _seed_strategy(
        self,
        conn: sqlite3.Connection,
        sha: str,
        *,
        experiment_id: int = 1,
        reward_ema: float | None = None,
        visits: int = 0,
    ) -> None:
        conn.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 reward_ema, surprise_ema, visits, created_at)
            VALUES (?, ?, 's', 'novel', 'agent_authored',
                    ?, NULL, ?, '2026-01-01T00:00:00+00:00')
            """,
            (sha, experiment_id, reward_ema, visits),
        )

    def test_attribute_rewards_uses_welford_on_first_observation(self, harness_db):
        """First observation must be stored directly, NOT halved by EMA."""
        sha = "abc123def456"
        self._seed_strategy(harness_db, sha, reward_ema=None, visits=0)
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=4_000,  # cycle 4
            objective_value=0.8,
        )

        attribute_rewards(harness_db, cycle_id=4, experiment_id=1)

        row = harness_db.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()
        assert row[0] == pytest.approx(0.8), (
            "Welford on first observation: stored directly, NOT 0.5*0.8 + 0.5*0"
        )
        assert row[1] == 1

    def test_attribute_rewards_uses_ema_after_first_observation(self, harness_db):
        sha = "ema12345abcd"
        self._seed_strategy(harness_db, sha, reward_ema=0.6, visits=1)
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=5_000,  # cycle 5
            objective_value=1.0,
        )

        attribute_rewards(harness_db, cycle_id=5, experiment_id=1)

        row = harness_db.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()
        # EMA with alpha=0.5: 0.5*1.0 + 0.5*0.6 = 0.8
        assert row[0] == pytest.approx(0.8)
        assert row[1] == 2

    def test_attribute_rewards_increments_visits(self, harness_db):
        sha = "visits000001"
        self._seed_strategy(harness_db, sha, reward_ema=0.5, visits=3)
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=2_000,
            objective_value=0.5,
        )
        attribute_rewards(harness_db, cycle_id=2, experiment_id=1)
        visits = harness_db.execute(
            "SELECT visits FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()[0]
        assert visits == 4

    def test_attribute_rewards_skips_untagged_candidates(self, harness_db):
        """operator_family='' candidates must not contribute to any reward."""
        sha = "tagged000001"
        self._seed_strategy(harness_db, sha, reward_ema=None, visits=0)
        # Untagged candidate at the same cycle
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family="",
            seed=6_000,
            objective_value=999.0,  # would dominate MAX if not excluded
        )
        # Tagged candidate at the same cycle
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=6_001,
            objective_value=0.42,
        )

        attribute_rewards(harness_db, cycle_id=6, experiment_id=1)

        row = harness_db.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()
        assert row[0] == pytest.approx(0.42)
        assert row[1] == 1

    def test_attribute_rewards_uses_max_over_candidates(self, harness_db):
        sha = "maxxxxxxxxxx"
        self._seed_strategy(harness_db, sha, reward_ema=None, visits=0)
        for idx, obj in enumerate([0.2, 0.9, 0.5]):
            _insert_candidate_with_metric(
                harness_db,
                experiment_id=1,
                operator_family=sha,
                seed=7_000 + idx,
                objective_value=obj,
            )
        attribute_rewards(harness_db, cycle_id=7, experiment_id=1)
        reward = harness_db.execute(
            "SELECT reward_ema FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()[0]
        # MAX(0.2, 0.9, 0.5) = 0.9, stored directly on first observation.
        assert reward == pytest.approx(0.9)

    def test_attribute_rewards_ignores_null_objective_values(self, harness_db):
        """NULL objective values do not feed the reward EMA."""
        sha = "nullobj11111"
        self._seed_strategy(harness_db, sha, reward_ema=None, visits=0)
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=8_000,
            objective_value=None,
        )
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=8_001,
            objective_value=0.3,
        )
        attribute_rewards(harness_db, cycle_id=8, experiment_id=1)
        row = harness_db.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()
        reward_ema, visits = row
        assert reward_ema == pytest.approx(0.3)
        assert visits == 1

    def test_attribute_rewards_counts_null_only_emission_as_visit_then_direct_reward(
        self, harness_db
    ):
        sha = "allnull11111"
        self._seed_strategy(harness_db, sha, reward_ema=None, visits=0)
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=8_000,
            objective_value=None,
        )

        attribute_rewards(harness_db, cycle_id=8, experiment_id=1)

        row = harness_db.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()
        reward_ema, visits = row
        assert reward_ema is None
        assert visits == 1
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=9_000,
            objective_value=0.8,
        )

        attribute_rewards(harness_db, cycle_id=9, experiment_id=1)

        row = harness_db.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()
        reward_ema, visits = row
        assert reward_ema == pytest.approx(0.8)
        assert visits == 2

    def test_attribute_rewards_logs_attribution_counts(self, harness_db, caplog):
        sha = "logcounts001"
        self._seed_strategy(harness_db, sha, reward_ema=None, visits=0)
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=8_000,
            objective_value=None,
        )
        caplog.set_level(logging.INFO, logger="harness.promote")

        attribute_rewards(harness_db, cycle_id=8, experiment_id=1)

        assert (
            "attribute_rewards: cycle=8 visited=1 updated=0 "
            "feasibility_updated=1 null_reward=1 strategies" in caplog.text
        )

    def test_attribute_rewards_records_feasibility_distance_and_constraints(
        self, harness_db
    ):
        sha = "evidence0001"
        self._seed_strategy(harness_db, sha, reward_ema=None, visits=0)
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=10_000,
            objective_value=-2.5,
            feasibility=0.30,
            raw_json={
                "violations": {
                    "iota_edge": 0.10,
                    "average_triangularity": -0.20,
                }
            },
        )
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=10_001,
            objective_value=-2.0,
            feasibility=0.20,
            raw_json={"violations": {"iota_edge": 0.04}},
        )
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=10_002,
            objective_value=-2.2,
            feasibility=0.0,
            is_feasible=1,
            raw_json={"violations": {}},
        )

        attribute_rewards(harness_db, cycle_id=10, experiment_id=1)

        row = harness_db.execute(
            """
            SELECT reward_ema, feasibility_distance_ema, feasible_count,
                   constraint_overshoot_json, visits
            FROM strategies
            WHERE sha = ?
            """,
            (sha,),
        ).fetchone()
        assert row["reward_ema"] == pytest.approx(-2.0)
        assert row["feasibility_distance_ema"] == pytest.approx(0.0)
        assert row["feasible_count"] == 1
        assert row["visits"] == 1
        overshoots = json.loads(row["constraint_overshoot_json"])
        assert overshoots["iota_edge"]["n_violating"] == 2
        assert overshoots["iota_edge"]["mean_overshoot"] == pytest.approx(0.07)

    def test_attribute_rewards_filters_inf_feasibility_distance(self, harness_db):
        sha = "filterinf01"
        self._seed_strategy(harness_db, sha, reward_ema=None, visits=0)
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=10_000,
            objective_value=-2.5,
            feasibility=0.4,
            raw_json={"violations": {"iota_edge": 0.40}},
        )
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=10_001,
            objective_value=-2.0,
            feasibility=float("inf"),
            raw_json={"violations": {}},
        )
        attribute_rewards(harness_db, cycle_id=10, experiment_id=1)
        row = harness_db.execute(
            "SELECT feasibility_distance_ema FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()
        assert row["feasibility_distance_ema"] == pytest.approx(0.4)

    def test_attribute_rewards_all_inf_leaves_ema_none(self, harness_db):
        sha = "allinf0001"
        self._seed_strategy(harness_db, sha, reward_ema=None, visits=0)
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=10_000,
            objective_value=None,
            feasibility=float("inf"),
            raw_json={"violations": {}},
        )
        attribute_rewards(harness_db, cycle_id=10, experiment_id=1)
        row = harness_db.execute(
            "SELECT feasibility_distance_ema FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()
        assert row["feasibility_distance_ema"] is None

    def test_attribute_rewards_scopes_by_cycle(self, harness_db):
        sha = "scopecycle00"
        self._seed_strategy(harness_db, sha, reward_ema=None, visits=0)
        # Cycle 3 candidate that we are attributing.
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=3_000,
            objective_value=0.4,
        )
        # Cycle 9 candidate — must NOT be counted in cycle 3 attribution.
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=9_000,
            objective_value=999.0,
        )
        attribute_rewards(harness_db, cycle_id=3, experiment_id=1)
        reward = harness_db.execute(
            "SELECT reward_ema FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()[0]
        assert reward == pytest.approx(0.4)

    def test_attribute_rewards_noop_when_no_matching_candidates(self, harness_db):
        sha = "noopnoopnoop"
        self._seed_strategy(harness_db, sha, reward_ema=None, visits=0)
        attribute_rewards(harness_db, cycle_id=99, experiment_id=1)
        row = harness_db.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()
        assert row[0] is None
        assert row[1] == 0

    def test_attribute_rewards_uses_cycle_id_not_seed_range(self, harness_db):
        """M4 fix: scoping uses ``candidates.cycle_id`` exclusively, NOT
        the legacy ``seed BETWEEN cycle_id*1000 AND cycle_id*1000 + 999``
        window. Above 999 candidates per cycle the seed window aliases
        into the next cycle's range; with explicit cycle_id, each
        cycle's attribution stays scoped to its own candidates.

        Setup: cycle 5 emits 1500 candidates whose seed values overflow
        into the (seed BETWEEN 6000 AND 6999) band that cycle 6 would
        traditionally claim. Attributing cycle 6 must NOT pick up any
        of those overflow rows.
        """
        sha_c5 = "cyclefiveea1"
        sha_c6 = "cyclesixstr1"
        self._seed_strategy(harness_db, sha_c5, reward_ema=None, visits=0)
        self._seed_strategy(harness_db, sha_c6, reward_ema=None, visits=0)
        # Cycle 5: 1500 rows with seeds that overflow into the
        # (6000..6999) range traditionally claimed by cycle 6.
        for idx in range(1500):
            _insert_candidate_with_metric(
                harness_db,
                experiment_id=1,
                operator_family=sha_c5,
                seed=5_000
                + idx,  # 5000..6499 — last 500 are inside cycle 6's seed band
                objective_value=0.9,
                cycle_id=5,
            )
        # Cycle 6: a single legitimate candidate at seed 6_900 (also in
        # the 6000..6999 band).
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha_c6,
            seed=6_900,
            objective_value=0.3,
            cycle_id=6,
        )

        # Attribute cycle 6: must see ONLY the sha_c6 row (objective 0.3),
        # never any of cycle 5's overflow.
        attribute_rewards(harness_db, cycle_id=6, experiment_id=1)
        row_c6 = harness_db.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (sha_c6,)
        ).fetchone()
        assert row_c6[0] == pytest.approx(0.3)
        assert row_c6[1] == 1

        # And cycle 5's reward_ema is untouched (would have been 0.9 if
        # attributed; we deliberately did NOT attribute cycle 5 yet).
        row_c5_pre = harness_db.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (sha_c5,)
        ).fetchone()
        assert row_c5_pre[0] is None
        assert row_c5_pre[1] == 0

        # Sanity: attributing cycle 5 picks up its own 1500 rows
        # (MAX = 0.9, written once via Welford).
        attribute_rewards(harness_db, cycle_id=5, experiment_id=1)
        row_c5_post = harness_db.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (sha_c5,)
        ).fetchone()
        assert row_c5_post[0] == pytest.approx(0.9)
        assert row_c5_post[1] == 1


class TestAttributeRewardsUnregisteredOperatorFamily:
    """An evaluated candidate whose ``operator_family`` has no ``strategies``
    row must NOT crash the run AND must NOT pollute strategy selection.

    The live crash (``ValueError: strategies row
    'p1_nfp5_negtri_inflate' not found`` at ``_increment_strategy_visit``)
    happened because the agent wrote a free-text ``operator_family``
    sidecar that named no ``strategies/<stem>.md``; the sandbox passed
    the bare label through to ``candidates.operator_family`` and
    ``sweep_strategies`` never inserted a row for it. ``attribute_rewards``
    then iterated evidence for that family and hard-raised on the missing
    row.

    The fix canonicalizes any ``operator_family`` matching NO ``strategies``
    row down to untagged (``''``) *before* collecting evidence. Such a label
    is not a content-addressed strategy — it is a hallucinated free-text
    name — so the right repair is to drop the tag, not to mint a strategy
    row. Minting would give the junk label a real reward EMA + behavior
    descriptor and make it a selectable parent that skews the search. The
    candidate itself is retained (its metrics still count globally); only
    its bogus strategy tag is blanked.
    """

    _UNREGISTERED = "p1_nfp5_negtri_inflate"

    def test_unregistered_operator_family_blanked_no_crash_no_pollution(
        self, harness_db
    ):
        # No _seed_strategy call: the strategies table has NO row for this
        # free-text label, exactly as in the live crash.
        pre = harness_db.execute(
            "SELECT COUNT(*) FROM strategies WHERE sha = ?", (self._UNREGISTERED,)
        ).fetchone()[0]
        assert pre == 0

        candidate_id = _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=self._UNREGISTERED,
            seed=11_000,
            objective_value=0.55,
            feasibility=0.20,
            is_feasible=0,
            raw_json={"violations": {"iota_edge": 0.05}},
            cycle_id=11,
        )

        # Must complete without raising ValueError (it raised before the fix).
        attribute_rewards(harness_db, cycle_id=11, experiment_id=1)

        # No new strategies row was minted for the hallucinated label.
        post = harness_db.execute(
            "SELECT COUNT(*) FROM strategies WHERE sha = ?", (self._UNREGISTERED,)
        ).fetchone()[0]
        assert post == 0
        # The whole strategies table is still empty — nothing selectable.
        total = harness_db.execute("SELECT COUNT(*) FROM strategies").fetchone()[0]
        assert total == 0

        # The candidate survives; only its bogus tag is blanked to untagged.
        of = harness_db.execute(
            "SELECT operator_family FROM candidates WHERE id = ?", (candidate_id,)
        ).fetchone()[0]
        assert of == ""

    def test_unregistered_null_objective_family_blanked_no_row(self, harness_db):
        """An unregistered family that only produced objective-less
        emissions is also blanked to untagged — no strategies row, no
        visit accounting (untagged candidates do not contribute)."""
        candidate_id = _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=self._UNREGISTERED,
            seed=12_000,
            objective_value=None,
            cycle_id=12,
        )

        attribute_rewards(harness_db, cycle_id=12, experiment_id=1)

        row = harness_db.execute(
            "SELECT * FROM strategies WHERE sha = ?", (self._UNREGISTERED,)
        ).fetchone()
        assert row is None
        of = harness_db.execute(
            "SELECT operator_family FROM candidates WHERE id = ?", (candidate_id,)
        ).fetchone()[0]
        assert of == ""

    def test_registered_family_still_attributes_alongside_unregistered(
        self, harness_db
    ):
        """A legitimately-registered family attributes normally even when an
        unregistered label rides in the same cycle: the registered SHA keeps
        its reward/visit accounting, the junk label is blanked, and exactly
        the one real strategy row exists."""
        registered = "regstrat0001"
        harness_db.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 reward_ema, surprise_ema, visits, created_at)
            VALUES (?, 1, 's', 'novel', 'agent_authored',
                    NULL, NULL, 0, '2026-01-01T00:00:00+00:00')
            """,
            (registered,),
        )
        reg_candidate = _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=registered,
            seed=16_000,
            objective_value=0.7,
            cycle_id=16,
        )
        junk_candidate = _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=self._UNREGISTERED,
            seed=16_001,
            objective_value=0.9,  # would dominate if it were attributed
            cycle_id=16,
        )

        attribute_rewards(harness_db, cycle_id=16, experiment_id=1)

        # Registered family attributes normally (Welford first observation).
        reg_row = harness_db.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (registered,)
        ).fetchone()
        assert reg_row["reward_ema"] == pytest.approx(0.7)
        assert reg_row["visits"] == 1
        # The registered candidate keeps its tag; the junk one is blanked.
        assert (
            harness_db.execute(
                "SELECT operator_family FROM candidates WHERE id = ?", (reg_candidate,)
            ).fetchone()[0]
            == registered
        )
        assert (
            harness_db.execute(
                "SELECT operator_family FROM candidates WHERE id = ?", (junk_candidate,)
            ).fetchone()[0]
            == ""
        )
        # Exactly one strategy row total — no junk minted.
        total = harness_db.execute("SELECT COUNT(*) FROM strategies").fetchone()[0]
        assert total == 1

    def test_imported_prior_sha_survives_canonicalization(self, harness_db):
        """A legitimately-imported prior strategy SHA (e.g. transferred from
        another compatible experiment) keeps its tag and attributes normally."""
        imported = "imported0001"
        harness_db.execute(
            """INSERT INTO experiments
            (id, started_at, config_json, git_sha, constellaration_sha)
            VALUES (999, '2026-01-01', '{}', 'git', 'const_sha')"""
        )
        # Row registered under a DIFFERENT experiment_id (transferred prior).
        harness_db.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 reward_ema, surprise_ema, visits, created_at)
            VALUES (?, 999, 'transferred', 'novel', 'transferred_from_exp_999',
                    NULL, NULL, 0, '2026-01-01T00:00:00+00:00')
            """,
            (imported,),
        )
        candidate_id = _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=imported,
            seed=17_000,
            objective_value=0.5,
            cycle_id=17,
        )

        attribute_rewards(harness_db, cycle_id=17, experiment_id=1)

        # Tag preserved (matched a strategies row despite different exp id).
        assert (
            harness_db.execute(
                "SELECT operator_family FROM candidates WHERE id = ?", (candidate_id,)
            ).fetchone()[0]
            == imported
        )
        # And it attributed normally onto the imported row.
        row = harness_db.execute(
            "SELECT reward_ema, visits FROM strategies WHERE sha = ?", (imported,)
        ).fetchone()
        assert row["reward_ema"] == pytest.approx(0.5)
        assert row["visits"] == 1


class TestUpdateRunningMean:
    """``_update_running_mean`` is reused by W1D for surprise — it must be
    correct and generic over (table, col)."""

    def _seed(self, conn, sha, reward, visits):
        conn.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 reward_ema, surprise_ema, visits, created_at)
            VALUES (?, 1, 's', 'novel', 'agent_authored',
                    ?, NULL, ?, '2026-01-01T00:00:00+00:00')
            """,
            (sha, reward, visits),
        )

    def test_first_observation_sets_value_directly(self, harness_db):
        self._seed(harness_db, "first0000001", reward=None, visits=0)
        _update_running_mean(
            harness_db,
            table="strategies",
            col="reward_ema",
            sha="first0000001",
            new_value=0.7,
            alpha=0.5,
        )
        v = harness_db.execute(
            "SELECT reward_ema FROM strategies WHERE sha = ?", ("first0000001",)
        ).fetchone()[0]
        assert v == pytest.approx(0.7)

    def test_subsequent_observation_uses_ema(self, harness_db):
        self._seed(harness_db, "ema00000001x", reward=0.4, visits=2)
        _update_running_mean(
            harness_db,
            table="strategies",
            col="reward_ema",
            sha="ema00000001x",
            new_value=1.0,
            alpha=0.5,
        )
        v = harness_db.execute(
            "SELECT reward_ema FROM strategies WHERE sha = ?", ("ema00000001x",)
        ).fetchone()[0]
        assert v == pytest.approx(0.7)  # 0.5*1.0 + 0.5*0.4

    def test_zero_visits_treats_as_first_observation_even_if_value_set(
        self, harness_db
    ):
        """Edge case: row has reward 0.0 but visits=0 — should treat as first."""
        self._seed(harness_db, "zerovisits01", reward=0.0, visits=0)
        _update_running_mean(
            harness_db,
            table="strategies",
            col="reward_ema",
            sha="zerovisits01",
            new_value=0.9,
            alpha=0.5,
        )
        v = harness_db.execute(
            "SELECT reward_ema FROM strategies WHERE sha = ?", ("zerovisits01",)
        ).fetchone()[0]
        # Without the zero-visits guard, this would be 0.5*0.9 + 0.5*0.0 = 0.45;
        # with the guard, it is the raw observation 0.9.
        assert v == pytest.approx(0.9)

    def test_raises_on_unknown_sha(self, harness_db):
        with pytest.raises(ValueError, match="not found"):
            _update_running_mean(
                harness_db,
                table="strategies",
                col="reward_ema",
                sha="doesnotexist",
                new_value=0.5,
                alpha=0.5,
            )


class TestBehaviorDescriptors:
    def test_populates_descriptor_from_measured_candidate_payload(self, harness_db):
        sha = "behavdescr01"
        harness_db.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 reward_ema, surprise_ema, visits, created_at)
            VALUES (?, 1, 's', 'novel', 'agent_authored',
                    0.5, NULL, 1, '2026-01-01T00:00:00+00:00')
            """,
            (sha,),
        )
        boundary = dict(_VALID_BOUNDARY)
        boundary["n_field_periods"] = 5
        cursor = harness_db.execute(
            """
            INSERT INTO candidates
                (experiment_id, problem, params_json, seed, status,
                 design_hash, lineage_parent_hashes_json, novelty_score,
                 operator_family, model_route, cycle_id)
            VALUES (1, 'p1', ?, 0, 'done:t', 'design-behav',
                    '[]', NULL, ?, 'test', 0)
            """,
            (json.dumps(boundary), sha),
        )
        candidate_id = cursor.lastrowid
        assert candidate_id is not None
        harness_db.execute(
            """
            INSERT INTO metrics
                (candidate_id, raw_json, feasibility, objective, hv,
                 is_feasible, objective_value)
            VALUES (?, ?, 0.1, 2.3, NULL, 0, -2.3)
            """,
            (
                int(candidate_id),
                json.dumps(
                    {
                        "metrics": {
                            "aspect_ratio": 8.2,
                            "average_triangularity": -0.2,
                            "iota_edge": 0.18,
                            "max_elongation": 3.2,
                        }
                    }
                ),
            ),
        )

        updated = populate_behavior_descriptors(
            harness_db,
            cycle_id=0,
            experiment_id=1,
        )

        assert updated == (sha,)
        row = harness_db.execute(
            "SELECT behavior_descriptor_json FROM strategies WHERE sha = ?",
            (sha,),
        ).fetchone()
        assert json.loads(row["behavior_descriptor_json"]) == {
            "aspect_band": "7p0_10p0",
            "elongation_band": "2p5_4p0",
            "iota_band": "0p15_0p20",
            "nfp": 5,
            "triangularity_sign": -1,
        }

    def test_recomputes_stale_descriptor_without_aspect_band(self, harness_db):
        sha = "staledescr1"
        harness_db.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 reward_ema, surprise_ema, visits, behavior_descriptor_json,
                 created_at)
            VALUES (?, 1, 's', 'novel', 'agent_authored',
                    0.5, NULL, 1, ?, '2026-01-01T00:00:00+00:00')
            """,
            (
                sha,
                json.dumps(
                    {
                        "elongation_band": "gte_4p0",
                        "iota_band": "lt_0p15",
                        "nfp": 3,
                        "triangularity_sign": 1,
                    },
                    sort_keys=True,
                ),
            ),
        )
        boundary = dict(_VALID_BOUNDARY)
        boundary["n_field_periods"] = 5
        cursor = harness_db.execute(
            """
            INSERT INTO candidates
                (experiment_id, problem, params_json, seed, status,
                 design_hash, lineage_parent_hashes_json, novelty_score,
                 operator_family, model_route, cycle_id)
            VALUES (1, 'p1', ?, 0, 'done:t', 'design-stale',
                    '[]', NULL, ?, 'test', 0)
            """,
            (json.dumps(boundary), sha),
        )
        candidate_id = cursor.lastrowid
        assert candidate_id is not None
        harness_db.execute(
            """
            INSERT INTO metrics
                (candidate_id, raw_json, feasibility, objective, hv,
                 is_feasible, objective_value)
            VALUES (?, ?, 0.1, 2.3, NULL, 0, -2.3)
            """,
            (
                int(candidate_id),
                json.dumps(
                    {
                        "metrics": {
                            "aspect_ratio": 8.2,
                            "average_triangularity": -0.2,
                            "iota_edge": 0.18,
                            "max_elongation": 3.2,
                        }
                    }
                ),
            ),
        )

        updated = populate_behavior_descriptors(
            harness_db,
            cycle_id=0,
            experiment_id=1,
        )

        assert updated == (sha,)
        row = harness_db.execute(
            "SELECT behavior_descriptor_json FROM strategies WHERE sha = ?",
            (sha,),
        ).fetchone()
        assert json.loads(row["behavior_descriptor_json"]) == {
            "aspect_band": "7p0_10p0",
            "elongation_band": "2p5_4p0",
            "iota_band": "0p15_0p20",
            "nfp": 5,
            "triangularity_sign": -1,
        }

    def test_legacy_metric_payload_leaves_descriptor_null(self, harness_db):
        sha = "legacydescr1"
        harness_db.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 reward_ema, surprise_ema, visits, created_at)
            VALUES (?, 1, 's', 'novel', 'agent_authored',
                    0.5, NULL, 1, '2026-01-01T00:00:00+00:00')
            """,
            (sha,),
        )
        _insert_candidate_with_metric(
            harness_db,
            experiment_id=1,
            operator_family=sha,
            seed=0,
            objective_value=-3.0,
            cycle_id=0,
        )

        updated = populate_behavior_descriptors(
            harness_db,
            cycle_id=0,
            experiment_id=1,
        )

        assert updated == ()
        row = harness_db.execute(
            "SELECT behavior_descriptor_json FROM strategies WHERE sha = ?",
            (sha,),
        ).fetchone()
        assert row["behavior_descriptor_json"] is None


@pytest.mark.parametrize("parent_reference", ["content", "archive"])
@pytest.mark.parametrize("parent_first", [True, False])
def test_proposal_admission_matches_sweep_for_scoped_local_parents(
    tmp_path, harness_db, parent_reference, parent_first
):
    """Read-only admission and publication agree despite another runtime's key."""
    conn = harness_db
    staging = _staging(tmp_path)
    directory = _strategies_dir(staging)
    parent_path = _write_strategy(
        directory, "a_parent.md" if parent_first else "z_parent.md", summary="parent"
    )
    parent_text = parent_path.read_text()
    content_sha = compute_strategy_sha(parent_text)
    conn.execute(
        "INSERT INTO experiments "
        "(started_at, config_json, git_sha, constellaration_sha) "
        "VALUES ('fixture', '{}', 'fixture', 'other-runtime')"
    )
    conn.execute(
        "INSERT INTO strategies "
        "(sha, content_sha, experiment_id, summary, kind, provenance, created_at) "
        "VALUES (?, ?, 2, 'old parent', 'novel', 'agent_authored', 'fixture')",
        (content_sha, content_sha),
    )
    conn.commit()
    archive_sha = strategy_archive_sha(conn, content_sha, "const_sha")
    assert archive_sha != content_sha
    child_path = _write_strategy(
        directory,
        "b_child.md",
        summary="child",
        parents=[content_sha if parent_reference == "content" else archive_sha],
    )
    child_sha = compute_strategy_sha(child_path.read_text())
    ctx = ToolContext(
        run_dir=tmp_path,
        staging_dir=staging,
        db_path=Path(conn.execute("PRAGMA database_list").fetchone()[2]),
        experiment_id=1,
        strategy_archive=StrategyArchiveConfig(),
        require_strategy_tags=True,
    )
    before = conn.execute("SELECT COUNT(*) FROM strategies").fetchone()[0]
    if parent_first:
        validate_proposal_strategy_tags(ctx, [("candidate_0.json", child_sha)], [])
    else:
        with pytest.raises(ToolError, match="parent sha not in compatible archive"):
            validate_proposal_strategy_tags(ctx, [("candidate_0.json", child_sha)], [])
    assert conn.execute("SELECT COUNT(*) FROM strategies").fetchone()[0] == before
    assert not list(staging.glob("candidate_*"))

    result = sweep_strategies(conn, staging, experiment_id=1)
    if parent_first:
        assert result.inserted == (archive_sha, child_sha)
        assert result.skipped == ()
        edge = conn.execute(
            "SELECT parent_sha, child_sha FROM strategy_edges"
        ).fetchone()
        assert tuple(edge) == (archive_sha, child_sha)
    else:
        assert result.inserted == (archive_sha,)
        assert result.skipped[0][0] == "b_child.md"
        assert "parent sha not in compatible archive" in result.skipped[0][1]
