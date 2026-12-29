"""Tests for harness.promote.promote_atomic."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_scientist.memory import hash_payload
from ai_scientist.p3_enqueue import design_input_policy_payload, enqueue_candidate
from harness.promote import (
    CandidateValidationError,
    compute_strategy_sha,
    promote_atomic,
    promote_atomic_multi,
    wipe_staging,
)
from harness.types import collect_candidate_json_files

_VALID_BOUNDARY = {
    "r_cos": [[0.0, 1.0, 0.0]],
    "z_sin": [[0.0, 0.0, 0.0]],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}


def _staging(tmp_path: Path) -> Path:
    p = tmp_path / "cycle_0001_staging"
    p.mkdir()
    return p


def _enqueue_fixture(
    conn: sqlite3.Connection,
    run_dir: Path,
    boundary: dict,
    parents: list[str],
):
    return enqueue_candidate(
        conn,
        experiment_id=1,
        problem="p1",
        run_dir=run_dir,
        batch_id=-1,
        boundary=boundary,
        parents=parents,
        seed=0,
        move_family="fixture",
        knobs={},
        novelty_score=None,
        operator_family="",
        model_route="fixture",
    )


def _register_qualified_seed(
    conn: sqlite3.Connection, run_dir: Path, boundary: dict
) -> str:
    seed_hash = hash_payload(boundary)
    conn.execute(
        "UPDATE experiments SET config_json = ? WHERE id = 1",
        (
            json.dumps(
                {
                    "design_input_policy": design_input_policy_payload((3,), True),
                    "parent_trial": {
                        "seed_provenance": {"seeds": [{"design_hash": seed_hash}]}
                    },
                }
            ),
        ),
    )
    record = _enqueue_fixture(conn, run_dir, boundary, [])
    assert record is not None and record.design_hash == seed_hash
    return seed_hash


class TestCollectCandidateJsonFiles:
    def test_sorted_by_filename(self, tmp_path):
        s = _staging(tmp_path)
        for i in (2, 0, 1):
            (s / f"candidate_{i}.json").write_text("{}")
        names = [p.name for p in collect_candidate_json_files(s)]
        assert names == ["candidate_0.json", "candidate_1.json", "candidate_2.json"]

    def test_ignores_non_candidate_files(self, tmp_path):
        s = _staging(tmp_path)
        (s / "candidate_0.json").write_text("{}")
        (s / "notes.md").write_text("hi")
        (s / "other.json").write_text("{}")
        names = [p.name for p in collect_candidate_json_files(s)]
        assert names == ["candidate_0.json"]


class TestPromoteAtomic:
    def test_validation_aggregates_failures_before_enqueuing(
        self, tmp_path, harness_db
    ):
        s = _staging(tmp_path)
        even_grid = {**_VALID_BOUNDARY, "r_cos": [[1.0, 0.0]], "z_sin": [[0.0, 0.0]]}
        candidate_texts = [
            json.dumps(_VALID_BOUNDARY),
            "not json",
            "[1, 2, 3]",
            json.dumps(even_grid),
        ]
        for index, text in enumerate(candidate_texts):
            (s / f"candidate_{index}.json").write_text(text)

        with pytest.raises(CandidateValidationError) as excinfo:
            promote_atomic(
                conn=harness_db,
                staging_dir=s,
                run_dir=tmp_path / "run",
                experiment_id=1,
                problem="p1",
                cycle_id=1,
                model="t",
            )

        error = str(excinfo.value)
        assert "candidate_1.json: JSONDecodeError" in error
        assert "candidate_2.json: not a JSON object" in error
        assert "candidate_3.json: boundary validation failed" in error
        assert "column count" in error
        assert harness_db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0
        assert [
            (s / f"candidate_{index}.json").read_text()
            for index in range(len(candidate_texts))
        ] == candidate_texts

    def test_promote_persists_canonicalised_boundary(self, tmp_path, harness_db):
        s = _staging(tmp_path)
        boundary = {
            **_VALID_BOUNDARY,
            "r_cos": [[0.25, 1.0, 0.0]],
            "z_sin": [[0.5, 0.75, 0.0]],
        }
        (s / "candidate_0.json").write_text(json.dumps(boundary))

        result = promote_atomic(
            conn=harness_db,
            staging_dir=s,
            run_dir=tmp_path / "run",
            experiment_id=1,
            problem="p1",
            cycle_id=1,
            model="t",
        )

        assert len(result.inserted_ids) == 1
        row = harness_db.execute(
            "SELECT params_json FROM candidates WHERE id = ?",
            result.inserted_ids,
        ).fetchone()
        assert json.loads(row["params_json"]) == _VALID_BOUNDARY

    def test_promote_calls_enqueue_per_candidate(self, tmp_path):
        s = _staging(tmp_path)
        (s / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        (s / "candidate_1.json").write_text(json.dumps(_VALID_BOUNDARY))
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        conn = sqlite3.connect(":memory:")

        class _Rec:
            def __init__(self, cid):
                self.candidate_id = cid

        with patch(
            "harness.promote.enqueue_candidate", side_effect=[_Rec(7), _Rec(8)]
        ) as mock_enqueue:
            result = promote_atomic(
                conn=conn,
                staging_dir=s,
                run_dir=run_dir,
                experiment_id=1,
                problem="p1",
                cycle_id=4,
                model="m",
            )
        assert mock_enqueue.call_count == 2
        assert result.inserted_ids == (7, 8)
        assert result.duplicate_count == 0
        # Atomicity contract: staging is preserved until the caller wipes it
        # post-commit so a commit failure can be reconstructed from disk.
        assert s.exists()
        assert result.staging_dir == s

    def test_single_lineage_promote_defaults_lineage_zero(self, tmp_path, harness_db):
        s = _staging(tmp_path)
        (s / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        run_dir = tmp_path / "run"
        run_dir.mkdir()

        result = promote_atomic(
            conn=harness_db,
            staging_dir=s,
            run_dir=run_dir,
            experiment_id=1,
            problem="p1",
            cycle_id=1,
            model="t",
        )
        harness_db.commit()

        assert len(result.inserted_ids) == 1
        row = harness_db.execute(
            "SELECT lineage_id FROM candidates WHERE id = ?",
            (result.inserted_ids[0],),
        ).fetchone()
        assert row is not None
        assert row["lineage_id"] == 0

    def test_counts_duplicate_skips(self, tmp_path):
        s = _staging(tmp_path)
        (s / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        (s / "candidate_1.json").write_text(json.dumps(_VALID_BOUNDARY))
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        conn = sqlite3.connect(":memory:")

        class _Rec:
            candidate_id = 7

        with patch(
            "harness.promote.enqueue_candidate",
            side_effect=[_Rec(), None],
        ):
            result = promote_atomic(
                conn=conn,
                staging_dir=s,
                run_dir=run_dir,
                experiment_id=1,
                problem="p1",
                cycle_id=4,
                model="m",
            )
        assert result.inserted_ids == (7,)
        assert result.duplicate_count == 1
        assert s.exists()  # caller wipes after commit; promote preserves it
        assert result.staging_dir == s

    def test_promote_atomic_reads_operator_family_sidecar(self, tmp_path):
        """W1B: each candidate's operator_family comes from a sidecar file
        ``candidate_<n>.operator_family`` rather than the hardcoded
        ``"harness_gen"`` of the legacy code path."""
        s = _staging(tmp_path)
        (s / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        (s / "candidate_0.operator_family").write_text("strategy_sha_aaa\n")
        (s / "candidate_1.json").write_text(json.dumps(_VALID_BOUNDARY))
        (s / "candidate_1.operator_family").write_text("strategy_sha_bbb\n")
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        conn = sqlite3.connect(":memory:")

        captured: list[str] = []

        class _Rec:
            def __init__(self, cid):
                self.candidate_id = cid

        def _capture(conn, **kwargs):
            captured.append(kwargs["operator_family"])
            return _Rec(len(captured))

        with patch("harness.promote.enqueue_candidate", side_effect=_capture):
            promote_atomic(
                conn=conn,
                staging_dir=s,
                run_dir=run_dir,
                experiment_id=1,
                problem="p1",
                cycle_id=1,
                model="m",
            )
        assert captured == ["strategy_sha_aaa", "strategy_sha_bbb"]

    def test_promote_atomic_scrubs_local_strategy_when_archive_promotion_disabled(
        self, tmp_path
    ):
        s = _staging(tmp_path)
        strategy_sha = _write_strategy(s, "s0.md", "local strategy")
        (s / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        (s / "candidate_0.operator_family").write_text(strategy_sha)
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        conn = sqlite3.connect(":memory:")

        captured: list[str] = []

        class _Rec:
            candidate_id = 1

        def _capture(conn, **kwargs):
            captured.append(kwargs["operator_family"])
            return _Rec()

        with patch("harness.promote.enqueue_candidate", side_effect=_capture):
            promote_atomic(
                conn=conn,
                staging_dir=s,
                run_dir=run_dir,
                experiment_id=1,
                problem="p1",
                cycle_id=1,
                model="m",
                promote_strategies=False,
            )
        assert captured == [""]

    def test_promote_atomic_sweeps_strategies_when_enabled(self, tmp_path, harness_db):
        s = _staging(tmp_path)
        sha = _write_strategy(s, "s0.md", "local strategy")
        (s / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        (s / "candidate_0.operator_family").write_text(sha)
        run_dir = tmp_path / "run"
        run_dir.mkdir()

        result = promote_atomic(
            conn=harness_db,
            staging_dir=s,
            run_dir=run_dir,
            experiment_id=1,
            problem="p1",
            cycle_id=1,
            model="t",
        )
        harness_db.commit()

        assert result.sweep_inserted == (sha,)
        assert result.sweep_skipped == ()
        assert harness_db.execute("SELECT COUNT(*) FROM strategies").fetchone()[0] == 1

    def test_promote_atomic_keeps_local_tags_without_sweep_when_archive_off(
        self, tmp_path, harness_db
    ):
        """Governor archive-off path: tag sidecars stay, markdown is not inserted."""
        s = _staging(tmp_path)
        sha = _write_strategy(s, "s0.md", "local strategy")
        (s / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        (s / "candidate_0.operator_family").write_text(sha)
        run_dir = tmp_path / "run"
        run_dir.mkdir()

        result = promote_atomic(
            conn=harness_db,
            staging_dir=s,
            run_dir=run_dir,
            experiment_id=1,
            problem="p1",
            cycle_id=1,
            model="t",
            promote_strategies=True,
            sweep=False,
        )
        harness_db.commit()

        assert result.sweep_inserted == ()
        assert harness_db.execute("SELECT COUNT(*) FROM strategies").fetchone()[0] == 0
        tagged = harness_db.execute("SELECT operator_family FROM candidates").fetchone()
        assert tagged[0] == sha

    def test_promote_atomic_empty_operator_family_when_no_sidecar(self, tmp_path):
        """Backwards-compat: missing sidecar yields ``operator_family=""``
        (the legacy "untagged candidate" case). The DB column has
        ``DEFAULT ''`` so this is a valid value."""
        s = _staging(tmp_path)
        (s / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        # Note: no candidate_0.operator_family file
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        conn = sqlite3.connect(":memory:")

        captured: list[str] = []

        class _Rec:
            candidate_id = 1

        def _capture(conn, **kwargs):
            captured.append(kwargs["operator_family"])
            return _Rec()

        with patch("harness.promote.enqueue_candidate", side_effect=_capture):
            promote_atomic(
                conn=conn,
                staging_dir=s,
                run_dir=run_dir,
                experiment_id=1,
                problem="p1",
                cycle_id=1,
                model="m",
            )
        assert captured == [""]

    def test_promote_atomic_does_not_touch_notes(self, tmp_path):
        """C3 fix: notes are agent scratchpad persisted directly to
        RUN_DIR/notes.md by harness.tools._write_notes. promote_atomic
        must not move, overwrite, or otherwise touch notes — coupling
        notes to candidate-promotion atomicity silently dropped them
        on every error path and zero-candidate cycle.

        This test seeds a stray staging/notes.md (which should not
        normally exist) and an existing run_dir/notes.md, then asserts
        promote_atomic leaves both alone.
        """
        s = _staging(tmp_path)
        (s / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        (s / "notes.md").write_text("stray staging notes — should be ignored")
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "notes.md").write_text("real agent notes")
        conn = sqlite3.connect(":memory:")

        class _Rec:
            candidate_id = 1

        with patch("harness.promote.enqueue_candidate", return_value=_Rec()):
            promote_atomic(
                conn=conn,
                staging_dir=s,
                run_dir=run_dir,
                experiment_id=1,
                problem="p1",
                cycle_id=1,
                model="m",
            )
        # The agent's notes in RUN_DIR are untouched.
        assert (run_dir / "notes.md").read_text() == "real agent notes"

    def test_promote_atomic_seeds_follow_lexicographic_filename_order(
        self, tmp_path, harness_db
    ):
        s = _staging(tmp_path)
        (s / "candidate_10.json").write_text(json.dumps(_VALID_BOUNDARY))
        (s / "candidate_2.json").write_text(
            json.dumps({**_VALID_BOUNDARY, "n_field_periods": 5})
        )
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        result = promote_atomic(
            conn=harness_db,
            staging_dir=s,
            run_dir=run_dir,
            experiment_id=1,
            problem="p1",
            cycle_id=4,
            model="m",
        )
        harness_db.commit()
        rows = harness_db.execute(
            "SELECT seed, params_json FROM candidates ORDER BY seed"
        ).fetchall()
        assert len(result.inserted_ids) == 2
        # lexicographic: candidate_10.json before candidate_2.json
        assert [
            (row["seed"], json.loads(row["params_json"])["n_field_periods"])
            for row in rows
        ] == [(4000, 3), (4001, 5)]

    def test_promote_preserves_staging_for_post_commit_wipe(self, tmp_path):
        """Atomicity regression: staging must outlive promote_atomic so a
        post-promote commit failure leaves the agent's emitted candidates
        on disk for recovery rather than orphaning them."""
        s = _staging(tmp_path)
        (s / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        conn = sqlite3.connect(":memory:")

        class _Rec:
            candidate_id = 1

        with patch("harness.promote.enqueue_candidate", return_value=_Rec()):
            result = promote_atomic(
                conn=conn,
                staging_dir=s,
                run_dir=run_dir,
                experiment_id=1,
                problem="p1",
                cycle_id=1,
                model="m",
            )
        # Staging dir + candidates still on disk for caller to wipe.
        assert s.exists()
        assert (s / "candidate_0.json").exists()
        assert result.staging_dir == s


def _write_strategy(staging_dir: Path, name: str, summary: str) -> str:
    strategies_dir = staging_dir / "strategies"
    strategies_dir.mkdir()
    text = f'---\nsummary: "{summary}"\nparents: []\n---\n# body\n'
    path = strategies_dir / name
    path.write_text(text, encoding="utf-8")
    return compute_strategy_sha(text)


class TestPromoteAtomicMulti:
    def test_promotes_union_of_candidates_and_strategies(self, tmp_path, harness_db):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        staging_0 = tmp_path / "cycle_0001_l0_staging"
        staging_1 = tmp_path / "cycle_0001_l1_staging"
        staging_0.mkdir()
        staging_1.mkdir()
        sha_0 = _write_strategy(staging_0, "s0.md", "leaf 0")
        sha_1 = _write_strategy(staging_1, "s1.md", "leaf 1")
        for idx in range(5):
            boundary_0 = {
                **_VALID_BOUNDARY,
                "r_cos": [[0.0, 1.0 + idx * 0.01, 0.0]],
            }
            boundary_1 = {
                **_VALID_BOUNDARY,
                "r_cos": [[0.0, 1.2 + idx * 0.01, 0.0]],
                "n_field_periods": 5,
            }
            (staging_0 / f"candidate_{idx}.json").write_text(json.dumps(boundary_0))
            (staging_0 / f"candidate_{idx}.operator_family").write_text(sha_0)
            (staging_1 / f"candidate_{idx}.json").write_text(json.dumps(boundary_1))
            (staging_1 / f"candidate_{idx}.operator_family").write_text(sha_1)

        result = promote_atomic_multi(
            conn=harness_db,
            run_dir=run_dir,
            staging_dirs=[staging_1, staging_0],
            experiment_id=1,
            problem="p1",
            cycle_id=1,
            model="test",
        )
        harness_db.commit()

        assert len(result.inserted_ids) == 10
        assert result.duplicate_count == 0
        assert result.staging_dirs == (staging_0, staging_1)
        assert set(result.sweep_inserted) == {sha_0, sha_1}
        assert harness_db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 10
        assert harness_db.execute("SELECT COUNT(*) FROM strategies").fetchone()[0] == 2

    def test_bad_strategy_yaml_does_not_block_other_leaf(self, tmp_path, harness_db):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        bad_staging = tmp_path / "cycle_0001_l0_staging"
        good_staging = tmp_path / "cycle_0001_l1_staging"
        bad_staging.mkdir()
        good_staging.mkdir()
        bad_dir = bad_staging / "strategies"
        bad_dir.mkdir()
        (bad_dir / "bad.md").write_text("not frontmatter", encoding="utf-8")
        good_sha = _write_strategy(good_staging, "good.md", "good leaf")

        result = promote_atomic_multi(
            conn=harness_db,
            run_dir=run_dir,
            staging_dirs=[bad_staging, good_staging],
            experiment_id=1,
            problem="p1",
            cycle_id=1,
            model="test",
        )
        harness_db.commit()

        assert result.sweep_inserted == (good_sha,)
        assert result.sweep_skipped == (
            ("bad.md", "frontmatter: missing opening '---' fence"),
        )
        assert harness_db.execute("SELECT COUNT(*) FROM strategies").fetchone()[0] == 1

    def test_multi_promotion_disables_strategy_sweep_and_local_sidecars(
        self, tmp_path, harness_db
    ):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        staging_0 = tmp_path / "cycle_0001_l0_staging"
        staging_1 = tmp_path / "cycle_0001_l1_staging"
        staging_0.mkdir()
        staging_1.mkdir()
        sha_0 = _write_strategy(staging_0, "s0.md", "leaf 0")
        sha_1 = _write_strategy(staging_1, "s1.md", "leaf 1")
        (staging_0 / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        (staging_0 / "candidate_0.operator_family").write_text(sha_0)
        (staging_1 / "candidate_0.json").write_text(
            json.dumps({**_VALID_BOUNDARY, "n_field_periods": 5})
        )
        (staging_1 / "candidate_0.operator_family").write_text(sha_1)

        result = promote_atomic_multi(
            conn=harness_db,
            run_dir=run_dir,
            staging_dirs=[staging_1, staging_0],
            experiment_id=1,
            problem="p1",
            cycle_id=1,
            model="test",
            promote_strategies=False,
        )
        harness_db.commit()

        assert len(result.inserted_ids) == 2
        assert result.sweep_inserted == ()
        assert result.sweep_skipped == ()
        assert harness_db.execute("SELECT COUNT(*) FROM strategies").fetchone()[0] == 0
        rows = harness_db.execute(
            "SELECT operator_family FROM candidates ORDER BY id"
        ).fetchall()
        assert [row[0] for row in rows] == ["", ""]

    def test_per_lineage_cap_trims_before_validation(self, tmp_path, harness_db):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        staging_0 = tmp_path / "cycle_0001_l0_staging"
        staging_1 = tmp_path / "cycle_0001_l1_staging"
        staging_0.mkdir()
        staging_1.mkdir()
        for lineage_id, staging_dir in ((0, staging_0), (1, staging_1)):
            for idx in range(2):
                boundary = {
                    **_VALID_BOUNDARY,
                    "r_cos": [[0.0, 1.0 + lineage_id + idx * 0.01, 0.0]],
                    "n_field_periods": 3 + lineage_id,
                }
                (staging_dir / f"candidate_{idx}.json").write_text(json.dumps(boundary))
            # This invalid boundary proves dropped files are not validated.
            (staging_dir / "candidate_2.json").write_text(json.dumps({"bad": True}))

        result = promote_atomic_multi(
            conn=harness_db,
            run_dir=run_dir,
            staging_dirs=[staging_1, staging_0],
            lineage_ids_by_staging_dir={staging_0: 0, staging_1: 1},
            max_candidates_per_lineage=2,
            experiment_id=1,
            problem="p1",
            cycle_id=1,
            model="test",
        )
        harness_db.commit()

        assert len(result.inserted_ids) == 4
        assert result.trim_count == 2
        assert result.lineage_trim_counts_json == '{"0": 1, "1": 1}'
        rows = harness_db.execute(
            "SELECT lineage_id, seed, params_json FROM candidates ORDER BY id"
        ).fetchall()
        assert [int(row["lineage_id"]) for row in rows] == [0, 0, 1, 1]
        assert [row["seed"] for row in rows] == [1000, 1001, 1002, 1003]
        assert [
            json.loads(str(row["params_json"]))["n_field_periods"] for row in rows
        ] == [3, 3, 4, 4]

    def test_per_lineage_cap_advances_past_duplicates(self, tmp_path, harness_db):
        first = tmp_path / "leaf_0"
        second = tmp_path / "leaf_1"
        for staging in (first, second):
            staging.mkdir()
            (staging / "candidate_2.json").write_text(json.dumps(_VALID_BOUNDARY))
            (staging / "candidate_11.json").write_text("invalid JSON beyond the cap")
        fallback = {**_VALID_BOUNDARY, "r_cos": [[0.0, 1.1, 0.0]]}
        (second / "candidate_10.json").write_text(json.dumps(fallback))

        result = promote_atomic_multi(
            conn=harness_db,
            run_dir=tmp_path / "run",
            staging_dirs=[second, first],
            lineage_ids_by_staging_dir={first: 0, second: 1},
            max_candidates_per_lineage=1,
            experiment_id=1,
            problem="p1",
            cycle_id=4,
            model="test",
        )

        assert len(result.inserted_ids) == 2
        assert result.duplicate_count == 1
        assert result.invalid_count == 0
        assert json.loads(result.lineage_trim_counts_json) == {"0": 1, "1": 1}
        rows = harness_db.execute(
            "SELECT lineage_id, seed, params_json FROM candidates ORDER BY id"
        ).fetchall()
        assert [
            (row["lineage_id"], row["seed"], json.loads(row["params_json"]))
            for row in rows
        ] == [(0, 4000, _VALID_BOUNDARY), (1, 4002, fallback)]

    def test_promote_atomic_multi_seeds_follow_numeric_candidate_index(
        self, tmp_path, harness_db
    ):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        staging = tmp_path / "cycle_0001_l0_staging"
        staging.mkdir()
        (staging / "candidate_10.json").write_text(
            json.dumps({**_VALID_BOUNDARY, "n_field_periods": 4})
        )
        (staging / "candidate_2.json").write_text(
            json.dumps({**_VALID_BOUNDARY, "n_field_periods": 5})
        )

        result = promote_atomic_multi(
            conn=harness_db,
            run_dir=run_dir,
            staging_dirs=[staging],
            experiment_id=1,
            problem="p1",
            cycle_id=4,
            model="test",
        )
        harness_db.commit()

        assert len(result.inserted_ids) == 2
        rows = harness_db.execute(
            "SELECT seed, params_json FROM candidates ORDER BY seed"
        ).fetchall()
        assert [int(row["seed"]) for row in rows] == [4000, 4001]
        assert [
            json.loads(str(row["params_json"]))["n_field_periods"] for row in rows
        ] == [5, 4]

    def test_validation_failure_preserves_trim_metadata(self, tmp_path, harness_db):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        staging_0 = tmp_path / "cycle_0001_l0_staging"
        staging_1 = tmp_path / "cycle_0001_l1_staging"
        staging_0.mkdir()
        staging_1.mkdir()
        (staging_0 / "candidate_0.json").write_text(json.dumps({"bad": True}))
        (staging_0 / "candidate_1.json").write_text(json.dumps(_VALID_BOUNDARY))
        (staging_1 / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        (staging_1 / "candidate_1.json").write_text(json.dumps(_VALID_BOUNDARY))

        with pytest.raises(CandidateValidationError) as excinfo:
            promote_atomic_multi(
                conn=harness_db,
                run_dir=run_dir,
                staging_dirs=[staging_1, staging_0],
                lineage_ids_by_staging_dir={staging_0: 0, staging_1: 1},
                max_candidates_per_lineage=1,
                experiment_id=1,
                problem="p1",
                cycle_id=1,
                model="test",
            )

        assert excinfo.value.trim_count == 2
        assert excinfo.value.lineage_trim_counts_json == '{"0": 1, "1": 1}'
        assert harness_db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0


@pytest.mark.parametrize("multi", [False, True], ids=["single", "multi"])
def test_strategy_sweep_failure_rolls_back_candidate_rows_and_preserves_staging(
    tmp_path, harness_db, multi
):
    staging = _staging(tmp_path)
    candidate_path = staging / "candidate_0.json"
    candidate_text = json.dumps(_VALID_BOUNDARY)
    candidate_path.write_text(candidate_text)
    run_dir = tmp_path / "run"
    with (
        patch("harness.promote.sweep_strategies", side_effect=RuntimeError("sweep")),
        pytest.raises(RuntimeError, match="sweep"),
        harness_db,
    ):
        if multi:
            promote_atomic_multi(
                conn=harness_db,
                staging_dirs=[staging],
                run_dir=run_dir,
                experiment_id=1,
                problem="p1",
                cycle_id=4,
                model="m",
            )
        else:
            promote_atomic(
                conn=harness_db,
                staging_dir=staging,
                run_dir=run_dir,
                experiment_id=1,
                problem="p1",
                cycle_id=4,
                model="m",
            )

    assert harness_db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0
    assert harness_db.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 0
    assert candidate_path.read_text() == candidate_text


@pytest.mark.parametrize("field_periods", [4, 3.7, "3", None])
def test_single_promotion_rejects_raw_out_of_domain_sibling(
    tmp_path, harness_db, field_periods
):
    staging = _staging(tmp_path)
    forbidden = dict(_VALID_BOUNDARY)
    if field_periods is None:
        del forbidden["n_field_periods"]
    else:
        forbidden["n_field_periods"] = field_periods
    (staging / "candidate_0.json").write_text(json.dumps(forbidden))
    (staging / "candidate_1.json").write_text(json.dumps(_VALID_BOUNDARY))

    result = promote_atomic(
        conn=harness_db,
        staging_dir=staging,
        run_dir=tmp_path / "run",
        experiment_id=1,
        problem="p1",
        cycle_id=4,
        model="test",
        allowed_field_periods=(3,),
    )

    assert len(result.inserted_ids) == 1
    assert result.invalid_count == 1
    assert result.duplicate_count == result.trim_count == 0
    rows = harness_db.execute("SELECT params_json FROM candidates").fetchall()
    assert [json.loads(row["params_json"]) for row in rows] == [_VALID_BOUNDARY]


def test_capped_single_promotion_uses_numeric_proposal_priority(tmp_path, harness_db):
    staging = _staging(tmp_path)
    second = {**_VALID_BOUNDARY, "r_cos": [[0.0, 1.1, 0.0]]}
    (staging / "candidate_10.json").write_text(json.dumps(_VALID_BOUNDARY))
    (staging / "candidate_2.json").write_text(json.dumps(second))
    result = promote_atomic(
        conn=harness_db,
        staging_dir=staging,
        run_dir=tmp_path / "run",
        experiment_id=1,
        problem="p1",
        cycle_id=4,
        model="test",
        max_promoted_per_cycle=1,
    )

    assert len(result.inserted_ids) == result.trim_count == 1
    (row,) = harness_db.execute("SELECT params_json FROM candidates").fetchall()
    assert json.loads(row[0]) == second


@pytest.mark.parametrize("shared_cap", [None, 2], ids=["lineage-cap", "shared-cap"])
def test_duplicate_lineage_with_admission_gives_next_unique_candidate(
    tmp_path, harness_db, shared_cap
):
    staging_0 = tmp_path / "leaf_0"
    staging_1 = tmp_path / "leaf_1"
    for staging in (staging_0, staging_1):
        staging.mkdir()
        (staging / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
    forbidden = {**_VALID_BOUNDARY, "n_field_periods": 5}
    second = {**_VALID_BOUNDARY, "r_cos": [[0.0, 1.1, 0.0]]}
    third = {**_VALID_BOUNDARY, "r_cos": [[0.0, 1.2, 0.0]]}
    (staging_1 / "candidate_1.json").write_text(json.dumps(forbidden))
    (staging_1 / "candidate_2.json").write_text(json.dumps(second))
    (staging_1 / "candidate_3.json").write_text(json.dumps(third))

    result = promote_atomic_multi(
        conn=harness_db,
        run_dir=tmp_path / "run",
        staging_dirs=[staging_1, staging_0],
        lineage_ids_by_staging_dir={staging_0: 0, staging_1: 1},
        max_candidates_per_lineage=1,
        max_promoted_per_cycle=shared_cap,
        allowed_field_periods=(3,),
        experiment_id=1,
        problem="p1",
        cycle_id=4,
        model="test",
    )

    assert len(result.inserted_ids) == 2
    assert result.invalid_count == result.duplicate_count == result.trim_count == 1
    assert json.loads(result.lineage_trim_counts_json) == {"1": 1}
    rows = harness_db.execute(
        "SELECT lineage_id, params_json FROM candidates ORDER BY id"
    ).fetchall()
    assert [(row["lineage_id"], json.loads(row["params_json"])) for row in rows] == [
        (0, _VALID_BOUNDARY),
        (1, second),
    ]


def test_shared_cap_rotates_first_claim_across_nonempty_lineages(tmp_path, harness_db):
    for cycle_id in range(4):
        staging_by_lineage = {}
        for lineage_id in range(4):
            staging = tmp_path / f"cycle_{cycle_id}_leaf_{lineage_id}"
            staging.mkdir()
            staging_by_lineage[staging] = lineage_id
            if lineage_id == 1:
                continue
            boundary = {
                **_VALID_BOUNDARY,
                "r_cos": [[0.0, 1.0 + cycle_id + 0.1 * lineage_id, 0.0]],
            }
            (staging / "candidate_0.json").write_text(json.dumps(boundary))

        result = promote_atomic_multi(
            conn=harness_db,
            run_dir=tmp_path / "run",
            staging_dirs=list(reversed(staging_by_lineage)),
            lineage_ids_by_staging_dir=staging_by_lineage,
            max_promoted_per_cycle=2,
            experiment_id=1,
            problem="p1",
            cycle_id=cycle_id,
            model="test",
        )
        assert len(result.inserted_ids) == 2
        assert result.trim_count == 1
        assert result.invalid_count == result.duplicate_count == 0

    rows = harness_db.execute(
        "SELECT cycle_id, lineage_id FROM candidates ORDER BY id"
    ).fetchall()
    assert [(row["cycle_id"], row["lineage_id"]) for row in rows] == [
        (0, 0),
        (0, 2),
        (1, 2),
        (1, 3),
        (2, 3),
        (2, 0),
        (3, 0),
        (3, 2),
    ]


def test_qualified_promotion_rejects_unregistered_design_ancestry(tmp_path, harness_db):
    staging = _staging(tmp_path)
    run_dir = tmp_path / "run"
    seed = {**_VALID_BOUNDARY, "r_sin": None, "z_cos": None, "n_periodicity": 1}
    seed_hash = _register_qualified_seed(harness_db, run_dir, seed)
    harness_db.execute(
        """
        INSERT INTO experiments (started_at, config_json, git_sha, constellaration_sha)
        VALUES ('now', '{}', 'git', 'physics')
        """
    )
    other_hash = "0" * 64
    harness_db.execute(
        """
        INSERT INTO candidates (experiment_id, problem, params_json, seed, status, design_hash)
        VALUES (2, 'p1', '{}', 0, 'pending', ?)
        """,
        (other_hash,),
    )
    unregistered = {**seed, "r_cos": [[0.0, 2.2, 0.0]]}
    unregistered_hash = hash_payload(unregistered)
    corrupt_hash = "1" * 64
    harness_db.executemany(
        """
        INSERT INTO candidates (experiment_id, problem, params_json, seed, status,
                                design_hash, lineage_parent_hashes_json)
        VALUES (1, 'p1', ?, 0, 'pending', ?, ?)
        """,
        [
            (json.dumps(unregistered), unregistered_hash, "[]"),
            (json.dumps(seed), corrupt_hash, json.dumps([seed_hash])),
        ],
    )
    proposals = (
        ({**seed, "r_cos": [[0.0, 1.1, 0.0]]}, None),
        ({**seed, "r_cos": [[0.0, 1.2, 0.0]]}, []),
        ({**seed, "r_cos": [[0.0, 1.3, 0.0]]}, [seed_hash, other_hash]),
        ({**seed, "r_cos": [[0.0, 1.4, 0.0]]}, [unregistered_hash]),
        (seed, [corrupt_hash]),
        ({**seed, "r_cos": [[0.0, 1.5, 0.0]]}, [seed_hash]),
    )
    for index, (boundary, parents) in enumerate(proposals):
        candidate = staging / f"candidate_{index}.json"
        candidate.write_text(json.dumps(boundary))
        if parents is not None:
            candidate.with_suffix(".design_parents.json").write_text(
                json.dumps(parents)
            )

    result = promote_atomic(
        conn=harness_db,
        staging_dir=staging,
        run_dir=run_dir,
        experiment_id=1,
        problem="p1",
        cycle_id=1,
        model="test",
        qualified_design_inputs=True,
    )

    assert len(result.inserted_ids) == 1
    assert result.invalid_count == 5
    assert result.duplicate_count == 0
    row = harness_db.execute(
        "SELECT lineage_parent_hashes_json FROM candidates WHERE id = ?",
        (result.inserted_ids[0],),
    ).fetchone()
    assert json.loads(row["lineage_parent_hashes_json"]) == [seed_hash]


def test_qualified_promotion_deduplicates_optional_hugging_face_fields(
    tmp_path, harness_db
):
    seed = {**_VALID_BOUNDARY, "r_sin": None, "z_cos": None, "n_periodicity": 1}
    run_dir = tmp_path / "run"
    seed_hash = _register_qualified_seed(harness_db, run_dir, seed)
    extra = {**_VALID_BOUNDARY, "label": "same Fourier boundary"}
    assert _enqueue_fixture(harness_db, run_dir, extra, [seed_hash]) is None

    staging = _staging(tmp_path)
    distinct = {**_VALID_BOUNDARY, "r_cos": [[0.0, 1.1, 0.0]]}
    for index, boundary in enumerate(
        (_VALID_BOUNDARY, extra, {**_VALID_BOUNDARY, "n_periodicity": 2}, distinct)
    ):
        path = staging / f"candidate_{index}.json"
        path.write_text(json.dumps(boundary))
        path.with_suffix(".design_parents.json").write_text(json.dumps([seed_hash]))

    result = promote_atomic(
        conn=harness_db,
        staging_dir=staging,
        run_dir=run_dir,
        experiment_id=1,
        problem="p1",
        cycle_id=0,
        model="test",
        allowed_field_periods=(3,),
        qualified_design_inputs=True,
        max_promoted_per_cycle=1,
    )

    assert result.duplicate_count == 1
    assert result.invalid_count == 2
    assert result.trim_count == 0
    rows = harness_db.execute(
        "SELECT design_hash, params_json FROM candidates ORDER BY id"
    ).fetchall()
    assert len(rows) == 2
    assert rows[0]["design_hash"] == seed_hash
    assert json.loads(rows[1]["params_json"]) == {
        **seed,
        "r_cos": distinct["r_cos"],
    }


class TestWipeStaging:
    def test_removes_dir_and_contents(self, tmp_path):
        s = _staging(tmp_path)
        (s / "candidate_0.json").write_text("{}")
        (s / "notes.md").write_text("hi")
        nested = s / "nested"
        nested.mkdir()
        (nested / "leaf").write_text("x")

        wipe_staging(s)

        assert not s.exists()

    def test_idempotent_on_missing_dir(self, tmp_path):
        s = tmp_path / "never_existed"
        wipe_staging(s)  # must not raise

    def test_callable_after_promote_atomic(self, tmp_path):
        """End-to-end: promote_atomic preserves; wipe_staging cleans."""
        s = _staging(tmp_path)
        (s / "candidate_0.json").write_text(json.dumps(_VALID_BOUNDARY))
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        conn = sqlite3.connect(":memory:")

        class _Rec:
            candidate_id = 1

        with patch("harness.promote.enqueue_candidate", return_value=_Rec()):
            result = promote_atomic(
                conn=conn,
                staging_dir=s,
                run_dir=run_dir,
                experiment_id=1,
                problem="p1",
                cycle_id=1,
                model="m",
            )
        assert s.exists()
        assert result.staging_dir is not None
        wipe_staging(result.staging_dir)
        assert not s.exists()


@pytest.mark.parametrize("lineage_cap", [0, -1, 1])
def test_single_lineage_cap_preserves_legacy_order_and_trimming(
    tmp_path, harness_db, lineage_cap
):
    staging = _staging(tmp_path)
    second = {**_VALID_BOUNDARY, "r_cos": [[0.0, 1.1, 0.0]]}
    (staging / "candidate_10.json").write_text(json.dumps(_VALID_BOUNDARY))
    (staging / "candidate_2.json").write_text(json.dumps(second))
    result = promote_atomic(
        conn=harness_db,
        staging_dir=staging,
        run_dir=tmp_path / "run",
        experiment_id=1,
        problem="p1",
        cycle_id=4,
        model="test",
        max_candidates_per_lineage=lineage_cap,
    )
    rows = harness_db.execute(
        "SELECT params_json FROM candidates ORDER BY seed"
    ).fetchall()
    expected = (
        [second]
        if lineage_cap > 0
        else ([second, _VALID_BOUNDARY] if lineage_cap else [_VALID_BOUNDARY, second])
    )
    assert [json.loads(row[0]) for row in rows] == expected
    assert result.trim_count == (1 if lineage_cap > 0 else 0)
    assert result.invalid_count == result.duplicate_count == 0
    assert result.staging_dir == staging and staging.is_dir()
