"""Exercise P1 seed admission against small local pinned source shards."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_scientist.memory import hash_payload
from ai_scientist.p3_enqueue import sanitize_qualified_boundary
from analysis.scripts import hf_source
from scripts import p1_trial_inputs


def _digest(contents: bytes) -> str:
    return hashlib.sha256(contents).hexdigest()


@pytest.fixture
def seed_receipt(tmp_path, monkeypatch):
    output = tmp_path / "source"
    raw_dir = output / "raw"
    raw_dir.mkdir(parents=True)
    shards = []
    shard_paths = []
    seeds = []
    entries = []
    for index in range(3):
        r = [[0.0] * 9 for _ in range(5)]
        z = [[0.0] * 9 for _ in range(5)]
        r[0][4] = 1.0
        r[1][4] = z[1][4] = 0.1 * (1 + index)
        boundary = {
            "r_cos": r,
            "z_sin": z,
            "r_sin": None,
            "z_cos": None,
            "n_field_periods": 3,
            "n_periodicity": 1,
            "is_stellarator_symmetric": True,
        }
        hf_ids = {name: f"fixture-{index}-{name}" for name in hf_source.IDS}
        boundary_json = json.dumps(boundary)
        row = {
            "boundary.json": boundary_json,
            "misc.has_neurips_2025_forward_model_error": False,
            **{f"metrics.{name}": 0.1 for name in hf_source.METRICS},
            **hf_ids,
        }
        shard = raw_dir / f"train-{index:05d}-of-00003.parquet"
        pq.write_table(pa.Table.from_pylist([row]), shard)
        shard_paths.append(shard)
        source_path = f"data/{shard.name}"
        shard_bytes = shard.read_bytes()
        shard_sha = _digest(shard_bytes)
        shards.append(hf_source.Shard(source_path, len(shard_bytes), shard_sha))
        seed = tmp_path / f"seed-{index + 1}.json"
        seed.write_text(boundary_json)
        seeds.append(seed)
        entries.append(
            {
                "file": seed.name,
                "boundary_sha256": _digest(seed.read_bytes()),
                "trial_canonical_boundary_sha256": hash_payload(
                    sanitize_qualified_boundary(boundary)
                ),
                "hf_ids": hf_ids,
                "source_shard": source_path,
                "source_shard_sha256": shard_sha,
                "source_row_group": 0,
                "source_row_in_group": 0,
                "source_row_in_shard": 0,
                "source_global_row": index,
                "training_row": index,
                "project_partition": "TRAIN",
            }
        )
    monkeypatch.setattr(hf_source, "SHARDS", tuple(shards))
    hf_source._finish_extraction(output, tuple(shard_paths))
    manifest_path = output / "manifest.json"
    manifest_sha = _digest(manifest_path.read_bytes())
    manifest = json.loads(manifest_path.read_bytes())
    ordinals = tmp_path / "train_source_rows.json"
    ordinals.write_text("[0, 1]\n")
    ordinals_sha = _digest(ordinals.read_bytes())
    monkeypatch.setattr(p1_trial_inputs, "_SOURCE_MANIFEST_SHA256", manifest_sha)
    monkeypatch.setattr(p1_trial_inputs, "_TRAIN_ORDINALS_SHA256", ordinals_sha)
    receipt_path = tmp_path / "receipt.json"
    receipt = {
        "dataset": hf_source.REPOSITORY,
        "revision": hf_source.REVISION,
        "hf_source_split": "train",
        "source_manifest_path": "source/manifest.json",
        "source_manifest_sha256": manifest_sha,
        "extraction": manifest["output"],
        "raw_shards_verified": manifest["shards"],
        "train_partition": {
            "train_ordinals_sha256": ordinals_sha,
            "ordinals_path": ordinals.name,
        },
        "seeds": entries[:2],
    }
    receipt_path.write_text(json.dumps(receipt))
    return seeds, receipt_path, receipt, entries


def test_trial_inputs_return_bound_origins_in_input_order(seed_receipt):
    seeds, path, receipt, _ = seed_receipt
    result = p1_trial_inputs.validate_trial_seeds(seeds[:2][::-1], path)
    assert result["receipt_path"] == str(path.resolve())
    assert result["receipt_sha256"] == _digest(path.read_bytes())
    verified_seeds = result["seeds"]
    assert isinstance(verified_seeds, list)
    for index, bound in zip((1, 0), verified_seeds, strict=True):
        entry = receipt["seeds"][index]
        assert bound["source_sha256"] == _digest(seeds[index].read_bytes())
        assert bound["design_hash"] == entry["trial_canonical_boundary_sha256"]
        assert bound["origin"]["training_row"] == index
        assert bound["origin"]["source_shard"] == entry["source_shard"]


def test_trial_inputs_reject_holdout_even_with_matching_raw_row(seed_receipt):
    seeds, path, receipt, entries = seed_receipt
    receipt["seeds"] = [entries[2]]
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="outside the frozen TRAIN partition"):
        p1_trial_inputs.validate_trial_seeds(seeds[2:], path)


def test_trial_inputs_reject_holdout_claiming_a_train_ordinal(seed_receipt):
    seeds, path, receipt, entries = seed_receipt
    receipt["seeds"] = [{**entries[2], "training_row": 0}]
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="differs from extracted TRAIN row"):
        p1_trial_inputs.validate_trial_seeds(seeds[2:], path)


def test_trial_inputs_reject_forged_seed_with_refreshed_receipt(seed_receipt):
    seeds, path, receipt, _ = seed_receipt
    boundary = json.loads(seeds[0].read_bytes())
    boundary["r_cos"][1][4] = 0.75
    seeds[0].write_text(json.dumps(boundary))
    receipt["seeds"][0].update(
        boundary_sha256=_digest(seeds[0].read_bytes()),
        trial_canonical_boundary_sha256=hash_payload(
            sanitize_qualified_boundary(boundary)
        ),
    )
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="differs from extracted TRAIN row"):
        p1_trial_inputs.validate_trial_seeds(seeds[:2], path)


def test_partition_must_identify_its_ordinals_file(seed_receipt):
    seeds, path, receipt, _ = seed_receipt
    del receipt["train_partition"]["ordinals_path"]
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Missing file path"):
        p1_trial_inputs.validate_trial_seeds(seeds[:2], path)


def test_trial_inputs_reject_benchmark_dataset(seed_receipt):
    seeds, path, receipt, _ = seed_receipt
    receipt["dataset"] = "proxima-fusion/constellaration-bench-results"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="pinned Hugging Face train split"):
        p1_trial_inputs.validate_trial_seeds(seeds[:2], path)


def test_trial_inputs_reject_mutated_pinned_shard(seed_receipt):
    seeds, path, receipt, _ = seed_receipt
    shard_name = Path(receipt["seeds"][0]["source_shard"]).name
    shard = path.parent / "source" / "raw" / shard_name
    contents = shard.read_bytes()
    shard.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
    with pytest.raises(ValueError, match="Raw source bytes differ"):
        p1_trial_inputs.validate_trial_seeds(seeds[:2], path)


@pytest.fixture
def verified_hf_seeds(seed_receipt):
    seeds, path, _, _ = seed_receipt
    return p1_trial_inputs.validate_trial_seeds(seeds[:2], path)


def _history_db(path, entries=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE candidates (id INTEGER PRIMARY KEY, problem TEXT, "
            "params_json TEXT, status TEXT, design_hash TEXT)"
        )
        for index, (boundary, status, problem) in enumerate(entries, start=1):
            conn.execute(
                "INSERT INTO candidates VALUES (?, ?, ?, ?, ?)",
                (index, problem, json.dumps(boundary), status, hash_payload(boundary)),
            )
    return path


def _fresh_check(verified, roots, **kwargs):
    return p1_trial_inputs.validate_fresh_hf_history(verified, roots, **kwargs)


def test_fresh_hf_history_accepts_untried_rows_with_stable_hash_only_inventory(
    tmp_path, verified_hf_seeds, seed_receipt
):
    seeds, _, _, _ = seed_receipt
    historical = json.loads(seeds[2].read_text())
    root = tmp_path / "historical-runs"
    first = _history_db(
        root / "nested" / "first.sqlite", [(historical, "done:fixture", "p1")]
    )
    second = _history_db(root / "second.db")
    before = {path: path.read_bytes() for path in (first, second)}
    receipt = _fresh_check(verified_hf_seeds, [root, first])
    repeated = _fresh_check(verified_hf_seeds, [first, root])
    assert receipt == repeated
    assert p1_trial_inputs.is_fresh_hf_registration(receipt)
    assert len(receipt["inventory"]) == 2
    assert sum(row["candidate_count"] for row in receipt["inventory"]) == 1
    assert receipt["source_provenance_sha256"] == hash_payload(verified_hf_seeds)
    assert receipt["seed_design_hashes"] == sorted(
        seed["design_hash"] for seed in verified_hf_seeds["seeds"]
    )
    encoded = json.dumps(receipt)
    for excluded in (
        str(root),
        first.name,
        second.name,
        "r_cos",
        "params_json",
        "done:fixture",
    ):
        assert excluded not in encoded
    assert all(path.read_bytes() == contents for path, contents in before.items())


@pytest.mark.parametrize(
    "status",
    [
        "pending",
        "running:worker",
        "done:fixture",
        "failed:force",
        "aborted_by_stop:now",
    ],
)
def test_fresh_hf_history_rejects_every_previously_queued_canonical_shape(
    tmp_path, verified_hf_seeds, seed_receipt, status
):
    seeds, _, _, _ = seed_receipt
    # Old queue payloads omit nullable fields and periodicity. The canonical
    # shape identity must agree even when the stored representation hash differs.
    legacy = json.loads(seeds[0].read_text())
    for field in ("r_sin", "z_cos", "n_periodicity"):
        legacy.pop(field)
    path = _history_db(tmp_path / "history.sqlite", [(legacy, status, "p1")])
    with pytest.raises(ValueError, match="already occurs in inventoried run history"):
        _fresh_check(verified_hf_seeds, [path])


@pytest.mark.parametrize("problem", ["p2", "p3"])
def test_fresh_hf_history_rejects_shapes_from_other_problems(
    tmp_path, verified_hf_seeds, seed_receipt, problem
):
    seeds, _, _, _ = seed_receipt
    boundary = json.loads(seeds[0].read_text())
    path = _history_db(
        tmp_path / "history.sqlite", [(boundary, "done:fixture", problem)]
    )
    with pytest.raises(ValueError, match="already occurs in inventoried run history"):
        _fresh_check(verified_hf_seeds, [path])


def test_fresh_history_counts_invalid_legacy_periods_without_blocking_valid_seeds(
    tmp_path, verified_hf_seeds, seed_receipt
):
    seeds, _, _, _ = seed_receipt
    boundary = json.loads(seeds[0].read_text())
    invalid_periods = {**boundary, "n_field_periods": 0}
    path = _history_db(
        tmp_path / "history.sqlite", [(invalid_periods, "pending", "p1")]
    )

    receipt = _fresh_check(verified_hf_seeds, [path])
    assert receipt["inventory"][0]["candidate_count"] == 1
    assert p1_trial_inputs.is_fresh_hf_registration(receipt)

    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE candidates SET design_hash=?", ("0" * 64,))
    with pytest.raises(ValueError, match="Cannot establish fresh HF history inventory"):
        _fresh_check(verified_hf_seeds, [path])


@pytest.mark.parametrize(
    "damage", ["not_sqlite", "unsupported_schema", "bad_json", "bad_hash", "missing"]
)
def test_fresh_hf_history_fails_closed_on_unreadable_or_malformed_sources(
    tmp_path, verified_hf_seeds, seed_receipt, damage
):
    path = tmp_path / "broken.sqlite"
    if damage == "not_sqlite":
        path.write_bytes(b"not a database")
    elif damage != "missing":
        if damage == "unsupported_schema":
            with sqlite3.connect(path) as conn:
                conn.execute("CREATE TABLE unrelated (id INTEGER)")
        else:
            seeds, _, _, _ = seed_receipt
            path = _history_db(
                path, [(json.loads(seeds[2].read_text()), "done:fixture", "p1")]
            )
            with sqlite3.connect(path) as conn:
                if damage == "bad_json":
                    conn.execute("UPDATE candidates SET params_json='malformed'")
                else:
                    conn.execute("UPDATE candidates SET design_hash=?", ("0" * 64,))
    with pytest.raises(ValueError, match="Cannot establish fresh HF history inventory"):
        _fresh_check(verified_hf_seeds, [path])


def test_fresh_hf_history_requires_explicit_nonempty_database_inventory(
    tmp_path, verified_hf_seeds
):
    with pytest.raises(ValueError, match="explicit existing history inventory"):
        _fresh_check(verified_hf_seeds, [])
    with pytest.raises(ValueError, match="Cannot establish"):
        _fresh_check(verified_hf_seeds, [tmp_path])


def test_fresh_hf_history_rejects_eligible_past_run_origin(tmp_path, verified_hf_seeds):
    verified_hf_seeds["seeds"][0]["origin"]["kind"] = "past_trial"
    with pytest.raises(ValueError, match="only verified HF TRAIN origins"):
        _fresh_check(verified_hf_seeds, [_history_db(tmp_path / "empty.sqlite")])


def test_fresh_hf_history_excludes_current_output_and_resolved_aliases(
    tmp_path, verified_hf_seeds, seed_receipt
):
    root = tmp_path / "runs"
    _history_db(root / "old.sqlite")
    output = root / "current"
    seeds, _, _, _ = seed_receipt
    current = _history_db(
        output / "wm.sqlite", [(json.loads(seeds[0].read_text()), "pending", "p1")]
    )
    (root / "current-alias.sqlite").symlink_to(current)
    receipt = _fresh_check(verified_hf_seeds, [root], exclude_root=output)
    assert len(receipt["inventory"]) == 1
    assert receipt["excluded_root_sha256"] == _digest(str(output.resolve()).encode())
    assert receipt == _fresh_check(verified_hf_seeds, [root], exclude_root=output)


def test_fresh_hf_history_excludes_benchmark_paths_without_opening_them(
    tmp_path, verified_hf_seeds
):
    root = tmp_path / "runs"
    _history_db(root / "eligible.sqlite")
    prohibited = root / "benchmark-synthetic"
    prohibited.mkdir()
    (prohibited / "unreadable.sqlite").write_bytes(b"synthetic prohibited artifact")
    with patch.object(
        p1_trial_inputs,
        "_history_snapshot",
        wraps=p1_trial_inputs._history_snapshot,
    ) as read:
        receipt = _fresh_check(verified_hf_seeds, [root])
    assert [call.args[0].name for call in read.call_args_list] == ["eligible.sqlite"]
    assert receipt["excluded_benchmark_subtrees"] == 1


def test_fresh_hf_history_reads_committed_wal_rows(
    tmp_path, verified_hf_seeds, seed_receipt
):
    path = _history_db(tmp_path / "live.sqlite")
    seeds, _, _, _ = seed_receipt
    boundary = json.loads(seeds[0].read_text())
    with sqlite3.connect(path) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute(
            "INSERT INTO candidates VALUES (1, 'p1', ?, 'running:fixture', ?)",
            (json.dumps(boundary), hash_payload(boundary)),
        )
        writer.commit()
        assert path.with_name(path.name + "-wal").is_file()
        with pytest.raises(ValueError, match="already occurs"):
            _fresh_check(verified_hf_seeds, [path])


def test_frozen_freshness_receipt_reuse_does_not_reopen_history(
    tmp_path, verified_hf_seeds
):
    path = _history_db(tmp_path / "history.sqlite")
    receipt = _fresh_check(verified_hf_seeds, [path])
    path.unlink()
    with patch.object(p1_trial_inputs.sqlite3, "connect", side_effect=AssertionError):
        assert p1_trial_inputs.is_fresh_hf_registration(receipt)
    receipt["seed_design_hashes"][0] = "0" * 64
    assert not p1_trial_inputs.is_fresh_hf_registration(receipt)


def test_frozen_history_scope_check_never_reopens_changed_databases(
    tmp_path, verified_hf_seeds
):
    path = _history_db(tmp_path / "history.sqlite")
    output = tmp_path / "future-output"
    receipt = _fresh_check(verified_hf_seeds, [path], exclude_root=output)
    path.write_bytes(b"changed after preparation")
    with patch.object(p1_trial_inputs.sqlite3, "connect", side_effect=AssertionError):
        scope, excluded = p1_trial_inputs.fresh_hf_history_scope(
            [path, path], exclude_root=output
        )
    assert scope == receipt["history_root_sha256"]
    assert excluded == receipt["excluded_root_sha256"]
    different, _ = p1_trial_inputs.fresh_hf_history_scope([tmp_path / "other.sqlite"])
    assert different != scope


def test_fresh_history_rejects_unreadable_recognized_database(
    tmp_path, verified_hf_seeds
):
    path = _history_db(tmp_path / "unreadable.db")
    with (
        patch.object(
            p1_trial_inputs.sqlite3,
            "connect",
            side_effect=sqlite3.OperationalError("denied"),
        ),
        pytest.raises(ValueError, match="Cannot establish fresh HF history inventory"),
    ):
        _fresh_check(verified_hf_seeds, [path])
