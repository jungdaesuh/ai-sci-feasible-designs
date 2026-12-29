"""Offline tests for source-checked cold-start staging and restart."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import pytest

from harness.cold_start import stage_cold_start_seeds, validate_staged_seeds
from harness.seeds import get_seed_records


@pytest.mark.parametrize("problem", ["p1", "p2", "p3"])
def test_writes_checked_row_identity_and_reuses_without_acquisition(
    tmp_path, pinned_seed_source, problem
):
    source_path, _ = pinned_seed_source
    run = tmp_path / "run"
    staged = stage_cold_start_seeds(run, problem, n=2)
    assert len(staged) == 2
    for seed in staged:
        metadata = json.loads(seed.meta_path.read_text())
        assert metadata["source"] == "proxima-fusion/constellaration"
        assert metadata["problem"] == problem
        origin = metadata["origin"]
        assert origin["kind"] == "hf_train"
        assert origin["split"] == "train"
        assert origin["source_path"] == str(source_path)
        assert origin["source_row_in_shard"] in (0, 1)
        assert len(origin["revision"]) == 40
    with patch("harness.cold_start.get_seed_records", side_effect=AssertionError):
        expected = sorted(staged, key=lambda seed: seed.sha)
        assert stage_cold_start_seeds(run, problem) == expected
        assert validate_staged_seeds(run, problem=problem) == expected


def test_bare_existing_seed_is_rejected_and_never_relabelled(tmp_path):
    seeds = tmp_path / "seeds"
    seeds.mkdir()
    path = seeds / "deadbeef.json"
    path.write_text("{}")
    before = path.read_bytes()
    with (
        patch("harness.cold_start.get_seed_records") as get,
        pytest.raises(ValueError, match="Unverified seed"),
    ):
        stage_cold_start_seeds(tmp_path, "p1")
    get.assert_not_called()
    assert path.read_bytes() == before
    assert not path.with_suffix(".meta.json").exists()


@pytest.mark.parametrize(
    "changed", ["boundary", "row", "revision", "split", "source", "name"]
)
def test_saved_seed_or_sidecar_spoof_is_rejected(tmp_path, pinned_seed_source, changed):
    run = tmp_path / "run"
    seed = stage_cold_start_seeds(run, "p2", n=1)[0]
    metadata = json.loads(seed.meta_path.read_text())
    if changed == "boundary":
        boundary = json.loads(seed.boundary_path.read_text())
        boundary["r_cos"][0][0] = 999.0
        seed.boundary_path.write_text(json.dumps(boundary))
    elif changed == "source":
        # Copying valid-looking metadata cannot bless an arbitrary source file.
        fake = tmp_path / "fake.parquet"
        fake.write_bytes(b"not the pinned HF shard")
        metadata["origin"]["source_path"] = str(fake)
    elif changed == "name":
        seed.boundary_path.rename(seed.boundary_path.with_name("spoof.json"))
        seed.meta_path.rename(seed.meta_path.with_name("spoof.meta.json"))
    else:
        key, value = {
            "row": ("source_row_in_shard", 0),
            "revision": ("revision", "a" * 40),
            "split": ("split", "test"),
        }[changed]
        metadata["origin"][key] = value
    if changed != "name":
        seed.meta_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Unverified seed"):
        validate_staged_seeds(run, problem="p2")


def test_source_mutation_invalidates_in_process_verification_cache(
    tmp_path, pinned_seed_source
):
    source, _ = pinned_seed_source
    run = tmp_path / "run"
    stage_cold_start_seeds(run, "p1", n=1)
    validate_staged_seeds(run)
    contents = source.read_bytes()
    source.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
    with pytest.raises(ValueError, match="shard bytes differ"):
        validate_staged_seeds(run)


def test_missing_local_source_on_restart_never_downloads(tmp_path, pinned_seed_source):
    source, _ = pinned_seed_source
    run = tmp_path / "run"
    stage_cold_start_seeds(run, "p1", n=1)
    source.unlink()
    with (
        patch("harness.seeds.hf_source._download") as download,
        pytest.raises(ValueError, match="Unverified seed"),
    ):
        validate_staged_seeds(run)
    download.assert_not_called()


@pytest.mark.parametrize("offline", ["HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE"])
def test_fresh_acquisition_honors_offline_environment(tmp_path, monkeypatch, offline):
    monkeypatch.setenv("HARNESS_HF_SOURCE_DIR", str(tmp_path / "absent"))
    monkeypatch.setenv(offline, "1")
    with (
        patch("harness.seeds.hf_source._download") as download,
        pytest.raises(FileNotFoundError, match="offline mode"),
    ):
        get_seed_records("p3", n=1)
    download.assert_not_called()


def test_zero_requested_seeds_creates_no_boundary(tmp_path):
    assert stage_cold_start_seeds(tmp_path, "p1", n=0) == []
    assert (tmp_path / "seeds").is_dir()


def test_independent_runs_acquire_with_distinct_temporary_paths(
    tmp_path, pinned_seed_source, monkeypatch
):
    source, _ = pinned_seed_source
    contents = source.read_bytes()
    source.unlink()
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("HF_DATASETS_OFFLINE", raising=False)
    barrier = Barrier(2)
    temporary_paths = []

    def download(shard, path):
        temporary_paths.append(path)
        barrier.wait(timeout=5)
        path.write_bytes(contents)

    with (
        patch("harness.seeds.hf_source._download", side_effect=download),
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        first = executor.submit(get_seed_records, "p1", 1)
        second = executor.submit(get_seed_records, "p1", 1)
        assert first.result(timeout=10) == second.result(timeout=10)
    assert len(set(temporary_paths)) == 2
    assert source.read_bytes() == contents
    assert not list(source.parent.glob(".source-*"))


def test_repeated_admission_reuses_verified_source_rows(tmp_path, pinned_seed_source):
    source, _ = pinned_seed_source
    run = tmp_path / "run"
    stage_cold_start_seeds(run, "p1", n=1)
    validate_staged_seeds(run)
    with patch("harness.seeds.hf_source._hash", side_effect=AssertionError):
        for _ in range(3):
            assert len(validate_staged_seeds(run)) == 1
    assert source.is_file()


def test_interrupted_seed_publication_leaves_retryable_orphan_metadata(
    tmp_path, pinned_seed_source, monkeypatch
):
    run = tmp_path / "run"
    original_replace = Path.replace

    def interrupt_boundary(path, target):
        if str(target).endswith(".meta.json"):
            return original_replace(path, target)
        raise OSError("interrupted before boundary publication")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(Path, "replace", interrupt_boundary)
        with pytest.raises(OSError, match="interrupted before boundary"):
            stage_cold_start_seeds(run, "p2", n=1)
    assert len(list((run / "seeds").glob("*.meta.json"))) == 1
    assert validate_staged_seeds(run) == []
    assert len(stage_cold_start_seeds(run, "p2", n=1)) == 1
    assert len(validate_staged_seeds(run)) == 1
