"""Pinned acquisition contracts exercised without network or physics calls."""

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from analysis.scripts import hf_source


def _row() -> dict[str, object]:
    r = [[0.0] * 9 for _ in range(5)]
    z = [[0.0] * 9 for _ in range(5)]
    r[0][4] = 0.9994871156625027
    r[1][4] = 0.12345678901234567
    return {
        "boundary.json": json.dumps(
            {
                "r_cos": r,
                "z_sin": z,
                "r_sin": None,
                "z_cos": None,
                "n_field_periods": 3,
                "n_periodicity": 1,
                "is_stellarator_symmetric": True,
            }
        ),
        "misc.has_neurips_2025_forward_model_error": False,
        **{"metrics." + name: 0.12345678901234567 for name in hf_source.METRICS},
        **{name: "fixture-id" for name in hf_source.IDS},
    }


def test_exact_precision_original_json_and_ordinals(tmp_path: Path) -> None:
    row = _row()
    raw = tmp_path / "raw.parquet"
    pq.write_table(pa.Table.from_pylist([row, row]), raw)
    output = tmp_path / "training.parquet"
    counts = hf_source._extract((raw, raw, raw), output)
    rows = pq.read_table(output).to_pylist()
    assert counts == {"admitted": 6, "source_rows": 6}
    assert rows[0]["r_cos"][13] == 0.12345678901234567
    assert rows[0]["r_cos"][4] == 0.9994871156625027
    assert rows[0]["boundary_json"] == row["boundary.json"]
    assert (
        rows[0]["boundary_sha256"]
        == hashlib.sha256(str(row["boundary.json"]).encode()).hexdigest()
    )
    assert [r["training_row"] for r in rows] == list(range(6))
    assert [r["source_global_row"] for r in rows] == list(range(6))


@pytest.mark.parametrize("flag", [None, True])
def test_unknown_or_failed_metrics_are_not_admitted(flag: bool | None) -> None:
    row = _row()
    row["misc.has_neurips_2025_forward_model_error"] = flag
    assert hf_source._project(row) == (None, "unscored_or_failed")


@pytest.mark.parametrize("mode", ["grid", "pinned_modes", "unsupported_modes"])
def test_incompatible_modes_are_rejected(mode: str) -> None:
    row = _row()
    boundary = json.loads(str(row["boundary.json"]))
    if mode == "grid":
        boundary["r_cos"].append([0.0] * 9)
    elif mode == "pinned_modes":
        boundary["r_cos"][0][0] = 1e-12
    else:
        boundary["r_sin"] = [[1e-12]]
    row["boundary.json"] = json.dumps(boundary)
    assert hf_source._project(row) == (None, mode)


def _fixture_acquisition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    fixture = tmp_path / "fixture.parquet"
    pq.write_table(pa.Table.from_pylist([_row()]), fixture)
    content = fixture.read_bytes()
    shards = tuple(
        hf_source.Shard(
            f"data/train-{i:05d}-of-00003.parquet",
            len(content),
            hashlib.sha256(content).hexdigest(),
        )
        for i in range(3)
    )
    monkeypatch.setattr(hf_source, "SHARDS", shards)

    def download(shard: hf_source.Shard, path: Path) -> None:
        path.write_bytes(content)

    monkeypatch.setattr(hf_source, "_download", download)
    monkeypatch.setattr(hf_source, "MIN_FREE_BYTES", 0)
    output = tmp_path / "fresh"
    training = hf_source.acquire_hf_data(output)
    assert training == output / "training.parquet"
    manifest_path = output / "manifest.json"
    return manifest_path


def test_source_verification_rejects_repository_and_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = _fixture_acquisition(tmp_path, monkeypatch)
    output = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    manifest["repository"] = "forbidden/source"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="pinned HF"):
        hf_source.verify_hf_source(manifest_path)
    manifest["repository"] = hf_source.REPOSITORY
    manifest_path.write_text(json.dumps(manifest))
    (output / "raw" / Path(hf_source.SHARDS[0].path).name).write_bytes(b"altered")
    with pytest.raises(ValueError, match="Raw source"):
        hf_source.verify_hf_source(manifest_path)


@pytest.mark.parametrize(
    "field",
    [
        "r_cos",
        "boundary_json",
        "boundary_sha256",
        "m_aspect_ratio",
        "n_field_periods",
        "source_global_row",
        "plasma_config_id",
    ],
)
def test_semantic_mutation_rejected_even_with_refreshed_output_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    manifest_path = _fixture_acquisition(tmp_path, monkeypatch)
    assert hf_source.verify_hf_source(manifest_path)["counts"] == {
        "admitted": 3,
        "source_rows": 3,
    }
    path = manifest_path.parent / "training.parquet"
    rows = pq.read_table(path).to_pylist()
    if field == "r_cos":
        rows[0][field][13] += 1e-8
    elif field in ("n_field_periods", "source_global_row", "m_aspect_ratio"):
        rows[0][field] += 1
    else:
        rows[0][field] += "alteration"
    pq.write_table(pa.Table.from_pylist(rows, schema=hf_source.SCHEMA), path)
    manifest = json.loads(manifest_path.read_text())
    manifest["output"]["bytes"] = path.stat().st_size
    manifest["output"]["sha256"] = hf_source._hash(path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="semantic source binding differs at row 0"):
        hf_source.verify_hf_source(manifest_path)


def test_download_space_reserves_footprint_beyond_headroom(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    required = hf_source.MIN_FREE_BYTES + 5 * sum(s.size for s in hf_source.SHARDS)
    usage_type = type(hf_source.shutil.disk_usage(tmp_path))

    def usage(path: Path):
        return usage_type(required * 2, required + 1, required - 1)

    monkeypatch.setattr(hf_source.shutil, "disk_usage", usage)
    output = tmp_path / "insufficient"
    with pytest.raises(ValueError, match="raw/output space plus 20 GiB"):
        hf_source.acquire_hf_data(output)
    assert not output.exists()

    def enough_space(path: Path):
        return usage_type(required * 2, required, required)

    def reached_download(shard: hf_source.Shard, path: Path) -> None:
        raise RuntimeError("preflight admitted exact reserve")

    monkeypatch.setattr(hf_source.shutil, "disk_usage", enough_space)
    monkeypatch.setattr(hf_source, "_download", reached_download)
    with pytest.raises(RuntimeError, match="preflight admitted exact reserve"):
        hf_source.acquire_hf_data(tmp_path / "exact_reserve")
