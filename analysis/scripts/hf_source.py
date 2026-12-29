"""Acquire and verify the experiment's immutable HF training source."""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from analysis.scripts.featurize import M_DIM, N_DIM, R_MASK, Z_MASK

REPOSITORY = "proxima-fusion/constellaration"
REVISION = "8da71572eb63ce93e77ce89bec0d7c30b7eba89e"
EXTRACTION_VERSION = 2
MIN_FREE_BYTES = 20 * 1024**3
METRICS = (
    "aspect_ratio",
    "average_triangularity",
    "edge_rotational_transform_over_n_field_periods",
)
IDS = (
    "plasma_config_id",
    "omnigenous_field_and_targets.id",
    "desc_omnigenous_field_optimization_settings.id",
    "vmec_omnigenous_field_optimization_settings.id",
    "qp_init_omnigenous_field_optimization_settings.id",
    "nae_init_omnigenous_field_optimization_settings.id",
)
SETTINGS = {
    "grid": [M_DIM, N_DIM],
    "n_field_periods": 3,
    "n_periodicity": 1,
    "stellarator_symmetric": True,
    "metrics": list(METRICS),
    "error_admission": "explicit_false",
    "coefficient_precision": "float64_original_R00",
    "split": "unassigned; parent lineage unproven",
}


@dataclass(frozen=True)
class Shard:
    path: str
    size: int
    sha256: str


SHARDS = (
    Shard(
        "data/train-00000-of-00003.parquet",
        251687471,
        "e48dada8775f9c86820372cdfe34fd4b181635284bb254854bbd0f09514838c6",
    ),
    Shard(
        "data/train-00001-of-00003.parquet",
        203988362,
        "c574dcbc02f29417a7f5cc088dde6d38f1f165280ab166089a2b1752f3579b9b",
    ),
    Shard(
        "data/train-00002-of-00003.parquet",
        154525812,
        "92e816bdd9898fc7f481040279084dc71ae2130e974a49df0dc2336a693fc084",
    ),
)
SCHEMA = pa.schema(
    [
        ("r_cos", pa.list_(pa.float64())),
        ("z_sin", pa.list_(pa.float64())),
        ("n_field_periods", pa.int64()),
    ]
    + [("m_" + name, pa.float64()) for name in METRICS]
    + [
        ("err_has_neurips_2025_forward_model_error", pa.bool_()),
        ("boundary_json", pa.string()),
        ("boundary_sha256", pa.string()),
        ("source_shard", pa.string()),
        ("source_row_group", pa.int64()),
        ("source_row_in_group", pa.int64()),
        ("source_row_in_shard", pa.int64()),
        ("source_global_row", pa.int64()),
        ("training_row", pa.int64()),
    ]
    + [(name, pa.string()) for name in IDS]
)


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError("Expected JSON object")
    return dict(value)


def _project(row: dict[str, object]) -> tuple[dict[str, object] | None, str]:
    original = row["boundary.json"]
    if not isinstance(original, str):
        return None, "missing_boundary"
    boundary = _object(json.loads(original))
    if boundary.get("n_field_periods") != 3:
        return None, "nfp"
    if boundary.get("is_stellarator_symmetric") is not True:
        return None, "symmetry"
    if boundary.get("n_periodicity") != 1:
        return None, "periodicity"
    r = np.asarray(boundary.get("r_cos"), dtype=np.float64)
    z = np.asarray(boundary.get("z_sin"), dtype=np.float64)
    if r.shape != (M_DIM, N_DIM) or z.shape != (M_DIM, N_DIM):
        return None, "grid"
    for name in ("r_sin", "z_cos"):
        value = boundary.get(name)
        if value is not None and np.any(np.asarray(value, dtype=np.float64) != 0):
            return None, "unsupported_modes"
    if not np.isfinite(r).all() or not np.isfinite(z).all():
        return None, "nonfinite_boundary"
    if np.any(r[~R_MASK] != 0) or np.any(z[~Z_MASK] != 0):
        return None, "pinned_modes"
    if r[0, N_DIM // 2] <= 0:
        return None, "radius"
    if row.get("misc.has_neurips_2025_forward_model_error") is not False:
        return None, "unscored_or_failed"
    labels = [row.get("metrics." + name) for name in METRICS]
    if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in labels):
        return None, "nonfinite_metrics"
    record: dict[str, object] = {
        "r_cos": r.ravel().tolist(),
        "z_sin": z.ravel().tolist(),
        "n_field_periods": 3,
        "err_has_neurips_2025_forward_model_error": False,
        "boundary_json": original,
        "boundary_sha256": hashlib.sha256(original.encode()).hexdigest(),
    }
    record.update({"m_" + name: value for name, value in zip(METRICS, labels)})
    record.update({name: row.get(name) for name in IDS})
    return record, "admitted"


def _projected_batches(
    shard_paths: tuple[Path, ...], counts: Counter[str]
) -> Iterator[pa.Table]:
    global_row = 0
    columns = [
        "boundary.json",
        "misc.has_neurips_2025_forward_model_error",
        *["metrics." + name for name in METRICS],
        *IDS,
    ]
    for shard, path in zip(SHARDS, shard_paths, strict=True):
        parquet = pq.ParquetFile(path)
        shard_row = 0
        for group in range(parquet.num_row_groups):
            rows = parquet.read_row_group(group, columns=columns).to_pylist()
            admitted = []
            for offset, row in enumerate(rows):
                record, reason = _project(row)
                counts[reason] += 1
                counts["source_rows"] += 1
                if record is not None:
                    record.update(
                        {
                            "source_shard": shard.path,
                            "source_row_group": group,
                            "source_row_in_group": offset,
                            "source_row_in_shard": shard_row + offset,
                            "source_global_row": global_row + offset,
                            "training_row": counts["admitted"] - 1,
                        }
                    )
                    admitted.append(record)
            yield pa.Table.from_pylist(admitted, schema=SCHEMA)
            shard_row += len(rows)
            global_row += len(rows)


def _extract(shard_paths: tuple[Path, ...], output: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    with pq.ParquetWriter(output, SCHEMA, compression="zstd") as writer:
        for table in _projected_batches(shard_paths, counts):
            writer.write_table(table)
    return dict(counts)


def _download(shard: Shard, path: Path) -> None:
    url = (
        f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{shard.path}"
    )
    digest = hashlib.sha256()
    received = 0
    with urllib.request.urlopen(url, timeout=60) as response, path.open("xb") as stream:
        for block in iter(lambda: response.read(1024 * 1024), b""):
            received += len(block)
            if received > shard.size:
                raise ValueError("Source download exceeds pinned byte count")
            stream.write(block)
            digest.update(block)
    if received != shard.size or digest.hexdigest() != shard.sha256:
        raise ValueError("Downloaded source size/hash differs from pinned metadata")


def acquire_hf_data(output: Path) -> Path:
    """Acquire pinned raw shards and fresh exact-precision training rows.

    Output must not exist; failures preserve partial files for inspection.
    Returns training.parquet after verifying its source manifest.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    # Four times raw bytes reserves a conservative exact-JSON extraction footprint.
    required = MIN_FREE_BYTES + 5 * sum(shard.size for shard in SHARDS)
    if shutil.disk_usage(output.parent).free < required:
        raise ValueError("Acquisition requires raw/output space plus 20 GiB headroom")
    output.mkdir(exist_ok=False)
    raw = output / "raw"
    raw.mkdir()
    paths = tuple(raw / Path(shard.path).name for shard in SHARDS)
    for shard, path in zip(SHARDS, paths, strict=True):
        _download(shard, path)
    return _finish_extraction(output, paths)


def _finish_extraction(output: Path, paths: tuple[Path, ...]) -> Path:
    training = output / "training.parquet"
    counts = _extract(paths, training)
    manifest = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "config": "default",
        "split": "train",
        "extraction_version": EXTRACTION_VERSION,
        "settings": SETTINGS,
        "extraction_code_sha256": _hash(Path(__file__)),
        "mask_code_sha256": _hash(Path(__file__).with_name("featurize.py")),
        "shards": [
            {
                "source_path": shard.path,
                "local_path": str(path.relative_to(output)),
                "bytes": shard.size,
                "sha256": shard.sha256,
            }
            for shard, path in zip(SHARDS, paths, strict=True)
        ],
        "output": {
            "path": training.name,
            "bytes": training.stat().st_size,
            "sha256": _hash(training),
        },
        "counts": counts,
        "row_identity": "training_row equals zero-based training parquet ordinal",
        "lineage": "target/settings IDs retained; parent ancestry unproven",
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    verify_hf_source(manifest_path)
    return training


def verify_hf_source(manifest_path: Path) -> dict[str, object]:
    """Verify pinned source, extraction identity and actual raw/output bytes.

    Reject altered repositories, revisions, shard sets or file bindings.
    Returns the validated manifest; this performs no acquisition.
    """
    manifest = _object(json.loads(manifest_path.read_text()))
    if (
        manifest.get("repository") != REPOSITORY
        or manifest.get("revision") != REVISION
        or manifest.get("config") != "default"
        or manifest.get("split") != "train"
    ):
        raise ValueError("Manifest is not the pinned HF training source")
    if (
        manifest.get("extraction_version") != EXTRACTION_VERSION
        or manifest.get("settings") != SETTINGS
        or manifest.get("extraction_code_sha256") != _hash(Path(__file__))
        or manifest.get("mask_code_sha256")
        != _hash(Path(__file__).with_name("featurize.py"))
    ):
        raise ValueError("Extraction identity/settings differ")
    expected = [
        {
            "source_path": s.path,
            "local_path": "raw/" + Path(s.path).name,
            "bytes": s.size,
            "sha256": s.sha256,
        }
        for s in SHARDS
    ]
    if manifest.get("shards") != expected:
        raise ValueError("Manifest shard allowlist/size/hash differs")
    for shard in SHARDS:
        path = manifest_path.parent / "raw" / Path(shard.path).name
        if path.stat().st_size != shard.size or _hash(path) != shard.sha256:
            raise ValueError("Raw source bytes differ")
    binding = _object(manifest.get("output"))
    if binding.get("path") != "training.parquet":
        raise ValueError("Unexpected training output path")
    training = manifest_path.parent / "training.parquet"
    if training.stat().st_size != binding.get("bytes") or _hash(
        training
    ) != binding.get("sha256"):
        raise ValueError("Training output bytes differ")
    counts: Counter[str] = Counter()
    paths = tuple(manifest_path.parent / "raw" / Path(s.path).name for s in SHARDS)
    expected_rows = (
        row for table in _projected_batches(paths, counts) for row in table.to_pylist()
    )
    actual_rows = (
        row
        for batch in pq.ParquetFile(training).iter_batches(batch_size=1000)
        for row in batch.to_pylist()
    )
    for ordinal, (expected_row, actual_row) in enumerate(
        zip_longest(expected_rows, actual_rows)
    ):
        if expected_row != actual_row:
            raise ValueError(
                f"Training semantic source binding differs at row {ordinal}"
            )
    if dict(counts) != manifest.get("counts"):
        raise ValueError("Extraction admission counts differ from raw source")
    return manifest
