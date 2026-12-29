"""Verify the geometry and origin of every seed admitted to a P1 trial."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

import pyarrow.parquet as pq

from ai_scientist.memory import hash_payload
from ai_scientist.p3_enqueue import sanitize_qualified_boundary, validate_field_periods
from analysis.scripts import hf_source
from scripts.p1_past_trial import validate_past_trial_seed
from scripts.p1_trial_records import ALLOWED_FIELD_PERIODS

# These bindings freeze the project TRAIN partition independently of a receipt.
_SOURCE_MANIFEST_SHA256 = (
    "46a12e56be0e7a828634f3bcf6fc57984c8daae57472255697b1a63d17b296f9"
)
_TRAIN_ORDINALS_SHA256 = (
    "79f861cb52231539c84ba5ac4e2bf61742a1b8d718f1834c0bb465af90bf1970"
)
_ORDINAL_FIELDS = (
    "source_row_group",
    "source_row_in_group",
    "source_row_in_shard",
    "source_global_row",
    "training_row",
)
ISOLATED_SEED_VERIFICATION = "host_admitted_hf_train_seed_bytes"
_ISOLATED_ADMISSION_PIN = Path("/run/p1-admission.sha256")


@dataclass(frozen=True)
class _Seed:
    path: Path
    entry: dict[str, object]
    boundary: dict[str, object]
    source_sha256: str
    design_hash: str


def _object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object for {label}")
    return value


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _receipt_file(value: object, receipt_path: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing file path in seed receipt")
    return (receipt_path.parent / value).resolve(strict=True)


def _read_seed(path: Path, entry: dict[str, object]) -> _Seed:
    contents = path.read_bytes()
    if (source_sha256 := _digest(contents)) != entry.get("boundary_sha256"):
        raise ValueError(f"Seed bytes differ from receipt for {path.name}")
    raw = _object(json.loads(contents), path.name)
    validate_field_periods(raw, ALLOWED_FIELD_PERIODS)
    boundary = sanitize_qualified_boundary(raw)
    design_hash = hash_payload(boundary)
    if design_hash != entry.get("trial_canonical_boundary_sha256"):
        raise ValueError(f"Seed geometry differs from receipt for {path.name}")
    return _Seed(path, entry, boundary, source_sha256, design_hash)


def _validate_hf_seeds(
    seeds: Sequence[_Seed], receipt: dict[str, object], receipt_path: Path
) -> dict[Path, dict[str, object]]:
    if (
        receipt.get("dataset") != hf_source.REPOSITORY
        or receipt.get("revision") != hf_source.REVISION
        or receipt.get("hf_source_split") != "train"
    ):
        raise ValueError("Seed receipt is not for the pinned Hugging Face train split")
    manifest_path = _receipt_file(receipt.get("source_manifest_path"), receipt_path)
    if (
        _digest(manifest_path.read_bytes()) != _SOURCE_MANIFEST_SHA256
        or receipt.get("source_manifest_sha256") != _SOURCE_MANIFEST_SHA256
    ):
        raise ValueError("Seed source manifest differs from the pinned extraction")
    manifest = hf_source.verify_hf_source(manifest_path)
    if (
        receipt.get("extraction") != manifest["output"]
        or receipt.get("raw_shards_verified") != manifest["shards"]
    ):
        raise ValueError("Seed receipt extraction or shard bindings differ")

    partition = _object(receipt.get("train_partition"), "TRAIN partition")
    ordinals_path = _receipt_file(partition.get("ordinals_path"), receipt_path)
    ordinals_bytes = ordinals_path.read_bytes()
    if (
        _digest(ordinals_bytes) != _TRAIN_ORDINALS_SHA256
        or partition.get("train_ordinals_sha256") != _TRAIN_ORDINALS_SHA256
    ):
        raise ValueError("Seed receipt differs from the frozen TRAIN partition")
    train_ordinals = frozenset(json.loads(ordinals_bytes))
    extraction = _object(manifest["output"], "training extraction")
    training = pq.read_table(
        manifest_path.parent / str(extraction["path"]),
        columns=["boundary_sha256", "source_shard", *_ORDINAL_FIELDS, *hf_source.IDS],
    )
    shards = {shard.path: shard for shard in hf_source.SHARDS}
    origins: dict[Path, dict[str, object]] = {}
    for seed in seeds:
        entry = seed.entry
        ordinal = entry.get("training_row")
        if (
            type(ordinal) is not int
            or ordinal not in train_ordinals
            or not 0 <= ordinal < training.num_rows
            or entry.get("project_partition") != "TRAIN"
        ):
            raise ValueError(f"Seed is outside the frozen TRAIN partition: {seed.path}")
        row = training.slice(ordinal, 1).to_pylist()[0]
        shard_name = row["source_shard"]
        shard = shards[shard_name]
        expected_ids = {field: row[field] for field in hf_source.IDS}
        if (
            row["training_row"] != ordinal
            or entry.get("source_shard") != shard_name
            or entry.get("source_shard_sha256") != shard.sha256
            or entry.get("hf_ids") != expected_ids
            or any(
                type(entry.get(field)) is not int or entry[field] != row[field]
                for field in _ORDINAL_FIELDS
            )
            or seed.source_sha256 != row["boundary_sha256"]
        ):
            raise ValueError(
                f"Seed receipt differs from extracted TRAIN row: {seed.path}"
            )
        raw = pq.ParquetFile(manifest_path.parent / "raw" / Path(shard_name).name)
        source_row = (
            raw.read_row_group(row["source_row_group"], columns=["boundary.json"])
            .slice(row["source_row_in_group"], 1)
            .to_pylist()[0]
        )
        original = source_row["boundary.json"]
        if (
            _digest(original.encode()) != seed.source_sha256
            or json.loads(original) != seed.boundary
        ):
            raise ValueError(
                f"Seed bytes differ from pinned raw source row: {seed.path}"
            )
        origins[seed.path] = {
            "kind": "hf_train",
            "dataset": hf_source.REPOSITORY,
            "revision": hf_source.REVISION,
            "source_manifest_sha256": _SOURCE_MANIFEST_SHA256,
            "train_ordinals_sha256": _TRAIN_ORDINALS_SHA256,
            "project_partition": "TRAIN",
            "source_shard": shard_name,
            "source_shard_sha256": shard.sha256,
            "hf_ids": expected_ids,
            **{field: row[field] for field in _ORDINAL_FIELDS},
        }
    return origins


def validate_trial_seeds(
    paths: Sequence[Path],
    receipt_path: Path,
    *,
    training_only: bool = False,
    _seen: frozenset[Path] = frozenset(),
) -> dict[str, object]:
    """Bind trial inputs to checked source rows or an allowed prior trial."""
    receipt_path = receipt_path.resolve(strict=True)
    if receipt_path in _seen:
        raise ValueError(f"Cycle in seed receipt lineage: {receipt_path}")
    seen = _seen | {receipt_path}
    receipt_bytes = receipt_path.read_bytes()
    receipt = _object(json.loads(receipt_bytes), "seed receipt")
    entries = receipt.get("seeds")
    if not paths or not isinstance(entries, list) or len(entries) != len(paths):
        raise ValueError(
            "Seed receipt must cover every supplied seed file exactly once"
        )
    by_name: dict[str, dict[str, object]] = {}
    for value in entries:
        entry = _object(value, "seed receipt entry")
        name = entry.get("file")
        if not isinstance(name, str) or name in by_name:
            raise ValueError("Seed receipt must name distinct files")
        by_name[name] = entry
    if {path.name for path in paths} != by_name.keys():
        raise ValueError("Seed receipt file names differ from the supplied seeds")
    seeds = [_read_seed(path, by_name[path.name]) for path in paths]
    if len({seed.design_hash for seed in seeds}) != len(seeds):
        raise ValueError("Trial seeds must have distinct geometries")

    hf_seeds = [seed for seed in seeds if "past_trial_manifest" not in seed.entry]
    if training_only and len(hf_seeds) != len(seeds):
        raise ValueError("This trial accepts only direct HF TRAIN seeds")
    origins = _validate_hf_seeds(hf_seeds, receipt, receipt_path) if hf_seeds else {}
    for seed in seeds:
        if "past_trial_manifest" in seed.entry:
            origins[seed.path] = validate_past_trial_seed(
                seed.boundary,
                seed.entry,
                receipt_path,
                seen=seen,
                validate_seeds=validate_trial_seeds,
            )
    return {
        "receipt_path": str(receipt_path),
        "receipt_sha256": _digest(receipt_bytes),
        "seeds": [
            {
                "source_sha256": seed.source_sha256,
                "design_hash": seed.design_hash,
                "origin": origins[seed.path],
            }
            for seed in seeds
        ],
    }


def has_training_seed_origins(provenance: dict) -> bool:
    """Check that each registered origin names the pinned training partition."""
    entries = provenance["seeds"]
    return bool(entries) and all(
        seed["origin"].get("kind") == "hf_train"
        and seed["origin"].get("dataset") == hf_source.REPOSITORY
        and seed["origin"].get("revision") == hf_source.REVISION
        and seed["origin"].get("project_partition") == "TRAIN"
        for seed in entries
    )


def _read_isolated_admission_pin() -> str:
    pin = _ISOLATED_ADMISSION_PIN
    mounts = [
        fields[5].split(",")
        for line in Path("/proc/self/mountinfo").read_text().splitlines()
        if len(fields := line.split()) > 5 and fields[4] == str(pin)
    ]
    if (
        len(mounts) != 1
        or "ro" not in mounts[0]
        or not os.statvfs(pin).f_flag & os.ST_RDONLY
    ):
        raise ValueError(
            "Isolated seed admission requires a separate read-only deployment pin mount"
        )
    digest = pin.read_text(encoding="ascii").strip()
    if not _sha256_string(digest):
        raise ValueError("Isolated seed admission deployment pin is not a SHA-256")
    return digest


def validate_isolated_seed_admission(
    paths: Sequence[Path], admission_path: Path
) -> dict:
    """Bind mounted seed bytes to a trusted launcher pin of its host admission.

    The corresponding raw training rows are verified by the host. The isolated
    process sees the accepted inputs and the admission receipt only.
    """
    expected_sha256 = _read_isolated_admission_pin()
    admission_path = admission_path.resolve(strict=True)
    contents = admission_path.read_bytes()
    if _digest(contents) != expected_sha256:
        raise ValueError("Seed admission receipt differs from the trusted digest")
    admission = _object(json.loads(contents), "host seed admission")
    entries = admission.get("seeds")
    if (
        admission.keys() != {"seeds"}
        or not isinstance(entries, list)
        or len(entries) != 2
    ):
        raise ValueError("The host admission must contain exactly two seed entries")
    expected_names = {"seed-1.json", "seed-2.json"}
    if (
        len(paths) != 2
        or {path.name for path in paths} != expected_names
        or any(
            path.resolve(strict=True).parent != admission_path.parent for path in paths
        )
    ):
        raise ValueError("Use the two seed files mounted beside the host admission")
    by_name = {}
    for value in entries:
        entry = _object(value, "host seed entry")
        name = entry.get("filename")
        if (
            entry.keys() != {"filename", "source_sha256", "design_hash", "origin"}
            or not isinstance(name, str)
            or name not in expected_names
            or name in by_name
        ):
            raise ValueError("The host admission must name each mounted seed once")
        by_name[name] = entry
    seeds = []
    for path in paths:
        entry = by_name[path.name]
        origin = _object(entry["origin"], "host seed origin")
        if (
            origin.get("source_manifest_sha256") != _SOURCE_MANIFEST_SHA256
            or origin.get("train_ordinals_sha256") != _TRAIN_ORDINALS_SHA256
        ):
            raise ValueError("Host admission differs from the pinned training source")
        seed = _read_seed(
            path,
            {
                "boundary_sha256": entry["source_sha256"],
                "trial_canonical_boundary_sha256": entry["design_hash"],
            },
        )
        seeds.append(
            {
                "source_sha256": seed.source_sha256,
                "design_hash": seed.design_hash,
                "origin": origin,
            }
        )
    provenance = {
        "verification_mode": ISOLATED_SEED_VERIFICATION,
        "receipt_path": str(admission_path),
        "receipt_sha256": expected_sha256,
        "seeds": seeds,
    }
    if not has_training_seed_origins(provenance):
        raise ValueError("Host admission must identify direct HF TRAIN seeds")
    if len({seed["design_hash"] for seed in seeds}) != len(seeds):
        raise ValueError("Host admission must identify two distinct geometries")
    return provenance


_FRESH_HF_POLICY = "fresh_hf_train_no_prior_candidates"
_HISTORY_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3"})
_HISTORY_LIMITS = (
    "Only .db/.sqlite/.sqlite3 candidate tables under explicitly inventoried roots are covered.",
    "Every queue row counts across P1, P2 and P3, including pending, running, failed and aborted rows.",
    "Ad hoc solves, deleted records, unindexed artifacts and roots not supplied are not covered.",
    "Benchmark-named paths and the current output subtree are excluded without reading their contents.",
    "Canonical equality does not detect scaling, mode padding or other physical equivalences.",
    "The inventory is a read snapshot, not a reservation against concurrent future solves.",
)


def _history_path_hash(path: Path) -> str:
    return _digest(str(path).encode())


def fresh_hf_history_scope(
    history_roots: Sequence[Path], *, exclude_root: Path | None = None
) -> tuple[list[str], str | None]:
    """Hash the requested scope without reopening historical databases.

    Initial validation checks existence separately; frozen-receipt retry can
    compare scope even when a historical database has since changed or moved.
    """
    roots = sorted({_history_path_hash(Path(root).resolve()) for root in history_roots})
    excluded = (
        _history_path_hash(exclude_root.resolve()) if exclude_root is not None else None
    )
    return roots, excluded


def _history_databases(
    roots: Sequence[Path], exclude_root: Path | None
) -> tuple[list[Path], int]:
    databases: set[Path] = set()
    visited: set[Path] = set()
    excluded_benchmarks: set[Path] = set()

    def inventory(path: Path) -> None:
        if any("bench" in part.lower() for part in path.parts):
            excluded_benchmarks.add(path)
            return
        path = path.resolve(strict=True)
        if exclude_root is not None and path.is_relative_to(exclude_root):
            return
        if any("bench" in part.lower() for part in path.parts):
            excluded_benchmarks.add(path)
            return
        if path in visited:
            return
        visited.add(path)
        if path.is_dir():
            for child in sorted(path.iterdir()):
                inventory(child)
        elif path.suffix.lower() in _HISTORY_SUFFIXES:
            if not path.is_file():
                raise ValueError("Recognized history database is not a regular file")
            databases.add(path)

    for root in roots:
        inventory(root)
    return sorted(databases), len(excluded_benchmarks)


def _history_snapshot(path: Path) -> tuple[dict, set[str]]:
    """Read canonical candidate identities in one SQLite snapshot, including WAL rows."""
    with closing(
        sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)
    ) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        if [tuple(row) for row in conn.execute("PRAGMA quick_check")] != [("ok",)]:
            raise ValueError("Historical database integrity check failed")
        schema = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name='candidates' AND type='table'"
        ).fetchone()
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(candidates)")}
        required = {"id", "problem", "params_json", "status", "design_hash"}
        if schema is None or not required <= columns:
            raise ValueError("Historical database has an unsupported candidates schema")
        if (
            conn.execute(
                "SELECT 1 FROM candidates WHERE problem IS NULL "
                "OR problem NOT IN ('p1', 'p2', 'p3') LIMIT 1"
            ).fetchone()
            is not None
        ):
            raise ValueError("Historical candidates have an unknown problem identity")
        identities: set[str] = set()
        rows = []
        for row in conn.execute(
            "SELECT id, problem, params_json, status, design_hash FROM candidates ORDER BY id"
        ):
            if (
                type(row["id"]) is not int
                or row["id"] < 1
                or not isinstance(row["status"], str)
                or not row["status"]
            ):
                raise ValueError("Historical candidate has invalid identity or status")
            boundary = _object(json.loads(row["params_json"]), "historical candidate")
            stored_digest = hash_payload(boundary)
            periods = boundary.get("n_field_periods")
            # Legacy queues accepted nonpositive integer field-period counts.
            # These cannot match a qualified seed. Still verify their stored bytes.
            digest = (
                None
                if type(periods) is int and periods <= 0
                else hash_payload(sanitize_qualified_boundary(boundary))
            )
            if row["design_hash"] is None or row["design_hash"] not in {
                stored_digest,
                digest,
            }:
                raise ValueError("Historical candidate hash differs from its geometry")
            if digest is not None:
                identities.add(digest)
            rows.append(
                {
                    "id": row["id"],
                    "problem": row["problem"],
                    "status": row["status"],
                    "stored_hash": row["design_hash"],
                    "canonical_hash": digest,
                }
            )
        return {
            "path_sha256": _history_path_hash(path),
            "snapshot_sha256": hash_payload(
                {"schema": schema["sql"], "candidate_rows": rows}
            ),
            "candidate_count": len(rows),
            "unique_geometry_count": len(identities),
        }, identities


def validate_fresh_hf_history(
    verified_provenance: dict,
    history_roots: Sequence[Path],
    *,
    exclude_root: Path | None = None,
) -> dict:
    """Reject HF TRAIN seeds previously present in an inventoried candidate queue.

    Requires already verified seed provenance. Reads historical SQLite geometry
    only for equality checks; returns hash-only inventory metadata and limits.
    """
    entries = verified_provenance.get("seeds")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Fresh HF admission requires verified HF TRAIN seeds")
    seed_hashes: set[str] = set()
    for value in entries:
        entry = _object(value, "verified seed")
        origin = _object(entry.get("origin"), "verified HF origin")
        if (
            origin.get("kind") != "hf_train"
            or origin.get("dataset") != hf_source.REPOSITORY
            or origin.get("revision") != hf_source.REVISION
            or origin.get("project_partition") != "TRAIN"
        ):
            raise ValueError("Fresh HF admission allows only verified HF TRAIN origins")
        digest = entry.get("design_hash")
        if not _sha256_string(digest) or digest in seed_hashes:
            raise ValueError(
                "Fresh HF admission requires distinct canonical seed hashes"
            )
        seed_hashes.add(digest)
    if not history_roots:
        raise ValueError(
            "Fresh HF admission requires an explicit existing history inventory"
        )
    current_source: Path | None = None
    try:
        roots = sorted({Path(path).resolve(strict=True) for path in history_roots})
        excluded = exclude_root.resolve() if exclude_root is not None else None
        paths, benchmark_count = _history_databases(
            [Path(root).absolute() for root in history_roots], excluded
        )
        if not paths:
            raise ValueError(
                "History inventory contains no recognized candidate databases"
            )
        snapshots = []
        prior_hashes: set[str] = set()
        for path in paths:
            current_source = path
            snapshot, identities = _history_snapshot(path)
            snapshots.append(snapshot)
            prior_hashes.update(identities)
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError) as exc:
        source = (
            _history_path_hash(current_source)
            if current_source is not None
            else "discovery"
        )
        raise ValueError(
            f"Cannot establish fresh HF history inventory ({source}): {type(exc).__name__}"
        ) from exc
    repeated = sorted(seed_hashes & prior_hashes)
    if repeated:
        raise ValueError(
            "HF seed already occurs in inventoried run history: " + ", ".join(repeated)
        )
    root_hashes, excluded_hash = fresh_hf_history_scope(roots, exclude_root=excluded)
    registration = {
        "schema_version": 1,
        "policy": _FRESH_HF_POLICY,
        "seed_design_hashes": sorted(seed_hashes),
        "source_provenance_sha256": hash_payload(verified_provenance),
        "history_root_sha256": root_hashes,
        "excluded_root_sha256": excluded_hash,
        "inventory": sorted(snapshots, key=lambda snapshot: snapshot["path_sha256"]),
        "excluded_benchmark_subtrees": benchmark_count,
        "coverage_limits": list(_HISTORY_LIMITS),
    }
    return {**registration, "registration_sha256": hash_payload(registration)}


def _sha256_string(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def is_fresh_hf_registration(value: object) -> bool:
    """Check a frozen freshness receipt without reopening any historical input."""
    if not isinstance(value, dict):
        return False
    expected = {
        "schema_version",
        "policy",
        "seed_design_hashes",
        "source_provenance_sha256",
        "history_root_sha256",
        "excluded_root_sha256",
        "inventory",
        "excluded_benchmark_subtrees",
        "coverage_limits",
        "registration_sha256",
    }
    if (
        set(value) != expected
        or type(value["schema_version"]) is not int
        or value["schema_version"] != 1
        or value["policy"] != _FRESH_HF_POLICY
    ):
        return False
    for field in ("seed_design_hashes", "history_root_sha256"):
        hashes = value[field]
        if (
            not isinstance(hashes, list)
            or not hashes
            or not all(_sha256_string(item) for item in hashes)
            or hashes != sorted(set(hashes))
        ):
            return False
    if not _sha256_string(value["source_provenance_sha256"]) or (
        value["excluded_root_sha256"] is not None
        and not _sha256_string(value["excluded_root_sha256"])
    ):
        return False
    inventory = value["inventory"]
    if not isinstance(inventory, list) or not inventory:
        return False
    for snapshot in inventory:
        if not isinstance(snapshot, dict) or set(snapshot) != {
            "path_sha256",
            "snapshot_sha256",
            "candidate_count",
            "unique_geometry_count",
        }:
            return False
        if not all(
            _sha256_string(snapshot[key]) for key in ("path_sha256", "snapshot_sha256")
        ):
            return False
        if (
            any(
                type(snapshot[key]) is not int or snapshot[key] < 0
                for key in ("candidate_count", "unique_geometry_count")
            )
            or snapshot["unique_geometry_count"] > snapshot["candidate_count"]
        ):
            return False
    path_hashes = [snapshot["path_sha256"] for snapshot in inventory]
    if path_hashes != sorted(set(path_hashes)):
        return False
    if (
        type(value["excluded_benchmark_subtrees"]) is not int
        or value["excluded_benchmark_subtrees"] < 0
        or value["coverage_limits"] != list(_HISTORY_LIMITS)
    ):
        return False
    body = {key: entry for key, entry in value.items() if key != "registration_sha256"}
    return value["registration_sha256"] == hash_payload(body)
