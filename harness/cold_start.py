"""Cycle-0 cold-start seed staging.

Random Fourier sampling yields ~0% feasible plasma equilibria
(`CLAUDE.md`). The governor therefore pre-stages a small number of HF
dataset seed boundaries while no evaluated candidates exist, so the agent has
real boundaries to mutate from. Selection is deterministic — qualifying rows
of the pinned ``proxima-fusion/constellaration`` training split, ranked by
problem objective via :func:`harness.seeds.get_seed_records`.

Each seed lands at ``RUN_DIR/seeds/<sha>.json`` with provenance written
alongside as ``<sha>.meta.json``. The staging is no-op when the
``seeds/`` directory already contains verified seeds (idempotent re-runs).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis.scripts import hf_source
from harness.seeds import get_seed_records, verify_seed_boundary

log = logging.getLogger(__name__)

_DEFAULT_N_SEEDS: int = 3


@dataclass(frozen=True)
class StagedSeed:
    """One staged seed boundary plus its provenance metadata path."""

    sha: str
    boundary_path: Path
    meta_path: Path


def stage_cold_start_seeds(
    run_dir: Path,
    problem: str,
    *,
    n: int = _DEFAULT_N_SEEDS,
) -> list[StagedSeed]:
    """Pre-stage ``n`` HF dataset seed boundaries under ``RUN_DIR/seeds/``.

    Idempotent: verifies source-row evidence before returning existing seeds.
    Otherwise downloads via :func:`harness.seeds.get_seed_records` and writes both
    ``<sha>.json`` (the boundary) and ``<sha>.meta.json`` (provenance).

    Provenance schema (one ``<sha>.meta.json`` per seed)::

        {
          "source": "proxima-fusion/constellaration",
          "problem": "<problem-id>",
          "rank": <0-indexed selection rank>,
          "n_field_periods": <int>,
          "origin": <pinned revision, shard path and row identity>
        }
    """
    seeds_dir = run_dir / "seeds"
    seeds_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(seeds_dir.glob("*.json"))
    existing_boundaries = [p for p in existing if not p.name.endswith(".meta.json")]
    if existing_boundaries:
        return validate_staged_seeds(run_dir, problem=problem)

    boundaries = get_seed_records(problem, n=n)
    staged: list[StagedSeed] = []
    for rank, seed in enumerate(boundaries):
        boundary = seed.boundary
        sha = _boundary_sha(boundary)
        boundary_path = seeds_dir / f"{sha}.json"
        meta_path = seeds_dir / f"{sha}.meta.json"
        metadata = {
            "source": hf_source.REPOSITORY,
            "problem": problem,
            "rank": rank,
            "n_field_periods": int(boundary.get("n_field_periods", 3)),
            "origin": seed.origin,
        }
        with TemporaryDirectory(prefix=".seed-", dir=seeds_dir) as tmp:
            temporary_boundary = Path(tmp) / boundary_path.name
            temporary_meta = Path(tmp) / meta_path.name
            temporary_boundary.write_text(json.dumps(boundary, sort_keys=True))
            temporary_meta.write_text(json.dumps(metadata, sort_keys=True))
            temporary_meta.replace(meta_path)
            temporary_boundary.replace(boundary_path)
        staged.append(
            StagedSeed(sha=sha, boundary_path=boundary_path, meta_path=meta_path)
        )
    log.info(
        "cold_start.stage_cold_start_seeds: staged %d seeds for %s under %s",
        len(staged),
        problem,
        seeds_dir,
    )
    return staged


def _boundary_sha(boundary: dict) -> str:
    payload = json.dumps(boundary, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def validate_staged_seeds(
    run_dir: Path, *, problem: str | None = None
) -> list[StagedSeed]:
    """Admit persisted seeds only after checking every geometry against HF.

    Existing files without row evidence fail closed and are left untouched.
    This check performs no downloads and never assigns provenance to old data.
    """
    directory = run_dir / "seeds"
    staged: list[StagedSeed] = []
    for path in sorted(directory.glob("*.json")):
        if path.name.endswith(".meta.json"):
            continue
        meta_path = path.with_suffix(".meta.json")
        try:
            boundary = json.loads(path.read_text())
            metadata = json.loads(meta_path.read_text())
            if not isinstance(metadata, dict) or (
                problem is not None and metadata.get("problem") != problem
            ):
                raise ValueError("Seed metadata does not match the requested problem")
            origin = metadata.get("origin")
            if not isinstance(boundary, dict) or not isinstance(origin, dict):
                raise TypeError("Seed lacks a boundary and pinned source-row evidence")
            verify_seed_boundary(boundary, origin)
            if path.stem != _boundary_sha(boundary):
                raise ValueError("Seed filename differs from its checked geometry hash")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(
                f"Unverified seed {path.name}: {exc}. "
                "Supply checked HF train row evidence or use registered qualified "
                "past-run parents; existing files were not changed."
            ) from exc
        staged.append(StagedSeed(path.stem, path, meta_path))
    return staged


__all__ = ["StagedSeed", "stage_cold_start_seeds", "validate_staged_seeds"]
