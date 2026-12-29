"""Cold-start seed boundaries from the proxima-fusion/constellaration dataset.

Pulls per-problem seed boundaries near the feasibility ridge so the
LLM has real boundaries to mutate from cycle 0 instead of generating
from scratch.

Fresh seeds come from hash-verified shards of the pinned Hugging Face train
split. Saved cold-start geometry is reusable only after comparison with its source
row. Eligible past runs enter through the separately verified qualified-parent
route. Sidecars are claims, not proof.

Internal deps: ai_scientist.problem_profiles (SSOT for constraint names + relations).
External deps: pyarrow (Parquet source rows).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq

from ai_scientist.problem_profiles import get_problem_profile
from analysis.scripts import hf_source

# Mapping from problem_profiles constraint names to HuggingFace dataset columns.
# Profile names are short aliases; HF columns are the full metric names from
# the constellaration dataset (verified via bootstrap_dataset.py).
#
# Each entry: constraint_name -> (hf_column, threshold_transform).
# threshold_transform converts the profile threshold to the HF-column scale.
# None = identity (same scale).  E.g. log10_qi threshold -4.0 becomes 10^(-4.0).
_PROFILE_TO_HF: dict[str, tuple[str, Callable[[float], float] | None]] = {
    "log10_qi": ("metrics.qi", lambda t: math.pow(10, t)),
    "aspect_ratio": ("metrics.aspect_ratio", None),
    "max_elongation": ("metrics.max_elongation", None),
    "vacuum": ("metrics.vacuum_well", None),
    "flux": ("metrics.flux_compression_in_regions_of_bad_curvature", None),
    "iota_edge": ("metrics.edge_rotational_transform_over_n_field_periods", None),
    "iota": ("metrics.edge_rotational_transform_over_n_field_periods", None),
    "mirror": ("metrics.edge_magnetic_mirror_ratio", None),
    "average_triangularity": ("metrics.average_triangularity", None),
}

# Seed filters are intentionally looser than final benchmark constraints so
# cold-start always yields mutation anchors on the real HF dataset. The harness
# still enforces true constraints through evaluation and frontier logic.
_SEED_CONSTRAINT_OVERRIDES: dict[str, dict[str, float]] = {
    "p1": {
        "aspect_ratio": 6.8,
        "average_triangularity": 0.05,
        "iota_edge": 0.2,
    },
    "p2": {
        "iota_edge": 0.2,
        "log10_qi": math.log10(0.015),
        "mirror": 0.35,
        "max_elongation": 5.5,
    },
    "p3": {
        "iota": 0.2,
        "log10_qi": math.log10(0.03),
        "mirror": 0.4,
        "flux": 1.3,
        "vacuum": -0.08,
    },
}

# Mapping from problem_profiles objective_metric names to HF dataset columns.
# The harness uses short names (e.g. "lgradB") but HF has the full names.
_ASPECT_RATIO_COL = "metrics.aspect_ratio"
_LGRADB_COL = "metrics.minimum_normalized_magnetic_gradient_scale_length"

_OBJECTIVE_TO_HF: dict[str, str] = {
    "lgradB": _LGRADB_COL,
    "max_elongation": "metrics.max_elongation",
}


def _build_filters(problem: str) -> dict[str, tuple[str, float]]:
    """Build HF dataset filters from problem profile constraints.

    Returns {hf_column: (relation, threshold_in_raw_scale)}.
    Thresholds default to problem_profiles.py but may be loosened by
    _SEED_CONSTRAINT_OVERRIDES for cold-start seed selection.
    """
    profile = get_problem_profile(problem)
    overrides = _SEED_CONSTRAINT_OVERRIDES.get(problem, {})
    filters: dict[str, tuple[str, float]] = {}

    for spec in profile.constraints:
        mapping = _PROFILE_TO_HF.get(spec.name)
        if mapping is None:
            continue
        hf_col, transform = mapping
        threshold_src = overrides.get(spec.name, spec.threshold)
        threshold = transform(threshold_src) if transform else threshold_src
        filters[hf_col] = (spec.relation, threshold)

    return filters


def _row_get(row: dict, col: str) -> float | None:
    """Read a metric from a row, supporting both flattened and legacy keys."""
    val = row.get(col)
    if val is None and col.startswith("metrics."):
        val = row.get(col.removeprefix("metrics."))
    if val is None:
        return None
    return float(val)


def _passes_filters(row: dict, filters: dict[str, tuple[str, float]]) -> bool:
    """Check if a dataset row passes all filters."""
    for col, (relation, threshold) in filters.items():
        val = _row_get(row, col)
        if val is None:
            return False
        if relation == "<=" and val > threshold:
            return False
        if relation == ">=" and val < threshold:
            return False
    return True


def _project_boundary(boundary: dict) -> dict:
    """Project a raw boundary dict to the canonical 4-key seed contract."""
    return {
        "r_cos": boundary["r_cos"],
        "z_sin": boundary["z_sin"],
        "n_field_periods": boundary.get("n_field_periods", 3),
        "is_stellarator_symmetric": boundary.get("is_stellarator_symmetric", True),
    }


def _extract_boundary(row: dict) -> dict:
    """Extract a boundary dict from a dataset row."""
    boundary_raw = row.get("boundary.json", row.get("boundary_json", ""))
    if isinstance(boundary_raw, str):
        boundary = json.loads(boundary_raw)
    else:
        boundary = dict(boundary_raw)
    return _project_boundary(boundary)


def _pareto_values(row: dict) -> tuple[float, float] | None:
    ar = _aspect_ratio(row)
    lgrad_b = _lgrad_b(row)
    if ar is None or lgrad_b is None:
        return None
    return ar, lgrad_b


def _aspect_ratio(row: dict) -> float | None:
    return _row_get(row, _ASPECT_RATIO_COL)


def _lgrad_b(row: dict) -> float | None:
    return _row_get(row, _LGRADB_COL)


def _pareto_select(candidates: list[dict], n: int) -> list[dict]:
    """Select n Pareto-diverse points on (aspect_ratio, -lgradB).

    Computes non-dominated set, sorts by aspect_ratio ascending,
    picks n at equal-spacing indices.
    """
    if len(candidates) <= n:
        return candidates

    # Non-dominated filtering on (minimize AR, minimize -lgradB).
    sorted_by_ar = sorted(
        candidates,
        key=lambda r: v if (v := _aspect_ratio(r)) is not None else math.inf,
    )
    non_dominated: list[dict] = []
    best_lgradB = -math.inf
    for c in sorted_by_ar:
        _val = _lgrad_b(c)
        lgradB = _val if _val is not None else 0.0
        if lgradB > best_lgradB:
            non_dominated.append(c)
            best_lgradB = lgradB

    if len(non_dominated) <= n:
        return non_dominated[:n] if non_dominated else candidates[:n]

    # Pick at equal-spacing indices across the non-dominated set.
    total = len(non_dominated)
    if n == 1:
        indices = [0]
    else:
        indices = [round(i * (total - 1) / (n - 1)) for i in range(n)]
    return [non_dominated[i] for i in indices]


def _seed_columns(
    *,
    filters: dict[str, tuple[str, float]],
    objective_metric: str,
    is_multi_objective: bool,
) -> list[str]:
    columns = set(filters.keys())
    columns.add("boundary.json")
    columns.add(objective_metric)
    if is_multi_objective:
        columns.add(_ASPECT_RATIO_COL)
        columns.add(_LGRADB_COL)
    return sorted(columns)


def describe_seed_selection(problem: str) -> str:
    """Describe the cold-start seed filters using the same SSOT as selection."""
    filters = _build_filters(problem)
    profile = get_problem_profile(problem)
    objective_metric = profile.frontier_recipe.objective_metric
    hf_metric = _OBJECTIVE_TO_HF.get(objective_metric, objective_metric)
    filter_text = ", ".join(
        f"`{col}` {relation} {_format_filter_threshold(threshold)}"
        for col, (relation, threshold) in filters.items()
    )
    if profile.objective.direction == "multi_objective":
        return f"{filter_text}; then Pareto-select on aspect ratio and LgradB"
    rank = (
        "lowest"
        if profile.frontier_recipe.objective_direction == "minimize"
        else "highest"
    )
    return f"{filter_text}; then keep the {rank} `{hf_metric}` rows"


def _format_filter_threshold(value: float) -> str:
    return f"{value:g}"


def _ranked_insert(
    rows: list[dict],
    row: dict,
    *,
    n: int,
    metric: str,
    reverse: bool,
) -> None:
    if _row_get(row, metric) is None:
        return
    rows.append(dict(row))
    missing = -math.inf if reverse else math.inf
    rows.sort(
        key=lambda r: v if (v := _row_get(r, metric)) is not None else missing,
        reverse=reverse,
    )
    del rows[n:]


def _dominates(
    *,
    ar_a: float,
    lgrad_b_a: float,
    ar_b: float,
    lgrad_b_b: float,
) -> bool:
    return (ar_a <= ar_b and lgrad_b_a >= lgrad_b_b) and (
        ar_a < ar_b or lgrad_b_a > lgrad_b_b
    )


def _pareto_insert(rows: list[dict], row: dict) -> None:
    values = _pareto_values(row)
    if values is None:
        return
    ar, lgrad_b = values

    for existing in rows:
        existing_values = _pareto_values(existing)
        if existing_values is None:
            continue
        existing_ar, existing_lgrad_b = existing_values
        if _dominates(
            ar_a=existing_ar,
            lgrad_b_a=existing_lgrad_b,
            ar_b=ar,
            lgrad_b_b=lgrad_b,
        ):
            return

    kept: list[dict] = []
    for existing in rows:
        existing_values = _pareto_values(existing)
        if existing_values is None:
            continue
        existing_ar, existing_lgrad_b = existing_values
        if not _dominates(
            ar_a=ar,
            lgrad_b_a=lgrad_b,
            ar_b=existing_ar,
            lgrad_b_b=existing_lgrad_b,
        ):
            kept.append(existing)
    kept.append(dict(row))
    rows[:] = kept


@dataclass(frozen=True)
class SeedBoundary:
    """A boundary paired with a source claim that can be independently checked."""

    boundary: dict
    origin: dict


def _source_shard(name: str) -> hf_source.Shard:
    for shard in hf_source.SHARDS:
        if shard.path == name:
            return shard
    raise ValueError("Seed source is outside the pinned HF train shards")


@lru_cache(maxsize=12)
def _verify_shard(path: Path, identity: tuple, name: str) -> None:
    # Cache verified source bytes, never an unverified seed or its sidecar.
    shard = _source_shard(name)
    if path.stat().st_size != shard.size or hf_source._hash(path) != shard.sha256:
        raise ValueError("Seed source shard bytes differ from pinned HF train data")


def _checked_shard(path: Path, name: str) -> None:
    stat = path.stat()
    _verify_shard(
        path,
        (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns),
        name,
    )


def _training_rows(columns: list[str]) -> Iterator[dict]:
    """Read only pinned train shards; retain immutable shard and row identity."""
    cache = (
        Path(
            os.environ.get(
                "HARNESS_HF_SOURCE_DIR",
                Path.home() / ".cache/constellaration/harness-seeds",
            )
        )
        / hf_source.REVISION
    )
    cache.mkdir(parents=True, exist_ok=True)
    for shard in hf_source.SHARDS:
        path = cache / Path(shard.path).name
        if not path.exists():
            if any(
                os.environ.get(name, "").lower() in {"1", "true", "yes", "on"}
                for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")
            ):
                raise FileNotFoundError(
                    f"Pinned HF source unavailable in offline mode: {path}"
                )
            if shutil.disk_usage(cache).free < shard.size + 128 * 1024**2:
                raise ValueError("Insufficient space for pinned HF source shard")
            with tempfile.TemporaryDirectory(prefix=".source-", dir=cache) as tmp:
                temporary = Path(tmp) / path.name
                hf_source._download(shard, temporary)
                temporary.replace(path)
        _checked_shard(path, shard.path)
        source_path = str(path.resolve())
        ordinal = 0
        for batch in pq.ParquetFile(path).iter_batches(
            columns=columns, batch_size=1000
        ):
            for row in batch.to_pylist():
                row["_seed_origin"] = {
                    "kind": "hf_train",
                    "dataset": hf_source.REPOSITORY,
                    "revision": hf_source.REVISION,
                    "split": "train",
                    "source_shard": shard.path,
                    "source_path": source_path,
                    "source_row_in_shard": ordinal,
                }
                yield row
                ordinal += 1


@lru_cache(maxsize=256)
def _source_boundary(path: Path, identity: tuple, name: str, ordinal: int) -> dict:
    _checked_shard(path, name)
    raw = pq.ParquetFile(path)
    for group in range(raw.num_row_groups):
        count = raw.metadata.row_group(group).num_rows
        if ordinal < count:
            row = (
                raw.read_row_group(group, columns=["boundary.json"])
                .slice(ordinal, 1)
                .to_pylist()[0]
            )
            return _extract_boundary(row)
        ordinal -= count
    raise ValueError("Seed source row is outside its pinned HF train shard")


def verify_seed_boundary(boundary: dict, origin: dict) -> None:
    """Check saved geometry against pinned source bytes.

    This does no acquisition: a restart with unavailable evidence fails closed.
    P2/P3 training seeds use the same source check, without P1 admission limits.
    """
    if origin.get("kind") == "hf_train":
        if (
            origin.get("dataset") != hf_source.REPOSITORY
            or origin.get("revision") != hf_source.REVISION
            or origin.get("split") != "train"
        ):
            raise ValueError("Seed is not from the pinned HF train source")
        name = origin["source_shard"]
        _source_shard(name)
        ordinal = origin.get("source_row_in_shard")
        if type(ordinal) is not int or ordinal < 0:
            raise ValueError("Seed source row must be a nonnegative integer")
        path = Path(origin["source_path"])
        stat = path.stat()
        identity = (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
        expected = _source_boundary(path, identity, name, ordinal)
    else:
        raise ValueError(
            "Seed has no verified HF train origin; use registered qualified parents for past runs"
        )
    if boundary != expected:
        raise ValueError("Seed geometry differs from its verified source")


def get_seed_boundaries(problem: str, n: int = 3) -> list[dict]:
    """Return source-verified boundaries; unchecked shared caches are ignored."""
    return [seed.boundary for seed in get_seed_records(problem, n)]


def get_seed_records(problem: str, n: int = 3) -> list[SeedBoundary]:
    """Select source-bound seeds from pinned HF train rows for any problem."""
    if n <= 0:
        return []

    filters = _build_filters(problem)
    profile = get_problem_profile(problem)
    objective_metric = profile.frontier_recipe.objective_metric
    hf_metric = _OBJECTIVE_TO_HF.get(objective_metric, objective_metric)
    direction = profile.frontier_recipe.objective_direction
    is_multi_objective = profile.objective.direction == "multi_objective"

    ds = _training_rows(
        _seed_columns(
            filters=filters,
            objective_metric=hf_metric,
            is_multi_objective=is_multi_objective,
        )
    )
    passing: list[dict] = []
    for row in ds:
        if not _passes_filters(row, filters):
            continue
        if is_multi_objective:
            _pareto_insert(passing, row)
        else:
            _ranked_insert(
                passing,
                row,
                n=n,
                metric=hf_metric,
                reverse=direction != "minimize",
            )

    if not passing:
        raise ValueError(f"No seeds pass filters for {problem}. Filters: {filters}")

    if is_multi_objective:
        selected = _pareto_select(passing, n)
    else:
        selected = passing[:n]

    return [
        SeedBoundary(_extract_boundary(row), row["_seed_origin"]) for row in selected
    ]
