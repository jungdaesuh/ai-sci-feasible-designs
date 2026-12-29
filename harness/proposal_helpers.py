"""SSOT helpers for proposal scripts.

Imported from the sandbox to spare the LLM the boilerplate it was hand-rolling
in 350-400-line cycles: parent loading, mode get/set, |n|-axis spectrum
scaling, two-parent linear blending, candidate JSON write.

These functions are pure (no I/O except where named, no global state) and
free of physics evaluation — VMEC ownership stays with the worker.

Usage from a proposal script:

    from harness.proposal_helpers import (
        load_parent, set_mode, scale_abs_n, blend, write_candidate,
    )

    parent = load_parent("parents/abc.json")
    nudged = scale_abs_n(parent, abs_n=1, scale=1.04)
    write_candidate("candidate_0.json", nudged)
"""

from __future__ import annotations

import copy
import json
import re
import tempfile
from pathlib import Path

from harness.types import is_candidate_json_name

_DESIGN_HASH = re.compile(r"[0-9a-f]{64}")
_STRATEGY_NAME = re.compile(r"[a-zA-Z0-9_-]{1,128}")
_LOADED_PARENTS_DIR = ".loaded_design_parents"


def validate_parent_design_hashes(value: object) -> tuple[str, ...]:
    """Read an explicit, ordered list of unique candidate design hashes."""
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(item, str) or not _DESIGN_HASH.fullmatch(item) for item in value
    ):
        raise ValueError("parent_design_hashes must be an array of full design hashes")
    if len(set(value)) != len(value):
        raise ValueError("parent_design_hashes must not contain duplicate hashes")
    return tuple(value)


def _design_parent_sidecar(candidate_path: Path) -> Path:
    return candidate_path.with_suffix(".design_parents.json")


def read_candidate_parent_hashes(candidate_path: Path) -> tuple[str, ...] | None:
    """Return declared ancestry, or None for a legacy/unknown declaration.

    An empty tuple explicitly declares a parentless design. A present sidecar
    must be a regular JSON file with unique full design hashes.
    """
    sidecar = _design_parent_sidecar(candidate_path)
    if sidecar.is_symlink() or (sidecar.exists() and not sidecar.is_file()):
        raise ValueError(f"invalid design-parent sidecar for {candidate_path.name}")
    try:
        value = json.loads(sidecar.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"invalid design-parent sidecar for {candidate_path.name}"
        ) from exc
    return validate_parent_design_hashes(value)


def load_parent(path: str | Path) -> dict:
    """Read a parent boundary JSON. Raises FileNotFoundError if missing."""
    return json.loads(Path(path).read_text())


def load_design_parent(design_hash: str) -> dict:
    """Load a named, host-supplied parent and record the read for collection."""
    (design_hash,) = validate_parent_design_hashes((design_hash,))
    parent = load_parent(Path("parents") / f"{design_hash}.json")
    loaded = Path(_LOADED_PARENTS_DIR)
    loaded.mkdir(exist_ok=True)
    (loaded / design_hash).touch()
    return parent


def read_loaded_design_parent_hashes(staging: Path) -> frozenset[str]:
    """Collect successful reads of host-supplied design inputs."""
    loaded = staging / _LOADED_PARENTS_DIR
    if not loaded.is_dir():
        return frozenset()
    return frozenset(
        validate_parent_design_hashes(tuple(p.name for p in loaded.iterdir()))
    )


def write_strategy(name: str, markdown: str) -> None:
    """Emit rationale under strategies/ for a candidate's operator_family tag."""
    if not _STRATEGY_NAME.fullmatch(name):
        raise ValueError("strategy name must contain only letters, digits, _ or -")
    directory = Path("strategies")
    directory.mkdir(exist_ok=True)
    (directory / f"{name}.md").write_text(markdown, encoding="utf-8")


def set_mode(matrix: list[list[float]], m: int, n: int, value: float) -> None:
    """Set ``matrix[m][col]`` where ``col = n + ntor``. In-place.

    Matrix layout convention (matches SurfaceRZFourier):
      row m = poloidal mode (0, 1, 2, ...)
      n = col - ntor; ntor = (n_cols - 1) // 2
    """
    n_cols = len(matrix[0])
    ntor = (n_cols - 1) // 2
    matrix[m][n + ntor] = float(value)


def get_mode(matrix: list[list[float]], m: int, n: int) -> float:
    """Read ``matrix[m][n + ntor]``."""
    n_cols = len(matrix[0])
    ntor = (n_cols - 1) // 2
    return float(matrix[m][n + ntor])


def scale_abs_n(boundary: dict, abs_n: int, scale: float) -> dict:
    """Return a copy of boundary with all R/Z modes at |n|=abs_n scaled.

    Preserves stellarator symmetry (R and Z scaled by the same factor).
    R_00 (n=0 column at row 0) is unaffected when abs_n >= 1.
    """
    if abs_n < 1:
        raise ValueError("abs_n must be >= 1; n=0 is the major-radius column")
    out = copy.deepcopy(boundary)
    n_cols = len(out["r_cos"][0])
    ntor = (n_cols - 1) // 2
    factor = float(scale)
    for col, n_value in enumerate(range(-ntor, ntor + 1)):
        if abs(n_value) != abs_n:
            continue
        for row in out["r_cos"]:
            row[col] = float(row[col]) * factor
        for row in out["z_sin"]:
            row[col] = float(row[col]) * factor
    return out


def blend(boundary_a: dict, boundary_b: dict, alpha: float) -> dict:
    """Linear blend: ``alpha*A + (1-alpha)*B``. Both boundaries must share shape."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if boundary_a["n_field_periods"] != boundary_b["n_field_periods"]:
        raise ValueError("boundaries must share n_field_periods")
    a_r, b_r = boundary_a["r_cos"], boundary_b["r_cos"]
    a_z, b_z = boundary_a["z_sin"], boundary_b["z_sin"]
    if len(a_r) != len(b_r) or len(a_r[0]) != len(b_r[0]):
        raise ValueError("r_cos shapes must match")
    if len(a_z) != len(b_z) or len(a_z[0]) != len(b_z[0]):
        raise ValueError("z_sin shapes must match")
    out_r = [
        [
            alpha * float(a_r[i][j]) + (1.0 - alpha) * float(b_r[i][j])
            for j in range(len(a_r[0]))
        ]
        for i in range(len(a_r))
    ]
    out_z = [
        [
            alpha * float(a_z[i][j]) + (1.0 - alpha) * float(b_z[i][j])
            for j in range(len(a_z[0]))
        ]
        for i in range(len(a_z))
    ]
    return {
        "r_cos": out_r,
        "z_sin": out_z,
        "n_field_periods": int(boundary_a["n_field_periods"]),
        "is_stellarator_symmetric": bool(
            boundary_a.get("is_stellarator_symmetric", True)
        ),
    }


def stage_candidate(
    directory: Path,
    boundary: dict,
    *,
    filename: str | None = None,
    operator_family: str | None = None,
    parent_design_hashes: list[str] | tuple[str, ...] | None = None,
) -> Path:
    """Write a boundary and its attribution together in a staging directory.

    Staging has one owner; promotion must wait until this call completes.
    Automatic names skip occupied boundaries and tags; named edits replace both.
    Failed preparation preserves existing files, and failed publication restores
    the previous tags. A failed rollback retains backups in the temporary dir.
    """
    if filename is not None and not is_candidate_json_name(filename):
        raise ValueError(
            "filename must match candidate_<n>.json (e.g. candidate_0.json)"
        )
    parents = (
        None
        if parent_design_hashes is None
        else validate_parent_design_hashes(parent_design_hashes)
    )
    if filename is None:
        idx = 0
        while True:
            target = directory / f"candidate_{idx}.json"
            if not any(
                path.exists() or path.is_symlink()
                for path in (
                    target,
                    target.with_suffix(".operator_family"),
                    _design_parent_sidecar(target),
                )
            ):
                break
            idx += 1
    else:
        target = directory / filename
    encoded = json.dumps(boundary)
    tags = (
        (target.with_suffix(".operator_family"), "operator_family", operator_family),
        (
            _design_parent_sidecar(target),
            "design_parents.json",
            json.dumps(parents) if parents is not None else None,
        ),
    )
    temporary = Path(tempfile.mkdtemp(prefix=".candidate-", dir=directory))
    prepared_boundary = temporary / "boundary.json"
    prepared_tags = [
        (destination, temporary / name, temporary / f"previous_{name}", value)
        for destination, name, value in tags
    ]
    try:
        prepared_boundary.write_text(encoded)
        for _, prepared, _, value in prepared_tags:
            if value is not None:
                prepared.write_text(value)
        published: list[Path] = []
        try:
            for destination, prepared, previous, value in prepared_tags:
                if destination.exists() or destination.is_symlink():
                    destination.replace(previous)
                if value is not None:
                    prepared.replace(destination)
                    published.append(destination)
            # The boundary becomes publishable only after its tags are ready.
            prepared_boundary.replace(target)
        except OSError:
            for destination, _, previous, _ in reversed(prepared_tags):
                if previous.exists() or previous.is_symlink():
                    previous.replace(destination)
                elif destination in published:
                    destination.unlink()
            raise
        for _, _, previous, _ in prepared_tags:
            previous.unlink(missing_ok=True)
    finally:
        prepared_boundary.unlink(missing_ok=True)
        for _, prepared, _, _ in prepared_tags:
            prepared.unlink(missing_ok=True)
        # Preserve old tags if restoring them failed.
        if not any(temporary.iterdir()):
            temporary.rmdir()
    return target


def write_candidate(
    filename: str,
    boundary: dict,
    *,
    operator_family: str | None = None,
    parent_design_hashes: list[str] | tuple[str, ...] | None = None,
) -> None:
    """Write or edit a named candidate with its current provenance tags."""
    stage_candidate(
        Path.cwd(),
        boundary,
        filename=filename,
        operator_family=operator_family,
        parent_design_hashes=parent_design_hashes,
    )
