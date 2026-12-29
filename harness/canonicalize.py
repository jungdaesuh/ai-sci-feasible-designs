"""Stellarator-symmetry boundary canonicalizer.

Extracted from `harness/sandbox.py` so both the sandbox monkey-patch and the
new `tools.write_candidate` path share one source of truth.

Math: under stellarator symmetry, R is even and Z is odd in mode phases.
The poloidal m=0 row therefore requires:
  r_cos[0][n<0]  = 0   (R is even)
  z_sin[0][n<=0] = 0   (Z is odd; the middle column is the n=0 mode)
"""

from __future__ import annotations


def canonicalize_boundary(boundary: dict) -> dict:
    """Zero forbidden stellarator-symmetric modes to exact 0.0.

    Always wipes ``r_cos[0][n<0]`` and ``z_sin[0][n<=0]``, including tinies
    below 1e-12. ``sanitize_candidate_boundary`` must call this after matrix
    validation so hashes match. Unchanged if not a dict, not symmetric,
    missing/malformed ``r_cos``, or even columns.
    """
    if not isinstance(boundary, dict):
        return boundary
    if not bool(boundary.get("is_stellarator_symmetric", True)):
        return boundary
    r_cos = boundary.get("r_cos")
    if not isinstance(r_cos, list) or not r_cos:
        return boundary
    first_row = r_cos[0]
    if not isinstance(first_row, list):
        return boundary
    n_cols = len(first_row)
    if n_cols % 2 == 0:
        return boundary
    ntor = (n_cols - 1) // 2

    out = dict(boundary)
    r_copy = [list(row) for row in r_cos]
    for idx in range(ntor):
        r_copy[0][idx] = 0.0
    out["r_cos"] = r_copy

    z_sin = boundary.get("z_sin")
    if isinstance(z_sin, list) and z_sin:
        z_copy = [list(row) for row in z_sin]
        for idx in range(ntor + 1):
            z_copy[0][idx] = 0.0
        out["z_sin"] = z_copy

    return out


def field_period_domain(
    values: object, *, name: str = "field periods"
) -> tuple[int, ...]:
    """Normalize an explicit experiment domain without coercing its entries."""
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{name} must be a nonempty list of positive integers")
    if any(type(n) is not int or n < 1 for n in values):
        raise ValueError(f"{name} must be positive integers")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must be distinct")
    return tuple(values)
