"""Canonical featurization of stellarator boundaries.

Single source of truth for converting a boundary (r_cos, z_sin, n_field_periods)
into a fixed-length feature vector consumed by all downstream models. Importing
this module elsewhere guarantees train/inference parity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Canonical Fourier grid (m, n) with n centered (n_mid = N_DIM // 2 corresponds to n=0)
M_DIM = 5
N_DIM = 9
N_MID = N_DIM // 2  # index of n=0


# Per stellarator symmetry, these positions are pinned to zero in the dataset
# and can be safely dropped without information loss.
def _stell_sym_mask(
    m_dim: int = M_DIM, n_dim: int = N_DIM
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks indicating which r_cos / z_sin slots are FREE (True = keep)."""

    r_mask = np.ones((m_dim, n_dim), dtype=bool)
    z_mask = np.ones((m_dim, n_dim), dtype=bool)
    # r_cos: row m=0, n<0 are pinned to zero
    r_mask[0, :N_MID] = False
    # z_sin: row m=0, n<=0 are pinned to zero (Z_00 = 0 too)
    z_mask[0, : N_MID + 1] = False
    return r_mask, z_mask


R_MASK, Z_MASK = _stell_sym_mask()
N_R_FREE = int(R_MASK.sum())
N_Z_FREE = int(Z_MASK.sum())
N_NFP_ONEHOT = 5  # NFP ∈ {1, 2, 3, 4, 5}; >5 mapped to all-zero
FEATURE_DIM = N_R_FREE + N_Z_FREE + N_NFP_ONEHOT


@dataclass(frozen=True)
class FeatureSpec:
    """Describes the meaning of each feature index for downstream interpretability."""

    names: tuple[str, ...]
    r_mask: np.ndarray
    z_mask: np.ndarray
    feature_dim: int


def feature_spec() -> FeatureSpec:
    names: list[str] = []
    for m in range(M_DIM):
        for n_idx in range(N_DIM):
            if R_MASK[m, n_idx]:
                n_val = n_idx - N_MID
                names.append(f"r_cos[{m},{n_val:+d}]")
    for m in range(M_DIM):
        for n_idx in range(N_DIM):
            if Z_MASK[m, n_idx]:
                n_val = n_idx - N_MID
                names.append(f"z_sin[{m},{n_val:+d}]")
    for nfp in range(1, N_NFP_ONEHOT + 1):
        names.append(f"nfp_{nfp}")
    return FeatureSpec(
        names=tuple(names),
        r_mask=R_MASK,
        z_mask=Z_MASK,
        feature_dim=FEATURE_DIM,
    )


def featurize(
    r_cos: np.ndarray | list,
    z_sin: np.ndarray | list,
    n_field_periods: int,
) -> np.ndarray:
    """Convert a single boundary to a feature vector of shape (FEATURE_DIM,).

    Inputs may be flat (M_DIM * N_DIM) or 2D (M_DIM, N_DIM) arrays.
    """

    r = np.asarray(r_cos, dtype=np.float32).reshape(M_DIM, N_DIM)
    z = np.asarray(z_sin, dtype=np.float32).reshape(M_DIM, N_DIM)
    r_free = r[R_MASK]
    z_free = z[Z_MASK]
    nfp_onehot = np.zeros(N_NFP_ONEHOT, dtype=np.float32)
    if 1 <= n_field_periods <= N_NFP_ONEHOT:
        nfp_onehot[n_field_periods - 1] = 1.0
    return np.concatenate([r_free, z_free, nfp_onehot])


def featurize_batch(
    r_cos_flat: np.ndarray,
    z_sin_flat: np.ndarray,
    nfp: np.ndarray,
) -> np.ndarray:
    """Vectorized featurize for arrays of shape (N, M_DIM*N_DIM) and (N,)."""

    n = r_cos_flat.shape[0]
    r = r_cos_flat.reshape(n, M_DIM, N_DIM).astype(np.float32, copy=False)
    z = z_sin_flat.reshape(n, M_DIM, N_DIM).astype(np.float32, copy=False)
    r_free = r[:, R_MASK]
    z_free = z[:, Z_MASK]
    nfp_oh = np.zeros((n, N_NFP_ONEHOT), dtype=np.float32)
    valid = (nfp >= 1) & (nfp <= N_NFP_ONEHOT)
    rows = np.arange(n)[valid]
    cols = (nfp[valid] - 1).astype(np.int64)
    nfp_oh[rows, cols] = 1.0
    return np.concatenate([r_free, z_free, nfp_oh], axis=1)
