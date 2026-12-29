"""Tests for the shared stellarator-symmetry canonicalizer."""

from __future__ import annotations

import math
from typing import cast

import pytest

from ai_scientist.memory import hash_payload
from ai_scientist.p3_enqueue import sanitize_candidate_boundary
from harness.canonicalize import canonicalize_boundary


def _boundary(r_cos, z_sin, *, sym: bool = True) -> dict:
    return {
        "r_cos": r_cos,
        "z_sin": z_sin,
        "n_field_periods": 3,
        "is_stellarator_symmetric": sym,
    }


class TestCanonicalize:
    def test_zeros_r_cos_negative_n(self):
        # ntor=2 -> cols are [n=-2, -1, 0, 1, 2]; row m=0 must zero n<0
        b = _boundary(
            r_cos=[[1.0, 2.0, 3.0, 4.0, 5.0], [0.1, 0.2, 0.3, 0.4, 0.5]],
            z_sin=[[0.0, 0.0, 0.0, 0.0, 0.0], [0.1, 0.2, 0.3, 0.4, 0.5]],
        )
        out = canonicalize_boundary(b)
        assert out["r_cos"][0] == [0.0, 0.0, 3.0, 4.0, 5.0]
        # row m>=1 untouched
        assert out["r_cos"][1] == [0.1, 0.2, 0.3, 0.4, 0.5]

    def test_zeros_z_sin_n_le_zero(self):
        # row m=0 of z_sin must zero n<=0 (one more index than r_cos)
        b = _boundary(
            r_cos=[[1.0, 1.0, 1.0, 1.0, 1.0]],
            z_sin=[[1.0, 2.0, 3.0, 4.0, 5.0]],
        )
        out = canonicalize_boundary(b)
        assert out["z_sin"][0] == [0.0, 0.0, 0.0, 4.0, 5.0]

    def test_passthrough_when_not_symmetric(self):
        b = _boundary(
            r_cos=[[1.0, 2.0, 3.0]],
            z_sin=[[4.0, 5.0, 6.0]],
            sym=False,
        )
        out = canonicalize_boundary(b)
        assert out["r_cos"] == [[1.0, 2.0, 3.0]]
        assert out["z_sin"] == [[4.0, 5.0, 6.0]]

    def test_passthrough_on_even_columns(self):
        # Even ncol => no integer ntor; must not raise
        b = _boundary(r_cos=[[1.0, 2.0]], z_sin=[[3.0, 4.0]])
        out = canonicalize_boundary(b)
        assert out["r_cos"] == [[1.0, 2.0]]

    def test_passthrough_on_missing_r_cos(self):
        out = canonicalize_boundary({"is_stellarator_symmetric": True})
        assert out == {"is_stellarator_symmetric": True}

    def test_does_not_mutate_input(self):
        original_r = [[1.0, 2.0, 3.0]]
        original_z = [[4.0, 5.0, 6.0]]
        b = _boundary(r_cos=original_r, z_sin=original_z)
        canonicalize_boundary(b)
        assert original_r == [[1.0, 2.0, 3.0]]
        assert original_z == [[4.0, 5.0, 6.0]]

    def test_passthrough_on_non_dict(self):
        # Type-erased calls — function explicitly returns the input unchanged.
        assert canonicalize_boundary(cast(dict, [])) == []
        assert canonicalize_boundary(cast(dict, None)) is None

    @pytest.mark.parametrize("forbidden", [1e-13, 1e-12, 1.0, -0.0])
    def test_forbidden_modes_have_exact_zero_and_stable_hash(self, forbidden):
        payload = _boundary(
            r_cos=[[forbidden, 1.0, -0.0]],
            z_sin=[[forbidden, forbidden, 0.5]],
        )
        canonical = canonicalize_boundary(payload)
        sanitized = sanitize_candidate_boundary(payload)
        for boundary in (canonical, sanitized):
            assert boundary["r_cos"] == [[0.0, 1.0, -0.0]]
            assert boundary["z_sin"] == [[0.0, 0.0, 0.5]]
            assert math.copysign(1.0, boundary["r_cos"][0][0]) == 1.0
            assert math.copysign(1.0, boundary["z_sin"][0][0]) == 1.0
            assert math.copysign(1.0, boundary["z_sin"][0][1]) == 1.0
            assert math.copysign(1.0, boundary["r_cos"][0][2]) == -1.0
            # Frozen existing queue identity, including allowed signed zero.
            assert hash_payload(boundary) == (
                "9c0de99e8e71da11e020e0d4a90348852f0a7336c62dd70f5682bcbd2261360f"
            )

    def test_non_symmetric_boundary_keeps_forbidden_modes_and_signed_zero(self):
        payload = _boundary(
            r_cos=[[-0.0, 1.0, 0.0]],
            z_sin=[[1e-13, -0.0, 0.5]],
            sym=False,
        )
        for boundary in (
            canonicalize_boundary(payload),
            sanitize_candidate_boundary(payload),
        ):
            assert boundary == payload
            assert math.copysign(1.0, boundary["r_cos"][0][0]) == -1.0
            assert math.copysign(1.0, boundary["z_sin"][0][1]) == -1.0
