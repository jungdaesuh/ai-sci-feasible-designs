"""Tests for harness.types — candidate JSON contract and bundle freeze."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from harness.types import CandidateBundle, is_candidate_json_name


def test_candidate_json_name_requires_ascii_digits():
    assert is_candidate_json_name("candidate_0.json")
    assert not is_candidate_json_name("candidate_١.json")
    assert not is_candidate_json_name("candidate_final.json")


def test_candidate_bundle_deeply_immutable():
    original = {"r_cos": [[1, 2]], "nested": {"a": [3]}}
    bundle = CandidateBundle.of(boundary=original, metadata={"key": "val"})

    with pytest.raises(TypeError):
        bundle.boundary["r_cos"] = [[9]]  # type: ignore[index]

    assert isinstance(bundle.boundary["r_cos"], tuple)
    assert isinstance(bundle.boundary["r_cos"][0], tuple)
    assert isinstance(bundle.boundary, MappingProxyType)
    assert isinstance(bundle.metadata, MappingProxyType)

    with pytest.raises(TypeError):
        bundle.boundary["nested"]["a"] = [99]  # type: ignore[index]

    original["r_cos"][0][0] = 999
    assert bundle.boundary["r_cos"][0][0] == 1
