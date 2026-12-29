"""Tests for harness.proposal_helpers — SSOT helpers for proposal scripts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.proposal_helpers import (
    blend,
    get_mode,
    load_parent,
    scale_abs_n,
    set_mode,
    stage_candidate,
    write_candidate,
)


def _boundary(r00: float = 1.0, z11: float = 0.1) -> dict:
    return {
        "r_cos": [[0.0, r00, 0.0], [0.0, 0.05, 0.0]],
        "z_sin": [[0.0, 0.0, 0.0], [0.0, z11, 0.0]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }


class TestLoadParent:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "p.json"
        b = _boundary(r00=1.0, z11=0.1)
        path.write_text(json.dumps(b))
        loaded = load_parent(path)
        assert loaded == b

    def test_missing_path_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_parent(tmp_path / "missing.json")


class TestSetGetMode:
    def test_set_then_get_round_trip(self):
        b = _boundary()
        set_mode(b["r_cos"], m=0, n=1, value=0.42)
        assert get_mode(b["r_cos"], m=0, n=1) == pytest.approx(0.42)

    def test_set_handles_negative_n(self):
        b = _boundary()
        set_mode(b["r_cos"], m=1, n=-1, value=-0.07)
        # ntor = 1, so col = -1 + 1 = 0
        assert b["r_cos"][1][0] == pytest.approx(-0.07)


class TestScaleAbsN:
    def test_scales_both_signs_of_n(self):
        b = _boundary(r00=1.0)
        b["r_cos"][0][0] = 0.20  # n=-1
        b["r_cos"][0][2] = 0.30  # n=+1
        b["z_sin"][0][0] = 0.05
        out = scale_abs_n(b, abs_n=1, scale=2.0)
        assert out["r_cos"][0][0] == pytest.approx(0.40)
        assert out["r_cos"][0][2] == pytest.approx(0.60)
        assert out["z_sin"][0][0] == pytest.approx(0.10)

    def test_does_not_mutate_input(self):
        b = _boundary(r00=1.0)
        b["r_cos"][1][0] = 0.05
        snapshot = json.loads(json.dumps(b))
        scale_abs_n(b, abs_n=1, scale=1.5)
        assert b == snapshot

    def test_n_zero_axis_rejected(self):
        with pytest.raises(ValueError, match="abs_n must be >= 1"):
            scale_abs_n(_boundary(), abs_n=0, scale=1.04)

    def test_r00_unchanged(self):
        # Sanity: scaling abs_n=1 must not touch the major-radius cell.
        b = _boundary(r00=1.0)
        out = scale_abs_n(b, abs_n=1, scale=1.5)
        # r_cos[0][1] is n=0 (= ntor)
        assert out["r_cos"][0][1] == pytest.approx(1.0)


class TestBlend:
    def test_midpoint(self):
        a = _boundary(r00=1.0, z11=0.10)
        b = _boundary(r00=2.0, z11=0.20)
        out = blend(a, b, 0.5)
        assert out["r_cos"][0][1] == pytest.approx(1.5)
        assert out["z_sin"][1][1] == pytest.approx(0.15)

    def test_alpha_one_returns_a(self):
        a = _boundary(r00=1.0)
        b = _boundary(r00=2.0)
        out = blend(a, b, 1.0)
        assert out["r_cos"][0][1] == pytest.approx(1.0)

    def test_alpha_outside_range_rejected(self):
        a = _boundary()
        b = _boundary()
        with pytest.raises(ValueError, match="alpha"):
            blend(a, b, 1.5)

    def test_nfp_mismatch_rejected(self):
        a = _boundary()
        b = _boundary()
        b["n_field_periods"] = 5
        with pytest.raises(ValueError, match="n_field_periods"):
            blend(a, b, 0.5)

    def test_shape_mismatch_rejected(self):
        a = _boundary()
        b = {
            "r_cos": [[1.0, 0.0]],
            "z_sin": [[0.0, 0.0]],
            "n_field_periods": 3,
            "is_stellarator_symmetric": True,
        }
        with pytest.raises(ValueError, match="shapes"):
            blend(a, b, 0.5)


class TestWriteCandidate:
    def test_writes_json(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        b = _boundary()
        write_candidate("candidate_0.json", b)
        assert json.loads(Path("candidate_0.json").read_text()) == b

    def test_rejects_non_candidate_filename(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="candidate_<n>"):
            write_candidate("c0.json", _boundary())


def test_named_candidate_edit_clears_previous_strategy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_candidate("candidate_0.json", _boundary(z11=0.1))
    (tmp_path / "candidate_0.operator_family").write_text("old-strategy")
    write_candidate("candidate_0.json", _boundary(z11=0.2))
    assert load_parent(tmp_path / "candidate_0.json")["z_sin"][1][1] == 0.2
    assert not (tmp_path / "candidate_0.operator_family").exists()


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    "failure", ["boundary_write", "tag_write", "tag_publish", "boundary_publish"]
)
def test_failed_candidate_write_preserves_previous_files(
    tmp_path, monkeypatch, existing, failure
):
    target = tmp_path / "candidate_0.json"
    sidecar = target.with_suffix(".operator_family")
    if existing:
        target.write_text(json.dumps(_boundary(z11=0.1)))
        sidecar.write_text("old-strategy")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    original_write = Path.write_text
    original_replace = Path.replace

    def write(path, *args, **kwargs):
        if (failure == "boundary_write" and path.name == "boundary.json") or (
            failure == "tag_write" and path.name == "operator_family"
        ):
            # Model a disk filling after a partial temporary-file write.
            original_write(path, "partial")
            raise OSError("simulated write failure")
        return original_write(path, *args, **kwargs)

    def replace(path, destination):
        if (failure == "boundary_publish" and path.name == "boundary.json") or (
            failure == "tag_publish" and path.name == "operator_family"
        ):
            raise OSError("simulated rename failure")
        return original_replace(path, destination)

    monkeypatch.setattr(Path, "write_text", write)
    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(OSError, match="simulated"):
        stage_candidate(
            tmp_path,
            _boundary(z11=0.2),
            filename=target.name if existing else None,
            operator_family="new-strategy",
        )
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_failed_untagged_edit_restores_previous_attribution(tmp_path, monkeypatch):
    target = tmp_path / "candidate_0.json"
    sidecar = target.with_suffix(".operator_family")
    target.write_text(json.dumps(_boundary(z11=0.1)))
    sidecar.write_text("old-strategy")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    original_replace = Path.replace

    def replace(path, destination):
        if path.name == "boundary.json":
            raise OSError("simulated rename failure")
        return original_replace(path, destination)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(OSError, match="simulated"):
        write_candidate(target.name, _boundary(z11=0.2))
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
