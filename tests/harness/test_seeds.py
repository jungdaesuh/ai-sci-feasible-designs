"""Tests for harness.seeds."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from harness.seeds import (
    _build_filters,
    _extract_boundary,
    _pareto_select,
    _passes_filters,
    describe_seed_selection,
    get_seed_boundaries,
)


def _make_row(
    ar: float = 8.0,
    qi: float = 0.00005,
    vacuum_well: float = 0.01,
    max_elong: float = 3.0,
    lgradB: float = 7.0,
    flux: float = 0.5,
    iota: float = 0.35,
    mirror: float = 0.1,
    avg_tri: float = -0.6,
) -> dict:
    """Create a fake dataset row with HF dataset column names."""
    return {
        "metrics.aspect_ratio": ar,
        "metrics.qi": qi,
        "metrics.vacuum_well": vacuum_well,
        "metrics.max_elongation": max_elong,
        "metrics.minimum_normalized_magnetic_gradient_scale_length": lgradB,
        "metrics.flux_compression_in_regions_of_bad_curvature": flux,
        "metrics.edge_rotational_transform_over_n_field_periods": iota,
        "metrics.edge_magnetic_mirror_ratio": mirror,
        "metrics.average_triangularity": avg_tri,
        # Legacy aliases kept to exercise `_row_get` fallback path.
        "aspect_ratio": ar,
        "qi": qi,
        "vacuum_well": vacuum_well,
        "max_elongation": max_elong,
        "minimum_normalized_magnetic_gradient_scale_length": lgradB,
        "flux_compression_in_regions_of_bad_curvature": flux,
        "edge_rotational_transform_over_n_field_periods": iota,
        "edge_magnetic_mirror_ratio": mirror,
        "average_triangularity": avg_tri,
        "boundary.json": (
            '{"r_cos": [[1.0, 0.0], [0.1, 0.05]], "z_sin": [[0.0, 0.0], [0.0, 0.1]]}'
        ),
    }


class TestBuildFilters:
    def test_p2_filters_apply_seed_override_for_qi(self):
        filters = _build_filters("p2")
        # Seed override relaxes P2 qi to 0.015 for non-empty cold start.
        assert "metrics.qi" in filters
        rel, thresh = filters["metrics.qi"]
        assert rel == "<="
        assert abs(thresh - 0.015) < 1e-12

    def test_p2_filters_include_aspect_ratio(self):
        filters = _build_filters("p2")
        assert "metrics.aspect_ratio" in filters
        rel, thresh = filters["metrics.aspect_ratio"]
        assert rel == "<="
        assert thresh == 10.0

    def test_p3_filters_qi_threshold(self):
        filters = _build_filters("p3")
        assert "metrics.qi" in filters
        rel, thresh = filters["metrics.qi"]
        assert rel == "<="
        assert abs(thresh - 0.03) < 1e-12

    def test_p2_filters_include_iota_and_mirror(self):
        """iota_edge and mirror map to HF columns and appear in filters."""
        filters = _build_filters("p2")
        assert "metrics.edge_rotational_transform_over_n_field_periods" in filters
        assert "metrics.edge_magnetic_mirror_ratio" in filters

    def test_p3_filters_include_iota(self):
        """P3 iota constraint maps to edge_rotational_transform."""
        filters = _build_filters("p3")
        assert "metrics.edge_rotational_transform_over_n_field_periods" in filters
        rel, thresh = filters["metrics.edge_rotational_transform_over_n_field_periods"]
        assert rel == ">="
        assert thresh == 0.2

    def test_p3_filters_include_flux(self):
        """P3 flux constraint must be enforced in seed filtering."""
        filters = _build_filters("p3")
        assert "metrics.flux_compression_in_regions_of_bad_curvature" in filters
        rel, thresh = filters["metrics.flux_compression_in_regions_of_bad_curvature"]
        assert rel == "<="
        assert thresh == 1.3


class TestPassesFilters:
    def test_passing_row(self):
        filters = _build_filters("p2")
        row = _make_row(ar=8.0, qi=0.005, vacuum_well=0.01, max_elong=3.0)
        assert _passes_filters(row, filters) is True

    def test_failing_qi(self):
        filters = _build_filters("p2")
        row = _make_row(qi=0.1)  # exceeds 0.015
        assert _passes_filters(row, filters) is False

    def test_failing_aspect_ratio(self):
        filters = _build_filters("p2")
        row = _make_row(ar=12.0)  # exceeds 10.0
        assert _passes_filters(row, filters) is False

    def test_failing_flux_for_p3(self):
        """P3 seed with flux > 1.3 must be rejected."""
        filters = _build_filters("p3")
        row = _make_row(flux=1.5)  # exceeds 1.3
        assert _passes_filters(row, filters) is False

    def test_passing_flux_for_p3(self):
        """P3 seed with flux <= 1.3 passes."""
        filters = _build_filters("p3")
        row = _make_row(flux=1.0)
        assert _passes_filters(row, filters) is True


class TestDescribeSeedSelection:
    def test_p1_summary_uses_seed_filter_ssot(self):
        summary = describe_seed_selection("p1")
        assert "`metrics.aspect_ratio` <= 6.8" in summary
        assert "`metrics.average_triangularity` <= 0.05" in summary
        assert (
            "`metrics.edge_rotational_transform_over_n_field_periods` >= 0.2" in summary
        )
        assert "lowest `metrics.max_elongation`" in summary


class TestExtractBoundary:
    def test_extracts_all_keys(self):
        row = _make_row()
        boundary = _extract_boundary(row)
        assert "r_cos" in boundary
        assert "z_sin" in boundary
        assert boundary["n_field_periods"] == 3
        assert boundary["is_stellarator_symmetric"] is True

    def test_r_cos_is_2d_list(self):
        row = _make_row()
        boundary = _extract_boundary(row)
        assert isinstance(boundary["r_cos"], list)
        assert isinstance(boundary["r_cos"][0], list)


class TestParetoSelect:
    def test_selects_three_diverse_points(self):
        candidates = [
            {
                "metrics.aspect_ratio": 6.0,
                "metrics.minimum_normalized_magnetic_gradient_scale_length": 3.0,
            },
            {
                "metrics.aspect_ratio": 7.0,
                "metrics.minimum_normalized_magnetic_gradient_scale_length": 4.0,
            },
            {
                "metrics.aspect_ratio": 8.0,
                "metrics.minimum_normalized_magnetic_gradient_scale_length": 5.6,
            },
            {
                "metrics.aspect_ratio": 9.0,
                "metrics.minimum_normalized_magnetic_gradient_scale_length": 7.0,
            },
            {
                "metrics.aspect_ratio": 10.0,
                "metrics.minimum_normalized_magnetic_gradient_scale_length": 8.5,
            },
            {
                "metrics.aspect_ratio": 12.0,
                "metrics.minimum_normalized_magnetic_gradient_scale_length": 11.0,
            },
        ]
        selected = _pareto_select(candidates, 3)
        assert len(selected) == 3
        ars = [float(s["metrics.aspect_ratio"]) for s in selected]
        # Should span from low to high
        assert ars[0] < ars[-1]

    def test_fewer_than_n_returns_all(self):
        candidates = [
            {
                "metrics.aspect_ratio": 6.0,
                "metrics.minimum_normalized_magnetic_gradient_scale_length": 3.0,
            }
        ]
        selected = _pareto_select(candidates, 3)
        assert len(selected) == 1


class TestGetSeedBoundaries:
    def test_empty_result_raises(self):
        with (
            patch("harness.seeds._training_rows", return_value=iter([])),
            pytest.raises(ValueError, match="No seeds pass filters"),
        ):
            get_seed_boundaries("p2", n=3)

    def test_p2_ranking_and_column_projection(self):
        rows = [
            _make_row(ar=8.0, lgradB=5.0),
            _make_row(ar=8.1, lgradB=9.0),
            _make_row(ar=8.2, lgradB=7.0),
        ]
        for index, row in enumerate(rows):
            row["boundary.json"] = json.dumps(
                {
                    "r_cos": [[float(index)]],
                    "z_sin": [[0.0]],
                    "n_field_periods": 5,
                    "is_stellarator_symmetric": True,
                }
            )
            row["_seed_origin"] = {"source_row_in_shard": index}
        with patch("harness.seeds._training_rows", return_value=iter(rows)) as source:
            results = get_seed_boundaries("p2", n=2)
        assert [row["r_cos"][0][0] for row in results] == [1.0, 2.0]
        columns = source.call_args.args[0]
        assert "boundary.json" in columns
        assert "metrics.minimum_normalized_magnetic_gradient_scale_length" in columns

    def test_zero_requested_seeds_does_not_load_source(self):
        with patch("harness.seeds._training_rows") as source:
            assert get_seed_boundaries("p2", n=0) == []
        source.assert_not_called()

    @pytest.mark.parametrize("problem", ["p1", "p2", "p3"])
    def test_unchecked_shared_cache_and_spoofed_sidecar_are_ignored(
        self, tmp_path, monkeypatch, problem
    ):
        cache = tmp_path / problem
        cache.mkdir()
        (cache / "seed.json").write_text('{"r_cos": [[999]]}')
        (cache / "seed.meta.json").write_text(
            json.dumps(
                {
                    "source": "proxima-fusion/constellaration",
                    "split": "train",
                    "rank": 0,
                }
            )
        )
        monkeypatch.setenv("HARNESS_SEED_CACHE_DIR", str(tmp_path))
        row = _make_row(ar=6.0)
        row["_seed_origin"] = {"source_row_in_shard": 42}
        with patch("harness.seeds._training_rows", return_value=iter([row])) as source:
            result = get_seed_boundaries(problem, n=1)
        source.assert_called_once()
        assert result == [_extract_boundary(row)]
        assert json.loads((cache / "seed.json").read_text())["r_cos"] == [[999]]
