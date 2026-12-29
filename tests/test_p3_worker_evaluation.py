"""Behavioral coverage for the worker's official evaluation settings."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

from ai_scientist.memory.schema import init_db
from constellaration import forward_model, problems
from scripts import p3_worker

VALID_BOUNDARY = {
    "r_cos": [
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.1, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    "z_sin": [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.1, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}


def _metrics(*, qi: float | None = 1e-5) -> forward_model.ConstellarationMetrics:
    return forward_model.ConstellarationMetrics(
        aspect_ratio=3.5,
        aspect_ratio_over_edge_rotational_transform=8.75,
        max_elongation=2.5,
        axis_rotational_transform_over_n_field_periods=0.2,
        edge_rotational_transform_over_n_field_periods=0.4,
        axis_magnetic_mirror_ratio=0.05,
        edge_magnetic_mirror_ratio=0.1,
        average_triangularity=-0.9,
        vacuum_well=0.05,
        minimum_normalized_magnetic_gradient_scale_length=6.0,
        qi=qi,
        flux_compression_in_regions_of_bad_curvature=0.8,
    )


def _settings_values(
    settings: forward_model.ConstellarationSettings,
) -> dict[str, object]:
    vmec = settings.vmec_preset_settings
    boozer = settings.boozer_preset_settings
    qi = settings.qi_settings
    turbulence = settings.turbulent_settings
    return {
        "vmec": (vmec.fidelity, vmec.verbose, vmec.multithreaded),
        "boozer": (
            None
            if boozer is None
            else (tuple(boozer.normalized_toroidal_flux or ()), boozer.verbose)
        ),
        "qi": (
            None
            if qi is None
            else (
                qi.n_field_lines,
                qi.n_toroidal_points,
                qi.n_field_contours,
                qi.n_output_toroidal_points,
            )
        ),
        "turbulence": (
            None
            if turbulence is None
            else (
                tuple(float(value) for value in turbulence.normalized_toroidal_flux),
                turbulence.n_field_lines,
                turbulence.n_toroidal_points,
            )
        ),
    }


@pytest.mark.usefixtures("real_constellaration")
def test_p1_evaluation_skips_qi_but_keeps_required_metrics(monkeypatch) -> None:
    returned_metrics = _metrics(qi=None)
    observed_settings: list[forward_model.ConstellarationSettings] = []

    def fake_forward_model(
        boundary: object,
        *,
        settings: forward_model.ConstellarationSettings,
    ) -> tuple[forward_model.ConstellarationMetrics, None]:
        if (
            settings.qi_settings is not None
            or settings.boozer_preset_settings is not None
        ):
            raise RuntimeError("QI evaluation must be skipped for P1")
        observed_settings.append(settings)
        return returned_metrics, None

    monkeypatch.setattr(forward_model, "forward_model", fake_forward_model)
    payload, summary = p3_worker._evaluate_boundary(
        problem="p1",
        boundary=VALID_BOUNDARY,
    )

    assert len(observed_settings) == 1, "P1 must reach forward_model with QI disabled"
    expected_settings = (
        forward_model.ConstellarationSettings.default_high_fidelity_skip_qi()
    )
    assert _settings_values(observed_settings[0]) == _settings_values(expected_settings)
    assert isinstance(p3_worker._problem_instance("p1"), problems.GeometricalProblem)

    assert payload["metrics"] == {
        "aspect_ratio": 3.5,
        "lgradB": 6.0,
        "iota_edge": 0.4,
        "qi": None,
        "log10_qi": None,
        "mirror": 0.1,
        "flux_compression": 0.8,
        "vacuum_well": 0.05,
        "max_elongation": 2.5,
        "average_triangularity": -0.9,
    }
    assert set(payload["violations"]) == {
        "aspect_ratio",
        "average_triangularity",
        "iota_edge",
    }
    assert payload["violations"] == pytest.approx(
        {
            "aspect_ratio": -0.125,
            "average_triangularity": -0.8,
            "iota_edge": -1.0 / 3.0,
        }
    )
    assert payload["feasibility"] == pytest.approx(0.0)
    assert payload["is_feasible"] is True
    assert summary.feasibility == pytest.approx(0.0)
    assert summary.is_feasible is True
    assert summary.objective == pytest.approx(2.5)
    assert summary.aspect == pytest.approx(3.5)


@pytest.mark.parametrize(
    ("problem", "problem_type", "constraint_names"),
    [
        (
            "p2",
            problems.SimpleToBuildQIStellarator,
            {
                "aspect_ratio",
                "iota_edge",
                "log10_qi",
                "mirror",
                "max_elongation",
            },
        ),
        (
            "p3",
            problems.MHDStableQIStellarator,
            {"iota", "log10_qi", "mirror", "flux", "vacuum"},
        ),
    ],
)
@pytest.mark.usefixtures("real_constellaration")
def test_qi_problems_keep_full_official_settings_and_metrics(
    problem: str,
    problem_type: type[problems._Problem],
    constraint_names: set[str],
    monkeypatch,
) -> None:
    returned_metrics = _metrics()
    observed_settings: list[forward_model.ConstellarationSettings] = []

    def fake_forward_model(
        boundary: object,
        *,
        settings: forward_model.ConstellarationSettings,
    ) -> tuple[forward_model.ConstellarationMetrics, None]:
        observed_settings.append(settings)
        return returned_metrics, None

    monkeypatch.setattr(forward_model, "forward_model", fake_forward_model)
    payload, summary = p3_worker._evaluate_boundary(
        problem=problem,
        boundary=VALID_BOUNDARY,
    )

    assert len(observed_settings) == 1
    expected_settings = forward_model.ConstellarationSettings.default_high_fidelity()
    assert _settings_values(observed_settings[0]) == _settings_values(expected_settings)
    assert isinstance(p3_worker._problem_instance(problem), problem_type)
    assert payload["metrics"]["qi"] == pytest.approx(1e-5)
    assert payload["metrics"]["log10_qi"] == pytest.approx(-5.0)
    assert payload["metrics"]["flux_compression"] == pytest.approx(0.8)
    assert set(payload["violations"]) == constraint_names
    assert payload["feasibility"] == pytest.approx(0.0)
    assert payload["is_feasible"] is True
    assert summary.feasibility == pytest.approx(0.0)
    assert summary.is_feasible is True
    assert summary.objective == pytest.approx(6.0)
    assert summary.aspect == pytest.approx(3.5)


def test_forward_model_errors_propagate_from_worker(monkeypatch) -> None:
    def failing_forward_model(
        boundary: object,
        *,
        settings: forward_model.ConstellarationSettings,
    ) -> tuple[forward_model.ConstellarationMetrics, None]:
        raise RuntimeError("official forward model failed")

    monkeypatch.setattr(forward_model, "forward_model", failing_forward_model)

    with pytest.raises(RuntimeError, match="official forward model failed"):
        p3_worker._evaluate_boundary(problem="p2", boundary=VALID_BOUNDARY)


def _setup_worker_db(tmp_path: Path, *, problem: str) -> tuple[Path, str]:
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    design_hash = f"design_{problem}"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
            VALUES ('2026-01-01T00:00:00+00:00', '{}', 'sha', 'const_sha', NULL)
            """
        )
        conn.execute(
            """
            INSERT INTO candidates
            (experiment_id, problem, params_json, seed, status, design_hash,
             operator_family, model_route)
            VALUES (1, ?, ?, 123, 'pending', ?, 'seed', 'test')
            """,
            (problem, json.dumps(VALID_BOUNDARY), design_hash),
        )
    provenance = p3_worker._runtime_provenance(p3_worker._evaluation_settings(problem))
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE experiments SET git_sha = ?, constellaration_sha = ?, "
            "config_json = ?",
            (
                provenance["git_sha"] or "unknown",
                provenance["solver_compatibility_key"],
                json.dumps(
                    {
                        "evaluation_provenance": p3_worker._provenance_expectations(
                            provenance
                        )
                    }
                ),
            ),
        )
    return db_path, design_hash


@pytest.mark.parametrize(
    ("problem", "expected_flags"),
    [
        (
            "p1",
            {
                "vmec_fidelity": "high_fidelity",
                "boozer": False,
                "qi": False,
                "turbulence": True,
            },
        ),
        (
            "p2",
            {
                "vmec_fidelity": "high_fidelity",
                "boozer": True,
                "qi": True,
                "turbulence": True,
            },
        ),
        (
            "p3",
            {
                "vmec_fidelity": "high_fidelity",
                "boozer": True,
                "qi": True,
                "turbulence": True,
            },
        ),
    ],
)
@pytest.mark.usefixtures("real_constellaration")
def test_worker_persists_settings_used_for_feasible_evaluation(
    tmp_path: Path,
    monkeypatch,
    problem: str,
    expected_flags: dict[str, object],
) -> None:
    db_path, design_hash = _setup_worker_db(tmp_path, problem=problem)
    run_dir = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p3_worker.py",
            "--problem",
            problem,
            "--db",
            str(db_path),
            "--experiment-id",
            "1",
            "--run-dir",
            str(run_dir),
            "--worker-id",
            "1",
            "--limit",
            "1",
        ],
    )

    def fake_forward_model(
        boundary: object,
        *,
        settings: forward_model.ConstellarationSettings,
    ) -> tuple[forward_model.ConstellarationMetrics, None]:
        return _metrics(qi=None if problem == "p1" else 1e-5), None

    monkeypatch.setattr(forward_model, "forward_model", fake_forward_model)
    p3_worker.main()

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT settings_json FROM pareto_archive "
            "WHERE experiment_id = 1 AND design_hash = ?",
            (design_hash,),
        ).fetchall()
    assert len(rows) == 1, "feasible worker evaluation must be archived"
    recorded_settings = json.loads(rows[0][0])
    assert {key: recorded_settings[key] for key in expected_flags} == expected_flags
    expected_settings = p3_worker._settings_payload(
        p3_worker._evaluation_settings(problem)
    )
    assert recorded_settings["parameters"] == expected_settings
    assert recorded_settings["runtime_provenance"]["settings"] == expected_settings
