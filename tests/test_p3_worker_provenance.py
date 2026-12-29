"""Runtime identity checks use synthetic packages and never run a physics solver."""

from __future__ import annotations

import copy
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from ai_scientist.memory.schema import init_db
from scripts import p3_init_run, p3_worker


pytestmark = pytest.mark.usefixtures("worker_runtime")


def _fake_packages(monkeypatch, *, dirty=False, installed=False):
    identities = {
        "constellaration": {
            "module_path": "/executing/constellaration/__init__.py",
            "git_sha": None if installed else "solver-commit",
            "source_sha256": "solver-source",
            "tracked_dirty": None if installed else dirty,
            "distribution_version": "1.0",
        },
        "vmecpp": {
            "module_path": "/executing/site-packages/vmecpp/__init__.py",
            "git_sha": None,
            "source_sha256": "native-source-and-binary",
            "tracked_dirty": None,
            "distribution_version": "2.0",
        },
    }
    monkeypatch.setattr(p3_worker, "_git_revision", lambda _: "root-commit")
    monkeypatch.setattr(
        p3_worker,
        "_package_identity",
        lambda _, *, distribution: copy.deepcopy(identities[distribution]),
    )
    return identities


def _provenance_db(tmp_path, actual, *, legacy=False):
    db_path = tmp_path / "worker.sqlite"
    init_db(db_path)
    config = (
        {}
        if legacy
        else {"evaluation_provenance": p3_worker._provenance_expectations(actual)}
    )
    key = (
        actual["constellaration_sha"] if legacy else actual["solver_compatibility_key"]
    )
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO experiments "
            "(started_at, config_json, git_sha, constellaration_sha) "
            "VALUES (?, ?, ?, ?)",
            ("2026-01-01", json.dumps(config), actual["git_sha"] or "unknown", key),
        )
        conn.execute(
            "INSERT INTO candidates "
            "(experiment_id, problem, params_json, seed, status, design_hash) "
            "VALUES (1, 'p3', '{}', 0, 'pending', 'design')"
        )
    return db_path


def _argv(monkeypatch, db_path, run_dir, *, problem="p3"):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p3_worker.py",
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
            "--problem",
            problem,
        ],
    )


@pytest.mark.parametrize("changed", ["root", "source", "native", "settings"])
def test_worker_rejects_mismatched_runtime_before_claiming(
    tmp_path, monkeypatch, changed
):
    identities = _fake_packages(monkeypatch)
    settings = p3_worker._evaluation_settings("p3")
    expected = p3_worker._runtime_provenance(settings)
    db_path = _provenance_db(tmp_path, expected)
    if changed == "root":
        monkeypatch.setattr(p3_worker, "_git_revision", lambda _: "new-root-commit")
    elif changed == "source":
        identities["constellaration"]["source_sha256"] = "new-solver-source"
    elif changed == "native":
        identities["vmecpp"]["source_sha256"] = "new-native-binary"
    else:
        settings.qi_settings.n_field_lines += 1
        monkeypatch.setattr(p3_worker, "_evaluation_settings", lambda _: settings)
    _argv(monkeypatch, db_path, tmp_path / "run")
    with pytest.raises(ValueError, match="provenance mismatch"):
        p3_worker.main()
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT status FROM candidates").fetchone()[0] == "pending"
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 0
    assert list((tmp_path / "run" / "eval").iterdir()) == []


def test_legacy_clean_experiment_keeps_existing_key(tmp_path, monkeypatch):
    _fake_packages(monkeypatch)
    actual = p3_worker._runtime_provenance(p3_worker._evaluation_settings("p3"))
    db_path = _provenance_db(tmp_path, actual, legacy=True)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        experiment = conn.execute("SELECT * FROM experiments").fetchone()
    verified = p3_worker._verify_runtime_provenance(experiment, actual)
    assert verified["archive_compatibility_key"] == "solver-commit"
    assert verified["experiment_expectations"]["constellaration_sha"] == "solver-commit"


def test_legacy_bare_commit_rejects_dirty_solver(tmp_path, monkeypatch):
    _fake_packages(monkeypatch, dirty=True)
    actual = p3_worker._runtime_provenance(p3_worker._evaluation_settings("p3"))
    db_path = _provenance_db(tmp_path, actual, legacy=True)
    _argv(monkeypatch, db_path, tmp_path / "run")
    with pytest.raises(ValueError, match="tracked source changes.*explicit"):
        p3_worker.main()
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT status FROM candidates").fetchone()[0] == "pending"


@pytest.mark.parametrize("installed", [False, True])
@pytest.mark.parametrize("problem", ["p1", "p3"])
def test_init_pins_dirty_or_installed_runtime_and_worker_reuses_identity(
    tmp_path, monkeypatch, installed, problem
):
    _fake_packages(monkeypatch, dirty=not installed, installed=installed)
    db_path = tmp_path / "init.sqlite"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p3_init_run.py",
            "--db",
            str(db_path),
            "--run-root",
            str(tmp_path / "runs"),
            "--problem",
            problem,
        ],
    )
    p3_init_run.main()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        experiment = conn.execute("SELECT * FROM experiments").fetchone()
        original_key = experiment["constellaration_sha"]
        config = json.loads(experiment["config_json"])
        run_dir = Path(config["run_dir"])
        conn.execute(
            "INSERT INTO candidates "
            "(experiment_id, problem, params_json, seed, status, design_hash) "
            "VALUES (1, ?, '{}', 0, 'pending', 'design')",
            (problem,),
        )
    actual = config["initial_runtime_provenance"]
    assert config["problem"] == problem
    assert f"_{problem}_" in config["run_id"]
    assert original_key == actual["solver_compatibility_key"]
    assert (
        actual["vmecpp"]["module_path"] == "/executing/site-packages/vmecpp/__init__.py"
    )
    assert actual["constellaration_sha"] == (None if installed else "solver-commit")
    assert (
        json.loads((run_dir / "meta.json").read_text())["evaluation_provenance"]
        == actual
    )
    seen_settings = []

    def evaluate(*, problem, boundary, settings):
        seen_settings.append(p3_worker._settings_payload(settings))
        return {}, p3_worker.EvalSummary(0.0, True, 7.0, 8.0)

    monkeypatch.setattr(p3_worker, "_evaluate_boundary", evaluate)
    _argv(monkeypatch, db_path, run_dir, problem=problem)
    p3_worker.main()
    with sqlite3.connect(db_path) as conn:
        archive_key, archive_settings = conn.execute(
            "SELECT constellaration_sha, settings_json FROM pareto_archive"
        ).fetchone()
        resumed_key = conn.execute(
            "SELECT constellaration_sha FROM experiments"
        ).fetchone()[0]
        record = json.loads(conn.execute("SELECT raw_json FROM metrics").fetchone()[0])
    assert resumed_key == original_key == archive_key
    assert seen_settings == [json.loads(archive_settings)["parameters"]]
    assert (
        record["runtime_provenance"]["constellaration_sha"]
        == actual["constellaration_sha"]
    )
    assert (
        record["runtime_provenance"]["experiment_expectations"]["constellaration_sha"]
        == archive_key
    )


def test_paths_can_move_without_changing_scoring_identity(tmp_path, monkeypatch):
    identities = _fake_packages(monkeypatch)
    actual = p3_worker._runtime_provenance(p3_worker._evaluation_settings("p3"))
    db_path = _provenance_db(tmp_path, actual)
    identities["constellaration"]["module_path"] = (
        "/restored/constellaration/__init__.py"
    )
    identities["vmecpp"]["module_path"] = "/restored/site-packages/vmecpp/__init__.py"
    monkeypatch.setattr(sys, "executable", "/restored/env/bin/python")
    relocated = p3_worker._runtime_provenance(p3_worker._evaluation_settings("p3"))
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        experiment = conn.execute("SELECT * FROM experiments").fetchone()
    verified = p3_worker._verify_runtime_provenance(experiment, relocated)
    assert verified["solver_compatibility_key"] == actual["solver_compatibility_key"]


def test_package_identity_hashes_source_and_native_content(tmp_path):
    package_file = tmp_path / "__init__.py"
    package_file.write_text("# synthetic installed package\n")
    binary_file = tmp_path / "solver.so"
    binary_file.write_bytes(b"first binary")
    original = p3_worker._package_identity(
        package_file, distribution="absent-test-package"
    )
    binary_file.write_bytes(b"second binary")
    changed_binary = p3_worker._package_identity(
        package_file, distribution="absent-test-package"
    )
    package_file.write_text("# changed installed package\n")
    changed_source = p3_worker._package_identity(
        package_file, distribution="absent-test-package"
    )
    assert original["git_sha"] is None
    assert original["tracked_dirty"] is None
    assert original["distribution_version"] is None
    assert original["module_path"] == str(package_file)
    assert original["source_sha256"] != changed_binary["source_sha256"]
    assert changed_binary["source_sha256"] != changed_source["source_sha256"]


def test_untracked_installed_library_inside_checkout_has_no_git_revision(tmp_path):
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    tracked = tmp_path / "tracked.py"
    tracked.write_text("# application\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "tracked.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "test",
        ],
        check=True,
        capture_output=True,
    )
    package = tmp_path / ".venv" / "site-packages" / "solver"
    package.mkdir(parents=True)
    module = package / "__init__.py"
    module.write_text("# installed library\n")
    assert p3_worker._git_revision(tracked) is not None
    assert p3_worker._git_revision(module) is None


@pytest.mark.usefixtures("real_constellaration")
def test_identical_checkout_and_installed_sources_share_runtime_identity(
    tmp_path: Path,
) -> None:
    """Measure real copied packages in separate interpreters; no identity mocks."""
    original = Path(p3_worker.forward_model.__file__).parent
    checkout = tmp_path / "checkout"
    checkout_package = checkout / "src" / "constellaration"
    installed = tmp_path / "installed" / "site-packages"
    shutil.copytree(
        original, checkout_package, ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copytree(
        original,
        installed / "constellaration",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    subprocess.run(["git", "init", str(checkout)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(checkout), "add", "src"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(checkout),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "package fixture",
        ],
        check=True,
        capture_output=True,
    )
    inspect_code = """
import json
import sys
sys.path.insert(0, sys.argv[1])
from constellaration import forward_model
from scripts import p3_worker
actual = p3_worker._runtime_provenance(p3_worker._evaluation_settings("p3"))
print(json.dumps(actual))
"""
    measured = []
    for package_parent in (checkout / "src", installed):
        process = subprocess.run(
            [sys.executable, "-c", inspect_code, str(package_parent)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        measured.append(json.loads(process.stdout.splitlines()[-1]))
    checkout_actual, installed_actual = measured
    assert checkout_actual["constellaration"]["git_sha"] is not None
    assert installed_actual["constellaration"]["git_sha"] is None
    assert (
        checkout_actual["constellaration"]["source_sha256"]
        == installed_actual["constellaration"]["source_sha256"]
    )
    assert (
        checkout_actual["solver_compatibility_key"]
        == installed_actual["solver_compatibility_key"]
    )
    db_path = _provenance_db(tmp_path, checkout_actual)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        experiment = conn.execute("SELECT * FROM experiments").fetchone()
    verified = p3_worker._verify_runtime_provenance(experiment, installed_actual)
    assert (
        verified["archive_compatibility_key"]
        == checkout_actual["solver_compatibility_key"]
    )
