"""CLI smoke checks for harness.governor."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from unittest.mock import patch

import pytest

from harness.decision_client import RateLimitedDecisionClient
from harness.governor import _bind_design_policy, _configure_logging, main


def test_governor_module_help_outputs_usage() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "harness.governor", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    for flag in (
        "--problem",
        "--decision-client",
        "--decision-reasoning-effort",
        "--llm-log-mode",
        "--activity-trace",
        "--max-cycles",
        "--max-turns",
        "--prior-runs-glob",
        "--prior-channel",
        "--parallel-lineages-k",
        "--leaf-timeout-sec",
        "--llm-max-concurrency",
        "--alm-refine",
        "--max-candidates-per-lineage",
        "--p1-search-policy",
        "--eval-timeout-sec",
    ):
        assert flag in result.stdout


def test_parallel_lineage_cli_flags_reject_invalid_values(tmp_path) -> None:
    base_args = [
        sys.executable,
        "-m",
        "harness.governor",
        "--problem",
        "p1",
        "--db",
        str(tmp_path / "world.sqlite"),
        "--experiment-id",
        "1",
        "--run-dir",
        str(tmp_path / "run"),
    ]
    cases = (
        ("--parallel-lineages-k", "0", "must be positive"),
        ("--leaf-timeout-sec", "0", "must be positive and finite"),
        ("--leaf-timeout-sec", "nan", "must be positive and finite"),
        ("--leaf-timeout-sec", "inf", "must be positive and finite"),
        ("--leaf-timeout-sec", "1e309", "must be positive and finite"),
        ("--eval-timeout-sec", "0", "must be positive and finite"),
        ("--eval-timeout-sec", "nan", "must be positive and finite"),
        ("--llm-max-concurrency", "0", "must be positive"),
        ("--workers", "-1", "must be non-negative"),
        ("--max-candidates-per-lineage", "-1", "must be non-negative"),
        ("--max-turns", "0", "must be positive"),
        ("--p1-search-policy", "unknown", "invalid choice"),
    )
    for flag, value, message in cases:
        result = subprocess.run(
            [*base_args, flag, value],
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 2
        assert message in result.stderr
        assert "Traceback" not in result.stderr


def test_parallel_lineage_workers_less_than_k_fails_fast(tmp_path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "harness.governor",
            "--problem",
            "p1",
            "--db",
            str(tmp_path / "world.sqlite"),
            "--experiment-id",
            "1",
            "--run-dir",
            str(tmp_path / "run"),
            "--parallel-lineages-k",
            "4",
            "--workers",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "workers must be 0 or at least --parallel-lineages-k" in result.stderr
    assert "Traceback" not in result.stderr


def test_configure_logging_adds_governor_log_for_llm_mode(tmp_path) -> None:
    run_dir = tmp_path / "run"
    _configure_logging(log_level="INFO", run_dir=run_dir, llm_log_mode="verbose")

    logging.getLogger("harness.decision_client").info("llm log visible")
    for handler in logging.getLogger().handlers:
        handler.flush()

    assert "llm log visible" in (run_dir / "governor.log").read_text()


def test_configure_logging_preserves_existing_handlers(tmp_path, caplog) -> None:
    run_dir = tmp_path / "run"
    caplog.set_level(logging.INFO, logger="harness.decision_client")

    _configure_logging(log_level="INFO", run_dir=run_dir, llm_log_mode="verbose")
    logging.getLogger("harness.decision_client").info("caplog still visible")

    assert "caplog still visible" in caplog.text


def test_main_threads_llm_log_mode_into_config(tmp_path) -> None:
    script_path = tmp_path / "proposal.py"
    script_path.write_text("print('proposal')\n")
    run_dir = tmp_path / "run"
    prior_runs_glob = str(tmp_path / "runs" / "*" / "wm.sqlite")

    with patch("harness.governor.run_governor") as mock_run:
        main(
            [
                "--problem",
                "p3",
                "--db",
                str(tmp_path / "world.sqlite"),
                "--experiment-id",
                "1",
                "--run-dir",
                str(run_dir),
                "--decision-client",
                "file",
                "--decision-file",
                str(script_path),
                "--llm-log-mode",
                "files",
                "--activity-trace",
                "--max-cycles",
                "3",
                "--max-turns",
                "40",
                "--prior-runs-glob",
                prior_runs_glob,
                "--prior-channel",
                "both",
                "--parallel-lineages-k",
                "4",
                "--leaf-timeout-sec",
                "42.5",
                "--llm-max-concurrency",
                "3",
                "--max-candidates-per-lineage",
                "6",
                "--eval-timeout-sec",
                "900",
                "--log-level",
                "WARNING",
            ]
        )

    config = mock_run.call_args.args[0]
    assert config.llm_log_mode == "files"
    assert config.activity_trace is True
    assert config.max_cycles == 3
    assert config.max_turns == 40
    assert config.prior_runs_glob == prior_runs_glob
    assert config.strategy_archive.prior_channel == "both"
    assert config.eval_timeout_sec == 900.0
    assert config.workers == 4
    assert config.strategy_archive.parallel_lineages_k == 4
    assert config.strategy_archive.max_candidates_per_cycle_per_lineage == 6
    assert config.strategy_archive.leaf_timeout_sec == 42.5
    assert config.strategy_archive.llm_max_concurrency == 3
    assert isinstance(config.decision_client, RateLimitedDecisionClient)
    assert config.decision_client.max_concurrent == 3
    assert config.run_dir == run_dir
    assert (run_dir / "governor.log").exists()


def test_main_preserves_workers_zero_for_parallel_lineages(tmp_path) -> None:
    script_path = tmp_path / "proposal.py"
    script_path.write_text("print('proposal')\n")

    with patch("harness.governor.run_governor") as mock_run:
        main(
            [
                "--problem",
                "p1",
                "--db",
                str(tmp_path / "world.sqlite"),
                "--experiment-id",
                "1",
                "--run-dir",
                str(tmp_path / "run"),
                "--decision-client",
                "file",
                "--decision-file",
                str(script_path),
                "--parallel-lineages-k",
                "4",
                "--workers",
                "0",
            ]
        )

    config = mock_run.call_args.args[0]
    assert config.workers == 0
    assert config.strategy_archive.parallel_lineages_k == 4


@pytest.mark.parametrize(
    "policy",
    [
        "archive",
        "archive-no-ancestry",
        "candidate",
        "candidate-ancestry",
        "candidate-ancestry-physics",
        "candidate-no-surprise",
    ],
)
def test_main_threads_p1_search_arm_and_explicit_single_cap(tmp_path, policy) -> None:
    decision_file = tmp_path / "decision.txt"
    decision_file.write_text('```tool_call\n{"name":"done","args":{}}\n```')
    with patch("harness.governor.run_governor") as run:
        main(
            [
                "--problem",
                "p1",
                "--db",
                str(tmp_path / "world.sqlite"),
                "--experiment-id",
                "1",
                "--run-dir",
                str(tmp_path / "run"),
                "--decision-client",
                "file",
                "--decision-file",
                str(decision_file),
                "--p1-search-policy",
                policy,
                "--max-candidates-per-lineage",
                "1",
            ]
        )
    config = run.call_args.args[0]
    assert config.strategy_archive.p1_search_policy == policy
    assert config.strategy_archive.max_candidates_per_cycle_per_lineage == 1
    assert config.single_lineage_candidate_cap == 1


@pytest.mark.parametrize(
    ("problem", "saved", "expected"),
    [
        ("p1", {}, "candidate-ancestry"),
        ("p1", {"p1_search_policy": "archive"}, "archive"),
        (
            "p1",
            {"parent_trial": {"policy": "candidate-ancestry-physics"}},
            "candidate-ancestry-physics",
        ),
        (
            "p1",
            {"parent_trial": {"policy": "candidate-no-surprise-serial"}},
            "candidate-no-surprise",
        ),
        ("p2", {}, "archive"),
        ("p3", {}, "archive"),
    ],
)
def test_omitted_policy_resolves_at_launch(
    tmp_path, harness_db, problem, saved, expected
) -> None:
    harness_db.execute("UPDATE experiments SET config_json=?", (json.dumps(saved),))
    harness_db.commit()
    decision_file = tmp_path / "decision.txt"
    decision_file.write_text('```tool_call\n{"name":"done","args":{}}\n```')
    with patch("harness.governor.run_governor") as run:
        main(
            [
                "--problem",
                problem,
                "--db",
                str(tmp_path / "world.sqlite"),
                "--experiment-id",
                "1",
                "--run-dir",
                str(tmp_path / "run"),
                "--decision-client",
                "file",
                "--decision-file",
                str(decision_file),
            ]
        )
    config = _bind_design_policy(harness_db, run.call_args.args[0])
    assert config.strategy_archive.p1_search_policy == expected
    stored = json.loads(
        harness_db.execute("SELECT config_json FROM experiments").fetchone()[0]
    )
    if problem == "p1" and "parent_trial" not in saved:
        assert stored["p1_search_policy"] == expected
    else:
        assert stored == saved
    assert config.strategy_archive.max_candidates_per_cycle_per_lineage == 8
    assert config.single_lineage_candidate_cap is None


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (["--problem", "p2"], "require --problem p1"),
        (["--max-candidates-per-lineage", "0"], "require a positive candidate cap"),
    ],
)
def test_candidate_arm_invalid_combination_fails_before_launch(
    tmp_path, capsys, extra_args, message
):
    with patch("harness.governor.run_governor") as run:
        with pytest.raises(SystemExit) as exc:
            main(
                [
                    "--problem",
                    "p1",
                    "--db",
                    str(tmp_path / "world.sqlite"),
                    "--experiment-id",
                    "1",
                    "--run-dir",
                    str(tmp_path / "run"),
                    "--p1-search-policy",
                    "candidate",
                    *extra_args,
                ]
            )
    assert exc.value.code == 2
    assert not run.called
    assert message in capsys.readouterr().err


def test_main_threads_alm_refine_toggle_into_config(tmp_path) -> None:
    script_path = tmp_path / "proposal.py"
    script_path.write_text("print('proposal')\n")

    def _config_for(extra: list[str]):
        with patch("harness.governor.run_governor") as mock_run:
            main(
                [
                    "--problem",
                    "p1",
                    "--db",
                    str(tmp_path / "world.sqlite"),
                    "--experiment-id",
                    "1",
                    "--run-dir",
                    str(tmp_path / "run"),
                    "--decision-client",
                    "file",
                    "--decision-file",
                    str(script_path),
                    *extra,
                ]
            )
        return mock_run.call_args.args[0]

    # Default is the experiment arm: the tool is registered.
    assert _config_for([]).strategy_archive.alm_refine_enabled is True
    # 'off' is the clean control arm: the tool is hidden and rejected.
    assert (
        _config_for(["--alm-refine", "off"]).strategy_archive.alm_refine_enabled
        is False
    )


def test_main_accepts_official_reasoning_effort_values(tmp_path) -> None:
    run_dir = tmp_path / "run"

    with (
        patch("harness.governor.OpenAICodexClient") as mock_client,
        patch("harness.governor.run_governor"),
    ):
        main(
            [
                "--problem",
                "p3",
                "--db",
                str(tmp_path / "world.sqlite"),
                "--experiment-id",
                "1",
                "--run-dir",
                str(run_dir),
                "--decision-client",
                "openai-codex",
                "--decision-reasoning-effort",
                "minimal",
            ]
        )

    assert mock_client.call_args.kwargs["reasoning_effort"] == "minimal"


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--conductor", "fugu"),
        ("--conductor", "algorithmic"),
        ("--conductor-client", "file"),
        ("--conductor-model", "fugu-test"),
        ("--conductor-decision-file", "conductor.json"),
    ],
)
def test_retired_conductor_flags_fail_before_launch(tmp_path, capsys, flag, value):
    with patch("harness.governor.run_governor") as run:
        with pytest.raises(SystemExit) as exc:
            main(
                [
                    "--problem",
                    "p1",
                    "--db",
                    str(tmp_path / "world.sqlite"),
                    "--experiment-id",
                    "1",
                    "--run-dir",
                    str(tmp_path / "run"),
                    flag,
                    value,
                ]
            )
    assert exc.value.code == 2
    assert not run.called
    assert f"unrecognized arguments: {flag} {value}" in capsys.readouterr().err
