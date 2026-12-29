from __future__ import annotations

import json
import sqlite3

import pytest
from test_p1_parent_trial import (
    _fake_cycle,
    _prepare_args,
    _prepared_with_seed_metrics,
    _stub_seed_source_verification,
)

from scripts import p1_parent_trial as trial


@pytest.fixture(autouse=True)
def verified_synthetic_seeds(monkeypatch):
    _stub_seed_source_verification.__wrapped__(monkeypatch)


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("objective", float("inf")),
        ("objective", float("-inf")),
        ("objective", float("nan")),
        ("objective", None),
        ("feasibility", float("inf")),
        ("feasibility", float("-inf")),
        ("feasibility", "invalid"),
    ],
)
def test_invalid_persisted_measurement_is_counted_and_excludes_comparison(
    tmp_path, monkeypatch, historical, field, value
):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, generated_attempts=2
    )
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    trial.run_arm(output, "archive")
    arm = manifest["arms"]["archive"]
    with sqlite3.connect(arm["db_path"]) as conn:
        candidate_id, metrics_id = conn.execute(
            "SELECT candidates.id, metrics.id FROM candidates "
            "JOIN metrics ON metrics.candidate_id = candidates.id "
            "WHERE cycle_id >= 0 AND status LIKE 'done:%' ORDER BY candidates.id "
            "LIMIT 1"
        ).fetchone()
        # SQLite persists NaN as NULL, so this also covers that legacy encoding.
        conn.execute(
            f"UPDATE metrics SET {field} = ? WHERE candidate_id = ?",
            (value, candidate_id),
        )
    if historical:
        manifest = {**manifest, "schema_version": "legacy"}

    report = trial.summarize_arm(output, "archive", manifest)
    group = report["generated"]
    assert group["attempts"] == 2
    assert group["numerical_failures"] == 1
    assert (
        group["solver_failures"]
        + group["numerical_failures"]
        + group["valid_infeasible"]
        + group["feasible_attempts"]
    ) == group["attempts"]
    assert group["worker_wall_seconds"] == 2.0
    assert report["actual_committed_attempts"] == 4
    assert not report["comparable"]
    assert "invalid numeric measurements" in report["censor_reasons"]
    assert report["invalid_numeric_measurements"] == [
        {"candidate_id": candidate_id, "metrics_id": metrics_id, "fields": [field]}
    ]
    if not historical:
        assert report["budget_status"] == "verified"
        persisted = json.loads((output / "archive" / "metrics.json").read_text())
        assert persisted["generated"]["numerical_failures"] == 1
        proposals = [
            json.loads(line)
            for line in (output / "archive" / "proposals.jsonl")
            .read_text()
            .splitlines()
        ]
        invalid = next(row for row in proposals if row["candidate_id"] == candidate_id)
        assert invalid["numerical_failure"]
        assert not invalid["is_feasible"]


def test_driver_time_includes_persisted_seed_and_governor_invocations(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, generated_attempts=2
    )
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    arm = trial.run_arm(output, "archive")
    arm["seed_invocations"] = [
        {"elapsed_seconds": 2.0, "state": "finished"},
        {"elapsed_seconds": 3.0, "state": "finished"},
    ]
    for invocation in arm["invocations"]:
        invocation["elapsed_seconds"] = 7.0
    trial._write_json(output / "archive" / "arm.json", arm)

    report = trial.summarize_arm(output, "archive", manifest)
    assert report["driver_wall_seconds"] == 5.0 + 7.0 * len(arm["invocations"])

    del arm["seed_invocations"]
    trial._write_json(output / "archive" / "arm.json", arm)
    report = trial.summarize_arm(output, "archive", manifest)
    assert report["driver_wall_seconds"] == 7.0 * len(arm["invocations"])


def test_worker_reported_numerical_failure_counts_as_its_own_attempt(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, generated_attempts=1
    )
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    trial.run_arm(output, "archive")
    arm = manifest["arms"]["archive"]
    with sqlite3.connect(arm["db_path"]) as conn:
        candidate_id, raw_json = conn.execute(
            "SELECT candidates.id, raw_json FROM candidates JOIN metrics "
            "ON candidates.id = metrics.candidate_id WHERE cycle_id >= 0"
        ).fetchone()
        raw = json.loads(raw_json)
        raw.update(
            error="Nonfinite P1 measurement: objective",
            invalid_numeric_fields=["objective"],
        )
        conn.execute(
            "UPDATE metrics SET raw_json = ?, objective = NULL, is_feasible = 0 "
            "WHERE candidate_id = ?",
            (json.dumps(raw), candidate_id),
        )
        conn.execute(
            "UPDATE candidates SET status = 'failed:fixture' WHERE id = ?",
            (candidate_id,),
        )
    report = trial.summarize_arm(output, "archive", manifest)
    assert report["generated"]["attempts"] == 1
    assert report["generated"]["numerical_failures"] == 1
    assert report["generated"]["solver_failures"] == 0
    assert not report["comparable"]


@pytest.mark.parametrize(
    "field", ["aspect_ratio", "average_triangularity", "iota_edge", "max_elongation"]
)
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), None])
def test_report_rejects_invalid_raw_p1_constraints(tmp_path, monkeypatch, field, value):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, generated_attempts=2
    )
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    trial.run_arm(output, "archive")
    with sqlite3.connect(manifest["arms"]["archive"]["db_path"]) as conn:
        candidate_id, raw_json = conn.execute(
            "SELECT c.id, m.raw_json FROM candidates c JOIN metrics m ON m.candidate_id=c.id WHERE c.cycle_id >= 0 AND c.status LIKE 'done:%'"
        ).fetchone()
        raw = json.loads(raw_json)
        raw["metrics"][field] = value
        conn.execute(
            "UPDATE metrics SET raw_json=? WHERE candidate_id=?",
            (json.dumps(raw), candidate_id),
        )
    report = trial.summarize_arm(output, "archive", manifest)
    assert not report["comparable"]
    assert report["generated"]["feasible_attempts"] == 0
    assert report["generated"]["numerical_failures"] == 1
    assert report["invalid_numeric_measurements"][0]["fields"] == [f"metrics.{field}"]


@pytest.mark.parametrize("state", ["timed_out", "interrupted", "aborted_by_stop"])
def test_report_disqualifies_saved_failed_seed_receipts(tmp_path, monkeypatch, state):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, generated_attempts=1
    )
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    arm = trial.run_arm(output, "archive")
    seed_id = arm["seed_candidate_ids"][0]
    arm["seed_invocations"] = [
        {
            "state": "finished",
            "eval_state": state,
            "returncode": -9,
            "candidate_ids": [seed_id],
        },
        {
            "state": "finished",
            "eval_state": "completed",
            "returncode": 0,
            "candidate_ids": [seed_id],
        },
    ]
    trial._write_json(output / "archive/arm.json", arm)
    report = trial.summarize_arm(output, "archive", manifest)
    assert not report["comparable"]
    assert report["budget_status"] == "unverified"
    assert (
        trial._seed_failure_reason(arm["seed_invocations"][0], [seed_id])
        in report["censor_reasons"]
    )


def test_recovered_cycle_reports_unknown_driver_duration(tmp_path, monkeypatch):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, generated_attempts=1
    )

    def finish_then_lose_driver(command, *, log, seed):
        _fake_cycle(command, log=log, seed=seed)
        raise InterruptedError("driver lost before timing checkpoint")

    monkeypatch.setattr(trial, "_run_command", finish_then_lose_driver)
    with pytest.raises(InterruptedError):
        trial.run_arm(output, "archive")
    arm = trial.run_arm(output, "archive")
    assert arm["invocations"][-1]["state"] == "recovered"
    report = trial.summarize_arm(output, "archive", manifest)
    assert report["driver_wall_seconds"] is None
    assert report["driver_wall_seconds_lower_bound"] == 0
    assert report["driver_timing_complete"] is False


def test_surprise_report_uses_arm_strategies_in_current_and_saved_snapshots(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, generated_attempts=1
    )
    policy = "candidate-no-surprise"
    arm = manifest["arms"][policy]
    with sqlite3.connect(arm["db_path"]) as conn:
        arm_sha = conn.execute(
            "SELECT sha FROM strategies WHERE experiment_id = ? ORDER BY sha LIMIT 1",
            (arm["experiment_id"],),
        ).fetchone()[0]
        conn.execute(
            "UPDATE strategies SET surprise_ema = 0.25 WHERE sha = ?", (arm_sha,)
        )
        for problem in ("p1", "p2"):
            foreign_id = conn.execute(
                "INSERT INTO experiments (started_at, config_json, git_sha, constellaration_sha) "
                "VALUES ('now', ?, 'root', 'runtime:common')",
                (json.dumps({"problem": problem}),),
            ).lastrowid
            conn.execute(
                "INSERT INTO strategies (sha, experiment_id, summary, kind, provenance, "
                "surprise_ema, visits, created_at) "
                "VALUES (?, ?, 'foreign', 'novel', 'agent_authored', 0.75, 3, 'now')",
                (f"{problem}-foreign", foreign_id),
            )
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    checkpoint = trial.run_arm(output, policy)
    signals = checkpoint["invocations"][0]["strategy_signals_after"]
    assert arm_sha in {row["sha"] for row in signals}
    assert {"p1-foreign", "p2-foreign"}.isdisjoint(row["sha"] for row in signals)

    # Existing checkpoints collected all strategies. Reports scope them on read.
    checkpoint["invocations"][0]["strategy_signals_after"] = [
        *signals,
        {"sha": "p2-foreign", "surprise_ema": 0.75, "visits": 3},
    ]
    trial._write_json(output / policy / "arm.json", checkpoint)
    report = trial.summarize_arm(output, policy, manifest)
    assert report["comparable"]
    exposure = report["surprise_exposure"]
    assert exposure["computed_signals"] == 0
    assert [row["sha"] for row in exposure["nonzero_strategy_signals"]] == [arm_sha]
    assert report["surprise_signal_snapshots"][0]["signals"] == signals


def test_nonpositive_turn_limit_fails_before_preparing_arms(tmp_path):
    args = _prepare_args(tmp_path)
    args.max_turns = 0
    with pytest.raises(ValueError, match="max-turns.*positive"):
        trial.prepare_trial(args)
    assert not args.output.exists()


def test_saved_nonpositive_turn_limit_fails_before_evaluating_seeds(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    manifest["common"]["max_turns"] = 0
    trial._write_json(output / trial.MANIFEST_NAME, manifest)
    with pytest.raises(ValueError, match="max-turns.*positive"):
        trial.run_arm(output, "archive")
    assert not (output / "archive/arm.json").exists()
