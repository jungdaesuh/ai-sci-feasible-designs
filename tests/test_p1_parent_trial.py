from __future__ import annotations

import fcntl
import hashlib
import json
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from ai_scientist.memory.schema import init_db
from ai_scientist.p3_enqueue import sanitize_qualified_boundary
from harness.conductor import LineageDirective, record_conductor_decision
from harness.process_registry import (
    ProcessRegistry,
    live_registered_pids,
    wait_for_child_exit,
)
from harness.strategy_selection import NOVEL_LINEAGE_TOKEN
from scripts import p1_parent_trial as trial
from scripts import p1_trial_inputs
from scripts.p1_trial_inputs import (
    _SOURCE_MANIFEST_SHA256,
    _TRAIN_ORDINALS_SHA256,
    ISOLATED_SEED_VERIFICATION,
    hf_source,
)


def _prepare_args(
    tmp_path: Path, *, lineages=1, generated_attempts=5, max_cycles=20, max_turns=8
):
    seeds = []
    for index in range(2):
        path = tmp_path / f"source_{index}.json"
        path.write_text(
            json.dumps(
                {
                    "r_cos": [[1.0], [0.1 + index * 0.01]],
                    "z_sin": [[0.0], [0.1]],
                    "n_field_periods": 3,
                    "is_stellarator_symmetric": True,
                }
            )
        )
        seeds.append(path)
    receipt = tmp_path / "seed_provenance.json"
    receipt.write_text(
        json.dumps([hashlib.sha256(path.read_bytes()).hexdigest() for path in seeds])
    )
    return trial._parser().parse_args(
        [
            "prepare",
            "--output",
            str(tmp_path / "trial"),
            "--seed-boundary",
            str(seeds[0]),
            "--seed-boundary",
            str(seeds[1]),
            "--seed-provenance",
            str(receipt),
            "--parallel-lineages-k",
            str(lineages),
            "--generated-attempts",
            str(generated_attempts),
            "--max-cycles",
            str(max_cycles),
            "--max-turns",
            str(max_turns),
            "--decision-model",
            "fixture-model",
        ]
    )


@pytest.fixture(autouse=True)
def _stub_seed_source_verification(monkeypatch):
    def verify(paths, receipt_path, **_options):
        raw_receipt = receipt_path.read_bytes()
        expected = json.loads(raw_receipt)
        sources = []
        for path, expected_hash in zip(paths, expected, strict=True):
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected_hash:
                raise ValueError("unverified seed source")
            boundary = sanitize_qualified_boundary(json.loads(raw))
            sources.append(
                {
                    "source_sha256": expected_hash,
                    "design_hash": trial.hash_payload(boundary),
                    "origin": {"kind": "fixture"},
                }
            )
        return {
            "receipt_sha256": hashlib.sha256(raw_receipt).hexdigest(),
            "seeds": sources,
        }

    monkeypatch.setattr(trial, "validate_trial_seeds", verify)


def _fake_initialize(command, *, log, seed):
    assert command[1:3] == ["-m", "scripts.p3_init_run"]
    db_path = Path(command[command.index("--db") + 1])
    run_dir = Path(command[command.index("--run-root") + 1]) / "fixture_run"
    run_dir.mkdir(parents=True)
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO experiments "
            "(started_at, config_json, git_sha, constellaration_sha) "
            "VALUES (?, ?, 'root', 'runtime:common')",
            ("now", json.dumps({"run_dir": str(run_dir), "problem": "p1"})),
        )
    return 0


def test_prepare_creates_three_independent_identical_tagged_seed_queues(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    manifest = trial.prepare_trial(_prepare_args(tmp_path))
    arm_boundaries = []
    for arm in manifest["arms"].values():
        with sqlite3.connect(arm["db_path"]) as conn:
            rows = conn.execute(
                "SELECT params_json, operator_family, status "
                "FROM candidates ORDER BY id"
            ).fetchall()
            assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 0
            tags = {row[0] for row in conn.execute("SELECT sha FROM strategies")}
        assert len(rows) == 2
        assert all(row[1] in tags and row[2] == "pending" for row in rows)
        arm_boundaries.append([row[0] for row in rows])
    assert arm_boundaries[0] == arm_boundaries[1] == arm_boundaries[2]
    assert manifest["common"]["total_attempts"] == 7
    assert len({arm["db_path"] for arm in manifest["arms"].values()}) == 3


def test_trial_records_broker_default_effort_before_launch(tmp_path, monkeypatch):
    args = _prepare_args(tmp_path)
    args.decision_model = "gpt-6.2-sol"
    monkeypatch.setenv("P1_BROKER_SOCKET", str(tmp_path / "unused.sock"))
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    manifest = trial.prepare_trial(args)
    assert manifest["common"]["decision_reasoning_effort"] == "high"
    # Reading a saved registration must not depend on the reporting environment.
    monkeypatch.delenv("P1_BROKER_SOCKET")
    command = trial._governor_command(
        manifest["common"], manifest["arms"]["archive"], "archive", 0
    )
    assert _arg_value(command, "--decision-reasoning-effort") == "high"


@pytest.mark.parametrize(
    ("client", "model", "effort"),
    [
        ("openai-codex", "gpt-6.2-sol", "low"),
        ("openai-codex", "gpt-6.2-astra", "high"),
        ("sakana-fugu", "fixture", "high"),
    ],
)
def test_prepare_rejects_unsupported_settings_before_initialization(
    tmp_path, monkeypatch, client, model, effort
):
    args = _prepare_args(tmp_path)
    args.decision_client = client
    args.decision_model = model
    args.decision_reasoning_effort = effort
    monkeypatch.setenv("P1_BROKER_SOCKET", str(tmp_path / "unused.sock"))
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    with pytest.raises(ValueError, match="reasoning effort|broker"):
        trial.prepare_trial(args)
    assert not args.output.exists()


def test_new_broker_default_cannot_change_registered_effort_on_resume(
    tmp_path, monkeypatch
):
    args = _prepare_args(tmp_path, generated_attempts=1)
    args.decision_model = "gpt-6.2-sol"
    monkeypatch.delenv("P1_BROKER_SOCKET", raising=False)
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    manifest = trial.prepare_trial(args)
    arm = manifest["arms"]["archive"]
    with sqlite3.connect(arm["db_path"]) as conn:
        for candidate_id in arm["seed_candidate_ids"]:
            _record_attempt(conn, candidate_id)

    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    monkeypatch.setenv("P1_BROKER_SOCKET", str(tmp_path / "unused.sock"))
    with pytest.raises(ValueError, match="reasoning effort differs"):
        trial.run_arm(args.output, "archive")
    assert not trial._database_snapshot(arm)["cycles"]
    monkeypatch.delenv("P1_BROKER_SOCKET")
    assert trial.run_arm(args.output, "archive")["state"] == "complete"


def test_prepare_rejects_identical_seeds_before_creating_output(tmp_path):
    args = _prepare_args(tmp_path)
    args.seed_boundary[1] = args.seed_boundary[0]
    with pytest.raises(ValueError, match="must be distinct"):
        trial.prepare_trial(args)
    assert not args.output.exists()


def test_prepare_resumes_missing_arms_with_original_inputs(tmp_path, monkeypatch):
    args = _prepare_args(tmp_path)
    initialized = []

    def initialize(command, *, log, seed):
        initialized.append(Path(_arg_value(command, "--db")))
        code = _fake_initialize(command, log=log, seed=seed)
        if len(initialized) == 2:
            log.write_text("interrupted initialization")
            return 1
        return code

    monkeypatch.setattr(trial, "_run_command", initialize)
    with pytest.raises(RuntimeError, match="Initialization failed for candidate"):
        trial.prepare_trial(args)
    manifest_path = args.output / trial.MANIFEST_NAME
    partial = json.loads(manifest_path.read_text())

    def database_contents(path):
        with closing(sqlite3.connect(path)) as conn:
            return list(conn.iterdump())

    original_archive = database_contents(initialized[0])
    failed_candidate = database_contents(initialized[1])
    args.generated_attempts += 1
    with pytest.raises(ValueError, match="original trial arguments"):
        trial.prepare_trial(args)
    args.generated_attempts -= 1

    completed = trial.prepare_trial(args)
    assert list(completed["arms"]) == list(trial.ARMS)
    assert completed["arms"]["archive"] == partial["arms"]["archive"]
    assert database_contents(initialized[0]) == original_archive
    assert database_contents(initialized[1]) == failed_candidate
    assert initialized[1].with_name("prepare.log").read_text() == (
        "interrupted initialization"
    )
    assert completed["arms"]["candidate"]["db_path"] == str(initialized[2])
    assert len(initialized) == 4


def _record_attempt(conn, candidate_id, *, objective=3.0, feasible=True, error=None):
    seed, experiment_id, design_hash = conn.execute(
        "SELECT seed, experiment_id, design_hash FROM candidates WHERE id = ?",
        (candidate_id,),
    ).fetchone()
    distance = 0.0 if feasible else 0.5
    raw = {
        "candidate_id": candidate_id,
        "experiment_id": experiment_id,
        "design_hash": design_hash,
        "problem": "p1",
        "meta": {"seed": seed},
        "error": error,
        "wall_seconds": 1.0,
        "runtime_provenance": {
            "archive_compatibility_key": "runtime:common",
            "solver_compatibility_key": "runtime:common",
        },
    }
    if error is None:
        raw.update(
            metrics={
                "max_elongation": objective,
                "aspect_ratio": 3.5,
                "average_triangularity": -0.6,
                "iota_edge": 0.4,
            },
            violations={},
            feasibility=distance,
            is_feasible=feasible,
        )
    conn.execute(
        "INSERT INTO metrics (candidate_id, raw_json, feasibility, objective, "
        "is_feasible, objective_value) VALUES (?, ?, ?, ?, ?, ?)",
        (
            candidate_id,
            json.dumps(raw),
            distance if error is None else float("inf"),
            objective if error is None else None,
            int(feasible and error is None),
            -objective if error is None else None,
        ),
    )
    conn.execute(
        "UPDATE candidates SET status = ? WHERE id = ?",
        ("done:fixture" if error is None else "failed:fixture", candidate_id),
    )


def _prepared_with_seed_metrics(tmp_path, monkeypatch, **prepare_options):
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    args = _prepare_args(tmp_path, **prepare_options)
    manifest = trial.prepare_trial(args)
    for arm in manifest["arms"].values():
        with sqlite3.connect(arm["db_path"]) as conn:
            for candidate_id in arm["seed_candidate_ids"]:
                _record_attempt(conn, candidate_id)
    return args.output, manifest


def _fresh_hf_fixture(monkeypatch):
    verify = trial.validate_trial_seeds

    def verified_hf(paths, receipt, **options):
        provenance = verify(paths, receipt, **options)
        for entry in provenance["seeds"]:
            entry["origin"] = {
                "kind": "hf_train",
                "dataset": hf_source.REPOSITORY,
                "revision": hf_source.REVISION,
                "project_partition": "TRAIN",
            }
        return provenance

    monkeypatch.setattr(trial, "validate_trial_seeds", verified_hf)
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)


def test_fresh_trial_rejects_previously_queued_training_shape(tmp_path, monkeypatch):
    _fresh_hf_fixture(monkeypatch)
    args = _prepare_args(tmp_path, lineages=4)
    history = trial.prepare_trial(args)
    args.output = tmp_path / "fresh_trial"
    args.fresh_hf_history = [Path(history["arms"]["archive"]["db_path"])]
    with pytest.raises(ValueError, match="already occurs in inventoried run history"):
        trial.prepare_trial(args)
    assert not args.output.exists()


def test_fresh_five_arm_trial_matches_physics_budgets_and_worker_limits(
    tmp_path, monkeypatch
):
    _fresh_hf_fixture(monkeypatch)
    history = tmp_path / "history.sqlite"
    init_db(history)
    args = _prepare_args(tmp_path, lineages=4)
    args.fresh_hf_history = [history]
    manifest = trial.prepare_trial(args)
    assert set(manifest["arms"]) == {
        "archive",
        "archive-no-ancestry",
        "candidate",
        "candidate-no-surprise",
        "candidate-no-surprise-serial",
    }
    for arm in manifest["arms"].values():
        with sqlite3.connect(arm["db_path"]) as conn:
            assert conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 2
            assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 0
            for seed_id in arm["seed_candidate_ids"]:
                _record_attempt(conn, seed_id)

    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    for name in manifest["arms"]:
        arm = trial.run_arm(args.output, name)
        assert arm["state"] == "complete", arm.get("control_issues", arm.get("reason"))
        assert len(arm["invocations"]) == (5 if name.endswith("-serial") else 2)
    report = trial.summarize_trial(args.output)
    assert report["comparable"], {
        name: entry["censor_reasons"] for name, entry in report["arms"].items()
    }
    assert all(entry["comparable"] for entry in report["feature_comparisons"].values())
    assert {entry["solver_workers"] for entry in report["arms"].values()} == {4}
    assert {
        entry["actual_committed_attempts"] for entry in report["arms"].values()
    } == {7}
    assert (
        len(report["arms"]["candidate"]["surprise_exposure"]["matched_parent_choices"])
        == 5
    )
    assert str(history) not in json.dumps(manifest["common"]["fresh_hf_history"])


def test_model_usage_marks_missing_tokens_as_unobserved():
    logs = [
        "Codex leaf_0_cycle_0000 done model=m latency_ms=1 chars=20 total_tokens=170\n",
        "Codex guide_feasibility done model=m latency_ms=1 chars=4 total_tokens=None\n",
        "Sakana guide_feasibility done model=m latency_ms=1 tool_calls=0 total_tokens=23\n",
    ]
    usage = trial._model_usage(logs)
    assert usage["logged_completed_calls"] == 3
    assert usage["completed_calls_with_token_usage"] == 2
    assert usage["observed_total_tokens_lower_bound"] == 193
    assert usage["by_label"]["guide_feasibility"] == {
        "completed": 2,
        "with_tokens": 1,
        "tokens": 23,
    }


def test_surprise_reports_changed_active_assignment_and_which_parent_was_used():
    decisions = [
        {
            "cycle_id": 2,
            "chosen_plan_json": json.dumps([{}, {"parent_design_hash": "selected"}]),
            "shadow_plan_json": json.dumps([{}, {"parent_design_hash": "control"}]),
        }
    ]
    audits = [{"cycle_id": 2, "lineages": [{"lineage_id": 1}]}]
    generated = [
        {
            "cycle_id": 2,
            "lineage_id": 1,
            "candidate_id": 17,
            "assigned_parent_used": True,
        }
    ]
    assert trial._surprise_parent_choices(decisions, audits, generated) == [
        {
            "cycle_id": 2,
            "lineage_id": 1,
            "assigned_parent_design_hash": "selected",
            "surprise_off_parent_design_hash": "control",
            "assignment_changed": True,
            "candidate_id": 17,
            "assigned_parent_used": True,
        }
    ]


def _arg_value(command, flag):
    return command[command.index(flag) + 1]


def _tool_result(turn, index, *, ok=True, payload=None):
    result = json.dumps({"ok": ok, "payload": {} if payload is None else payload})
    return {
        "role": "user",
        "content": f"```tool_result[c-{turn}-{index}]\n{result}\n```",
    }


def _tool_call(name, **args):
    return "```tool_call\n" + json.dumps({"name": name, "args": args}) + "\n```"


def _fake_cycle(command, *, log, seed, record_signal_shadow=False, capped_leaf=None):
    assert command[1:3] == ["-m", "harness.governor"]
    assert "--conductor" not in command
    lineage_count = int(_arg_value(command, "--parallel-lineages-k"))
    cap = int(_arg_value(command, "--max-promoted-per-cycle"))
    model = _arg_value(command, "--decision-model")
    assert int(_arg_value(command, "--workers")) >= lineage_count
    for flag, value in {
        "--max-candidates-per-lineage": "1",
        "--alm-refine": "off",
        "--allowed-field-periods": "3",
        "--eval-probe": "off",
        "--llm-log-mode": "files",
        "--reclaim-after-sec": "0",
    }.items():
        assert _arg_value(command, flag) == value
    assert "--qualified-design-inputs" in command
    cycle_id = int(_arg_value(command, "--max-cycles")) - 1
    active_ids = list(range(lineage_count))
    if "--bounded-proposal-width" in command:
        active_ids = sorted(
            (cycle_id + offset) % lineage_count
            for offset in range(min(cap, lineage_count))
        )
    db = _arg_value(command, "--db")
    run_dir = Path(_arg_value(command, "--run-dir"))
    records_dir = run_dir / "qualified_proposals"
    records_dir.mkdir(exist_ok=True)
    observation = "observation"
    sessions = []
    promoted_count = cap - (capped_leaf in active_ids)
    with sqlite3.connect(db) as conn:
        parent_hash, parent_boundary = conn.execute(
            "SELECT design_hash, params_json FROM candidates WHERE cycle_id=-2"
        ).fetchone()
        if lineage_count > 1:
            is_ancestry = _arg_value(command, "--p1-search-policy") in (
                "candidate-ancestry",
                "candidate-ancestry-physics",
            )
            plan = tuple(
                LineageDirective(
                    f"fixture:{lid}" if is_ancestry else f"{NOVEL_LINEAGE_TOKEN}:{lid}",
                    3,
                    "exploit" if is_ancestry else "novel",
                    parent_design_hash=parent_hash if is_ancestry else None,
                )
                for lid in range(lineage_count)
            )
            shadow = (
                tuple(
                    LineageDirective(f"{NOVEL_LINEAGE_TOKEN}:{lid}", 3, "novel")
                    for lid in range(lineage_count)
                )
                if is_ancestry
                else None
            )
            signal = None
            if is_ancestry and record_signal_shadow:
                other_parent = conn.execute(
                    "SELECT design_hash FROM candidates WHERE cycle_id=-1"
                ).fetchone()[0]
                signal = tuple(
                    LineageDirective(
                        f"fixture:{lid}",
                        3,
                        "exploit",
                        parent_design_hash=other_parent,
                    )
                    for lid in range(lineage_count)
                )
            record_conductor_decision(
                conn,
                cycle_id=cycle_id,
                experiment_id=1,
                plan=plan,
                shadow_plan=shadow,
                signal_shadow_plan=signal,
                latency_ms=1,
            )
            observation = json.dumps(
                [
                    {
                        "lineage_id": lid,
                        "error_type": "max_turns_no_output"
                        if lid == capped_leaf
                        else None,
                        "stop_run": False,
                        "retryable_transient": False,
                        "turn_count": 1,
                    }
                    for lid in active_ids
                ]
            )
        failures = 0
        for lid in active_ids:
            if lid == capped_leaf:
                sessions.append(
                    (
                        lid,
                        _tool_call(
                            "run_python",
                            code="raise ValueError('fixture geometry error')",
                            parent_design_hashes=[parent_hash],
                        ),
                        _tool_result(
                            0,
                            0,
                            ok=False,
                            payload={
                                "error": "sandbox error: SandboxExecutionError: fixture"
                            },
                        ),
                    )
                )
                continue
            boundary = json.loads(parent_boundary)
            coefficient = 0.06 + (cycle_id * lineage_count + lid) / 10000
            boundary["r_cos"][1][0] = coefficient
            design_hash = trial.hash_payload(boundary)
            source = (
                "from harness.proposal_helpers import load_design_parent, "
                "write_candidate\n"
                f"sha = {parent_hash!r}\n"
                "boundary = load_design_parent(sha)\n"
                f'boundary["r_cos"][1][0] = {coefficient!r}\n'
                'write_candidate("candidate_0.json", boundary, '
                "parent_design_hashes=[sha])\n"
            )
            record = {
                "experiment_id": 1,
                "problem": "p1",
                "source": source,
                "parent_inputs": [parent_hash],
                "outputs": [
                    {
                        "design_hash": design_hash,
                        "source_file": "candidate_0.json",
                        "operator_family": None,
                        "parent_design_hashes": [parent_hash],
                    }
                ],
            }
            record_name = f"{trial.hash_payload(record)}.json"
            (records_dir / record_name).write_text(json.dumps(record))
            sessions.append(
                (
                    lid,
                    _tool_call(
                        "run_python", code=source, parent_design_hashes=[parent_hash]
                    )
                    + "\n"
                    + _tool_call("done", reason="batch"),
                    _tool_result(
                        0,
                        0,
                        payload={
                            "source_record": f"qualified_proposals/{record_name}",
                            "candidates_written": ["candidate_0.json"],
                        },
                    ),
                )
            )
            if active_ids.index(lid) >= cap:
                continue
            cursor = conn.execute(
                "INSERT INTO candidates (experiment_id, problem, params_json, seed, "
                "status, design_hash, cycle_id, lineage_id, model_route, "
                "lineage_parent_hashes_json) "
                "VALUES (1, 'p1', ?, ?, 'pending', ?, ?, ?, ?, ?)",
                (
                    json.dumps(boundary),
                    cycle_id,
                    design_hash,
                    cycle_id,
                    lid,
                    f"harness/{model}/{cycle_id}",
                    json.dumps([parent_hash]),
                ),
            )
            error = "fixture failure" if cycle_id == 0 and lid == 0 else None
            failures += bool(error)
            _record_attempt(
                conn, cursor.lastrowid, objective=2.5 - cycle_id * 0.1, error=error
            )
        conn.execute(
            "INSERT INTO harness_cycles (cycle_id, experiment_id, snapshot_hash, "
            "candidate_count, inserted, skipped, evaluated_count, "
            "feasible_count_cycle, failed_count_cycle, eval_probe_count, "
            "directive_deviation, stop_decision, observation, harness_version, "
            "created_at, model, eval_state, attribution_completed, error_type) "
            "VALUES (?, 1, 'snapshot', ?, ?, ?, ?, ?, ?, 0, NULL, 0, ?, "
            "'fixture', 'now', ?, 'completed', 1, ?)",
            (
                cycle_id,
                len(active_ids) - (capped_leaf in active_ids),
                promoted_count,
                len(active_ids) - cap,
                promoted_count - failures,
                promoted_count - failures,
                failures,
                observation,
                model,
                "partial_parallel_leaves_failed" if capped_leaf is not None else None,
            ),
        )
    (run_dir / "sessions").mkdir(exist_ok=True)
    (run_dir / "llm").mkdir(exist_ok=True)
    initial = [{"role": "system", "content": "fixture"}]
    for index, message, generated_result in sessions:
        lid = None if lineage_count == 1 else index
        suffix = "" if lid is None else f"_l{lid}"
        label = (
            f"invoke_cycle_{cycle_id:04d}"
            if lid is None
            else f"leaf_{lid}_cycle_{cycle_id:04d}"
        )
        session = {
            "cycle_id": cycle_id,
            "lineage_id": lid,
            "messages": initial
            + [{"role": "assistant", "content": message}, generated_result],
            "turn_count": 1,
        }
        if index == capped_leaf:
            session.update(
                error_type="max_turns_no_output", candidates_written=[], stop_run=False
            )
        else:
            session["messages"].append(_tool_result(0, 1))
        (
            run_dir / "sessions" / f"cycle_{cycle_id:04d}{suffix}_session.json"
        ).write_text(json.dumps(session))
        request = {"label": label, "model": model, "input": initial}
        if "--decision-reasoning-effort" in command:
            request["reasoning_effort"] = _arg_value(
                command, "--decision-reasoning-effort"
            )
        (run_dir / "llm" / f"invoke_0001_{label}_request.json").write_text(
            json.dumps(request)
        )
        (run_dir / "llm" / f"invoke_0001_{label}_response.txt").write_text(message)
    return 0


def test_run_arm_spends_exact_budget_including_failure_and_resumes_without_replay(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    completed = trial.run_arm(output, "archive")
    assert completed["state"] == "complete"
    assert len(completed["invocations"]) == 5
    with sqlite3.connect(completed["db_path"]) as conn:
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 7
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM candidates WHERE status LIKE 'failed:%'"
            ).fetchone()[0]
            == 1
        )
        seed_visits = conn.execute(
            "SELECT visits FROM strategies ORDER BY sha"
        ).fetchall()
        assert seed_visits == [(1,), (1,)]
    resumed = trial.run_arm(output, "archive")
    assert len(resumed["invocations"]) == 5
    with sqlite3.connect(resumed["db_path"]) as conn:
        assert (
            conn.execute("SELECT visits FROM strategies ORDER BY sha").fetchall()
            == seed_visits
        )
    # A second policy has independent state; completing one arm never changes it.
    with sqlite3.connect(manifest["arms"]["candidate"]["db_path"]) as conn:
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 2


def test_run_arm_refuses_running_seed_and_missing_tool_evidence(tmp_path, monkeypatch):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    arm = manifest["arms"]["archive"]
    with sqlite3.connect(arm["db_path"]) as conn:
        conn.execute(
            "DELETE FROM metrics WHERE candidate_id = ?",
            (arm["seed_candidate_ids"][0],),
        )
        conn.execute(
            "UPDATE candidates SET status='running:fixture' WHERE id = ?",
            (arm["seed_candidate_ids"][0],),
        )
    with pytest.raises(RuntimeError, match="unmeasured"):
        trial.run_arm(output, "archive")
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    command = trial._governor_command(
        manifest["common"], manifest["arms"]["candidate"], "candidate", 0
    )
    _fake_cycle(command, log=tmp_path / "unused", seed=1)
    session = (
        Path(manifest["arms"]["candidate"]["run_dir"])
        / "sessions/cycle_0000_session.json"
    )
    session.unlink()
    censored = trial.run_arm(output, "candidate")
    assert censored["state"] == "censored"
    assert censored["reason"] == "unverified tool source budget"


@pytest.mark.parametrize(
    "source",
    [
        "from constellaration import problems\n"
        "problems.GeometricallyOptimizedStellarator().evaluate(boundary)",
        "import vmecpp\nvmecpp.run(x)",
        "f = callbacks[0]\nf()",
        "import mystery\nmystery.work()",
    ],
)
def test_source_audit_rejects_unbounded_physics_or_unknown_calls(source):
    assert trial.audit_python_source(source)


def test_source_audit_accepts_geometry_helpers_and_array_edits():
    source = """import json
import numpy as np
from pathlib import Path
from harness.proposal_helpers import scale_abs_n, write_candidate
boundary = json.loads(Path("parents/seed.json").read_text())
values = np.asarray(boundary["r_cos"]).copy()
values[1, 0] *= 1.01
boundary["r_cos"] = values.tolist()
write_candidate("candidate_0.json", scale_abs_n(boundary, 1, 0.99))
"""
    assert trial.audit_python_source(source) == []


def test_summary_reports_equal_attempt_budget_and_raw_feasible_objectives(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    for policy in trial.ARMS:
        trial.run_arm(output, policy)
    report = trial.summarize_trial(output)
    assert report["comparable"]
    for policy, arm in report["arms"].items():
        assert arm["budget_status"] == "verified"
        assert arm["actual_committed_attempts"] == 7
        assert arm["seed_replays"]["attempts"] == 2
        assert arm["generated"]["attempts"] == 5
        assert arm["generated"]["solver_failures"] == 1
        assert arm["generated"]["feasible_attempts"] == 4
        assert arm["generated"]["first_feasible_attempt"] == 4
        assert arm["generated"]["first_feasible_generated_attempt"] == 2
        assert arm["including_common_seeds"]["first_feasible_attempt"] == 1
        assert arm["generated"]["best_feasible_raw_max_elongation"] == pytest.approx(
            2.1
        )
        proposals = [
            json.loads(line)
            for line in Path(arm["proposal_trace"]).read_text().splitlines()
        ]
        assert len(proposals) == 7
        assert sum(row["common_seed"] for row in proposals) == 2
        assert (
            len(
                list(
                    Path(manifest["arms"][policy]["run_dir"]).glob(
                        "transcripts/*/llm/*_request.json"
                    )
                )
            )
            == 5
        )


def test_summary_censors_shortfall_pending_terminal_unknown_and_mismatched_runtime(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    archive = manifest["arms"]["archive"]
    with sqlite3.connect(archive["db_path"]) as conn:
        conn.execute(
            "INSERT INTO candidates (experiment_id, problem, params_json, seed, "
            "status, design_hash, cycle_id) "
            "VALUES (1, 'p1', '{}', 3, 'aborted_by_stop:now', 'unpublished', 0)"
        )
    candidate = manifest["arms"]["candidate"]
    with sqlite3.connect(candidate["db_path"]) as conn:
        conn.execute(
            "UPDATE metrics SET raw_json = ? WHERE candidate_id=1",
            (
                json.dumps(
                    {
                        "runtime_provenance": {
                            "archive_compatibility_key": "runtime:different"
                        }
                    }
                ),
            ),
        )
    report = trial.summarize_trial(output)
    assert not report["comparable"]
    assert report["arms"]["archive"]["budget_status"] == "unverified"
    assert report["arms"]["archive"]["unmeasured_terminal_candidate_ids"]
    assert not report["arms"]["archive"]["pre_evaluation_rejections"]
    assert report["arms"]["archive"]["committed_attempts_are_lower_bound"]
    assert report["arms"]["candidate"]["budget_status"] == "unverified"
    assert report["arms"]["candidate-no-surprise"]["budget_status"] == "verified"
    assert not report["arms"]["candidate-no-surprise"]["comparable"]
    assert report["arms"]["candidate-no-surprise"]["actual_committed_attempts"] == 2


@pytest.mark.parametrize(
    "rejection", ["field_period_policy", "design_input_policy", "pre_evaluation_input"]
)
def test_restart_censors_known_pre_evaluation_rejections_without_charge(
    tmp_path, monkeypatch, rejection
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    archive = manifest["arms"]["archive"]
    candidate_id = archive["seed_candidate_ids"][0]
    status = f"failed:{rejection}:20261119T123456"
    with sqlite3.connect(archive["db_path"]) as conn:
        conn.execute("DELETE FROM metrics WHERE candidate_id=?", (candidate_id,))
        conn.execute(
            "UPDATE candidates SET status=? WHERE id=?", (status, candidate_id)
        )

    def unexpected_launch(*args, **kwargs):
        pytest.fail("A stored input rejection must prevent the next worker or governor")

    monkeypatch.setattr(trial, "_run_command", unexpected_launch)
    assert trial.main(["run", "--output", str(output), "--arm", "archive"]) == 1
    report = trial.summarize_arm(output, "archive", manifest)
    assert (
        report["driver_reason"] == "queued candidates rejected before solver evaluation"
    )
    assert report["pre_evaluation_rejections"] == [
        {"candidate_id": candidate_id, "cycle_id": -2, "status": status}
    ]
    assert report["actual_committed_attempts"] == 1
    assert report["seed_replays"]["solver_failures"] == 0
    assert not report["committed_attempts_are_lower_bound"]
    assert not report["unmeasured_terminal_candidate_ids"]
    assert not report["comparable"]


def test_driver_records_malformed_seed_rejected_during_worker_invocation(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    args = _prepare_args(tmp_path)
    manifest = trial.prepare_trial(args)
    archive = manifest["arms"]["archive"]
    first_id, second_id = archive["seed_candidate_ids"]

    def reject_seed(command, **kwargs):
        assert command[1:3] == ["-m", "scripts.p3_worker"]
        assert command[command.index("--candidate-ids") + 1] == str(first_id)
        with sqlite3.connect(archive["db_path"]) as conn:
            conn.execute(
                "UPDATE candidates SET status=?, params_json=? WHERE id=?",
                ("failed:pre_evaluation_input:20261119T123456", "{", first_id),
            )
        return 0, "completed"

    monkeypatch.setattr(trial, "_run_seed_worker", reject_seed)
    assert trial.main(["run", "--output", str(args.output), "--arm", "archive"]) == 1
    report = json.loads((args.output / "archive" / "metrics.json").read_text())
    assert "common seed 0 has invalid boundary JSON" in report["seed_identity_issues"]
    assert report["pre_evaluation_rejections"][0]["candidate_id"] == first_id
    assert report["actual_committed_attempts"] == 0
    assert report["pending_candidate_ids"] == [second_id]


def test_generated_input_rejection_does_not_trigger_replacement_batch(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)

    def reject_generated_input(command, *, log, seed):
        assert _arg_value(command, "--max-cycles") == "1"
        _fake_cycle(command, log=log, seed=seed)
        with sqlite3.connect(_arg_value(command, "--db")) as conn:
            candidate_id = conn.execute(
                "SELECT id FROM candidates WHERE cycle_id=0"
            ).fetchone()[0]
            conn.execute("DELETE FROM metrics WHERE candidate_id=?", (candidate_id,))
            conn.execute(
                "UPDATE candidates SET status=?, params_json=? WHERE id=?",
                ("failed:design_input_policy:20261119T123456", "[", candidate_id),
            )
        return 1

    monkeypatch.setattr(trial, "_run_command", reject_generated_input)
    assert trial.main(["run", "--output", str(output), "--arm", "archive"]) == 1
    report = trial.summarize_arm(output, "archive", manifest)
    assert (
        report["driver_reason"] == "queued candidates rejected before solver evaluation"
    )
    assert report["actual_committed_attempts"] == 2
    assert report["generated"]["attempts"] == 0
    assert report["generated"]["solver_failures"] == 0
    assert report["pre_evaluation_rejections"][0]["cycle_id"] == 0
    assert not report["committed_attempts_are_lower_bound"]
    assert not report["unmeasured_terminal_candidate_ids"]


def test_cycle_audit_records_known_tools_and_disabled_solver_rejections(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "sessions").mkdir(parents=True)
    (run_dir / "llm").mkdir()
    names = [
        "write_candidate",
        "expand_strategy",
        "expand_lineage",
        "trace_back",
        "search_archive",
        "list_recent_lessons",
        "evaluate_boundary",
    ]
    calls = "\n".join(
        "```tool_call\n" + json.dumps({"name": name, "args": {}}) + "\n```"
        for name in names
    )
    messages = [
        {"role": "assistant", "content": calls},
        *[_tool_result(0, index) for index in range(6)],
        _tool_result(
            0,
            6,
            ok=False,
            payload={"error": "evaluate_boundary is disabled for this run"},
        ),
    ]
    (run_dir / "sessions/cycle_0000_session.json").write_text(
        json.dumps({"messages": messages, "turn_count": 1})
    )
    (run_dir / "llm/invoke_0001_invoke_cycle_0000_request.json").write_text(
        json.dumps(
            {"label": "invoke_cycle_0000", "model": "fixture-model", "input": []}
        )
    )
    (run_dir / "llm/invoke_0001_invoke_cycle_0000_response.txt").write_text(calls)
    audit = trial._audit_cycle(run_dir, 0)
    assert audit["status"] == "verified"
    assert audit["calls"][-1]["rejected_before_execution"]
    messages[-1]["content"] = '```tool_result[c-0-6]\n{"ok":true,"payload":{}}\n```'
    (run_dir / "sessions/cycle_0000_session.json").write_text(
        json.dumps({"messages": messages, "turn_count": 1})
    )
    assert trial._audit_cycle(run_dir, 0)["status"] == "unverified"


def test_source_verifier_censorship_can_resume_after_evidence_is_restored(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    arm = trial.run_arm(output, "archive")
    session = Path(arm["run_dir"]) / "sessions/cycle_0000_session.json"
    original = session.read_text()
    session.unlink()
    assert trial.run_arm(output, "archive")["state"] == "censored"
    session.write_text(original)
    resumed = trial.run_arm(output, "archive")
    assert resumed["state"] == "complete"
    assert len(resumed["invocations"]) == 5


def test_cycle_ceiling_censors_zero_progress_and_does_not_spend_physics(
    tmp_path, monkeypatch
):
    output, _ = _prepared_with_seed_metrics(tmp_path, monkeypatch, max_cycles=2)

    def empty_cycle(command, *, log, seed):
        _fake_cycle(command, log=log, seed=seed)
        db = command[command.index("--db") + 1]
        cycle = int(command[command.index("--max-cycles") + 1]) - 1
        with sqlite3.connect(db) as conn:
            conn.execute(
                "DELETE FROM metrics WHERE candidate_id IN "
                "(SELECT id FROM candidates WHERE cycle_id=?)",
                (cycle,),
            )
            conn.execute("DELETE FROM candidates WHERE cycle_id=?", (cycle,))
            conn.execute(
                "UPDATE harness_cycles SET inserted=0, evaluated_count=0, "
                "failed_count_cycle=0, eval_state='not_started' WHERE cycle_id=?",
                (cycle,),
            )
        return 0

    monkeypatch.setattr(trial, "_run_command", empty_cycle)
    arm = trial.run_arm(output, "archive")
    assert arm["state"] == "censored"
    assert arm["reason"] == "cycle ceiling reached before attempt budget"
    assert len(arm["invocations"]) == 2
    assert len(trial._database_snapshot(arm)["metrics"]) == 2


@pytest.mark.parametrize(
    "source",
    [
        "from pathlib import os\nos.spawnv(0, '/solver', ['solver'])",
        "from random import _os\n_os.execve('/solver', [], {})",
        "import numpy as np\nnp.ctypeslib.load_library('solver', '.')",
    ],
)
def test_source_audit_rejects_callable_paths_through_exported_modules(source):
    assert trial.audit_python_source(source)


def test_run_arm_waits_for_live_worker_but_resumes_after_exit(tmp_path, monkeypatch):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, generated_attempts=1
    )
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    registry = ProcessRegistry(Path(manifest["arms"]["archive"]["run_dir"]))
    command = [sys.executable, "-c", "import sys; sys.stdin.read()"]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as worker:
        registry.register_child(kind="eval_worker", pid=worker.pid, cmd=command)
        try:
            with pytest.raises(RuntimeError, match="Live registered processes"):
                trial.run_arm(output, "archive")
        finally:
            assert worker.stdin is not None
            worker.stdin.close()
        assert wait_for_child_exit(worker.pid, 5)
        assert trial.run_arm(output, "archive")["state"] == "complete"


def test_runner_lock_prevents_duplicate_same_arm_launch(tmp_path, monkeypatch):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    with (output / "archive/runner.lock").open("a") as lock:
        trial.fcntl.flock(lock, trial.fcntl.LOCK_EX | trial.fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Another runner owns archive"):
            trial.run_arm(output, "archive")
    assert len(trial._database_snapshot(manifest["arms"]["archive"])["metrics"]) == 2


def test_runner_censors_promotion_cap_breach_instead_of_counting_emitted_shapes(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)

    def over_cap(command, *, log, seed):
        _fake_cycle(command, log=log, seed=seed)
        db = command[command.index("--db") + 1]
        with sqlite3.connect(db) as conn:
            cursor = conn.execute(
                "INSERT INTO candidates (experiment_id, problem, params_json, "
                "seed, status, design_hash, cycle_id) "
                "VALUES (1, 'p1', '{}', 3, 'pending', 'extra', 0)"
            )
            _record_attempt(conn, cursor.lastrowid)
            conn.execute("UPDATE harness_cycles SET inserted=2 WHERE cycle_id=0")
        return 0

    monkeypatch.setattr(trial, "_run_command", over_cap)
    arm = trial.run_arm(output, "archive")
    assert arm["state"] == "censored"
    assert "measured attempt delta 2" in arm["reason"]
    report = trial.summarize_arm(output, "archive", manifest)
    assert report["budget_status"] == "unverified"
    assert not report["comparable"]
    assert report["actual_committed_attempts"] == 4


def test_report_rejects_an_archive_command_receipt_in_a_candidate_arm(
    tmp_path, monkeypatch
):
    output, _ = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    for policy in trial.ARMS:
        trial.run_arm(output, policy)
    assert trial.summarize_trial(output)["comparable"]
    checkpoint = output / "candidate/arm.json"
    arm = json.loads(checkpoint.read_text())
    command = arm["invocations"][0]["command"]
    command[command.index("--p1-search-policy") + 1] = "archive"
    trial._write_json(checkpoint, arm)
    report = trial.summarize_trial(output)
    assert not report["comparable"], (
        "Relabeling an archive run as candidate must not pass"
    )
    assert report["arms"]["candidate"]["control_issues"]


def test_report_rejects_equal_seed_geometry_with_different_rng_integers(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    for policy in trial.ARMS:
        trial.run_arm(output, policy)
    assert trial.summarize_trial(output)["comparable"]
    with sqlite3.connect(manifest["arms"]["candidate"]["db_path"]) as conn:
        conn.execute(
            "UPDATE candidates SET seed=seed+1 WHERE id=?",
            (manifest["arms"]["candidate"]["seed_candidate_ids"][0],),
        )
    report = trial.summarize_trial(output)
    assert not report["comparable"], (
        "Matched geometry alone does not establish seed identity"
    )
    assert any(
        "RNG integer" in issue
        for issue in report["arms"]["candidate"]["seed_identity_issues"]
    )


def test_restart_archives_completed_cycle_guide_evidence_before_next_governor(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, generated_attempts=2
    )
    arm = manifest["arms"]["archive"]
    command = trial._governor_command(manifest["common"], arm, "archive", 0)
    _fake_cycle(command, log=tmp_path / "unused", seed=1)
    run_dir = Path(arm["run_dir"])
    guide_name = "invoke_0001_guide_feasibility_request.json"
    (run_dir / "llm" / guide_name).write_text('{"belongs_to_cycle": 0}')
    # The DB/session are committed but the runner died before archival/checkpoint.
    arm["invocations"] = [
        {"cycle_id": 0, "command": command, "state": "running", "attempts_before": 2}
    ]
    arm["state"] = "running"
    trial._write_json(output / "archive/arm.json", arm)

    def next_cycle(command, *, log, seed):
        archived = run_dir / "transcripts/cycle_0000/llm" / guide_name
        assert archived.is_file(), (
            "Prior guide transcript must be archived before launching another governor"
        )
        assert json.loads(archived.read_text())["belongs_to_cycle"] == 0
        assert not (run_dir / "llm" / guide_name).exists()
        _fake_cycle(command, log=log, seed=seed)
        (run_dir / "llm" / guide_name).write_text('{"belongs_to_cycle": 1}')
        return 0

    monkeypatch.setattr(trial, "_run_command", next_cycle)
    completed = trial.run_arm(output, "archive")
    assert completed["state"] == "complete"
    assert len(completed["invocations"]) == 2
    assert completed["invocations"][0]["state"] == "recovered"
    assert completed["invocations"][0]["attempts_after"] == 3
    assert (
        json.loads((run_dir / "transcripts/cycle_0000/llm" / guide_name).read_text())[
            "belongs_to_cycle"
        ]
        == 0
    )
    assert (
        json.loads((run_dir / "transcripts/cycle_0001/llm" / guide_name).read_text())[
            "belongs_to_cycle"
        ]
        == 1
    )


def test_restart_rejects_transcripts_for_an_unrecorded_cycle(tmp_path, monkeypatch):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    run_dir = Path(manifest["arms"]["archive"]["run_dir"])
    (run_dir / "llm").mkdir()
    (run_dir / "llm/invoke_0001_invoke_cycle_0000_response.txt").write_text(
        "uncommitted evidence"
    )
    with pytest.raises(RuntimeError, match="Unrecorded LLM transcripts"):
        trial.run_arm(output, "archive")
    assert len(trial._database_snapshot(manifest["arms"]["archive"])["metrics"]) == 2


def test_source_audit_accepts_only_reviewed_rotating_ellipse_generator():
    source = """from constellaration.initial_guess import generate_rotating_ellipse
from harness.proposal_helpers import write_candidate
surface = generate_rotating_ellipse(
    aspect_ratio=4., elongation=2., rotational_transform=.4, n_field_periods=3
)
write_candidate("candidate_0.json", surface.model_dump(mode="json"))
"""
    assert trial.audit_python_source(source) == []
    assert trial.audit_python_source(
        "from constellaration.initial_guess import generate_nae\ngenerate_nae()"
    )
    assert trial.audit_python_source(
        "import constellaration.initial_guess\n"
        "constellaration.initial_guess.generate_nae()"
    )


def _fake_seed_worker(command, *, log, seed):
    assert command[1:3] == ["-m", "scripts.p3_worker"]
    assert command[command.index("--worker-id") + 1] == "1"
    assert command[command.index("--reclaim-after-sec") + 1] == "0"
    candidate_ids = [
        int(value) for value in command[command.index("--candidate-ids") + 1].split(",")
    ]
    assert int(command[command.index("--limit") + 1]) == len(candidate_ids)
    db = command[command.index("--db") + 1]
    with sqlite3.connect(db) as conn:
        for candidate_id in candidate_ids:
            assert (
                conn.execute(
                    "SELECT status FROM candidates WHERE id=?", (candidate_id,)
                ).fetchone()[0]
                == "pending"
            )
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM metrics WHERE candidate_id=?", (candidate_id,)
                ).fetchone()[0]
                == 0
            )
            _record_attempt(conn, candidate_id)
    with log.open("a") as handle:
        handle.write("fake scoped seed evaluation\n")
    return 0


def _isolated_arm_args(tmp_path, policy="candidate-ancestry"):
    args = _prepare_args(tmp_path, lineages=4, generated_attempts=32, max_cycles=32)
    seeds = []
    entries = []
    for index, source in enumerate(args.seed_boundary, 1):
        seed = source.rename(tmp_path / f"seed-{index}.json")
        contents = seed.read_bytes()
        seeds.append(seed)
        entries.append(
            {
                "filename": seed.name,
                "source_sha256": hashlib.sha256(contents).hexdigest(),
                "design_hash": trial.hash_payload(
                    sanitize_qualified_boundary(json.loads(contents))
                ),
                "origin": {
                    "kind": "hf_train",
                    "dataset": hf_source.REPOSITORY,
                    "revision": hf_source.REVISION,
                    "project_partition": "TRAIN",
                    "source_manifest_sha256": _SOURCE_MANIFEST_SHA256,
                    "train_ordinals_sha256": _TRAIN_ORDINALS_SHA256,
                },
            }
        )
    admission = tmp_path / "admission.json"
    admission.write_text(json.dumps({"seeds": entries}))
    return trial._parser().parse_args(
        [
            "prepare",
            "--output",
            str(tmp_path / policy),
            "--candidate-ancestry-arm",
            policy,
            "--isolated-seed-admission",
            str(admission),
            "--seed-boundary",
            str(seeds[0]),
            "--seed-boundary",
            str(seeds[1]),
            "--parallel-lineages-k",
            "4",
            "--generated-attempts",
            "32",
            "--max-cycles",
            "32",
            "--decision-model",
            "gpt-6.2-sol",
            "--decision-reasoning-effort",
            "high",
        ]
    )


@pytest.mark.parametrize(
    ("control_policy", "treatment_policy", "signal_shadow"),
    [
        ("candidate", "candidate-ancestry", False),
        ("candidate-ancestry", "candidate-ancestry-physics", True),
    ],
)
def test_isolated_ancestry_arms_match_32_new_solves_and_resume_without_replay(
    tmp_path, monkeypatch, control_policy, treatment_policy, signal_shadow
):
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    treatment = _isolated_arm_args(tmp_path, treatment_policy)
    control = _isolated_arm_args(tmp_path, control_policy)
    admission_digest = hashlib.sha256(control.isolated_seed_admission.read_bytes())
    monkeypatch.setattr(
        p1_trial_inputs, "_read_isolated_admission_pin", admission_digest.hexdigest
    )
    manifests = [trial.prepare_trial(args) for args in (control, treatment)]
    assert [list(manifest["arms"]) for manifest in manifests] == [
        [control_policy],
        [treatment_policy],
    ]
    assert manifests[0]["seeds"] == manifests[1]["seeds"]
    assert manifests[0]["seed_provenance"] == manifests[1]["seed_provenance"]
    assert (
        manifests[0]["seed_provenance"]["verification_mode"]
        == ISOLATED_SEED_VERIFICATION
    )

    def evaluate_seed(command, *, log, seed, run_dir, deadline):
        return _fake_seed_worker(command, log=log, seed=seed), "completed"

    monkeypatch.setattr(trial, "_run_seed_worker", evaluate_seed)

    def unexpected_governor(*args, **kwargs):
        pytest.fail("Seed-only execution must finish before the first proposal call")

    monkeypatch.setattr(trial, "_run_command", unexpected_governor)
    for args in (control, treatment):
        policy = args.candidate_ancestry_arm
        assert (
            trial.main(
                ["run", "--output", str(args.output), "--arm", policy, "--seeds-only"]
            )
            == 0
        )
        state = trial.run_arm(args.output, policy, seeds_only=True)
        assert state["state"] == "seeds_ready"
        assert not state["invocations"]
        assert len(state["seed_invocations"]) == 2
        assert len(trial._database_snapshot(state)["metrics"]) == 2

    calls = []

    def record_cycle(command, **kwargs):
        calls.append(command)
        result = _fake_cycle(command, **kwargs, record_signal_shadow=signal_shadow)
        if len(calls) == 1:
            raise RuntimeError("fixture interruption after governor completed")
        return result

    monkeypatch.setattr(trial, "_run_command", record_cycle)
    interrupted = treatment if signal_shadow else control
    with pytest.raises(RuntimeError, match="interruption after governor completed"):
        trial.run_arm(interrupted.output, interrupted.candidate_ancestry_arm)

    reports = []
    for args in (control, treatment):
        policy = args.candidate_ancestry_arm
        assert trial.main(["run", "--output", str(args.output), "--arm", policy]) == 0
        arm = trial.run_arm(args.output, policy, seeds_only=True)
        assert arm["state"] == "complete"
        assert [receipt["attempts_after"] for receipt in arm["invocations"]] == list(
            range(6, 35, 4)
        )
        assert arm["invocations"][0]["state"] == (
            "recovered" if policy == interrupted.candidate_ancestry_arm else "finished"
        )
        assert len(arm["seed_invocations"]) == 2
        summary = trial.summarize_trial(args.output)
        assert summary["comparison_status"] == "isolated arm budget verified"
        report = summary["arms"][policy]
        assert report["comparable"], report["censor_reasons"]
        assert (
            report["generated"]["attempts"] == report["new_solver_attempt_budget"] == 32
        )
        assert (
            report["seed_replays"]["attempts"]
            == report["seed_solver_attempt_budget"]
            == 2
        )
        assert report["actual_committed_attempts"] == 34
        assert report["generated"]["solver_failures"] == 1
        assert report["generated"]["feasible_attempts"] == 31
        assert report["committed_leaf_probe_count"] == 0
        assert report["parallel_proposal_tracks"] == report["solver_workers"] == 4
        reports.append(report["candidate_ancestry_comparison"])

    assert len(calls) == 16
    for key in ("seed_manifest_sha256", "controlled_settings_sha256"):
        assert reports[0][key] == reports[1][key]
    assert all(report["surprise_enabled"] for report in reports)
    if signal_shadow:
        assert [report["shadow_policy"] for report in reports] == ["candidate"] * 2
        assert [report["shadow_parent_changes"] for report in reports] == [32, 32]
        assert [report["signal_shadow_policy"] for report in reports] == [
            treatment_policy,
            control_policy,
        ]
        for report in reports:
            assert report["signal_shadow_parent_changes"] == 32
            assert len(report["signal_shadow_parent_choices"]) == 32
            assert report["signal_shadow_coverage"] == {
                "status": "complete",
                "expected_assignments": 32,
                "covered_assignments": 32,
                "observed_parent_changes": 32,
            }
            assert all(
                row["signal_shadow_parent_design_hash"] is not None
                and row["signal_shadow_parent_design_hash"]
                != row["assigned_parent_design_hash"]
                for row in report["signal_shadow_parent_choices"]
            )
    else:
        assert [report["shadow_policy"] for report in reports] == [
            "candidate-no-surprise",
            "candidate",
        ]
        assert [report["shadow_parent_changes"] for report in reports] == [0, 32]
        assert all("signal_shadow_policy" not in report for report in reports)
        assert reports[1]["signal_shadow_coverage"] == {
            "status": "unavailable",
            "expected_assignments": 32,
            "covered_assignments": 0,
            "observed_parent_changes": None,
        }


@pytest.mark.parametrize("recorded_effort", [None, "low", 1])
def test_ancestry_rejects_missing_or_conflicting_effort(
    tmp_path, monkeypatch, recorded_effort
):
    args = _isolated_arm_args(tmp_path)
    args.generated_attempts = 4
    pin = hashlib.sha256(args.isolated_seed_admission.read_bytes()).hexdigest()
    monkeypatch.setattr(p1_trial_inputs, "_read_isolated_admission_pin", lambda: pin)
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    manifest = trial.prepare_trial(args)

    def evaluate_seed(command, *, log, seed, run_dir, deadline):
        return _fake_seed_worker(command, log=log, seed=seed), "completed"

    def corrupt_effort(command, *, log, seed):
        code = _fake_cycle(command, log=log, seed=seed)
        run_dir = Path(_arg_value(command, "--run-dir"))
        path = run_dir / "llm/invoke_0001_leaf_2_cycle_0000_request.json"
        request = json.loads(path.read_text())
        assert request.pop("reasoning_effort") == "high"
        if recorded_effort is not None:
            request["reasoning_effort"] = recorded_effort
        path.write_text(json.dumps(request))
        return code

    monkeypatch.setattr(trial, "_run_seed_worker", evaluate_seed)
    monkeypatch.setattr(trial, "_run_command", corrupt_effort)
    policy = args.candidate_ancestry_arm
    arm = trial.run_arm(args.output, policy)
    assert arm["state"] == "censored"
    assert arm["reason"] == "unverified tool source budget"
    report = trial.summarize_arm(args.output, policy, manifest)
    assert not report["comparable"]
    leaf = report["source_audits"][0]["lineages"][2]
    assert any("reasoning effort" in issue for issue in leaf["issues"])


def test_signal_coverage_counts_recorded_new_family_slots():
    plan = (
        LineageDirective("candidate:2", 3, "exploit", parent_design_hash="a" * 64),
        LineageDirective(f"{NOVEL_LINEAGE_TOKEN}:1", 3, "novel"),
    )
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        record_conductor_decision(
            conn,
            experiment_id=1,
            cycle_id=0,
            plan=plan,
            signal_shadow_plan=plan,
            latency_ms=1,
        )
        decision = dict(conn.execute("SELECT * FROM conductor_decisions").fetchone())
    report = trial._signal_shadow_comparison(
        "candidate-ancestry-physics",
        [decision],
        [{"cycle_id": 0, "lineages": [{"lineage_id": 0}, {"lineage_id": 1}]}],
        [],
        2,
        measured_cycles={"a" * 64: -1},
    )
    assert report["signal_shadow_coverage"] == {
        "status": "complete",
        "expected_assignments": 2,
        "covered_assignments": 2,
        "observed_parent_changes": 0,
    }


def test_resumed_ancestry_arm_reports_partial_signal_coverage_without_replay(
    tmp_path, monkeypatch
):
    args = _isolated_arm_args(tmp_path)
    args.max_turns = 1
    args.generated_attempts = 6
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    pin = hashlib.sha256(args.isolated_seed_admission.read_bytes()).hexdigest()
    monkeypatch.setattr(p1_trial_inputs, "_read_isolated_admission_pin", lambda: pin)
    manifest = trial.prepare_trial(args)
    policy = args.candidate_ancestry_arm
    cycle_calls = []

    def evaluate_seed(command, *, log, seed, run_dir, deadline):
        return _fake_seed_worker(command, log=log, seed=seed), "completed"

    monkeypatch.setattr(trial, "_run_seed_worker", evaluate_seed)
    assert trial.run_arm(args.output, policy, seeds_only=True)["state"] == "seeds_ready"
    seeds_only = trial.summarize_arm(args.output, policy, manifest)
    assert seeds_only["candidate_ancestry_comparison"]["signal_shadow_coverage"] == {
        "status": "unavailable",
        "expected_assignments": 0,
        "covered_assignments": 0,
        "observed_parent_changes": None,
    }

    def old_cycle(command, *, log, seed):
        cycle_calls.append(int(_arg_value(command, "--max-cycles")) - 1)
        _fake_cycle(command, log=log, seed=seed)
        raise InterruptedError("old runner interrupted after completed cycle")

    monkeypatch.setattr(trial, "_run_command", old_cycle)
    with pytest.raises(InterruptedError, match="old runner interrupted"):
        trial.run_arm(args.output, policy)

    def new_cycle(command, *, log, seed):
        cycle = int(_arg_value(command, "--max-cycles")) - 1
        cycle_calls.append(cycle)
        return _fake_cycle(
            command,
            log=log,
            seed=seed,
            record_signal_shadow=True,
            capped_leaf=2 if cycle == 1 else None,
        )

    monkeypatch.setattr(trial, "_run_command", new_cycle)
    arm = trial.run_arm(args.output, policy)
    assert arm["state"] == "complete", arm.get("reason")
    assert cycle_calls == [0, 1, 2]
    assert arm["invocations"][0]["state"] == "recovered"
    assert [receipt["attempts_after"] for receipt in arm["invocations"]] == [6, 7, 8]
    report = trial.summarize_arm(args.output, policy, manifest)
    assert report["comparable"], report["censor_reasons"]
    assert report["generated"]["attempts"] == 6
    comparison = report["candidate_ancestry_comparison"]
    assert comparison["signal_shadow_parent_changes"] is None
    assert comparison["signal_shadow_coverage"] == {
        "status": "partial",
        "expected_assignments": 7,
        "covered_assignments": 3,
        "observed_parent_changes": 3,
    }
    choices = comparison["signal_shadow_parent_choices"]
    assert [(row["cycle_id"], row["lineage_id"]) for row in choices] == [
        (1, 1),
        (1, 2),
        (2, 2),
    ]
    assert choices[1]["candidate_id"] is None


def test_isolated_ancestry_trial_rejects_unpinned_or_changed_seed_inputs(
    tmp_path, monkeypatch
):
    args = _isolated_arm_args(tmp_path)
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    pin = hashlib.sha256(args.isolated_seed_admission.read_bytes()).hexdigest()
    ordinary_file = tmp_path / "p1-admission.sha256"
    ordinary_file.write_text(pin + "\n")
    ordinary_file.chmod(0o444)
    monkeypatch.setattr(p1_trial_inputs, "_ISOLATED_ADMISSION_PIN", ordinary_file)
    with pytest.raises(
        ValueError, match="requires a separate read-only deployment pin mount"
    ):
        trial.prepare_trial(args)
    assert not args.output.exists()

    monkeypatch.setattr(
        p1_trial_inputs, "_read_isolated_admission_pin", lambda: "0" * 64
    )
    with pytest.raises(ValueError, match="differs from the trusted digest"):
        trial.prepare_trial(args)
    assert not args.output.exists()
    monkeypatch.setattr(p1_trial_inputs, "_read_isolated_admission_pin", lambda: pin)
    trial.prepare_trial(args)
    with monkeypatch.context() as resumed:
        resumed.setattr(
            p1_trial_inputs, "_read_isolated_admission_pin", lambda: "0" * 64
        )
        with pytest.raises(ValueError, match="differs from the trusted digest"):
            trial.run_arm(args.output, args.candidate_ancestry_arm)
    with args.seed_boundary[0].open("a") as seed_file:
        seed_file.write("\n")
    with pytest.raises(ValueError, match="Seed bytes differ from receipt"):
        trial.run_arm(args.output, args.candidate_ancestry_arm)
    assert not (args.output / args.candidate_ancestry_arm / "arm.json").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "absent",
        "period_only",
        "null_parent",
        "bad_hash",
        "bad_chosen",
        "unmeasured_chosen",
        "unmeasured_shadow",
        "unmeasured_signal",
        "same_cycle_signal",
        "bad_period",
        "bad_novel",
    ],
)
def test_physical_ancestry_does_not_complete_without_a_signal_shadow(
    tmp_path, monkeypatch, fault
):
    args = _isolated_arm_args(tmp_path, "candidate-ancestry-physics")
    args.generated_attempts = 4
    admission_digest = hashlib.sha256(args.isolated_seed_admission.read_bytes())
    monkeypatch.setattr(
        p1_trial_inputs, "_read_isolated_admission_pin", admission_digest.hexdigest
    )
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    manifest = trial.prepare_trial(args)

    def evaluate_seed(command, *, log, seed, run_dir, deadline):
        return _fake_seed_worker(command, log=log, seed=seed), "completed"

    monkeypatch.setattr(trial, "_run_seed_worker", evaluate_seed)

    def malformed_cycle(command, *, log, seed):
        code = _fake_cycle(
            command, log=log, seed=seed, record_signal_shadow=fault != "absent"
        )
        if fault == "absent":
            return code
        key = {
            "bad_chosen": "chosen_plan_json",
            "unmeasured_chosen": "chosen_plan_json",
            "unmeasured_shadow": "shadow_plan_json",
        }.get(fault, "signal_shadow_plan_json")
        with sqlite3.connect(_arg_value(command, "--db")) as conn:
            plan = json.loads(
                conn.execute(f"SELECT {key} FROM conductor_decisions").fetchone()[0]
            )
            if fault == "period_only":
                plan = [{"target_nfp": 3}] * 4
            elif fault == "null_parent":
                plan[1]["parent_design_hash"] = None
            elif fault == "bad_hash":
                plan[1]["parent_design_hash"] = "abc"
            elif fault.startswith("unmeasured_") or fault == "same_cycle_signal":
                parent_hash = "f" * 64
                if fault == "same_cycle_signal":
                    parent_hash = conn.execute(
                        "SELECT design_hash FROM candidates WHERE cycle_id=0 ORDER BY id LIMIT 1"
                    ).fetchone()[0]
                plan[1].update(
                    operator="exploit",
                    parent_sha="fixture:1",
                    parent_design_hash=parent_hash,
                )
            elif fault == "bad_period":
                plan[1]["target_nfp"] = 3.0
            elif fault == "bad_novel":
                plan[1] = {
                    "target_nfp": 3,
                    "operator": "novel",
                    "parent_sha": f"{NOVEL_LINEAGE_TOKEN}:0",
                }
            else:
                del plan[1]["parent_design_hash"]
            conn.execute(f"UPDATE conductor_decisions SET {key}=?", (json.dumps(plan),))
        return code

    monkeypatch.setattr(trial, "_run_command", malformed_cycle)
    policy = args.candidate_ancestry_arm
    arm = trial.run_arm(args.output, policy)
    assert arm["state"] == "censored"
    assert arm["control_issues"] == [
        "cycle 0 lacks a registered three-period lineage plan"
        if fault in ("bad_chosen", "unmeasured_chosen", "unmeasured_shadow")
        else "cycle 0 lacks a registered ancestry signal shadow plan"
    ]
    report = trial.summarize_arm(args.output, policy, manifest)
    assert report["generated"]["attempts"] == 4
    coverage = report["candidate_ancestry_comparison"]["signal_shadow_coverage"]
    assert coverage["status"] == "unavailable"
    assert coverage["covered_assignments"] == 0
    assert not report["comparable"]
    with pytest.raises(RuntimeError, match="is censored"):
        trial.run_arm(args.output, policy)


def test_no_surprise_rejects_unmeasured_parent_even_when_plans_agree(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch, lineages=4)
    policy = "candidate-no-surprise"

    def forged_plans(command, *, log, seed):
        code = _fake_cycle(command, log=log, seed=seed)
        with sqlite3.connect(_arg_value(command, "--db")) as conn:
            chosen = json.loads(
                conn.execute(
                    "SELECT chosen_plan_json FROM conductor_decisions"
                ).fetchone()[0]
            )
            chosen[0].update(
                operator="exploit", parent_sha="fixture:0", parent_design_hash="f" * 64
            )
            conn.execute(
                "UPDATE conductor_decisions SET chosen_plan_json=?, shadow_plan_json=?",
                (json.dumps(chosen), json.dumps(chosen)),
            )
        return code

    monkeypatch.setattr(trial, "_run_command", forged_plans)
    arm = trial.run_arm(output, policy)
    assert arm["state"] == "censored"
    assert (
        "cycle 0 lacks a registered three-period lineage plan" in arm["control_issues"]
    )
    assert not trial.summarize_arm(output, policy, manifest)["comparable"]


def test_fresh_prepare_then_run_evaluates_only_registered_seeds_before_governor(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    args = _prepare_args(tmp_path)
    manifest = trial.prepare_trial(args)
    worker_commands = []

    def evaluate(command, *, log, seed, run_dir, deadline):
        worker_commands.append(command)
        return _fake_seed_worker(command, log=log, seed=seed), "completed"

    monkeypatch.setattr(trial, "_run_seed_worker", evaluate)
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    arm = trial.run_arm(args.output, "archive")
    assert arm["state"] == "complete"
    assert [
        command[command.index("--candidate-ids") + 1] for command in worker_commands
    ] == [str(value) for value in manifest["arms"]["archive"]["seed_candidate_ids"]]
    assert len(trial._database_snapshot(arm)["metrics"]) == 7
    assert len(arm["invocations"]) == 5
    assert len(arm["seed_invocations"]) == 2
    assert all(receipt["state"] == "finished" for receipt in arm["seed_invocations"])


@pytest.mark.parametrize(
    ("stop", "eval_state", "reason"),
    [
        (True, "aborted_by_stop", "STOP marker before full budget"),
        (False, "timed_out", "seed evaluation timed out"),
    ],
)
def test_seed_worker_is_stopped_and_later_seed_stays_pending(
    tmp_path, monkeypatch, stop, eval_state, reason
):
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    args = _prepare_args(tmp_path)
    args.eval_timeout_sec = 5.0 if stop else 1.5
    worker = tmp_path / "physics_python"
    worker.write_text(
        f"#!{sys.executable}\n"
        "import sqlite3, sys, time\n"
        "from pathlib import Path\n"
        "assert sys.argv[1:3] == ['-m', 'scripts.p3_worker']\n"
        "candidate_id = int(sys.argv[sys.argv.index('--candidate-ids') + 1])\n"
        "db_path = sys.argv[sys.argv.index('--db') + 1]\n"
        "run_dir = Path(sys.argv[sys.argv.index('--run-dir') + 1])\n"
        "with sqlite3.connect(db_path) as conn:\n"
        "    conn.execute('UPDATE candidates SET status=? WHERE id=?', "
        "('running:seed_fixture', candidate_id))\n"
        + ("(run_dir / 'STOP').touch()\n" if stop else "")
        + "time.sleep(20)\n"
    )
    worker.chmod(0o700)
    args.physics_python = worker
    manifest = trial.prepare_trial(args)

    def unexpected_governor(*args, **kwargs):
        pytest.fail("Cancelled seed work must not start a governor")

    monkeypatch.setattr(trial, "_run_command", unexpected_governor)
    assert trial.main(["run", "--output", str(args.output), "--arm", "archive"]) == 1
    arm = manifest["arms"]["archive"]
    first_id, second_id = arm["seed_candidate_ids"]
    checkpoint = json.loads((args.output / "archive/arm.json").read_text())
    assert (checkpoint["state"], checkpoint["reason"]) == ("censored", reason)
    (receipt,) = checkpoint["seed_invocations"]
    assert receipt["candidate_ids"] == [first_id]
    assert receipt["eval_state"] == eval_state
    assert receipt["elapsed_seconds"] < 10
    assert live_registered_pids(Path(arm["run_dir"])) == []
    report = json.loads((args.output / "archive/metrics.json").read_text())
    assert report["actual_committed_attempts"] == 0
    assert report["pending_candidate_ids"] == [second_id]
    assert report["running_candidate_ids"] == [first_id]
    assert report["committed_attempts_are_lower_bound"]


def test_seed_worker_cleans_up_descendant_after_leader_exits(tmp_path):
    lease = tmp_path / "descendant.lock"
    child = (
        "import fcntl, sys, time\n"
        "with open(sys.argv[1], 'w') as lease:\n"
        "    fcntl.flock(lease, fcntl.LOCK_EX)\n"
        "    print('started', flush=True)\n"
        "    time.sleep(10)\n"
    )
    leader = (
        "import subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]], "
        "stdout=subprocess.PIPE, text=True)\n"
        "assert child.stdout.readline().strip() == 'started'\n"
    )
    assert trial._run_seed_worker(
        [sys.executable, "-c", leader, child, str(lease)],
        log=tmp_path / "worker.log",
        seed=0,
        run_dir=tmp_path,
        deadline=time.monotonic() + 5,
    ) == (0, "completed")
    assert live_registered_pids(tmp_path) == []
    with lease.open("a") as handle:
        deadline = time.monotonic() + 2
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                assert time.monotonic() < deadline, (
                    "worker descendant still holds lease"
                )
                time.sleep(0.02)


@pytest.mark.parametrize("state", ["completed", "timed_out"])
def test_seed_restart_honors_prior_receipt_and_original_deadline(
    tmp_path, monkeypatch, state
):
    args = _prepare_args(tmp_path)
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    manifest = trial.prepare_trial(args)
    arm = manifest["arms"]["archive"]
    first, _ = arm["seed_candidate_ids"]
    if state == "completed":
        with sqlite3.connect(arm["db_path"]) as conn:
            _record_attempt(conn, first)
    start = "2000-01-01T00:00:00+00:00" if state == "completed" else trial._now()
    checkpoint = args.output / "archive/arm.json"
    trial._write_json(
        checkpoint,
        {
            **arm,
            "state": "evaluating_seeds",
            "seed_invocations": [
                {
                    "state": "finished",
                    "eval_state": state,
                    "returncode": 0 if state == "completed" else -9,
                    "candidate_ids": [first],
                    "started_at": start,
                }
            ],
        },
    )

    def unexpected_worker(*args, **kwargs):
        pytest.fail("A spent seed deadline must block another launch")

    monkeypatch.setattr(trial, "_run_seed_worker", unexpected_worker)
    monkeypatch.setattr(trial, "_run_command", unexpected_worker)
    resumed = trial.run_arm(args.output, "archive")
    assert (resumed["state"], resumed["reason"]) == (
        "censored",
        "seed evaluation timed out",
    )
    assert len(json.loads(checkpoint.read_text())["seed_invocations"]) == 1
    assert not trial.summarize_arm(args.output, "archive", manifest)["comparable"]


def test_terminated_trial_cli_settles_seed_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    args = _prepare_args(tmp_path)
    worker = tmp_path / "physics_python"
    worker.write_text(
        f"#!{sys.executable}\n"
        "import fcntl, sys, time\n"
        "from pathlib import Path\n"
        "run_dir = Path(sys.argv[sys.argv.index('--run-dir') + 1])\n"
        "with (run_dir / 'worker.lock').open('w') as lease:\n"
        "    fcntl.flock(lease, fcntl.LOCK_EX)\n"
        "    (run_dir / 'seed_started').touch()\n"
        "    time.sleep(5)\n"
    )
    worker.chmod(0o700)
    args.physics_python = worker
    args.eval_timeout_sec = 30
    manifest = trial.prepare_trial(args)
    run_dir = Path(manifest["arms"]["archive"]["run_dir"])
    command = [
        sys.executable,
        "-m",
        "scripts.p1_parent_trial",
        "run",
        "--output",
        str(args.output),
        "--arm",
        "archive",
    ]
    with subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    ) as runner:
        deadline = time.monotonic() + 15
        try:
            while not (run_dir / "seed_started").exists():
                assert runner.poll() is None, runner.stderr.read().decode()
                assert time.monotonic() < deadline, "seed worker did not start"
                time.sleep(0.02)
            runner.terminate()
            assert runner.wait(timeout=3) == 1
        finally:
            if runner.poll() is None:
                runner.kill()
                runner.wait(timeout=3)
    with (run_dir / "worker.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert live_registered_pids(run_dir) == []
    checkpoint = json.loads((args.output / "archive/arm.json").read_text())
    assert (checkpoint["state"], checkpoint["reason"]) == (
        "censored",
        "seed evaluation interrupted",
    )
    (receipt,) = checkpoint["seed_invocations"]
    assert receipt["state"] == "finished"
    assert receipt["eval_state"] == "interrupted"


def test_restart_accepts_completed_legacy_seed_receipt(tmp_path, monkeypatch):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, generated_attempts=1
    )
    arm = manifest["arms"]["archive"]
    trial._write_json(
        output / "archive/arm.json",
        {
            **arm,
            "state": "evaluating_seeds",
            "seed_invocations": [
                {
                    "state": "finished",
                    "candidate_ids": arm["seed_candidate_ids"],
                    "returncode": 0,
                    "started_at": trial._now(),
                }
            ],
        },
    )
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    assert trial.run_arm(output, "archive")["state"] == "complete"
    assert trial.summarize_arm(output, "archive", manifest)["comparable"]


def test_run_with_completed_and_pending_seed_skips_completed_attempt_and_keeps_logs(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    arm = manifest["arms"]["archive"]
    completed_id, pending_id = arm["seed_candidate_ids"]
    with sqlite3.connect(arm["db_path"]) as conn:
        conn.execute("DELETE FROM metrics WHERE candidate_id=?", (pending_id,))
        conn.execute("UPDATE candidates SET status='pending' WHERE id=?", (pending_id,))
        original_metric = conn.execute(
            "SELECT * FROM metrics WHERE candidate_id=?", (completed_id,)
        ).fetchone()
    log = output / "archive/seed_evaluation.log"
    log.write_text("existing seed evaluation evidence\n")
    worker_commands = []

    def evaluate(command, *, log, seed, run_dir, deadline):
        worker_commands.append(command)
        return _fake_seed_worker(command, log=log, seed=seed), "completed"

    monkeypatch.setattr(trial, "_run_seed_worker", evaluate)
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    completed = trial.run_arm(output, "archive")
    assert completed["state"] == "complete"
    assert len(worker_commands) == 1
    command = worker_commands[0]
    assert command[command.index("--candidate-ids") + 1] == str(pending_id)
    assert command[command.index("--limit") + 1] == "1"
    with sqlite3.connect(arm["db_path"]) as conn:
        assert (
            conn.execute(
                "SELECT * FROM metrics WHERE candidate_id=?", (completed_id,)
            ).fetchone()
            == original_metric
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM metrics WHERE candidate_id=?", (completed_id,)
            ).fetchone()[0]
            == 1
        )
    assert (
        log.read_text()
        == "existing seed evaluation evidence\nfake scoped seed evaluation\n"
    )
    trial.run_arm(output, "archive")
    assert len(worker_commands) == 1


@pytest.mark.parametrize("outstanding", ["running_seed", "unknown_seed", "generated"])
def test_seed_bootstrap_refuses_unmeasured_work_outside_fresh_pending_seeds(
    tmp_path, monkeypatch, outstanding
):
    monkeypatch.setattr(trial, "_run_command", _fake_initialize)
    args = _prepare_args(tmp_path)
    manifest = trial.prepare_trial(args)
    arm = manifest["arms"]["archive"]
    with sqlite3.connect(arm["db_path"]) as conn:
        if outstanding == "generated":
            conn.execute(
                "INSERT INTO candidates (experiment_id, problem, params_json, "
                "seed, status, design_hash, cycle_id) "
                "VALUES (1, 'p1', '{}', 5, 'pending', 'generated_outstanding', 0)"
            )
        else:
            status = (
                "running:fixture"
                if outstanding == "running_seed"
                else "aborted_by_stop:fixture"
            )
            conn.execute(
                "UPDATE candidates SET status=? WHERE id=?",
                (status, arm["seed_candidate_ids"][0]),
            )

    def unexpected_command(*args, **kwargs):
        pytest.fail("Unexplained outstanding work must block workers and governors")

    monkeypatch.setattr(trial, "_run_command", unexpected_command)
    with pytest.raises(RuntimeError, match="unmeasured"):
        trial.run_arm(args.output, "archive")


def test_seed_bootstrap_refuses_duplicate_measurements_and_unfinished_worker_receipt(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    arm = manifest["arms"]["archive"]
    completed, pending = arm["seed_candidate_ids"]
    with sqlite3.connect(arm["db_path"]) as conn:
        conn.execute("DELETE FROM metrics WHERE candidate_id=?", (pending,))
        conn.execute("UPDATE candidates SET status='pending' WHERE id=?", (pending,))
        _record_attempt(conn, completed)

    def unexpected_command(*args, **kwargs):
        pytest.fail("A duplicate receipt must block new seed physics")

    monkeypatch.setattr(trial, "_run_command", unexpected_command)
    assert trial.run_arm(output, "archive")["reason"] == "duplicate metric rows"
    with sqlite3.connect(arm["db_path"]) as conn:
        conn.execute(
            "DELETE FROM metrics WHERE id="
            "(SELECT MAX(id) FROM metrics WHERE candidate_id=?)",
            (completed,),
        )
    arm.update(
        state="evaluating_seeds",
        seed_invocations=[{"state": "running", "candidate_ids": [pending]}],
    )
    trial._write_json(output / "archive/arm.json", arm)
    with pytest.raises(RuntimeError, match="Unfinished seed worker receipt"):
        trial.run_arm(output, "archive")


def _set_proposal_width_registration(output, manifest, bounded):
    if bounded:
        manifest["common"]["bounded_proposal_width"] = True
    else:
        manifest["common"].pop("bounded_proposal_width", None)
    (output / trial.MANIFEST_NAME).write_text(json.dumps(manifest))
    for arm in manifest["arms"].values():
        with sqlite3.connect(arm["db_path"]) as conn:
            config = json.loads(
                conn.execute("SELECT config_json FROM experiments").fetchone()[0]
            )
            config["parent_trial"]["common"] = manifest["common"]
            conn.execute("UPDATE experiments SET config_json=?", (json.dumps(config),))


def test_bounded_cycle_audit_keeps_read_only_runtime_checks(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        trial.p1_trial_audit,
        "_audit_cycle",
        lambda *args, **kwargs: calls.append(kwargs) or {},
    )
    common = {
        "parallel_lineages_k": 4,
        "promotion_cap": 4,
        "total_attempts": 7,
        "seed_attempts": 2,
        "bounded_proposal_width": True,
        "decision_model": "model",
        "decision_client": "openai-codex",
    }
    trial.p1_trial_audit.audit_trial_cycles(
        tmp_path,
        common,
        [
            {"cycle_id": 0, "evaluated_count": 3, "failed_count_cycle": 1},
            {"cycle_id": 1, "evaluated_count": 1, "failed_count_cycle": 0},
        ],
        write_sources=False,
    )
    assert [call["lineage_ids"] for call in calls] == [(0, 1, 2, 3), (1,)]
    assert all(call["historical"] for call in calls)
    assert all(call["qualified_design_inputs"] for call in calls)
    assert all(call["expected_model"] == "model" for call in calls)
    assert all(call["expected_client"] == "openai-codex" for call in calls)


@pytest.mark.parametrize("bounded", [False, True])
def test_parallel_arms_share_one_remaining_attempt_limit_per_cycle(
    tmp_path, monkeypatch, bounded
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch, lineages=4)
    _set_proposal_width_registration(output, manifest, bounded)
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    for policy in trial.ARMS:
        assert trial.main(["run", "--output", str(output), "--arm", policy]) == 0
        arm = json.loads((output / policy / "arm.json").read_text())
        assert [entry["attempts_after"] for entry in arm["invocations"]] == [6, 7]
        assert [
            _arg_value(entry["command"], "--max-promoted-per-cycle")
            for entry in arm["invocations"]
        ] == ["4", "1"]
        assert [
            _arg_value(entry["command"], "--parallel-lineages-k")
            for entry in arm["invocations"]
        ] == ["4", "4"]
        run_dir = Path(manifest["arms"][policy]["run_dir"])
        assert len(list(run_dir.glob("transcripts/*/llm/*_request.json"))) == (
            5 if bounded else 8
        )
        tail = sorted(
            path.name
            for path in (run_dir / "sessions").glob("cycle_0001_l*_session.json")
        )
        assert tail == [
            f"cycle_0001_l{lid}_session.json" for lid in ([1] if bounded else range(4))
        ]
    assert trial.main(["summarize", "--output", str(output)]) == 0
    report = json.loads((output / "summary.json").read_text())
    assert report["comparable"]
    assert report["arms"]["archive"]["generated"]["solver_failures"] == 1
    assert all(
        len(audit["lineages"]) == (1 if bounded and audit["cycle_id"] == 1 else 4)
        for arm in report["arms"].values()
        for audit in arm["source_audits"]
    )


def test_missing_tail_lineage_censors_full_budget_without_replaying_it(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch, lineages=4)
    _set_proposal_width_registration(output, manifest, True)

    def incomplete_cycle(command, *, log, seed):
        _fake_cycle(command, log=log, seed=seed)
        if _arg_value(command, "--max-cycles") == "2":
            assert _arg_value(command, "--max-promoted-per-cycle") == "1"
            run_dir = Path(_arg_value(command, "--run-dir"))
            (run_dir / "sessions/cycle_0001_l1_session.json").unlink()
        return 0

    monkeypatch.setattr(trial, "_run_command", incomplete_cycle)
    assert trial.main(["run", "--output", str(output), "--arm", "archive"]) == 1
    report = trial.summarize_arm(output, "archive", manifest)
    assert report["actual_committed_attempts"] == 7
    assert report["budget_status"] == "unverified"
    assert not report["comparable"]
    assert "missing session transcript" in " ".join(
        report["source_audits"][-1]["issues"]
    )
    assert trial.main(["summarize", "--output", str(output)]) == 1
    assert len(trial.run_arm(output, "archive")["invocations"]) == 2


def test_failed_leaf_does_not_silently_turn_a_batch_into_a_smaller_trial(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch, lineages=4)

    def failed_leaf(command, *, log, seed):
        _fake_cycle(command, log=log, seed=seed)
        with sqlite3.connect(_arg_value(command, "--db")) as conn:
            observation = json.loads(
                conn.execute("SELECT observation FROM harness_cycles").fetchone()[0]
            )
            observation[3]["error_type"] = "leaf_timeout"
            conn.execute(
                "UPDATE harness_cycles SET observation=?", (json.dumps(observation),)
            )
        return 0

    monkeypatch.setattr(trial, "_run_command", failed_leaf)
    assert trial.main(["run", "--output", str(output), "--arm", "archive"]) == 1
    report = trial.summarize_arm(output, "archive", manifest)
    assert report["governor_cycle_count"] == 1
    assert "cycle 0 lineage 3 failed: leaf_timeout" in report["control_issues"]


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing_response",
        "unexpected_queue",
        "relabeled_geometry_failure",
        "probe",
    ],
)
def test_turn_capped_empty_leaf_requires_complete_zero_spend_evidence(
    tmp_path, monkeypatch, fault
):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, lineages=4, max_turns=1
    )
    policy = "candidate"
    invocation_caps = []
    missing_response = None

    def run_cycle(command, *, log, seed):
        nonlocal missing_response
        cycle = int(_arg_value(command, "--max-cycles")) - 1
        invocation_caps.append(int(_arg_value(command, "--max-promoted-per-cycle")))
        _fake_cycle(command, log=log, seed=seed, capped_leaf=2 if cycle == 0 else None)
        if cycle != 0:
            return 0
        run_dir = Path(_arg_value(command, "--run-dir"))
        if fault == "missing_response":
            response = run_dir / "llm/invoke_0001_leaf_2_cycle_0000_response.txt"
            missing_response = response.read_bytes()
            response.unlink()
        if fault == "relabeled_geometry_failure":
            session_path = run_dir / "sessions/cycle_0000_l2_session.json"
            session = json.loads(session_path.read_text())
            session["messages"][-1] = _tool_result(
                0,
                0,
                ok=False,
                payload={"error": "could not record qualified proposal source"},
            )
            session_path.write_text(json.dumps(session))
        with sqlite3.connect(_arg_value(command, "--db")) as conn:
            if fault == "unexpected_queue":
                conn.execute(
                    "UPDATE candidates SET lineage_id=2 WHERE cycle_id=0 AND lineage_id=3"
                )
            if fault == "probe":
                conn.execute(
                    "UPDATE harness_cycles SET eval_probe_count=1 WHERE cycle_id=0"
                )
        return 0

    monkeypatch.setattr(trial, "_run_command", run_cycle)
    arm = trial.run_arm(output, policy)
    if fault:
        assert arm["state"] == "censored"
        assert invocation_caps == [4]
        assert len(trial._database_snapshot(arm)["metrics"]) == 5
        if fault != "missing_response":
            return
        # The original completed calls stay charged once when independent
        # transcript evidence is restored and the persisted arm resumes.
        archived_response = (
            Path(arm["run_dir"])
            / "transcripts/cycle_0000/llm/invoke_0001_leaf_2_cycle_0000_response.txt"
        )
        assert isinstance(missing_response, bytes)
        archived_response.write_bytes(missing_response)
        arm = trial.run_arm(output, policy)
    assert arm["state"] == "complete", arm.get("reason")
    assert invocation_caps == [4, 2]
    assert [receipt["attempts_after"] for receipt in arm["invocations"]] == [5, 7]
    report = trial.summarize_arm(output, policy, manifest)
    assert report["comparable"], report["censor_reasons"]
    assert report["generated"]["attempts"] == 5
    capped = report["source_audits"][0]["lineages"][2]
    assert capped["verified_no_output_at_turn_cap"]
    assert not capped["issues"]


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing_staging",
        "staged_output",
        "symlink_staging",
        "unexpected_source_receipt",
        "wrong_marker",
        "unqualified_source",
        "queue",
        "probe",
    ],
)
def test_turn_capped_strategy_tag_rejection_needs_empty_staging(
    tmp_path, monkeypatch, fault
):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, lineages=4, max_turns=1
    )
    cycle_calls = []

    def run_cycle(command, *, log, seed):
        cycle = int(_arg_value(command, "--max-cycles")) - 1
        cycle_calls.append(cycle)
        _fake_cycle(command, log=log, seed=seed, capped_leaf=2 if not cycle else None)
        if cycle:
            return 0
        with sqlite3.connect(_arg_value(command, "--db")) as conn:
            parent = conn.execute(
                "SELECT design_hash FROM candidates WHERE cycle_id=-2"
            ).fetchone()[0]
            if fault == "queue":
                conn.execute(
                    "UPDATE candidates SET lineage_id=2 WHERE cycle_id=0 AND lineage_id=3"
                )
            if fault == "probe":
                conn.execute("UPDATE harness_cycles SET eval_probe_count=1")
        source = (
            "from harness.proposal_helpers import load_design_parent, write_candidate\n"
            f"sha = {parent!r}\n"
            'write_candidate("candidate_0.json", load_design_parent(sha), '
            'operator_family="unregistered", parent_design_hashes=[sha])\n'
        )
        if fault == "unqualified_source":
            source += "import subprocess\n"
        response = _tool_call("run_python", code=source, parent_design_hashes=[parent])
        run_dir = Path(_arg_value(command, "--run-dir"))
        (run_dir / "llm/invoke_0001_leaf_2_cycle_0000_response.txt").write_text(
            response
        )
        session_path = run_dir / "sessions/cycle_0000_l2_session.json"
        session = json.loads(session_path.read_text())
        session["messages"][1]["content"] = response
        payload = {
            "error": "candidate_0.json: missing compatible strategy. "
            "No candidates from this batch were staged.",
            "proposal_tag_rejected": fault != "wrong_marker",
        }
        if fault == "unexpected_source_receipt":
            payload["source_record"] = "qualified_proposals/unexpected.json"
        session["messages"][-1] = _tool_result(0, 0, ok=False, payload=payload)
        session_path.write_text(json.dumps(session))
        staging = run_dir / "cycle_0000_l2_staging"
        if fault == "symlink_staging":
            empty_dir = tmp_path / "empty-staging"
            empty_dir.mkdir()
            staging.symlink_to(empty_dir, target_is_directory=True)
        elif fault != "missing_staging":
            staging.mkdir()
        if fault == "staged_output":
            (staging / "candidate_0.json").write_text("{}")
        return 0

    monkeypatch.setattr(trial, "_run_command", run_cycle)
    arm = trial.run_arm(output, "candidate")
    if fault:
        assert arm["state"] == "censored"
        assert cycle_calls == [0]
        assert len(trial._database_snapshot(arm)["metrics"]) == 5
        return
    assert arm["state"] == "complete", arm.get("reason")
    assert cycle_calls == [0, 1]
    assert [receipt["attempts_after"] for receipt in arm["invocations"]] == [5, 7]
    report = trial.summarize_arm(output, "candidate", manifest)
    assert report["comparable"], report["censor_reasons"]
    leaf = report["source_audits"][0]["lineages"][2]
    assert leaf["verified_no_output_at_turn_cap"]
    call = leaf["calls"][0]
    assert call["classification"] == "geometry_or_data_source"
    assert not call["rejected_before_execution"]
    assert call["outcome"]["payload"]["proposal_tag_rejected"] is True


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "wrong_digest",
        "altered_preceding_response",
        "nonterminal_request",
        "request_context",
        "missing_dispatch",
        "staged_output",
        "unexpected_queue",
        "unexpected_probe",
        "different_session_error",
        "different_db_error_context",
    ],
)
def test_incomplete_model_call_stays_censored_even_with_matching_receipt(
    tmp_path, monkeypatch, fault
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch, lineages=4)
    audit = trial.p1_trial_audit
    verified_receipts = {}
    attest = fault is not None
    cycle_calls = []
    host_hash = "5" * 64

    def run_cycle(command, *, log, seed):
        cycle = int(_arg_value(command, "--max-cycles")) - 1
        cycle_calls.append(cycle)
        _fake_cycle(command, log=log, seed=seed, capped_leaf=2 if not cycle else None)
        if cycle:
            return 0
        run_dir = Path(_arg_value(command, "--run-dir"))
        session_path = run_dir / "sessions/cycle_0000_l2_session.json"
        session = json.loads(session_path.read_text())
        session.pop("stop_run")
        session["error_type"] = (
            "CodexStreamError"
            if fault == "different_session_error"
            else "CodexConnectError"
        )
        prior_text = _tool_call("query_db", entity="strategies")
        session["messages"][1]["content"] = prior_text
        session["messages"][-1] = _tool_result(0, 0)
        if fault == "missing_dispatch":
            session["messages"].pop()
        session_path.write_text(json.dumps(session))
        response = run_dir / "llm/invoke_0001_leaf_2_cycle_0000_response.txt"
        response.write_text(
            "altered" if fault == "altered_preceding_response" else prior_text
        )
        request = run_dir / "llm/invoke_0002_leaf_2_cycle_0000_request.json"
        request.write_text(
            json.dumps(
                {
                    "label": "leaf_2_cycle_0000",
                    "model": manifest["common"]["decision_model"],
                    "instructions": "fixture",
                    "input": []
                    if fault == "request_context"
                    else session["messages"][1:],
                }
            )
        )
        if fault == "nonterminal_request":
            request.with_name("invoke_0003_leaf_2_cycle_0000_request.json").write_bytes(
                request.read_bytes()
            )
        staging = run_dir / "cycle_0000_l2_staging"
        staging.mkdir()
        if fault == "staged_output":
            (staging / "unexpected.json").write_text("{}")
        req_digest = hashlib.sha256(request.read_bytes()).hexdigest()
        session_digest = hashlib.sha256(session_path.read_bytes()).hexdigest()
        verified_receipts[
            ("0" * 64 if fault == "wrong_digest" else req_digest, session_digest)
        ] = host_hash
        with sqlite3.connect(_arg_value(command, "--db")) as conn:
            observation = json.loads(
                conn.execute("SELECT observation FROM harness_cycles").fetchone()[0]
            )
            observation[2].update(
                error_type="CodexConnectError",
                terminal_reason="model broker transport unavailable",
                retryable_transient=True,
            )
            conn.execute(
                "UPDATE harness_cycles SET observation=?, error_context=?",
                (
                    json.dumps(observation),
                    json.dumps(
                        []
                        if fault == "different_db_error_context"
                        else [observation[2]]
                    ),
                ),
            )
            if fault == "unexpected_queue":
                conn.execute(
                    "UPDATE candidates SET lineage_id=2 WHERE cycle_id=0 AND lineage_id=3"
                )
            if fault == "unexpected_probe":
                conn.execute("UPDATE harness_cycles SET eval_probe_count=1")
        return 0

    monkeypatch.setattr(trial, "_run_command", run_cycle)
    # Even reinstating the old deployment hook must not waive missing responses.
    monkeypatch.setattr(
        audit,
        "_load_undelivered_receipts",
        lambda: verified_receipts if attest else {},
        raising=False,
    )
    arm = trial.run_arm(output, "candidate")
    assert arm["state"] == "censored"
    assert cycle_calls == [0]
    assert len(trial._database_snapshot(arm)["metrics"]) == 5
    if fault:
        return
    assert arm["reason"] == "unverified tool source budget"
    attest = True
    arm = trial.run_arm(output, "candidate")
    assert arm["state"] == "censored"
    assert cycle_calls == [0]
    report = trial.summarize_arm(output, "candidate", manifest)
    assert not report["comparable"]
    leaf = report["source_audits"][0]["lineages"][2]
    assert any("missing LLM request or response" in issue for issue in leaf["issues"])
    assert len(leaf["llm_requests"]) == 2 and len(leaf["llm_responses"]) == 1


def test_legacy_trial_is_reportable_but_cannot_run_or_become_comparable(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch)
    existing_summary = output / "summary.json"
    existing_summary.write_text('{"preserved": true}')
    manifest["schema_version"] = 1
    manifest.pop("seed_provenance")
    trial._write_json(output / trial.MANIFEST_NAME, manifest)
    with pytest.raises(ValueError, match="Historical trials"):
        trial.run_arm(output, "archive")
    assert trial.main(["summarize", "--output", str(output)]) == 1
    report = json.loads((output / "historical-summary.json").read_text())
    assert report["historical"] and not report["comparable"]
    assert report["arms"]["archive"]["actual_committed_attempts"] == 2
    assert json.loads(existing_summary.read_text()) == {"preserved": True}


def test_prepare_rejects_unverified_source_before_creating_output(tmp_path):
    args = _prepare_args(tmp_path)
    args.seed_provenance.write_text(json.dumps(["not the seed hash"] * 2))
    with pytest.raises(ValueError, match="unverified seed source"):
        trial.prepare_trial(args)
    assert not args.output.exists()


def test_mutated_proposal_receipt_blocks_next_batch_and_comparison(
    tmp_path, monkeypatch
):
    output, manifest = _prepared_with_seed_metrics(tmp_path, monkeypatch, lineages=4)

    def mutate_proof(command, *, log, seed):
        assert _arg_value(command, "--max-cycles") == "1"
        _fake_cycle(command, log=log, seed=seed)
        records = Path(_arg_value(command, "--run-dir")) / "qualified_proposals"
        proof = next(records.glob("*.json"))
        replacement = json.loads(proof.read_text())
        replacement["outputs"][0]["design_hash"] = "0" * 64
        proof.write_text(json.dumps(replacement))
        return 0

    monkeypatch.setattr(trial, "_run_command", mutate_proof)
    arm = trial.run_arm(output, "archive")
    assert arm["state"] == "censored"
    assert arm["reason"] == "unverified design ancestry"
    assert len(arm["invocations"]) == 1
    report = trial.summarize_arm(output, "archive", manifest)
    assert report["actual_committed_attempts"] == 6
    assert report["design_lineage_issues"]
    assert report["budget_status"] == "unverified"
    assert not report["comparable"]


@pytest.mark.parametrize(
    ("candidate_id", "edit"),
    [
        (4, "objective = 1.8"),
        (4, "objective = 1.8, objective_value = -1.8"),
        (
            4,
            "objective = 0.0, objective_value = 0.0, "
            "raw_json = json_set(raw_json, '$.metrics.max_elongation', 0.0)",
        ),
        (
            4,
            "feasibility = -1.0, raw_json = json_set(raw_json, '$.feasibility', -1.0)",
        ),
        (4, "objective_value = -1.8"),
        (4, "feasibility = 0.2"),
        (4, "is_feasible = 2"),
        (4, "raw_json = json_set(raw_json, '$.candidate_id', 9999)"),
        (4, "raw_json = json_set(raw_json, '$.experiment_id', json('true'))"),
        (4, "raw_json = json_set(raw_json, '$.problem', 'p3')"),
        (4, "raw_json = json_set(raw_json, '$.design_hash', 'other')"),
        (4, "raw_json = json_set(raw_json, '$.is_feasible', json('false'))"),
        (4, "raw_json = json_set(raw_json, '$.feasibility', 0.2)"),
        (4, "raw_json = json_set(raw_json, '$.error', 'failure')"),
        (4, "raw_json = json_set(raw_json, '$.metrics.max_elongation', 1.8)"),
        (
            4,
            "raw_json = json_set(raw_json, "
            "'$.runtime_provenance.solver_compatibility_key', 'runtime:other')",
        ),
        (4, "raw_json = '[]'"),
        (3, "feasibility = 0.0"),
        (3, "objective = 1.8"),
        (3, "is_feasible = 1"),
        (3, "raw_json = json_remove(raw_json, '$.error')"),
        (3, "raw_json = json_set(raw_json, '$.candidate_id', 9999)"),
        (1, "raw_json = '{'"),
        (4, "status = 'pending'"),
        (4, "status = 'done:failed'"),
        (4, "status = 'done:FAILURE'"),
    ],
)
def test_unbound_measurement_cannot_win_or_resume(
    tmp_path, monkeypatch, candidate_id, edit
):
    output, manifest = _prepared_with_seed_metrics(
        tmp_path, monkeypatch, generated_attempts=2
    )
    monkeypatch.setattr(trial, "_run_command", _fake_cycle)
    arm = trial.run_arm(output, "archive")
    assert arm["state"] == "complete"
    with sqlite3.connect(arm["db_path"]) as conn:
        if edit.startswith("status"):
            conn.execute(f"UPDATE candidates SET {edit} WHERE id=?", (candidate_id,))
        else:
            conn.execute(
                f"UPDATE metrics SET {edit} WHERE candidate_id=?", (candidate_id,)
            )
    report = trial.summarize_arm(output, "archive", manifest)
    assert not report["comparable"]
    assert report["actual_committed_attempts"] == 4
    assert report["unverified_measurement_candidate_ids"] == [candidate_id]
    if candidate_id == 4:
        assert report["generated"]["best_feasible_candidate_id"] is None
    assert trial.run_arm(output, "archive")["state"] == "censored"
