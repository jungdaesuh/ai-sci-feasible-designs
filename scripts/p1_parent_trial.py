#!/usr/bin/env python
# ruff: noqa: E402
"""Prepare, run and audit matched P1 parent-selection comparisons.

The budget counts committed high-fidelity worker attempts, including failures
and each arm's independent seed replays. Probe/refinement tools are disabled.
A short, interrupted or over-budget arm is censored, never a comparable result.

Repeated governor invocations each drain one proposal batch. Fresh HF trials
include matched controls for proposal width, surprise and archive ancestry.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, cast
from uuid import uuid4

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ai_scientist.memory import hash_payload
from ai_scientist.p3_enqueue import (
    PRE_EVALUATION_REJECTION_PREFIXES,
    design_input_policy_payload,
    enqueue_candidate,
    sanitize_qualified_boundary,
)
from harness.decision_client import P1_BROKER_MODEL, P1_BROKER_REASONING_EFFORT
from harness.process_registry import (
    ProcessRegistry,
    live_registered_pids,
    wait_for_child_exit,
)
from harness.promote import (
    attribute_rewards,
    compute_strategy_sha,
    populate_behavior_descriptors,
    sweep_strategies,
)
from harness.strategy_config import (
    P1SearchPolicy,
    is_candidate_search_policy,
    p1_shadow_policy,
    p1_signal_shadow_policy,
)
from harness.strategy_selection import NOVEL_LINEAGE_TOKEN
from scripts import p1_trial_audit
from scripts.p1_past_trial import verify_trial_design_inputs
from scripts.p1_trial_inputs import (
    ISOLATED_SEED_VERIFICATION,
    fresh_hf_history_scope,
    has_training_seed_origins,
    is_fresh_hf_registration,
    validate_fresh_hf_history,
    validate_isolated_seed_admission,
    validate_trial_seeds,
)
from scripts.p1_trial_records import (
    ALLOWED_FIELD_PERIODS,
    MATCHED_ARMS,
    TRIAL_SCHEMA_VERSION,
    arm_common,
    arm_policy,
    arm_storage,
    new_arm_attempt,
    trial_measurements,
)
from scripts.p1_trial_records import (
    ANCESTRY_POLICIES as _ANCESTRY_POLICIES,
)
from scripts.p1_trial_records import ARMS as ARMS  # noqa: PLC0414 - legacy callers
from scripts.p1_trial_records import (
    CANDIDATE_ANCESTRY_POLICIES as _CANDIDATE_ANCESTRY_POLICIES,
)
from scripts.p1_trial_records import read_json as _read_json
from scripts.p1_trial_records import trial_arms as _trial_arms
from scripts.p1_trial_records import write_json as _write_json

MANIFEST_NAME = "trial.json"
_CANDIDATE_ANCESTRY_WIDTH: Final = 4
_SIGNAL_SHADOW_PLAN_KEY: Final = "signal_shadow_plan_json"

_audit_cycle = p1_trial_audit._audit_cycle
audit_python_source = p1_trial_audit.audit_python_source


def _environment(seed: int) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(seed)
    bootstrap = f"{_REPO_ROOT / 'constellaration' / 'src'}:{_REPO_ROOT}"
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{bootstrap}:{previous}" if previous else bootstrap
    return env


def _run_command(command: list[str], *, log: Path, seed: int) -> int:
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"command": command, "started_at": _now()}) + "\n")
        handle.flush()
        result = subprocess.run(
            command,
            cwd=_REPO_ROOT,
            env=_environment(seed),
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return result.returncode


@contextmanager
def _seed_interrupts() -> Iterator[Callable[[], bool]]:
    """Record termination requests until the owned child group is settled."""
    interrupted = False

    def was_interrupted() -> bool:
        return interrupted

    if threading.current_thread() is not threading.main_thread():
        yield was_interrupted
        return
    previous = {}

    def interrupt(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, interrupt)
        yield was_interrupted
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _run_seed_worker(
    command: list[str], *, log: Path, seed: int, run_dir: Path, deadline: float
) -> tuple[int | None, str]:
    """Run one scoped worker within the seed batch's monotonic deadline."""
    stop = run_dir / "STOP"
    if stop.exists():
        return None, "aborted_by_stop"
    if time.monotonic() >= deadline:
        return None, "timed_out"

    registry = ProcessRegistry(run_dir)
    with _seed_interrupts() as interrupted, log.open("a", encoding="utf-8") as handle:
        if interrupted():
            return None, "interrupted"
        handle.write(json.dumps({"command": command, "started_at": _now()}) + "\n")
        handle.flush()
        process = subprocess.Popen(
            command,
            cwd=_REPO_ROOT,
            env=_environment(seed),
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        child_id = None
        state = "completed"
        try:
            child_id = registry.register_child(
                kind="eval_worker", pid=process.pid, cmd=command, label="common_seed"
            )
            while not interrupted():
                if stop.exists():
                    state = "aborted_by_stop"
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    state = "timed_out"
                    break
                if wait_for_child_exit(process.pid, min(0.1, remaining)):
                    break
        finally:
            # A completed worker can leave descendants. The unreaped leader
            # reserves its group ID through this signal, even after exit.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
            if child_id is not None:
                registry.unregister_child(child_id)
        if interrupted():
            state = "interrupted"
        return process.returncode, state


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_turn_limit(max_turns: int) -> None:
    if type(max_turns) is not int or max_turns <= 0:
        raise ValueError("max-turns must be a positive integer")


def _candidate_ancestry_limits_match(common: dict) -> bool:
    return (
        common["parallel_lineages_k"]
        == common["workers"]
        == common["promotion_cap"]
        == _CANDIDATE_ANCESTRY_WIDTH
        and type(common["generated_attempts"]) is int
        and common["max_cycles"] >= common["generated_attempts"] > 0
        and common["bounded_proposal_width"] is True
        and common["tool_policy"] == {"eval_probe": "off", "alm_refine": "off"}
    )


def _effective_reasoning_effort(
    client: str, model: str, effort: str | None
) -> str | None:
    """Resolve transport defaults at preparation and before new proposals only."""
    if client != "openai-codex":
        if effort is not None:
            raise ValueError("Only openai-codex accepts a registered reasoning effort")
        return None
    if not os.environ.get("P1_BROKER_SOCKET"):
        return effort
    if model != P1_BROKER_MODEL or effort not in (None, P1_BROKER_REASONING_EFFORT):
        raise ValueError("Trial model or reasoning effort conflicts with the broker")
    return P1_BROKER_REASONING_EFFORT


def prepare_trial(args: argparse.Namespace) -> dict:
    """Create independent queues with identical, explicitly tagged seed shapes.

    Preparation imports no historic metric labels and launches no physics work.
    Every source boundary and command is pinned before any arm can be executed.
    Retry incomplete preparation with the same arguments.
    """
    if min(args.generated_attempts, args.max_cycles, args.parallel_lineages_k) <= 0:
        raise ValueError(
            "generated-attempts, max-cycles, and parallel-lineages-k must be positive"
        )
    _validate_turn_limit(args.max_turns)
    effort = _effective_reasoning_effort(
        args.decision_client, args.decision_model, args.decision_reasoning_effort
    )
    if not math.isfinite(args.eval_timeout_sec) or args.eval_timeout_sec <= 0:
        raise ValueError("eval-timeout-sec must be finite and positive")
    if len(args.seed_boundary) != 2:
        raise ValueError("This pilot requires exactly two common seed boundaries")
    if not 0 <= args.trial_seed <= 4_294_967_295:
        raise ValueError("trial-seed must be in the PYTHONHASHSEED integer domain")
    candidate_ancestry_arm = getattr(args, "candidate_ancestry_arm", None)
    if (
        candidate_ancestry_arm is not None
        and candidate_ancestry_arm not in _CANDIDATE_ANCESTRY_POLICIES
    ):
        raise ValueError("Unknown candidate ancestry trial arm")
    output = args.output.absolute()
    python = args.physics_python.absolute()  # Preserve virtualenv symlinks.
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"Physics interpreter is not executable: {python}")
    seed_sources = []
    for index, path in enumerate(args.seed_boundary):
        source = path.absolute()
        source_bytes = source.read_bytes()
        boundary = sanitize_qualified_boundary(json.loads(source_bytes))
        if boundary["n_field_periods"] not in ALLOWED_FIELD_PERIODS:
            raise ValueError(f"Common seed {source} must have three field periods")
        encoded = json.dumps(boundary, sort_keys=True, separators=(",", ":"))
        seed_sources.append(
            {
                "index": index,
                "source": str(source),
                "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
                "canonical_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
                "design_hash": hash_payload(boundary),
                "boundary": boundary,
            }
        )
    if len({seed["canonical_sha256"] for seed in seed_sources}) != 2:
        raise ValueError("The two starting boundaries must be distinct")
    seed_paths = [Path(seed["source"]) for seed in seed_sources]
    admission = getattr(args, "isolated_seed_admission", None)
    history_roots = getattr(args, "fresh_hf_history", None)
    if admission is not None:
        if candidate_ancestry_arm is None or history_roots:
            raise ValueError(
                "Isolated seed admission requires one candidate ancestry arm and "
                "no local history inventory"
            )
        seed_provenance = validate_isolated_seed_admission(seed_paths, admission)
    else:
        seed_provenance = validate_trial_seeds(
            seed_paths,
            args.seed_provenance.absolute(),
            training_only=candidate_ancestry_arm is not None,
        )
    if not _provenance_matches_seeds(seed_provenance, seed_sources):
        raise ValueError("Verified provenance does not match the common seed bytes")
    if history_roots and (
        args.parallel_lineages_k < 2 or args.max_cycles < args.generated_attempts
    ):
        raise ValueError(
            "Fresh HF comparisons require at least two parallel tracks and "
            "a cycle ceiling that can accommodate the full serial budget"
        )
    common = {
        "physics_python": str(python),
        "trial_seed": args.trial_seed,
        "seed_attempts": len(seed_sources),
        "generated_attempts": args.generated_attempts,
        "total_attempts": len(seed_sources) + args.generated_attempts,
        "max_cycles": args.max_cycles,
        "decision_client": args.decision_client,
        "decision_model": args.decision_model,
        "decision_reasoning_effort": effort,
        "max_turns": args.max_turns,
        "eval_timeout_sec": args.eval_timeout_sec,
        "skip_preflight": args.skip_preflight,
        "provider_randomness": (
            "not controlled; one pilot is not a statistical comparison"
        ),
        "tool_policy": {"eval_probe": "off", "alm_refine": "off"},
        "workers": args.parallel_lineages_k,
        "parallel_lineages_k": args.parallel_lineages_k,
        "promotion_cap": args.parallel_lineages_k,
        "allowed_field_periods": list(ALLOWED_FIELD_PERIODS),
        "qualified_design_inputs": True,
        "bounded_proposal_width": True,
    }
    if candidate_ancestry_arm is not None:
        if not _candidate_ancestry_limits_match(common):
            raise ValueError(
                "Candidate ancestry arms require four parallel tracks and "
                "a cycle ceiling that can accommodate the full serial budget"
            )
        if not has_training_seed_origins(seed_provenance):
            raise ValueError("Candidate ancestry arms require direct HF TRAIN seeds")
        common["candidate_ancestry_arm"] = candidate_ancestry_arm
    path = output / MANIFEST_NAME
    if history_roots:
        if path.is_file():
            frozen = _read_json(path)["common"].get("fresh_hf_history")
            roots, excluded = fresh_hf_history_scope(history_roots, exclude_root=output)
            if (
                not is_fresh_hf_registration(frozen)
                or frozen["source_provenance_sha256"] != hash_payload(seed_provenance)
                or frozen["history_root_sha256"] != roots
                or frozen["excluded_root_sha256"] != excluded
            ):
                raise ValueError("Retry preparation with the original fresh HF inputs")
            common["fresh_hf_history"] = frozen
        else:
            common["fresh_hf_history"] = validate_fresh_hf_history(
                seed_provenance, history_roots, exclude_root=output
            )
    manifest = {
        "schema_version": TRIAL_SCHEMA_VERSION,
        "created_at": _now(),
        "common": common,
        "seeds": seed_sources,
        "seed_provenance": seed_provenance,
        "arms": {},
    }
    lock_path = output / "prepare.lock"
    if (
        output.exists()
        and not path.exists()
        and any(
            entry != lock_path
            and not re.fullmatch(r"trial\.json\.[0-9a-f]{32}\.tmp", entry.name)
            for entry in output.iterdir()
        )
    ):
        raise ValueError(f"Output exists without a trial manifest: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is preparing {output}") from None
        if path.exists():
            registered = _read_json(path)
            if set(registered["arms"]) == set(_trial_arms(registered)):
                raise ValueError(
                    f"Output already exists; use run/summarize to resume: {output}"
                )
            if (
                not history_roots
                and "bounded_proposal_width" not in registered["common"]
            ):
                common.pop("bounded_proposal_width")
            if any(
                registered.get(key) != manifest[key]
                for key in ("schema_version", "common", "seeds", "seed_provenance")
            ):
                raise ValueError("Retry preparation with the original trial arguments")
            manifest = registered
        else:
            _write_json(path, manifest)
        prepare_arms(output, manifest, _trial_arms(manifest))
    return manifest


def prepare_arms(output: Path, manifest: dict, policies: tuple[str, ...]) -> None:
    """Initialize the selected policies with the admitted starting shapes."""
    seed_sources = manifest["seeds"]
    for policy in policies:
        if policy in manifest["arms"]:
            continue
        common = arm_common(manifest, policy)
        attempt_dir = new_arm_attempt(output / policy)
        db_path, run_root = arm_storage(attempt_dir)
        command = [
            common["physics_python"],
            "-m",
            "scripts.p3_init_run",
            "--problem",
            "p1",
            "--db",
            str(db_path),
            "--run-root",
            str(run_root),
            "--tag",
            f"parent_trial_{policy}",
        ]
        log = attempt_dir / "prepare.log"
        if _run_command(command, log=log, seed=common["trial_seed"]):
            raise RuntimeError(f"Initialization failed for {policy}; see {log}")
        with closing(sqlite3.connect(db_path)) as conn:
            conn.row_factory = sqlite3.Row
            experiment = conn.execute("SELECT * FROM experiments").fetchone()
            if experiment is None:
                raise RuntimeError(
                    f"Initialization produced no experiment for {policy}"
                )
            experiment_id = int(experiment["id"])
            config = json.loads(experiment["config_json"])
            run_dir = Path(config["run_dir"])
            # The trial registration owns this arm's policy, including on restart.
            config.pop("p1_search_policy", None)
            config["parent_trial"] = {
                "policy": policy,
                "common": common,
                "seed_provenance": manifest["seed_provenance"],
            }
            config["design_input_policy"] = design_input_policy_payload(
                ALLOWED_FIELD_PERIODS, True
            )
            conn.execute(
                "UPDATE experiments SET config_json = ? WHERE id = ?",
                (json.dumps(config), experiment_id),
            )
            seed_ids = []
            for seed in seed_sources:
                index = int(seed["index"])
                cycle_id = -len(seed_sources) + index
                staging = attempt_dir / f"seed_{index}_staging"
                strategies = staging / "strategies"
                strategies.mkdir(parents=True)
                text = (
                    "---\nsummary: Common starting boundary "
                    + str(index + 1)
                    + "\nparents: []\n---\n"
                    + "Use small coefficient changes to improve the official P1 "
                    + "constraint distances and maximum elongation from this seed.\n"
                )
                content_sha = compute_strategy_sha(text)
                (strategies / f"{content_sha}.md").write_text(text)
                sweep = sweep_strategies(conn, staging, experiment_id)
                if sweep.skipped or len(sweep.inserted) != 1:
                    raise RuntimeError(f"Could not register common seed {index}")
                strategy_sha = sweep.inserted[0]
                (run_dir / "strategies").mkdir(exist_ok=True)
                (run_dir / "strategies" / f"{content_sha}.md").write_text(text)
                record = enqueue_candidate(
                    conn,
                    experiment_id=experiment_id,
                    problem="p1",
                    run_dir=run_dir,
                    batch_id=cycle_id,
                    boundary=seed["boundary"],
                    seed=common["trial_seed"] + index,
                    move_family="common_seed",
                    parents=[],
                    knobs={"common_seed_index": index},
                    novelty_score=None,
                    operator_family=strategy_sha,
                    model_route="p1_parent_trial/common_seed",
                    cycle_id=cycle_id,
                )
                if record is None:
                    raise RuntimeError(f"Could not queue common seed {index}")
                seed_ids.append(record.candidate_id)
            conn.commit()
        manifest["arms"][policy] = {
            "db_path": str(db_path),
            "run_dir": str(run_dir),
            "experiment_id": experiment_id,
            "seed_candidate_ids": seed_ids,
            "state": "prepared",
            "invocations": [],
        }
        _write_json(output / MANIFEST_NAME, manifest)


def _provenance_matches_seeds(provenance: object, seeds: list[dict]) -> bool:
    if not isinstance(provenance, dict):
        return False
    receipt_hash = provenance.get("receipt_sha256")
    receipts = provenance.get("seeds")
    return (
        isinstance(receipt_hash, str)
        and re.fullmatch(r"[0-9a-f]{64}", receipt_hash) is not None
        and isinstance(receipts, list)
        and len(receipts) == len(seeds) == 2
        and all(
            isinstance(receipt, dict)
            and isinstance(receipt.get("origin"), dict)
            and receipt["origin"]
            and receipt.get("source_sha256") == seed.get("source_sha256")
            and receipt.get("design_hash") == seed.get("design_hash")
            and bool(seed.get("design_hash"))
            for receipt, seed in zip(receipts, seeds, strict=True)
        )
    )


def _registered_trial_issues(manifest: dict, policy: str, config: dict) -> list[str]:
    if manifest.get("schema_version") != TRIAL_SCHEMA_VERSION:
        return [
            "historical or unsupported trial schema has no qualified seed registration"
        ]
    common = arm_common(manifest, policy)
    provenance = manifest.get("seed_provenance")
    issues = []
    provenance_matches = _provenance_matches_seeds(provenance, manifest["seeds"])
    if not provenance_matches:
        issues.append("missing or mismatched qualified seed registration")
    if "candidate_ancestry_arm" in common and (
        common["candidate_ancestry_arm"] != policy
        or not _candidate_ancestry_limits_match(common)
        or not isinstance(provenance, dict)
        or not provenance_matches
        or not has_training_seed_origins(provenance)
    ):
        issues.append("missing or mismatched candidate ancestry arm controls")
    if "fresh_hf_history" in common:
        history = common["fresh_hf_history"]
        if (
            not isinstance(provenance, dict)
            or not provenance_matches
            or not is_fresh_hf_registration(history)
            or history["source_provenance_sha256"] != hash_payload(provenance)
            or any(
                seed["origin"].get("kind") != "hf_train" for seed in provenance["seeds"]
            )
            or history["seed_design_hashes"]
            != sorted(seed["design_hash"] for seed in manifest["seeds"])
            or common.get("bounded_proposal_width") is not True
        ):
            issues.append("missing or mismatched fresh HF history exclusion receipt")
    if (
        config.get("design_input_policy")
        != design_input_policy_payload(ALLOWED_FIELD_PERIODS, True)
        or common.get("allowed_field_periods") != list(ALLOWED_FIELD_PERIODS)
        or common.get("qualified_design_inputs") is not True
    ):
        issues.append("missing or mismatched experiment design input policy")
    registered = config.get("parent_trial") or {}
    if (
        registered.get("policy") != policy
        or registered.get("common") != common
        or registered.get("seed_provenance") != provenance
    ):
        issues.append("trial registration differs from the experiment")
    if (
        not common["workers"]
        >= common["parallel_lineages_k"]
        == common["promotion_cap"]
        > 0
        or common["workers"] != manifest["common"]["parallel_lineages_k"]
        or common["seed_attempts"] != len(manifest["seeds"])
        or common["total_attempts"]
        != common["seed_attempts"] + common["generated_attempts"]
    ):
        issues.append("registered lineage and attempt limits disagree")
    return issues


def _verify_isolated_seed_mount(manifest: dict) -> None:
    provenance = manifest.get("seed_provenance")
    if not isinstance(provenance, dict) or (
        provenance.get("verification_mode") != ISOLATED_SEED_VERIFICATION
    ):
        return
    pinned = validate_isolated_seed_admission(
        [Path(seed["source"]) for seed in manifest["seeds"]],
        Path(provenance["receipt_path"]),
    )
    if pinned != provenance or not _provenance_matches_seeds(pinned, manifest["seeds"]):
        raise ValueError("Isolated seed admission changed since registration")


def _arm_checkpoint(output: Path, policy: str, initial: dict) -> dict:
    path = output / policy / "arm.json"
    if not path.exists():
        return dict(initial)
    arm = _read_json(path)
    if any(
        arm.get(key) != initial[key]
        for key in ("db_path", "run_dir", "experiment_id", "seed_candidate_ids")
    ):
        raise ValueError(f"{policy} arm identity differs from the trial manifest")
    return arm


def _database_snapshot(arm: dict) -> dict:
    db_uri = Path(arm["db_path"]).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db_uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        experiment = dict(
            conn.execute(
                "SELECT * FROM experiments WHERE id = ?", (arm["experiment_id"],)
            ).fetchone()
        )
        candidates = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM candidates WHERE experiment_id = ? ORDER BY id",
                (arm["experiment_id"],),
            )
        ]
        metrics = trial_measurements(
            conn, arm["experiment_id"], experiment["constellaration_sha"]
        )
        cycles = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM harness_cycles WHERE experiment_id = ? "
                "ORDER BY cycle_id, id",
                (arm["experiment_id"],),
            )
        ]
        strategies = [
            dict(row)
            for row in conn.execute(
                "SELECT sha, surprise_ema, visits FROM strategies "
                "WHERE experiment_id = ? ORDER BY sha",
                (arm["experiment_id"],),
            )
        ]
        conductor_decisions = []
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='conductor_decisions'"
        ).fetchone():
            conductor_decisions = [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM conductor_decisions "
                    "WHERE experiment_id = ? ORDER BY id",
                    (arm["experiment_id"],),
                )
            ]
    return {
        "experiment": experiment,
        "candidates": candidates,
        "metrics": metrics,
        "cycles": cycles,
        "strategies": strategies,
        "conductor_decisions": conductor_decisions,
    }


def _seed_attribution(arm: dict) -> None:
    # The replay marker shares the reward transaction: a crash cannot add visits twice.
    with sqlite3.connect(arm["db_path"]) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT config_json FROM experiments WHERE id = ?", (arm["experiment_id"],)
        ).fetchone()
        config = json.loads(row[0])
        trial_config = config["parent_trial"]
        if trial_config.get("seed_attribution_completed"):
            return
        for candidate_id in arm["seed_candidate_ids"]:
            candidate = conn.execute(
                "SELECT cycle_id FROM candidates WHERE id = ?", (candidate_id,)
            ).fetchone()
            if (
                conn.execute(
                    "SELECT COUNT(*) FROM metrics WHERE candidate_id = ?",
                    (candidate_id,),
                ).fetchone()[0]
                != 1
            ):
                raise ValueError(
                    "Seed attribution requires exactly one measured attempt per seed"
                )
            cycle_id = int(candidate[0])
            attribute_rewards(conn, cycle_id, arm["experiment_id"])
            populate_behavior_descriptors(
                conn, cycle_id=cycle_id, experiment_id=arm["experiment_id"]
            )
        trial_config["seed_attribution_completed"] = True
        conn.execute(
            "UPDATE experiments SET config_json = ? WHERE id = ?",
            (json.dumps(config), arm["experiment_id"]),
        )
        conn.commit()


def _governor_command(
    common: dict,
    arm: dict,
    policy: str,
    next_cycle: int,
    attempts_before: int | None = None,
) -> list[str]:
    if attempts_before is None:
        attempts_before = int(common["seed_attempts"])
    command = [
        common["physics_python"],
        "-m",
        "harness.governor",
        "--problem",
        "p1",
        "--db",
        arm["db_path"],
        "--experiment-id",
        str(arm["experiment_id"]),
        "--run-dir",
        arm["run_dir"],
        "--decision-client",
        common["decision_client"],
        "--decision-model",
        common["decision_model"],
        "--max-turns",
        str(common["max_turns"]),
        "--workers",
        str(common["workers"]),
        "--parallel-lineages-k",
        str(common["parallel_lineages_k"]),
        "--max-candidates-per-lineage",
        "1",
        "--max-cycles",
        str(next_cycle + 1),
        "--alm-refine",
        "off",
        "--eval-probe",
        "off",
        "--p1-search-policy",
        policy,
        "--llm-log-mode",
        "files",
        "--activity-trace",
        "--sleep-sec",
        "0",
        "--reclaim-after-sec",
        "0",
        "--eval-timeout-sec",
        str(common["eval_timeout_sec"]),
    ]
    if common.get("qualified_design_inputs"):
        command += [
            "--max-promoted-per-cycle",
            str(_cycle_promotion_cap(common, attempts_before)),
            "--allowed-field-periods",
            ",".join(map(str, common["allowed_field_periods"])),
            "--qualified-design-inputs",
        ]
    if common["decision_reasoning_effort"]:
        command += ["--decision-reasoning-effort", common["decision_reasoning_effort"]]
    if common["skip_preflight"]:
        command += ["--skip-preflight"]
    if common.get("bounded_proposal_width"):
        command += ["--bounded-proposal-width"]
    return command


def _cycle_promotion_cap(common: dict, attempts_before: int) -> int:
    return min(common["promotion_cap"], common["total_attempts"] - attempts_before)


def _cycle_lineage_ids(
    common: dict, cycle_id: int, attempts_before: int
) -> tuple[int, ...]:
    return p1_trial_audit.scheduled_lineage_ids(common, cycle_id, attempts_before)


def _archive_cycle_transcripts(run_dir: Path, cycle_id: int) -> None:
    # The guide client resets its counter/label in each governor subprocess.
    # Move the completed invocation's directory before that name can be reused.
    archive = run_dir / "transcripts" / f"cycle_{cycle_id:04d}" / "llm"
    current = run_dir / "llm"
    if current.exists() and not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        current.rename(archive)


def _recover_completed_transcripts(run_dir: Path, cycles: list[dict]) -> None:
    """Recover the exit-before-archive boundary before another LLM can log.

    Proposal labels identify their cycle. Unscoped guide files belong to the
    latest completed invocation; unrecorded cycle evidence blocks a restart.
    """
    current = run_dir / "llm"
    if not current.exists():
        return
    cycle_ids = {int(cycle["cycle_id"]) for cycle in cycles}
    files = [path for path in current.iterdir() if path.is_file()]
    if not files:
        current.rmdir()
        return
    if not cycle_ids:
        raise RuntimeError("Unrecorded LLM transcripts prevent a safe restart")
    destinations = []
    for source in files:
        label = re.search(r"_cycle_(\d+)_(?:request|response)\.", source.name)
        cycle_id = int(label[1]) if label else max(cycle_ids)
        if cycle_id not in cycle_ids:
            raise RuntimeError("Unrecorded LLM cycle prevents a safe restart")
        destination = (
            run_dir / "transcripts" / f"cycle_{cycle_id:04d}" / "llm" / source.name
        )
        if destination.exists() and destination.read_bytes() != source.read_bytes():
            raise RuntimeError(
                "Conflicting archived LLM evidence prevents a safe restart"
            )
        destinations.append((source, destination))
    for source, destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.replace(destination)
    current.rmdir()


def _seed_identity_issues(arm: dict, manifest: dict, snapshot: dict) -> list[str]:
    issues = []
    by_id = {candidate["id"]: candidate for candidate in snapshot["candidates"]}
    if len(set(arm["seed_candidate_ids"])) != len(arm["seed_candidate_ids"]) or len(
        arm["seed_candidate_ids"]
    ) != len(manifest["seeds"]):
        return ["common seed candidate registry differs from the manifest"]
    for index, source in enumerate(manifest["seeds"]):
        candidate = by_id.get(arm["seed_candidate_ids"][index])
        if candidate is None:
            issues.append("missing common seed candidate")
            continue
        try:
            boundary = json.loads(candidate["params_json"])
        except json.JSONDecodeError:
            issues.append(f"common seed {index} has invalid boundary JSON")
            continue
        encoded = json.dumps(boundary, sort_keys=True, separators=(",", ":"))
        expected_seed = manifest["common"]["trial_seed"] + index
        if hashlib.sha256(encoded.encode()).hexdigest() != source["canonical_sha256"]:
            issues.append(f"common seed {index} geometry differs from manifest")
        if (
            source.get("design_hash")
            and candidate["design_hash"] != source["design_hash"]
        ):
            issues.append(f"common seed {index} queue hash differs from manifest")
        if candidate["seed"] != expected_seed:
            issues.append(f"common seed {index} RNG integer differs from manifest")
        if (
            candidate["problem"] != "p1"
            or candidate["cycle_id"] != -len(manifest["seeds"]) + index
            or candidate["lineage_id"] != 0
            or candidate["model_route"] != "p1_parent_trial/common_seed"
        ):
            issues.append(f"common seed {index} queue identity differs from manifest")
        for metric in snapshot["metrics"]:
            if metric["candidate_id"] != candidate["id"]:
                continue
            meta = metric["raw"].get("meta")
            if not isinstance(meta, dict) or meta.get("seed") != expected_seed:
                issues.append(
                    f"common seed {index} executing metadata RNG differs from manifest"
                )
    return issues


def _control_issues(
    arm: dict,
    common: dict,
    snapshot: dict,
    policy: str,
    audits: list[dict],
    *,
    measured_cycles: dict[str, int],
    recovering: bool = False,
) -> list[str]:
    issues = []
    cycles = snapshot["cycles"]
    cycle_ids = [cycle["cycle_id"] for cycle in cycles]
    invocations = arm["invocations"]
    lineage_count = common["parallel_lineages_k"]
    if cycle_ids != list(range(len(cycles))) or len(cycles) > common["max_cycles"]:
        issues.append("cycle history is discontinuous or exceeds its ceiling")
    if [invocation["cycle_id"] for invocation in invocations] != cycle_ids:
        issues.append("governor invocation and cycle histories differ")
    conductor_decisions = snapshot["conductor_decisions"]
    expected_conductor_cycles = cycle_ids if lineage_count > 1 else []
    if [
        decision["cycle_id"] for decision in conductor_decisions
    ] != expected_conductor_cycles:
        issues.append("conductor registration and cycle histories differ")
    decisions_by_cycle = {row["cycle_id"]: row for row in conductor_decisions}
    audits_by_cycle = {row["cycle_id"]: row for row in audits}

    seed_ids = set(arm["seed_candidate_ids"])
    candidates = [row for row in snapshot["candidates"] if row["id"] not in seed_ids]
    measured_ids = [row["candidate_id"] for row in snapshot["metrics"]]
    if any(row["cycle_id"] not in cycle_ids for row in candidates):
        issues.append("generated work exists outside registered cycles")
    attempts_before = int(common["seed_attempts"])
    for cycle in cycles:
        cycle_id = cycle["cycle_id"]
        label = f"cycle {cycle_id}"
        promoted = [row for row in candidates if row["cycle_id"] == cycle_id]
        attempted = sum(measured_ids.count(row["id"]) for row in promoted)
        attempts_after = attempts_before + attempted
        cap = _cycle_promotion_cap(common, attempts_before)
        expected_lineage_ids = _cycle_lineage_ids(common, cycle_id, attempts_before)
        matching = [
            invocation
            for invocation in invocations
            if invocation["cycle_id"] == cycle_id
        ]
        if len(matching) != 1:
            issues.append(f"{label} lacks one invocation receipt")
        else:
            receipt = matching[0]
            if receipt["command"] != _governor_command(
                common, arm, policy, cycle_id, attempts_before
            ):
                issues.append(f"{label} command differs from registered controls")
            if receipt.get("attempts_before") != attempts_before or (
                receipt.get("state") != "running"
                and receipt.get("attempts_after") != attempts_after
            ):
                issues.append(f"{label} attempt receipt differs from measured history")
            state = receipt.get("state")
            if not (
                (state == "finished" and receipt.get("returncode") == 0)
                or (state == "recovered" and receipt.get("returncode") is None)
                or (state == "running" and recovering and cycle_id == cycle_ids[-1])
            ):
                issues.append(f"{label} invocation was interrupted or failed")
        attempts_before = attempts_after

        complete = cycle["eval_state"] == "completed" or (
            not promoted and cycle["eval_state"] == "not_started"
        )
        if not complete or not cycle["attribution_completed"]:
            issues.append(f"{label} is not fully attributed and completed")
        if (
            cap <= 0
            or not len(promoted) == cycle["inserted"] <= cap
            or attempted > cap
            or cycle["eval_probe_count"]
        ):
            issues.append(f"{label} violated promotion/probe controls")
        if attempted != len(promoted):
            issues.append(f"{label} promoted candidates and committed attempts differ")
        if cycle.get("model") != common["decision_model"]:
            issues.append(f"{label} executed model differs from registered model")
        audited_sessions = audits_by_cycle[cycle_id]["lineages"]
        audited_lineages = {
            session["lineage_id"]: session.get("turn_count")
            for session in audited_sessions
        }
        if any(
            type(turns) is int and turns > common["max_turns"]
            for turns in audited_lineages.values()
        ):
            issues.append(f"{label} exceeded the registered proposal turn limit")

        terminal = [row["status"].split(":", 1)[0] for row in promoted]
        if (
            len(promoted) != terminal.count("done") + terminal.count("failed")
            or cycle["evaluated_count"] != terminal.count("done")
            or cycle["failed_count_cycle"] != terminal.count("failed")
        ):
            issues.append(
                f"{label} completed/failed worker counts differ from the queue"
            )
        lineages = [row["lineage_id"] for row in promoted]
        if len(lineages) != len(set(lineages)) or any(
            lineage not in expected_lineage_ids for lineage in lineages
        ):
            issues.append(f"{label} violated per-lineage promotion controls")
        expected_empty_error = None
        if lineage_count > 1:
            decision = decisions_by_cycle.get(cycle_id)
            if not _registered_plans(decision, policy, lineage_count, measured_cycles):
                issues.append(f"{label} lacks a registered three-period lineage plan")
            if (
                policy == "candidate-ancestry-physics"
                or (
                    decision is not None
                    and decision.get(_SIGNAL_SHADOW_PLAN_KEY) is not None
                )
            ) and not _valid_lineage_plan(
                _chosen_plan(decision, _SIGNAL_SHADOW_PLAN_KEY),
                lineage_count,
                cycle_id,
                measured_cycles,
            ):
                issues.append(f"{label} lacks a registered ancestry signal shadow plan")
            try:
                leaves = json.loads(cycle["observation"] or "null")
            except json.JSONDecodeError:
                leaves = None
            if not isinstance(leaves, list) or (
                any(not isinstance(leaf, dict) for leaf in leaves)
                or [leaf.get("lineage_id") for leaf in leaves]
                != list(expected_lineage_ids)
            ):
                issues.append(f"{label} has missing or unexpected lineage outcomes")
            else:
                verified_empty = {
                    session["lineage_id"]
                    for session in audited_sessions
                    if session.get("verified_no_output_at_turn_cap") is True
                }
                confirmed_empty = {
                    leaf["lineage_id"]
                    for leaf in leaves
                    if leaf["lineage_id"] not in lineages
                    and leaf.get("error_type") == p1_trial_audit.MAX_TURNS_NO_OUTPUT
                    and leaf.get("terminal_reason") is None
                    and leaf.get("retryable_transient") is False
                    and leaf.get("stop_run") is False
                    and leaf.get("stop_reason") is None
                }
                if confirmed_empty != verified_empty:
                    issues.append(
                        f"{label} audited empty sessions differ from lineage outcomes"
                    )
                failed = [leaf for leaf in leaves if leaf.get("error_type")]
                for leaf in failed:
                    if leaf["lineage_id"] not in confirmed_empty:
                        issues.append(
                            f"{label} lineage {leaf['lineage_id']} failed: {leaf['error_type']}"
                        )
                if confirmed_empty and len(confirmed_empty) == len(failed):
                    expected_empty_error = (
                        "all_parallel_leaves_failed"
                        if len(failed) == len(leaves)
                        else "partial_parallel_leaves_failed"
                    )
                if any(
                    leaf.get("turn_count") != audited_lineages.get(leaf["lineage_id"])
                    for leaf in leaves
                ):
                    issues.append(
                        f"{label} lineage outcomes and session turn counts differ"
                    )
        allowed_cycle_errors = (
            (None, "candidate_validation_failed")
            if expected_empty_error is None
            else (expected_empty_error,)
        )
        if cycle.get("error_type") not in allowed_cycle_errors:
            issues.append(
                f"{label} proposal generation failed: {cycle.get('error_type')}"
            )
    return issues


def _chosen_plan(decision: dict | None, key: str = "chosen_plan_json") -> list[dict]:
    if decision is None:
        return []
    try:
        plan = json.loads(decision[key])
    except (KeyError, TypeError, json.JSONDecodeError):
        return []
    if isinstance(plan, list) and all(isinstance(leaf, dict) for leaf in plan):
        return plan
    return []


def _measured_parent_cycles(snapshot: dict) -> dict[str, int]:
    """Index eligible parents by the cycle that produced their measurement."""
    metrics = snapshot["metrics"]
    counts = Counter(row["candidate_id"] for row in metrics)
    successful = {
        row["candidate_id"]
        for row in metrics
        if counts[row["candidate_id"]] == 1
        and not row["measurement_issues"]
        and not row["invalid_numeric_fields"]
        and row["objective"] is not None
    }
    cycles: dict[str, int] = {}
    for candidate in snapshot["candidates"]:
        cycle = candidate["cycle_id"]
        if (
            candidate["id"] not in successful
            or candidate["problem"] != "p1"
            or type(cycle) is not int
        ):
            continue
        try:
            params = json.loads(candidate["params_json"])
        except (TypeError, json.JSONDecodeError):
            continue
        nfp = params.get("n_field_periods") if isinstance(params, dict) else None
        if type(nfp) is int and nfp in ALLOWED_FIELD_PERIODS:
            design = candidate["design_hash"]
            cycles[design] = min(cycle, cycles.get(design, cycle))
    return cycles


def _registered_plans(
    decision: dict | None,
    policy: str,
    lineage_count: int,
    measured_cycles: dict[str, int],
) -> bool:
    if not decision or decision["conductor"] != "algorithmic" or decision["fallback"]:
        return False
    plan = _chosen_plan(decision)
    shadow = _chosen_plan(decision, "shadow_plan_json")
    if p1_shadow_policy(cast(P1SearchPolicy, policy)) is None and plan != shadow:
        return False
    parents = measured_cycles if is_candidate_search_policy(policy) else None
    return all(
        _valid_lineage_plan(items, lineage_count, decision["cycle_id"], parents)
        for items in (plan, shadow)
    )


def _valid_lineage_plan(
    plan: list[dict],
    lineage_count: int,
    cycle_id: int,
    measured_cycles: dict[str, int] | None,
) -> bool:
    """Require a complete nominal plan, including rotated-out slots.

    Candidate picks name a measured design. The conductor omits the hash only
    when it records a new family using the matching slot's novel token.
    """
    if len(plan) != lineage_count:
        return False
    for slot, leaf in enumerate(plan):
        nfp = leaf.get("target_nfp")
        if type(nfp) is not int or nfp not in ALLOWED_FIELD_PERIODS:
            return False
        if measured_cycles is None:
            continue
        parent = leaf.get("parent_design_hash")
        if leaf.get("operator") == "novel":
            if (
                parent is not None
                or leaf.get("parent_sha") != f"{NOVEL_LINEAGE_TOKEN}:{slot}"
            ):
                return False
        elif (
            leaf.get("operator") != "exploit"
            or not isinstance(parent, str)
            or not re.fullmatch(r"[0-9a-f]{64}", parent)
            or measured_cycles.get(parent, cycle_id) >= cycle_id
        ):
            return False
    return True


def _cycle_audits(
    run_dir: Path, manifest: dict, cycles: list[dict], *, common: dict | None = None
) -> list[dict]:
    common = manifest["common"] if common is None else common
    historical = manifest.get("schema_version") != TRIAL_SCHEMA_VERSION
    return p1_trial_audit.audit_trial_cycles(
        run_dir, common, cycles, historical=historical
    )


_PRE_EVALUATION_REJECTION_REASON = "queued candidates rejected before solver evaluation"


def _pre_evaluation_rejections(
    candidates: list[dict], measured_ids: list[int]
) -> list[dict]:
    measured = set(measured_ids)
    return [
        {
            "candidate_id": row["id"],
            "cycle_id": row["cycle_id"],
            "status": row["status"],
        }
        for row in candidates
        if row["id"] not in measured
        and row["status"].startswith(PRE_EVALUATION_REJECTION_PREFIXES)
    ]


def _censor_rejected_inputs(arm: dict, snapshot: dict, measured_ids: list[int]) -> bool:
    rejections = _pre_evaluation_rejections(snapshot["candidates"], measured_ids)
    if not rejections:
        return False
    arm.update(
        state="censored",
        reason=_PRE_EVALUATION_REJECTION_REASON,
        pre_evaluation_rejections=rejections,
    )
    return True


_SEED_TIMEOUT_REASON = "seed evaluation timed out"


def _seed_failure_reason(receipt: dict, measured_ids: list[int]) -> str | None:
    """Interpret a finished receipt consistently at execution and recovery."""
    # Older successful receipts have only a return code and candidate IDs.
    state = receipt.get("eval_state", "completed")
    if state == "aborted_by_stop":
        return "STOP marker before full budget"
    if state == "timed_out":
        return _SEED_TIMEOUT_REASON
    if state == "interrupted":
        return "seed evaluation interrupted"
    if (
        state != "completed"
        or receipt.get("returncode") != 0
        or not receipt.get("candidate_ids")
        or not set(receipt["candidate_ids"]).issubset(measured_ids)
    ):
        return "incomplete seed worker attempt"
    return None


def _design_lineage_audit(
    arm: dict, manifest: dict, snapshot: dict, audits: list[dict], *, common: dict
) -> tuple[dict[int, str], list[str]]:
    try:
        source_records = verify_trial_design_inputs(
            Path(arm["run_dir"]),
            experiment_id=arm["experiment_id"],
            common=common,
            seed_ids=arm["seed_candidate_ids"],
            registered_seeds=manifest["seeds"],
            candidates=snapshot["candidates"],
            cycles=snapshot["cycles"],
            audits=audits,
        )
    except (ValueError, OSError) as exc:
        return {}, [str(exc)]
    return source_records, []


def run_arm(output: Path, policy: str, *, seeds_only: bool = False) -> dict:
    """Evaluate pending common seeds, then advance bounded governor cycles.
    Restarts skip measured attempts. Each arm owns its lock/checkpoint,
    permitting concurrent policies without duplicate work.
    """
    output = output.absolute()
    manifest = _read_json(output / MANIFEST_NAME)
    if manifest.get("schema_version") != TRIAL_SCHEMA_VERSION:
        raise ValueError(
            "Historical trials can be summarized only; prepare a qualified trial"
        )
    if set(manifest["arms"]) != set(_trial_arms(manifest)):
        raise ValueError(
            "Trial preparation is incomplete; rerun prepare with the original arguments"
        )
    if policy not in manifest["arms"]:
        raise ValueError(f"Arm {policy} was not registered for this trial")
    _verify_isolated_seed_mount(manifest)
    common = arm_common(manifest, policy)
    search_policy = arm_policy(policy)
    _validate_turn_limit(common["max_turns"])
    eval_timeout_sec = float(common["eval_timeout_sec"])
    if not math.isfinite(eval_timeout_sec) or eval_timeout_sec <= 0:
        raise ValueError("Registered evaluation timeout must be finite and positive")
    arm_dir = output / policy
    checkpoint_path = arm_dir / "arm.json"
    seed_deadline: float | None = None
    with (arm_dir / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another runner owns {policy}") from None
        arm = _arm_checkpoint(output, policy, manifest["arms"][policy])
        run_dir = Path(arm["run_dir"])
        if live_registered_pids(run_dir):
            raise RuntimeError(
                f"Live registered processes remain for {policy}; wait for checkpoint"
            )
        if (
            arm.get("state") == "censored"
            and arm.get("reason") != "unverified tool source budget"
        ):
            raise RuntimeError(f"Arm {policy} is censored: {arm.get('reason')}")
        while True:
            snapshot = _database_snapshot(arm)
            registration_issues = _registered_trial_issues(
                manifest, policy, json.loads(snapshot["experiment"]["config_json"])
            )
            if registration_issues:
                arm.update(
                    state="censored",
                    reason="unverified trial registration",
                    registration_issues=registration_issues,
                )
                break
            measured_ids = [m["candidate_id"] for m in snapshot["metrics"]]
            unmeasured = [
                c for c in snapshot["candidates"] if c["id"] not in measured_ids
            ]
            if len(set(measured_ids)) != len(measured_ids):
                arm.update(state="censored", reason="duplicate metric rows")
                break
            if len(measured_ids) > common["total_attempts"]:
                arm.update(state="censored", reason="physics attempt ceiling exceeded")
                break
            if _censor_rejected_inputs(arm, snapshot, measured_ids):
                break
            if any(
                "runtime_provenance" in row["measurement_issues"]
                for row in snapshot["metrics"]
            ):
                arm.update(
                    state="censored",
                    reason="missing or mismatched executing physics provenance",
                )
                break
            if any(
                row["measurement_issues"] or row["invalid_numeric_fields"]
                for row in snapshot["metrics"]
            ):
                arm.update(state="censored", reason="unverified worker measurements")
                break
            seed_issues = _seed_identity_issues(arm, manifest, snapshot)
            if seed_issues:
                arm.update(
                    state="censored",
                    reason="common seed identity mismatch",
                    seed_identity_issues=seed_issues,
                )
                break
            seed_invocations = arm.get("seed_invocations", [])
            if any(receipt["state"] != "finished" for receipt in seed_invocations):
                raise RuntimeError("Unfinished seed worker receipt prevents replay")
            seed_failure = next(
                (
                    reason
                    for receipt in seed_invocations
                    if (reason := _seed_failure_reason(receipt, measured_ids))
                ),
                None,
            )
            if seed_failure:
                arm.update(state="censored", reason=seed_failure)
                break
            if unmeasured:
                seed_ids = set(arm["seed_candidate_ids"])
                fresh_seed_queue = (
                    not snapshot["cycles"]
                    and not arm["invocations"]
                    and all(c["id"] in seed_ids for c in snapshot["candidates"])
                    and all(c["status"] == "pending" for c in unmeasured)
                )
                if not fresh_seed_queue:
                    raise RuntimeError(
                        f"{policy} has unmeasured running/terminal/generated work; "
                        "inspect interrupted work before resuming"
                    )
                if (run_dir / "STOP").exists():
                    arm.update(
                        state="censored", reason="STOP marker before full budget"
                    )
                    break
                started_at = _now()
                if seed_deadline is None:
                    elapsed = 0.0
                    if seed_invocations:
                        first_start = datetime.fromisoformat(
                            seed_invocations[0]["started_at"]
                        )
                        elapsed = (
                            datetime.fromisoformat(started_at) - first_start
                        ).total_seconds()
                    seed_deadline = (
                        time.monotonic() + eval_timeout_sec - max(0.0, elapsed)
                    )
                if seed_deadline <= time.monotonic():
                    arm.update(state="censored", reason=_SEED_TIMEOUT_REASON)
                    break
                _recover_completed_transcripts(run_dir, snapshot["cycles"])
                candidate_id = unmeasured[0]["id"]
                command = [
                    common["physics_python"],
                    "-m",
                    "scripts.p3_worker",
                    "--problem",
                    "p1",
                    "--db",
                    arm["db_path"],
                    "--experiment-id",
                    str(arm["experiment_id"]),
                    "--run-dir",
                    arm["run_dir"],
                    "--worker-id",
                    "1",
                    "--candidate-ids",
                    str(candidate_id),
                    "--limit",
                    "1",
                    "--reclaim-after-sec",
                    "0",
                ]
                receipt = {
                    "command": command,
                    "candidate_ids": [candidate_id],
                    "started_at": started_at,
                    "state": "running",
                }
                arm.setdefault("seed_invocations", []).append(receipt)
                arm.update(state="evaluating_seeds", updated_at=_now())
                _write_json(checkpoint_path, arm)
                started = time.monotonic()
                code, eval_state = _run_seed_worker(
                    command,
                    log=arm_dir / "seed_evaluation.log",
                    seed=common["trial_seed"],
                    run_dir=run_dir,
                    deadline=seed_deadline,
                )
                after = _database_snapshot(arm)
                after_ids = [metric["candidate_id"] for metric in after["metrics"]]
                receipt.update(
                    returncode=code,
                    eval_state=eval_state,
                    elapsed_seconds=time.monotonic() - started,
                    state="finished",
                    finished_at=_now(),
                )
                if _censor_rejected_inputs(arm, after, after_ids):
                    break
                seed_failure = _seed_failure_reason(receipt, after_ids)
                if (run_dir / "STOP").exists():
                    seed_failure = "STOP marker before full budget"
                if seed_failure:
                    arm.update(state="censored", reason=seed_failure)
                    break
                if len(after_ids) != len(measured_ids) + 1 or set(after_ids) != {
                    *measured_ids,
                    candidate_id,
                }:
                    arm.update(
                        state="censored", reason="incomplete seed worker attempt"
                    )
                    break
                _write_json(checkpoint_path, arm)
                continue
            if not set(arm["seed_candidate_ids"]).issubset(measured_ids):
                raise RuntimeError("Both common seeds must have measured attempts")
            _recover_completed_transcripts(run_dir, snapshot["cycles"])
            # Re-audit every persisted cycle on restart, including the crash boundary
            # between governor exit and arm.json checkpoint publication.
            audits = _cycle_audits(run_dir, manifest, snapshot["cycles"], common=common)
            if any(audit["status"] != "verified" for audit in audits):
                arm.update(
                    state="censored",
                    reason="unverified tool source budget",
                    source_audits=audits,
                )
                break
            control_issues = _control_issues(
                arm,
                common,
                snapshot,
                search_policy,
                audits,
                measured_cycles=_measured_parent_cycles(snapshot),
                recovering=True,
            )
            if control_issues:
                arm.update(
                    state="censored",
                    reason="promotion cap or tool policy receipt invalid",
                    control_issues=control_issues,
                )
                break
            _, lineage_issues = _design_lineage_audit(
                arm, manifest, snapshot, audits, common=common
            )
            if lineage_issues:
                arm.update(
                    state="censored",
                    reason="unverified design ancestry",
                    design_lineage_issues=lineage_issues,
                )
                break
            if arm["invocations"] and arm["invocations"][-1]["state"] == "running":
                # The governor drained its batch before the driver persisted its exit.
                arm["invocations"][-1].update(
                    state="recovered",
                    returncode=None,
                    attempts_after=len(measured_ids),
                    recovered_at=_now(),
                    strategy_signals_after=snapshot["strategies"],
                )
                _write_json(checkpoint_path, arm)
            if len(measured_ids) == common["total_attempts"]:
                arm.update(state="complete", reason=None, source_audits=audits)
                break
            if (run_dir / "STOP").exists():
                arm.update(state="censored", reason="STOP marker before full budget")
                break
            if seeds_only:
                if arm["invocations"]:
                    raise ValueError("Seed-only execution cannot rewind generated work")
                evaluated_seeds = {
                    candidate_id
                    for receipt in seed_invocations
                    for candidate_id in receipt["candidate_ids"]
                }
                if evaluated_seeds != set(arm["seed_candidate_ids"]):
                    raise ValueError(
                        "Seed-only execution needs both seed worker receipts"
                    )
                _seed_attribution(arm)
                arm.update(state="seeds_ready", reason=None, source_audits=audits)
                break
            if snapshot["cycles"] and snapshot["cycles"][-1]["stop_decision"]:
                arm.update(state="censored", reason="agent stopped before full budget")
                break
            next_cycle = (
                max((int(c["cycle_id"]) for c in snapshot["cycles"]), default=-1) + 1
            )
            if next_cycle >= common["max_cycles"]:
                arm.update(
                    state="censored",
                    reason="cycle ceiling reached before attempt budget",
                )
                break
            if (
                _effective_reasoning_effort(
                    common["decision_client"],
                    common["decision_model"],
                    common["decision_reasoning_effort"],
                )
                != common["decision_reasoning_effort"]
            ):
                raise ValueError(
                    "Broker reasoning effort differs from trial registration"
                )
            _seed_attribution(arm)
            cap = _cycle_promotion_cap(common, len(measured_ids))
            command = _governor_command(
                common, arm, search_policy, next_cycle, len(measured_ids)
            )
            invocation = {
                "cycle_id": next_cycle,
                "command": command,
                "started_at": _now(),
                "attempts_before": len(measured_ids),
                "state": "running",
            }
            arm["invocations"].append(invocation)
            arm.update(state="running", updated_at=_now())
            _write_json(checkpoint_path, arm)
            started = time.monotonic()
            code = _run_command(
                command,
                log=arm_dir / f"governor_{next_cycle:04d}.log",
                seed=common["trial_seed"],
            )
            _archive_cycle_transcripts(run_dir, next_cycle)
            after = _database_snapshot(arm)
            delta = len(after["metrics"]) - len(measured_ids)
            invocation.update(
                strategy_signals_after=after["strategies"],
                returncode=code,
                elapsed_seconds=time.monotonic() - started,
                attempts_after=len(after["metrics"]),
                state="finished",
                finished_at=_now(),
            )
            _write_json(checkpoint_path, arm)
            if _censor_rejected_inputs(
                arm, after, [metric["candidate_id"] for metric in after["metrics"]]
            ):
                break
            if not any(int(c["cycle_id"]) == next_cycle for c in after["cycles"]):
                arm.update(
                    state="censored",
                    reason="governor exited without a completed cycle checkpoint",
                )
                break
            if code or not 0 <= delta <= cap:
                arm.update(
                    state="censored",
                    reason=f"governor exit {code}; measured attempt delta {delta}",
                )
                break
        arm["updated_at"] = _now()
        _write_json(checkpoint_path, arm)
        return arm


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(path.name + f".{uuid4().hex}.tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(path)


_MODEL_CALL_DONE = re.compile(r"\b(?:Codex|Sakana) (\S+) done model=[^\r\n]+")
_MODEL_CALL_TOKENS = re.compile(r"\btotal_tokens=(\d+)\s*$")


def _model_usage(governor_logs: list[str]) -> dict:
    """Count successful invocations and available provider-reported usage."""
    by_label: dict[str, dict[str, int]] = {}
    for log in governor_logs:
        for match in _MODEL_CALL_DONE.finditer(log):
            counts = by_label.setdefault(
                match[1], {"completed": 0, "with_tokens": 0, "tokens": 0}
            )
            counts["completed"] += 1
            if usage := _MODEL_CALL_TOKENS.search(match[0]):
                counts["with_tokens"] += 1
                counts["tokens"] += int(usage[1])
    return {
        "by_label": by_label,
        "logged_completed_calls": sum(row["completed"] for row in by_label.values()),
        "completed_calls_with_token_usage": sum(
            row["with_tokens"] for row in by_label.values()
        ),
        "observed_total_tokens_lower_bound": sum(
            row["tokens"] for row in by_label.values()
        ),
        "scope": "Successful invocations in retained governor logs. Missing usage "
        "and unsuccessful or retried requests may add unobserved cost.",
    }


def _surprise_parent_choices(
    decisions: list[dict],
    audits: list[dict],
    generated: list[dict],
    *,
    shadow_parent_field: str = "surprise_off_parent_design_hash",
    shadow_plan_key: str = "shadow_plan_json",
) -> list[dict]:
    """Compare scheduled parent picks to the policy's same-snapshot shadow."""
    audited = {audit["cycle_id"]: audit["lineages"] for audit in audits}
    measured = {(row["cycle_id"], row["lineage_id"]): row for row in generated}
    choices = []
    for decision in decisions:
        cycle_id = decision["cycle_id"]
        chosen = _chosen_plan(decision)
        control = _chosen_plan(decision, shadow_plan_key)
        for audit in audited.get(cycle_id, []):
            slot = audit["lineage_id"]
            if type(slot) is not int or not 0 <= slot < min(len(chosen), len(control)):
                continue
            actual = chosen[slot]
            without = control[slot]
            row = measured.get((cycle_id, slot), {})
            choices.append(
                {
                    "cycle_id": cycle_id,
                    "lineage_id": slot,
                    "assigned_parent_design_hash": actual.get("parent_design_hash"),
                    shadow_parent_field: without.get("parent_design_hash"),
                    "assignment_changed": actual != without,
                    "candidate_id": row.get("candidate_id"),
                    "assigned_parent_used": row.get("assigned_parent_used"),
                }
            )
    return choices


def _signal_shadow_comparison(
    policy: P1SearchPolicy,
    decisions: list[dict],
    audits: list[dict],
    generated: list[dict],
    lineage_count: int,
    measured_cycles: dict[str, int],
) -> dict:
    """Count changes over recorded assignments and expose missing coverage."""
    decision_counts = Counter(decision["cycle_id"] for decision in decisions)
    covered_decisions = []
    for decision in decisions:
        if decision_counts[decision["cycle_id"]] != 1:
            continue
        shadow = _chosen_plan(decision, _SIGNAL_SHADOW_PLAN_KEY)
        if _registered_plans(
            decision, policy, lineage_count, measured_cycles
        ) and _valid_lineage_plan(
            shadow, lineage_count, decision["cycle_id"], measured_cycles
        ):
            covered_decisions.append(decision)
    shadow_parent_field = "signal_shadow_parent_design_hash"
    choices = _surprise_parent_choices(
        covered_decisions,
        audits,
        generated,
        shadow_parent_field=shadow_parent_field,
        shadow_plan_key=_SIGNAL_SHADOW_PLAN_KEY,
    )
    expected = sum(len(audit["lineages"]) for audit in audits)
    observed_changes = sum(
        row["assigned_parent_design_hash"] != row[shadow_parent_field]
        for row in choices
    )
    status = "unavailable"
    if choices:
        status = "complete" if len(choices) == expected else "partial"
    report: dict[str, object] = {
        "signal_shadow_coverage": {
            "status": status,
            "expected_assignments": expected,
            "covered_assignments": len(choices),
            "observed_parent_changes": observed_changes if choices else None,
        }
    }
    if choices:
        report.update(
            signal_shadow_policy=p1_signal_shadow_policy(policy),
            signal_shadow_parent_choices=choices,
            signal_shadow_parent_changes=observed_changes
            if status == "complete"
            else None,
        )
    return report


def _surprise_exposure(
    governor_logs: dict[Path, str], run_dir: Path, strategies: list[dict]
) -> dict:
    measurements = []
    guide_started = 0
    guide_completed = 0
    for path, text in governor_logs.items():
        guide_started += len(re.findall(r"Codex guide_feasibility start", text))
        guide_completed += len(
            re.findall(r"(?:Codex|Sakana) guide_feasibility done", text)
        )
        for match in re.finditer(
            r"attribute_surprise: cycle=(\d+) computed=(\d+) "
            r"failed=(\d+) strategies=(\d+)",
            text,
        ):
            measurements.append(
                {
                    "cycle_id": int(match[1]),
                    "computed": int(match[2]),
                    "failed": int(match[3]),
                    "strategies": int(match[4]),
                    "log": str(path),
                }
            )
    # Copied transcript folders can include old proposal logs, but guide request
    # names are unique inside each fresh per-invocation folder.
    retained_guide_requests = sorted(
        (run_dir / "transcripts").glob("*/llm/*guide_feasibility_request.json")
    )
    current_guide_requests = sorted(
        (run_dir / "llm").glob("*guide_feasibility_request.json")
    )
    nonzero = [
        {"sha": row["sha"], "surprise_ema": value, "visits": row["visits"]}
        for row in strategies
        if (value := _finite(row["surprise_ema"])) is not None and value != 0
    ]
    return {
        "guide_llm_calls_started_in_logs": guide_started,
        "guide_llm_calls_completed_in_logs": guide_completed,
        "cycle_measurements": measurements,
        "computed_signals": sum(row["computed"] for row in measurements),
        "failed_signal_computations": sum(row["failed"] for row in measurements),
        "retained_guide_request_files": [
            str(p) for p in retained_guide_requests + current_guide_requests
        ],
        "retained_guide_request_count": len(retained_guide_requests)
        + len(current_guide_requests),
        "nonzero_strategy_signals": nonzero,
        "nonzero_strategy_signal_count": len(nonzero),
        "interpretation": (
            "A signal is one strategy-level surprise computation; each computation "
            "can issue multiple guide LLM requests. Nonzero strategy scores describe "
            "the arm's accumulated archive state. The cycle logs and request files "
            "record guide activity during this arm."
        ),
    }


def summarize_arm(output: Path, policy: str, manifest: dict) -> dict:
    """Measure attempts from persisted worker rows and retain proposal evidence.

    Metric rows count solver failures. Workers can also reject a queued input
    before evaluating it and leave no metric row. Other unmeasured terminal
    work has unknown spend.
    Feasible objectives are raw maximum elongation, for which lower is better.
    """
    arm_dir = output / policy
    if policy not in manifest["arms"]:
        return {
            "policy": policy,
            "state": "censored",
            "comparable": False,
            "censor_reasons": ["arm was not prepared"],
            "budget_status": "unverified",
            "expected_compatibility_key": None,
        }
    arm = _arm_checkpoint(output, policy, manifest["arms"][policy])
    snapshot = _database_snapshot(arm)
    run_dir = Path(arm["run_dir"])
    common = arm_common(manifest, policy)
    historical = manifest.get("schema_version") != TRIAL_SCHEMA_VERSION
    lineage_count = common["parallel_lineages_k"]
    plans_by_cycle = {
        decision["cycle_id"]: _chosen_plan(decision)
        for decision in snapshot["conductor_decisions"]
    }
    audits = _cycle_audits(run_dir, manifest, snapshot["cycles"], common=common)
    source_records, lineage_issues = (
        ({}, [])
        if historical
        else _design_lineage_audit(arm, manifest, snapshot, audits, common=common)
    )
    seed_ids = set(arm["seed_candidate_ids"])
    by_candidate = {candidate["id"]: candidate for candidate in snapshot["candidates"]}
    by_design = {row["design_hash"]: row for row in snapshot["candidates"]}
    measured_ids = [metric["candidate_id"] for metric in snapshot["metrics"]]
    duplicates = sorted(
        {
            candidate_id
            for candidate_id in measured_ids
            if measured_ids.count(candidate_id) > 1
        }
    )
    unmeasured = [
        candidate
        for candidate in snapshot["candidates"]
        if candidate["id"] not in measured_ids
    ]
    pending = [
        candidate["id"] for candidate in unmeasured if candidate["status"] == "pending"
    ]
    running = [
        candidate["id"]
        for candidate in unmeasured
        if candidate["status"].startswith("running:")
    ]
    pre_evaluation_rejections = _pre_evaluation_rejections(
        snapshot["candidates"], measured_ids
    )
    rejected_ids = {row["candidate_id"] for row in pre_evaluation_rejections}
    classified_unmeasured = rejected_ids.union(pending, running)
    terminal_unknown = [
        candidate["id"]
        for candidate in unmeasured
        if candidate["id"] not in classified_unmeasured
    ]
    expected_key = snapshot["experiment"]["constellaration_sha"]
    expected_config = json.loads(snapshot["experiment"]["config_json"])
    actual_keys = set()
    missing_provenance = []
    trace = []
    for attempt, metric in enumerate(snapshot["metrics"], 1):
        candidate = by_candidate[metric["candidate_id"]]
        raw = metric["raw"]
        actual_key = metric["actual_compatibility_key"]
        if actual_key:
            actual_keys.add(actual_key)
        else:
            missing_provenance.append(metric["id"])
        seed = candidate["id"] in seed_ids
        cycle = next(
            (
                row
                for row in snapshot["cycles"]
                if row["cycle_id"] == candidate["cycle_id"]
            ),
            None,
        )
        cycle_id = candidate["cycle_id"]
        lineage_id = candidate["lineage_id"]
        plan = plans_by_cycle.get(cycle_id, [])
        assignment = (
            plan[lineage_id]
            if type(lineage_id) is int and 0 <= lineage_id < len(plan)
            else {}
        )
        directive = (
            assignment.get("directive") or ""
            if assignment
            else (cycle["observation"] or "")
            if cycle
            else ""
        )
        selected = re.search(r"Start from measured P1 candidate (\d+)", directive)
        assigned_hash = assignment.get("parent_design_hash")
        assigned_strategy = assignment.get("parent_sha")
        if not isinstance(assigned_strategy, str) or assigned_strategy.startswith(
            ("novel:", "candidate:")
        ):
            assigned_strategy = None
        source_record = source_records.get(candidate["id"])
        observed_parents = (
            json.loads(candidate["lineage_parent_hashes_json"])
            if source_record
            else None
        )
        assigned_parent_used = None
        if observed_parents is not None:
            if assigned_hash:
                assigned_parent_used = assigned_hash in observed_parents
            elif assigned_strategy:
                assigned_parent_used = any(
                    by_design[parent]["operator_family"] == assigned_strategy
                    for parent in observed_parents
                )
        error = raw.get("error")
        failed = bool(error) or candidate["status"].startswith("failed:")
        invalid_numeric_fields = metric["invalid_numeric_fields"]
        numerical_failure = bool(invalid_numeric_fields)
        trace.append(
            {
                "attempt": attempt,
                "generated_attempt": None
                if seed
                else sum(not row["common_seed"] for row in trace) + 1,
                "common_seed": seed,
                "candidate_id": candidate["id"],
                "metrics_id": metric["id"],
                "cycle_id": candidate["cycle_id"],
                "lineage_id": candidate["lineage_id"],
                "design_hash": candidate["design_hash"],
                "seed": candidate["seed"],
                "operator_family": candidate["operator_family"],
                "model_route": candidate["model_route"],
                "lineage_parent_hashes_json": candidate["lineage_parent_hashes_json"],
                "proposal_source_record_sha256": source_record,
                "selected_parent_candidate_id": int(selected[1]) if selected else None,
                "assigned_parent_design_hash": assigned_hash,
                "assigned_parent_strategy": assigned_strategy,
                "verified_parent_design_hashes": observed_parents,
                "assigned_parent_used": assigned_parent_used,
                "status": candidate["status"],
                "failed": failed,
                "error": error,
                "numerical_failure": numerical_failure,
                "invalid_numeric_fields": invalid_numeric_fields,
                "measurement_issues": metric["measurement_issues"],
                "is_feasible": bool(metric["is_feasible"])
                and not metric["measurement_issues"]
                and not failed
                and not numerical_failure,
                "raw_max_elongation": _finite(metric["objective"]),
                "feasibility_distance": _finite(metric["feasibility"]),
                "wall_seconds": _finite(raw.get("wall_seconds")),
                "actual_compatibility_key": actual_key,
                "params_json": candidate["params_json"],
                "raw_json": metric["raw_json"],
                "observation_session": str(
                    run_dir
                    / "sessions"
                    / (
                        f"cycle_{cycle_id:04d}_l{lineage_id}_session.json"
                        if lineage_count > 1
                        else f"cycle_{cycle_id:04d}_session.json"
                    )
                )
                if not seed and cycle_id is not None
                else None,
            }
        )
    # Retain unmeasured proposals separately; they must not inflate attempts.
    proposals = trace + [
        {
            "candidate_id": candidate["id"],
            "cycle_id": candidate["cycle_id"],
            "lineage_id": candidate["lineage_id"],
            "status": candidate["status"],
            "common_seed": candidate["id"] in seed_ids,
            "attempt": None,
            "rejected_before_evaluation": candidate["id"] in rejected_ids,
            "design_hash": candidate["design_hash"],
            "params_json": candidate["params_json"],
        }
        for candidate in unmeasured
    ]
    if not historical:
        _write_jsonl(arm_dir / "proposals.jsonl", proposals)
        # Store SQLite frontier values as source text for lossless audit.
        _write_jsonl(
            arm_dir / "cycles.jsonl",
            [
                {"cycle_id": cycle["cycle_id"], "record_json": json.dumps(cycle)}
                for cycle in snapshot["cycles"]
            ],
        )
        _write_jsonl(
            arm_dir / "emissions.jsonl",
            [
                {"cycle_id": audit["cycle_id"], **call}
                for audit in audits
                for call in audit["calls"]
                if call["name"] in {"run_python", "write_candidate"}
            ],
        )
    seed_receipt_issues = []
    for receipt in arm.get("seed_invocations", []):
        if receipt.get("state") != "finished":
            seed_receipt_issues.append("unfinished seed worker receipt")
        elif reason := _seed_failure_reason(receipt, measured_ids):
            seed_receipt_issues.append(reason)
    reasons = list(seed_receipt_issues)
    if arm["state"] != "complete":
        reasons.append("driver has no completed arm checkpoint")
    if duplicates:
        reasons.append("duplicate candidate metric rows")
    invalid_numeric_measurements = [
        {
            "candidate_id": row["candidate_id"],
            "metrics_id": row["metrics_id"],
            "fields": row["invalid_numeric_fields"],
        }
        for row in trace
        if row["numerical_failure"]
    ]
    if invalid_numeric_measurements:
        reasons.append("invalid numeric measurements")
    unverified_measurements = [
        row["candidate_id"] for row in trace if row["measurement_issues"]
    ]
    if unverified_measurements:
        reasons.append("unverified worker measurements")
    if pre_evaluation_rejections:
        reasons.append(_PRE_EVALUATION_REJECTION_REASON)
    if terminal_unknown:
        reasons.append(
            "terminal candidates without metric rows have unknown physics spend"
        )
    if any(audit["status"] != "verified" for audit in audits):
        reasons.append("unverified tool source budget")
    if missing_provenance or actual_keys != {expected_key}:
        reasons.append("missing or mismatched executing physics provenance")
    measured_cycles = _measured_parent_cycles(snapshot)
    control_issues = (
        []
        if historical
        else _control_issues(
            arm,
            common,
            snapshot,
            arm_policy(policy),
            audits,
            measured_cycles=measured_cycles,
        )
    )
    reasons.extend(control_issues)
    registration_issues = _registered_trial_issues(manifest, policy, expected_config)
    reasons.extend(registration_issues)
    reasons.extend(lineage_issues)
    seeds = [row for row in trace if row["common_seed"]]
    generated = [row for row in trace if not row["common_seed"]]
    if (
        len(seeds) != common["seed_attempts"]
        or len(generated) != common["generated_attempts"]
    ):
        reasons.append("physics attempt budget shortfall or overshoot")
    if pending or running:
        reasons.append("unmeasured pending or running proposals")
    seed_identity_issues = _seed_identity_issues(arm, manifest, snapshot)
    reasons.extend(seed_identity_issues)

    def group_metrics(rows: list[dict]) -> dict:
        feasible = [
            row
            for row in rows
            if row["is_feasible"] and row["raw_max_elongation"] is not None
        ]
        verified = [
            row
            for row in rows
            if not row["measurement_issues"] and not row["numerical_failure"]
        ]
        valid = [row for row in verified if not row["failed"]]
        outcome_counts = {
            "unverified_measurements": sum(
                bool(row["measurement_issues"]) and not row["numerical_failure"]
                for row in rows
            ),
            "solver_failures": sum(row["failed"] for row in verified),
            "numerical_failures": sum(row["numerical_failure"] for row in rows),
            "valid_infeasible": sum(not row["is_feasible"] for row in valid),
            "feasible_attempts": len(feasible),
        }
        if sum(outcome_counts.values()) != len(rows):
            raise RuntimeError("Outcome counts do not cover every measured attempt")
        best = min(feasible, key=lambda row: row["raw_max_elongation"], default=None)
        first = feasible[0] if feasible else None
        distances = [
            row["feasibility_distance"]
            for row in valid
            if row["feasibility_distance"] is not None
        ]
        return {
            "attempts": len(rows),
            **outcome_counts,
            "feasible_fraction_of_all_attempts": len(feasible) / len(rows)
            if rows
            else None,
            "first_feasible_attempt": first["attempt"] if first else None,
            "first_feasible_generated_attempt": first["generated_attempt"]
            if first
            else None,
            "best_feasible_raw_max_elongation": best["raw_max_elongation"]
            if best
            else None,
            "best_feasible_candidate_id": best["candidate_id"] if best else None,
            "minimum_feasibility_distance": min(distances) if distances else None,
            "worker_wall_seconds": sum(row["wall_seconds"] or 0 for row in rows),
        }

    completed = not reasons
    budget_verified = (
        not historical
        and not registration_issues
        and not lineage_issues
        and not seed_receipt_issues
        and not running
        and not duplicates
        and not pre_evaluation_rejections
        and not terminal_unknown
        and not missing_provenance
        and not unverified_measurements
        and actual_keys == {expected_key}
        and all(audit["status"] == "verified" for audit in audits)
        and not control_issues
    )
    durations = [
        _finite(invocation.get("elapsed_seconds"))
        for invocation in arm.get("seed_invocations", []) + arm["invocations"]
    ]
    timing_complete = all(value is not None and value >= 0 for value in durations)
    driver_seconds = sum(
        value for value in durations if value is not None and value >= 0
    )
    arm_strategies = {row["sha"] for row in snapshot["strategies"]}
    signal_snapshots = []
    for invocation in arm["invocations"]:
        signals = invocation.get("strategy_signals_after")
        signal_snapshots.append(
            {
                "cycle_id": invocation["cycle_id"],
                "signals": (
                    [row for row in signals if row["sha"] in arm_strategies]
                    if signals is not None
                    else None
                ),
            }
        )
    governor_logs = {
        path: path.read_text() for path in sorted(arm_dir.glob("governor_*.log"))
    }
    surprise = _surprise_exposure(governor_logs, run_dir, snapshot["strategies"])
    registered = [
        decision
        for decision in snapshot["conductor_decisions"]
        if _registered_plans(
            decision, arm_policy(policy), lineage_count, measured_cycles
        )
    ]
    choices = (
        _surprise_parent_choices(registered, audits, generated)
        if policy == "candidate"
        and lineage_count > 1
        and common.get("bounded_proposal_width")
        else None
    )
    surprise["matched_parent_choices"] = choices
    candidate_ancestry_comparison = None
    if "candidate_ancestry_arm" in common:
        if policy in _ANCESTRY_POLICIES:
            shadow_policy = "candidate"
            shadow_parent_field = "baseline_parent_design_hash"
            comparison_choices = _surprise_parent_choices(
                registered,
                audits,
                generated,
                shadow_parent_field=shadow_parent_field,
            )
        else:
            shadow_policy = "candidate-no-surprise"
            shadow_parent_field = "surprise_off_parent_design_hash"
            comparison_choices = choices or []
        candidate_ancestry_comparison = {
            "controlled_settings_sha256": hash_payload(
                {
                    key: value
                    for key, value in common.items()
                    if key != "candidate_ancestry_arm"
                }
            ),
            "seed_manifest_sha256": hash_payload(
                {
                    key: value
                    for key, value in manifest["seed_provenance"].items()
                    if key != "receipt_path"
                }
            ),
            "surprise_enabled": True,
            "shadow_policy": shadow_policy,
            "shadow_parent_choices": comparison_choices,
            "shadow_parent_changes": sum(
                row["assigned_parent_design_hash"] != row[shadow_parent_field]
                for row in comparison_choices
            ),
        }
        if policy in _ANCESTRY_POLICIES:
            candidate_ancestry_comparison.update(
                _signal_shadow_comparison(
                    cast(P1SearchPolicy, policy),
                    snapshot["conductor_decisions"],
                    audits,
                    generated,
                    lineage_count,
                    measured_cycles,
                )
            )
    report = {
        "policy": policy,
        "reported_at": _now(),
        "state": "complete" if completed else "censored",
        "driver_state": arm["state"],
        "driver_reason": arm.get("reason"),
        "comparable": completed,
        "censor_reasons": sorted(set(reasons)),
        "budget_status": "verified" if budget_verified else "unverified",
        "attempt_budget": common["total_attempts"],
        "new_solver_attempt_budget": common["generated_attempts"],
        "seed_solver_attempt_budget": common["seed_attempts"],
        "actual_committed_attempts": len(trace),
        "unpublished_running_attempts": len(running),
        "committed_attempts_are_lower_bound": bool(running or terminal_unknown),
        "seed_replays": group_metrics(seeds),
        "generated": group_metrics(generated),
        "including_common_seeds": group_metrics(trace),
        "pending_candidate_ids": pending,
        "running_candidate_ids": running,
        "pre_evaluation_rejections": pre_evaluation_rejections,
        "unmeasured_terminal_candidate_ids": terminal_unknown,
        "duplicate_metric_candidate_ids": duplicates,
        "invalid_numeric_measurements": invalid_numeric_measurements,
        "unverified_measurement_candidate_ids": unverified_measurements,
        "emitted_candidate_count": sum(
            cycle["candidate_count"] for cycle in snapshot["cycles"]
        ),
        "promoted_candidate_count": len(snapshot["candidates"]) - len(seed_ids),
        "governor_cycle_count": len(snapshot["cycles"]),
        "committed_leaf_probe_count": sum(
            cycle["eval_probe_count"] for cycle in snapshot["cycles"]
        ),
        "driver_wall_seconds": driver_seconds if timing_complete else None,
        "driver_wall_seconds_lower_bound": driver_seconds,
        "driver_timing_complete": timing_complete,
        "expected_compatibility_key": expected_key,
        "actual_compatibility_keys": sorted(actual_keys),
        "evaluation_provenance": expected_config.get("evaluation_provenance"),
        "source_audits": audits,
        "control_issues": control_issues,
        "registration_issues": registration_issues,
        "design_lineage_issues": lineage_issues,
        "seed_identity_issues": seed_identity_issues,
        "conductor_decisions": snapshot["conductor_decisions"],
        "parallel_proposal_tracks": lineage_count,
        "solver_workers": common.get("workers"),
        "model_usage": _model_usage(list(governor_logs.values())),
        "assigned_parent_usage": {
            "used": sum(row["assigned_parent_used"] is True for row in generated),
            "bypassed": sum(row["assigned_parent_used"] is False for row in generated),
            "unassigned_or_unverified": sum(
                row["assigned_parent_used"] is None for row in generated
            ),
        },
        "surprise_signal_snapshots": signal_snapshots,
        "surprise_exposure": surprise,
        "proposal_trace": str(arm_dir / "proposals.jsonl"),
        "proposal_trace_scope": (
            "Promoted worker candidates; cheap unpromoted shapes remain described "
            "by retained authoring source and tool-result emission records."
        ),
        "emission_trace": str(arm_dir / "emissions.jsonl"),
        "cycle_trace": str(arm_dir / "cycles.jsonl"),
        "seed_sources": manifest["seeds"],
    }
    if candidate_ancestry_comparison is not None:
        report["candidate_ancestry_comparison"] = candidate_ancestry_comparison
    if not historical:
        _write_json(arm_dir / "metrics.json", report)
    return report


def summarize_trial(output: Path) -> dict:
    output = output.absolute()
    manifest = _read_json(output / MANIFEST_NAME)
    arms = {
        policy: summarize_arm(output, policy, manifest)
        for policy in _trial_arms(manifest)
    }
    keys = {arm["expected_compatibility_key"] for arm in arms.values()}
    same_runtime = len(keys) == 1 and None not in keys
    historical = manifest.get("schema_version") != TRIAL_SCHEMA_VERSION
    comparable = all(arm["comparable"] for arm in arms.values()) and same_runtime
    comparisons = {}
    single_arm = "candidate_ancestry_arm" in manifest["common"]
    if not single_arm and "fresh_hf_history" in manifest["common"]:
        for name, treatment, control in (
            (
                "parallel_proposals",
                "candidate-no-surprise",
                "candidate-no-surprise-serial",
            ),
            ("surprise", "candidate", "candidate-no-surprise"),
            ("archive_ancestry", "archive", "archive-no-ancestry"),
        ):
            comparisons[name] = {
                "treatment": treatment,
                "control": control,
                "comparable": (
                    arms[treatment]["comparable"]
                    and arms[control]["comparable"]
                    and arms[treatment]["expected_compatibility_key"]
                    == arms[control]["expected_compatibility_key"]
                    is not None
                ),
            }
    report = {
        "reported_at": _now(),
        "comparable": comparable,
        "historical": historical,
        "comparison_status": (
            "isolated arm budget verified" if single_arm else "matched budget verified"
        )
        if comparable
        else "censored; do not compare as equal-budget results",
        "common": manifest["common"],
        "common_runtime_identity": same_runtime,
        "seed_provenance": manifest.get("seed_provenance"),
        "arms": arms,
        "feature_comparisons": comparisons,
        "interpretation": (
            "One finite pilot per policy with uncontrolled provider randomness. "
            "A matched physics budget is not evidence of statistical superiority. "
            "Lower feasible raw maximum elongation is better; infeasible "
            "elongations are not objective successes."
        ),
    }
    name = "historical-summary.json" if historical else "summary.json"
    _write_json(output / name, report)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    prepare = subparsers.add_parser("prepare", help="Initialize only; no physics calls")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed-boundary", type=Path, action="append", required=True)
    seeds = prepare.add_mutually_exclusive_group(required=True)
    seeds.add_argument(
        "--seed-provenance",
        type=Path,
        help="Receipt for both input seeds",
    )
    seeds.add_argument(
        "--isolated-seed-admission",
        type=Path,
        help="Read the two host-admitted training inputs without opening source data",
    )
    prepare.add_argument(
        "--candidate-ancestry-arm",
        choices=_CANDIDATE_ANCESTRY_POLICIES,
        help="Prepare only the selected four-agent ancestry arm",
    )
    prepare.add_argument(
        "--fresh-hf-history",
        type=Path,
        action="append",
        metavar="RUN_ROOT_OR_DB",
        help="Require direct HF training seeds absent from the supplied run inventory. "
        "Repeat for multiple roots or databases. Enable the matched five-arm trial.",
    )
    prepare.add_argument("--physics-python", type=Path, default=Path(sys.executable))
    prepare.add_argument("--generated-attempts", type=int, default=5)
    prepare.add_argument("--max-cycles", type=int, default=20)
    prepare.add_argument(
        "--parallel-lineages-k", type=int, default=1, help="Proposal lineages per cycle"
    )
    prepare.add_argument("--trial-seed", type=int, default=20261118)
    prepare.add_argument(
        "--decision-client",
        choices=("openai-codex", "sakana-fugu"),
        default="openai-codex",
    )
    prepare.add_argument("--decision-model", required=True)
    prepare.add_argument(
        "--decision-reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh"),
    )
    prepare.add_argument("--max-turns", type=int, default=8)
    prepare.add_argument("--eval-timeout-sec", type=float, default=900.0)
    prepare.add_argument("--skip-preflight", action="store_true")
    run = subparsers.add_parser(
        "run",
        help="Evaluate pending common seeds, then resume one independently locked arm",
    )
    run.add_argument("--output", type=Path, required=True)
    run.add_argument(
        "--arm", choices=(*MATCHED_ARMS, *_ANCESTRY_POLICIES), required=True
    )
    run.add_argument(
        "--seeds-only",
        action="store_true",
        help="Replay and checkpoint both seeds before calling the decision model",
    )
    summarize = subparsers.add_parser(
        "summarize",
        help="Audit persisted attempts and write arm metrics/trace plus summary",
    )
    summarize.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.action == "prepare":
        prepare_trial(args)
        print(args.output.absolute() / MANIFEST_NAME)
        return 0
    elif args.action == "run":
        try:
            arm = run_arm(args.output, args.arm, seeds_only=args.seeds_only)
        except (RuntimeError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps(arm, indent=2))
        output = args.output.absolute()
        manifest = _read_json(output / MANIFEST_NAME)
        report = summarize_arm(output, args.arm, manifest)
        if args.seeds_only and arm["state"] == "seeds_ready":
            return 0
        return 0 if report["comparable"] else 1
    report = summarize_trial(args.output)
    name = "historical-summary.json" if report["historical"] else "summary.json"
    print(args.output.absolute() / name)
    return 0 if report["comparable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
