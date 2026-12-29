"""Main cycle loop for the multi-turn autonomous harness.

The governor is the sole loop owner and stop authority. Each cycle:

  1. Pre-stage cold-start seeds while no evaluated candidates exist.
  2. Build the minimal observation prompt (goal + tools + state pointers).
  3. Drive ``harness.turn_loop.run_cycle`` until the agent calls ``done``,
     ``stop_run``, replies with no tool calls, or hits ``MAX_TURNS``.
  4. Atomically promote staged candidates (or record
     ``error_type="candidate_validation_failed"`` on validation failure).
     Notes (``notes.md``) are written by the agent directly to RUN_DIR
     and are not subject to candidate-promotion atomicity.
  5. Commit promoted candidates, then either record a supervised audit row before
     worker ownership or await blocking evaluation before the final audit row.
  6. Attribute archive rewards/surprise after completed metrics.

Internal deps: all harness modules.
External deps: argparse, subprocess, sqlite3, time, logging.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import glob as glob_module
import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from collections import deque
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from multiprocessing.connection import Connection
from multiprocessing.connection import wait as wait_connections
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import BinaryIO, Callable, Final, Protocol, cast, overload
from urllib.parse import quote

from ai_scientist.memory.schema import configure_writable_connection, init_db
from ai_scientist.p3_enqueue import (
    design_input_policy_payload,
    experiment_config,
    read_design_input_policy,
    require_isolated_experiment,
    validate_qualified_design_ancestry,
    validate_registered_run_dir,
)
from ai_scientist.problem_profiles import ProblemProfile, get_problem_profile
from harness import __version__ as _HARNESS_VERSION
from harness.activity_trace import append_activity
from harness.archive_proxima import (
    CLEAN_STRATEGY_SQL,
    archive_compatibility,
    compatible_strategy_sha,
    compatible_strategy_shas,
    experiment_compatibility,
    register_archive_compatibility,
    strategy_archive_sha,
)
from harness.beliefs import GuideLLM
from harness.canonicalize import field_period_domain
from harness.cold_start import stage_cold_start_seeds, validate_staged_seeds
from harness.compaction import summarization_prompt
from harness.conductor import (
    AlgorithmicConductor,
    ConductorRequest,
    LineagePlan,
    active_lineage_ids,
    record_conductor_decision,
)
from harness.decision_client import (
    DEFAULT_CODEX_MODEL,
    CodexAuthError,
    DecisionClient,
    FileClient,
    OpenAICodexClient,
    RateLimitedDecisionClient,
    SakanaFuguClient,
    ToolCallingDecisionClient,
    ToolCallMessage,
    TransientAPIError,
    unwrap_decision_client,
)
from harness.distill import index_strategy_summary, restore_strategy_summary
from harness.guide_client import CodexGuideLLM
from harness.lessons import (
    ExplicitLessonSource,
    matched_prior_db_paths,
    prior_lessons_cache_path,
)
from harness.observation import build_state_message, build_system_prompt
from harness.p1_parent_plan import assign_p1_parents, p1_parent_instruction
from harness.preflight import run_startup_preflight
from harness.process_registry import (
    ProcessRegistry,
)
from harness.process_registry import (
    wait_for_child_exit as _wait_for_leaf_exit,
)
from harness.promote import (
    CandidateValidationError,
    PromotionResult,
    apply_cycle_surprises,
    attribute_rewards,
    maybe_load_library,
    mirror_strategies_to_run_dir,
    normalize_behavior_descriptor_json,
    populate_behavior_descriptors,
    prepare_cycle_surprises,
    promote_atomic,
    promote_atomic_multi,
    publish_library_references,
    utc_now_iso,
    wipe_staging,
)
from harness.recorder import ensure_harness_table, record_cycle
from harness.state_reader import (
    query_best_feasibility,
    query_feasible_count,
    query_frontier,
    query_pareto_hypervolume,
    read_snapshot,
)
from harness.strategy_config import (
    CROSS_RUN_TRANSFER_K,
    DEFAULT_P1_SEARCH_POLICY,
    P1_SEARCH_POLICIES,
    PROVENANCE_TRANSFER_PREFIX,
    P1SearchPolicy,
    StrategyArchiveConfig,
    arm_policy,
    is_candidate_search_policy,
    p1_ancestry_signal,
    p1_shadow_policy,
    p1_signal_shadow_policy,
    uses_surprise,
)
from harness.strategy_selection import load_candidate_measurements
from harness.tools import ToolContext, leaf_tool_schemas
from harness.turn_loop import (
    DEFAULT_COMPACT_HEADROOM_FRAC,
    CycleResult,
    CycleSession,
    LlmTurnResponse,
    compact_token_budget,
    run_cycle,
)
from harness.types import (
    CycleSnapshot,
    EnqueueResult,
    LlmLogMode,
    ReasoningEffort,
    StopDecision,
    collect_candidate_json_files,
    short_hash,
)

log = logging.getLogger(__name__)

_LOG_FORMAT: Final = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_HARNESS_LOG_HANDLER_ATTR: Final = "_harness_governor_handler"

_WORKER_SCRIPT: Path = Path(__file__).resolve().parents[1] / "scripts" / "p3_worker.py"
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
_EVAL_POLL_SEC: float = 5.0
_EVAL_TIMEOUT_SEC: Final[float] = 900.0
_MAX_SUPERVISED_EVAL_LAG_CYCLES: Final[int] = 2

# Eval-state values whose cycles still need attribution. Excludes ``not_started``
# (legacy/blocking rows that never entered supervised eval) and ``completed``
# (terminal). Both ``recover_from_db`` and ``_finalize_ready_db_cycles`` filter
# by this set, so it is the single source of truth.
_RECOVERABLE_EVAL_STATES: Final[tuple[str, ...]] = (
    "pending",
    "timed_out",
    "worker_exited_incomplete",
)


@dataclass(frozen=True)
class GovernorConfig:
    """Frozen configuration for a governor run.

    The governor bounds *execution* (sandbox timeout, eval timeout,
    worker reclaim) but does not bound *policy* (when to stop, when to
    give up after failures). Termination is the agent's call via
    ``stop_run``; the user kill switch is ``run_dir/STOP``.

    ``strategy_archive`` toggles the Strategy Archive subsystem
    (Strategy Archive Plan W2). When ``strategy_archive.enabled`` is
    False, every archive code path is skipped: no
    ``sweep_strategies`` / ``attribute_rewards`` / ``attribute_surprise``,
    no cycle-0 ``transfer_priors_to_archive`` / ``maybe_load_library``,
    and the state message renders without the strategy block. This
    preserves byte-for-byte backwards compatibility with pre-W2 runs.
    """

    problem: str
    db_path: Path
    experiment_id: int
    run_dir: Path
    decision_client: DecisionClient
    sleep_sec: float = 30.0
    workers: int = 1
    max_cycles: int | None = None
    reclaim_after_sec: float = 600.0
    eval_timeout_sec: float = _EVAL_TIMEOUT_SEC
    llm_log_mode: LlmLogMode = "none"
    activity_trace: bool = False
    strategy_archive: StrategyArchiveConfig = field(
        default_factory=StrategyArchiveConfig
    )
    prior_runs_glob: str | None = None
    repo_root: Path = _REPO_ROOT
    # Default: STOP file triggers ``EvalSupervisor.abort()`` (fast, marks
    # in-flight rows ``aborted_by_stop``). ``graceful_drain=True`` restores
    # the pre-P0 behavior of draining every running VMEC to completion before
    # exit — slow, but useful when the operator wants completed metrics.
    graceful_drain: bool = False
    # Operator escape hatch: a concurrent daemonized governor (ppid 1) is
    # indistinguishable from a leaked orphan to the preflight's process scan,
    # so a legitimate overlapping run would otherwise hard-brick startup.
    skip_preflight: bool = False
    compact_token_limit: int | None = None
    compact_headroom_frac: float = DEFAULT_COMPACT_HEADROOM_FRAC
    max_turns: int = 25
    # None preserves the legacy uncapped single-lineage control. An explicit
    # --max-candidates-per-lineage also applies its cap to the single runner.
    single_lineage_candidate_cap: int | None = None
    allowed_field_periods: tuple[int, ...] | None = None
    qualified_design_inputs: bool = False
    max_promoted_per_cycle: int | None = None
    bounded_proposal_width: bool = False

    def __post_init__(self) -> None:
        archive = self.strategy_archive
        if self.allowed_field_periods is not None:
            archive = replace(
                archive,
                target_nfp_domain=field_period_domain(self.allowed_field_periods),
            )
        if self.qualified_design_inputs:
            if self.prior_runs_glob:
                raise ValueError(
                    "qualified experiments require registered inputs for prior runs"
                )
            archive = replace(
                archive,
                library_load_mode="off",
                prior_channel="lessons",
                eval_probe_enabled=False,
                alm_refine_enabled=False,
            )
        object.__setattr__(self, "strategy_archive", archive)
        if self.max_promoted_per_cycle is not None and (
            type(self.max_promoted_per_cycle) is not int
            or self.max_promoted_per_cycle < 0
        ):
            raise ValueError("max_promoted_per_cycle must be a non-negative integer")
        policy = self.strategy_archive.p1_search_policy
        if policy not in (None, "archive") and self.problem != "p1":
            raise ValueError("experimental P1 search policies require problem p1")
        if (
            is_candidate_search_policy(policy)
            and self.single_lineage_candidate_cap == 0
        ):
            raise ValueError(
                "candidate P1 search policies require a positive candidate cap"
            )
        if self.single_lineage_candidate_cap is not None and (
            isinstance(self.single_lineage_candidate_cap, bool)
            or not isinstance(self.single_lineage_candidate_cap, int)
            or self.single_lineage_candidate_cap < 0
        ):
            raise ValueError(
                "single_lineage_candidate_cap must be a non-negative int or None"
            )
        if self.workers < 0:
            raise ValueError(f"workers must be non-negative; got {self.workers}")
        if self.max_turns <= 0:
            raise ValueError(f"max_turns must be positive; got {self.max_turns}")
        if (
            self.workers > 0
            and self.strategy_archive.parallel_lineages_k > 1
            and self.workers < self.strategy_archive.parallel_lineages_k
        ):
            raise ValueError(
                "workers must be 0 or at least parallel_lineages_k when "
                "parallel lineage eval is enabled; got "
                f"workers={self.workers}, "
                f"parallel_lineages_k={self.strategy_archive.parallel_lineages_k}"
            )
        object.__setattr__(
            self,
            "decision_client",
            _rate_limit_decision_client(
                self.decision_client,
                config=self.strategy_archive,
            ),
        )


@dataclass(frozen=True)
class LeafSpec:
    """Serializable process-leaf input; no live DB/client objects cross IPC."""

    problem: str
    db_path: Path
    experiment_id: int
    run_dir: Path
    repo_root: Path
    cycle_id: int
    lineage_id: int
    lineage_count: int
    parent_strategy_sha: str
    target_nfp: int
    decision_client_kind: str
    decision_model: str
    decision_reasoning_effort: ReasoningEffort | None
    decision_file: Path | None
    llm_log_mode: LlmLogMode
    activity_trace: bool
    strategy_archive: StrategyArchiveConfig
    decision_context_window_tokens: int | None = None
    compact_token_limit: int | None = None
    compact_headroom_frac: float = DEFAULT_COMPACT_HEADROOM_FRAC
    max_turns: int = 25
    decision_read_timeout_sec: float | None = None
    prior_runs_glob: str | None = None
    prior_meta_lessons_path: Path | None = None
    operator: str = "algorithmic"
    directive: str | None = None
    allowed_field_periods: tuple[int, ...] | None = None
    qualified_design_inputs: bool = False


@dataclass(frozen=True)
class LeafResult:
    """Serializable process-leaf output, including failure state."""

    lineage_id: int
    parent_strategy_sha: str
    staging_dir: Path
    turn_count: int
    token_usage: int
    error_type: str | None
    terminal_reason: str | None
    stop_run: bool
    stop_reason: str | None
    eval_probe_count: int = 0
    directive_deviation: str | None = None
    retryable_transient: bool = False


class EvalProcess(Protocol):
    """Subprocess surface the eval supervisor owns."""

    @property
    def returncode(self) -> int | None: ...

    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int: ...


@dataclass
class EvalWorkerHandle:
    """One supervised VMEC worker process plus its owned log handle."""

    process: EvalProcess
    log_handle: BinaryIO
    registry_child_id: str = ""
    settled: bool = False


@dataclass(frozen=True)
class EvalCycleHandle:
    """In-memory supervisor state for one generated cycle's evaluation."""

    cycle_id: int
    candidate_ids: tuple[int, ...]
    started_at: float
    timeout_sec: float
    workers: tuple[EvalWorkerHandle, ...]


class LeafProcess(Protocol):
    """Process surface used by the leaf timeout supervisor."""

    @property
    def exitcode(self) -> int | None: ...

    def is_alive(self) -> bool: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def join(self, timeout: float | None = None) -> None: ...


class _OwnedLeafProcess:
    """Keep the direct child's PID reserved until its process group is settled."""

    def __init__(self, process: BaseProcess, pid: int) -> None:
        self._process = process
        self.pid = pid
        self.released = False
        self.settled = False
        self._reaped = False
        self._exitcode: int | None = None

    @property
    def exitcode(self) -> int | None:
        return self._exitcode

    def wait_for_exit(self, timeout: float) -> bool:
        if self._reaped:
            raise ChildProcessError(f"Leaf process {self.pid} was reaped")
        if hasattr(os, "waitid"):
            return _wait_for_leaf_exit(self.pid, timeout)
        # The governor finishes starting workers before release, then only
        # this wrapper can reap them. Sentinel readiness itself never reaps.
        exited = bool(wait_connections([self._process.sentinel], timeout))
        if exited and not self.released:
            # A later Process.start() can reap an early startup failure. No
            # child may create descendants before it receives its start token.
            raise ChildProcessError(f"Leaf process {self.pid} exited before release")
        return exited

    def is_alive(self) -> bool:
        try:
            return not self.wait_for_exit(0.0)
        except ChildProcessError:
            return False

    def terminate(self) -> None:
        if self.is_alive():
            self._process.terminate()

    def kill(self) -> None:
        if self.is_alive():
            self._process.kill()

    def join(self, timeout: float | None = None) -> None:
        self._process.join(timeout)
        self._exitcode = self._process.exitcode
        self._reaped = (
            timeout is None
            or self._exitcode is not None
            or bool(wait_connections([self._process.sentinel], 0.0))
        )


class LeafResultConnection(Protocol):
    """Parent-side pipe surface for one leaf result."""

    def poll(self, timeout: float = 0.0) -> bool: ...

    def recv(self) -> object: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class LeafProcessHandle:
    """One process-isolated leaf plus its parent-side result pipe."""

    spec: LeafSpec
    process: LeafProcess
    result_conn: LeafResultConnection
    registry_child_id: str = ""
    start_conn: Connection | None = None


# ---------------------------------------------------------------------------
# Activity tracing helpers
# ---------------------------------------------------------------------------


def _trace_activity(
    config: GovernorConfig,
    title: str,
    lines: tuple[str, ...] = (),
) -> None:
    if config.activity_trace:
        append_activity(config.run_dir, title, lines)


def _snapshot_hash(snapshot: CycleSnapshot) -> str:
    payload = (
        f"{snapshot.progress_value}:"
        f"{snapshot.pending_count}:{snapshot.running_count}:"
        f"{snapshot.done_count}:{snapshot.best_feasibility}"
    )
    return short_hash(payload)


@dataclass(frozen=True)
class _ProgressAudit:
    kind: str
    frontier_delta: float | None
    feasibility_delta: float | None


def _progress_audit(prev: CycleSnapshot, curr: CycleSnapshot) -> _ProgressAudit:
    """Classify post-cycle progress without collapsing frontier state changes."""
    if any(
        snapshot.progress_is_multi_objective
        and (snapshot.frontier_value is not None or snapshot.feasible_count > 0)
        and snapshot.pareto_hypervolume is None
        for snapshot in (prev, curr)
    ):
        return _ProgressAudit(
            kind="frontier_score_unknown", frontier_delta=None, feasibility_delta=None
        )
    if prev.progress_value is None and curr.progress_value is not None:
        return _ProgressAudit(
            kind="first_feasible",
            frontier_delta=0.0,
            feasibility_delta=0.0,
        )
    if prev.progress_value is not None and curr.progress_value is not None:
        delta = curr.progress_value - prev.progress_value
        if delta > 0.0:
            kind = "frontier_improved"
        elif delta < 0.0:
            kind = "frontier_regressed"
        else:
            kind = "frontier_unchanged"
        return _ProgressAudit(
            kind=kind,
            frontier_delta=delta,
            feasibility_delta=0.0,
        )
    if prev.progress_value is not None and curr.progress_value is None:
        return _ProgressAudit(
            kind="frontier_lost",
            frontier_delta=0.0,
            feasibility_delta=None,
        )

    prev_feas = prev.best_feasibility
    curr_feas = curr.best_feasibility
    if prev_feas is None and curr_feas is None:
        return _ProgressAudit(
            kind="no_progress_signal",
            frontier_delta=0.0,
            feasibility_delta=0.0,
        )
    if prev_feas is None and curr_feas is not None:
        return _ProgressAudit(
            kind="first_infeasible_measurement",
            frontier_delta=0.0,
            feasibility_delta=0.0,
        )
    if prev_feas is not None and curr_feas is None:
        return _ProgressAudit(
            kind="feasibility_signal_lost",
            frontier_delta=0.0,
            feasibility_delta=None,
        )
    assert prev_feas is not None and curr_feas is not None
    feasibility_delta = prev_feas - curr_feas
    if feasibility_delta > 0.0:
        kind = "feasibility_improved"
    elif feasibility_delta < 0.0:
        kind = "feasibility_regressed"
    else:
        kind = "feasibility_unchanged"
    return _ProgressAudit(
        kind=kind,
        frontier_delta=0.0,
        feasibility_delta=feasibility_delta,
    )


# ---------------------------------------------------------------------------
# Eval-wait
# ---------------------------------------------------------------------------


def _count_unfinished(
    conn: sqlite3.Connection,
    candidate_ids: tuple[int, ...],
) -> tuple[int, int]:
    if not candidate_ids:
        return 0, 0
    placeholders = ",".join("?" for _ in candidate_ids)
    rows = conn.execute(
        f"SELECT status FROM candidates WHERE id IN ({placeholders})",  # noqa: S608
        candidate_ids,
    ).fetchall()
    total = len(rows)
    unfinished = sum(
        1
        for r in rows
        if r["status"] == "pending" or str(r["status"]).startswith("running:")
    )
    return unfinished, total


def _query_cycle_outcome_counts(
    conn: sqlite3.Connection,
    candidate_ids: tuple[int, ...],
) -> tuple[int, int, int]:
    if not candidate_ids:
        return 0, 0, 0
    placeholders = ",".join("?" for _ in candidate_ids)
    rows = conn.execute(
        f"SELECT c.status, m.is_feasible FROM candidates c "  # noqa: S608
        f"LEFT JOIN metrics m ON m.candidate_id = c.id "
        f"WHERE c.id IN ({placeholders})",
        candidate_ids,
    ).fetchall()
    evaluated = sum(1 for r in rows if str(r["status"]).startswith("done:"))
    feasible = sum(
        1 for r in rows if str(r["status"]).startswith("done:") and r["is_feasible"]
    )
    failed = sum(1 for r in rows if str(r["status"]).startswith("failed:"))
    return evaluated, feasible, failed


def _build_eval_worker_cmd(
    config: GovernorConfig,
    candidate_ids: tuple[int, ...],
    worker_id: int,
) -> list[str]:
    worker_ids_csv = ",".join(str(cid) for cid in candidate_ids)
    cmd = [
        sys.executable,
        str(_WORKER_SCRIPT),
        "--problem",
        config.problem,
        "--db",
        str(config.db_path),
        "--experiment-id",
        str(config.experiment_id),
        "--run-dir",
        str(config.run_dir),
        "--worker-id",
        str(worker_id),
        "--limit",
        str(len(candidate_ids)),
        "--sleep-sec",
        "1",
        "--candidate-ids",
        worker_ids_csv,
    ]
    cmd += ["--reclaim-after-sec", str(config.reclaim_after_sec)]
    if config.strategy_archive.parallel_lineages_k > 1:
        preferred_lineage = worker_id % config.strategy_archive.parallel_lineages_k
        cmd += ["--preferred-lineage", str(preferred_lineage)]
    return cmd


def _eval_worker_count(config: GovernorConfig, candidate_count: int) -> int:
    if config.workers == 0 or candidate_count == 0:
        return 0
    min_affinity_workers = (
        config.strategy_archive.parallel_lineages_k
        if config.strategy_archive.parallel_lineages_k > 1
        else 1
    )
    return min(config.workers, max(candidate_count, min_affinity_workers))


def _spawn_eval_workers(
    config: GovernorConfig,
    *,
    cycle_id: int,
    candidate_ids: tuple[int, ...],
    registry: "ProcessRegistry | None" = None,
) -> tuple[EvalWorkerHandle, ...]:
    n_workers = _eval_worker_count(config, len(candidate_ids))
    log.info(
        "Cycle %d: spawning %d eval workers for %d candidates",
        cycle_id,
        n_workers,
        len(candidate_ids),
    )
    workers: list[EvalWorkerHandle] = []
    try:
        for wid in range(n_workers):
            if _operator_stop_requested(config):
                break
            worker_log_path = config.run_dir / f"worker_cycle_{cycle_id:04d}_w{wid}.log"
            handle = worker_log_path.open("ab")
            try:
                cmd = _build_eval_worker_cmd(config, candidate_ids, wid)
                if _operator_stop_requested(config):
                    handle.close()
                    break
                # The unreaped session leader reserves the group's identifier
                # until teardown has also signalled any surviving descendants.
                process = subprocess.Popen(
                    cmd,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except BaseException:
                handle.close()
                raise
            worker = EvalWorkerHandle(process=process, log_handle=handle)
            workers.append(worker)
            if registry is not None:
                worker.registry_child_id = registry.register_child(
                    kind="eval_worker",
                    pid=process.pid,
                    cmd=cmd,
                    label=f"cycle_{cycle_id}_w{wid}",
                )
        if workers:
            _trace_activity(
                config,
                f"Ran physics workers for cycle {cycle_id}",
                (
                    f"worker_count={len(workers)}",
                    f"candidate_count={len(candidate_ids)}",
                    f"worker_script={_WORKER_SCRIPT}",
                ),
            )
    except BaseException:
        try:
            _terminate_eval_workers(tuple(workers), registry=registry)
        finally:
            _close_eval_worker_logs(tuple(workers))
        raise
    return tuple(workers)


def _eval_worker_exited(worker: EvalWorkerHandle) -> bool:
    """Observe exit without reaping the leader that reserves the group ID."""
    process = worker.process
    if worker.settled or process.returncode is not None:
        return True
    pid = getattr(process, "pid", None)
    if pid is None:
        return process.poll() is not None
    return _wait_for_leaf_exit(int(pid), 0.0)


def _terminate_eval_workers(
    workers: tuple[EvalWorkerHandle, ...],
    *,
    registry: "ProcessRegistry | None" = None,
    grace_sec: float = 0.1,
) -> None:
    """Settle owned groups before reaping leaders; repeated settlement is safe."""
    failures: list[BaseException] = []
    pending = [worker for worker in workers if not worker.settled]
    group_term_sent = False
    for worker in pending:
        process = worker.process
        pid = getattr(process, "pid", None)
        try:
            # An externally reaped Popen no longer reserves its numeric ID.
            if pid is not None and process.returncode is not None:
                worker.settled = True
                continue
            if not _eval_worker_exited(worker):
                if pid is None:
                    process.terminate()
                else:
                    group_term_sent |= _signal_leaf_group(int(pid), signal.SIGTERM)
        except BaseException as exc:
            failures.append(exc)
    deadline = time.monotonic() + max(0.0, grace_sec)
    for worker in pending:
        process = worker.process
        pid = getattr(process, "pid", None)
        try:
            if worker.settled:
                continue
            if pid is None:
                try:
                    process.wait(timeout=max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    process.kill()
            else:
                _wait_for_leaf_exit(int(pid), max(0.0, deadline - time.monotonic()))
                # A leader can exit before its descendants handle TERM. Keep
                # the group's graceful window while its leader remains unreaped.
                if group_term_sent:
                    time.sleep(max(0.0, deadline - time.monotonic()))
                _signal_leaf_group(int(pid), signal.SIGKILL)
            process.wait(timeout=10.0)
            worker.settled = True
        except BaseException as exc:
            failures.append(exc)
    if registry is not None:
        for worker in workers:
            if worker.settled and worker.registry_child_id:
                try:
                    registry.unregister_child(worker.registry_child_id)
                    worker.registry_child_id = ""
                except OSError as exc:
                    log.warning(
                        "Could not update settled eval worker registry: %s", exc
                    )
    if failures:
        raise failures[0]


def _close_eval_worker_logs(workers: tuple[EvalWorkerHandle, ...]) -> None:
    for worker in workers:
        worker.log_handle.close()


def _await_cycle_evaluations(
    config: GovernorConfig,
    conn: sqlite3.Connection,
    cycle_id: int,
    candidate_ids: tuple[int, ...],
) -> str:
    """Spawn worker subprocess(es) and poll DB until all candidates evaluate.

    Workers coordinate via the SQLite atomic-claim path in
    ``p3_worker._claim_next``; concurrent claims are safe.
    """
    if config.workers <= 0 or not candidate_ids:
        return "not_started"
    if _operator_stop_requested(config):
        return "aborted_by_stop"

    workers = _spawn_eval_workers(
        config,
        cycle_id=cycle_id,
        candidate_ids=candidate_ids,
    )

    eval_state = "timed_out"
    try:
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < config.eval_timeout_sec:
                if _operator_stop_requested(config):
                    log.info("Cycle %d: STOP file detected mid-eval", cycle_id)
                    eval_state = "aborted_by_stop"
                    break
                if all(_eval_worker_exited(w) for w in workers):
                    _terminate_eval_workers(workers)
                    bad = [
                        (i, w.process.returncode)
                        for i, w in enumerate(workers)
                        if w.process.returncode != 0
                    ]
                    if bad:
                        log.warning(
                            "Cycle %d: %d worker(s) exited non-zero: %s",
                            cycle_id,
                            len(bad),
                            bad,
                        )
                    unfinished, total = _count_unfinished(conn, candidate_ids)
                    if unfinished > 0:
                        eval_state = "worker_exited_incomplete"
                        log.warning(
                            "Cycle %d: workers exited but %d/%d still unfinished",
                            cycle_id,
                            unfinished,
                            total,
                        )
                    else:
                        eval_state = "completed"
                        log.info(
                            "Cycle %d: all %d candidates evaluated", cycle_id, total
                        )
                    break

                unfinished, total = _count_unfinished(conn, candidate_ids)
                if total > 0 and unfinished == 0:
                    eval_state = "completed"
                    log.info("Cycle %d: all %d candidates evaluated", cycle_id, total)
                    break

                time.sleep(_EVAL_POLL_SEC)
            else:
                log.warning(
                    "Cycle %d: eval timeout (%.0fs), proceeding with partial results",
                    cycle_id,
                    config.eval_timeout_sec,
                )
        finally:
            _terminate_eval_workers(workers)
    finally:
        _close_eval_worker_logs(workers)
    return eval_state


def _candidate_ids_for_cycle(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    cycle_id: int,
) -> tuple[int, ...]:
    rows = conn.execute(
        """
        SELECT id
        FROM candidates
        WHERE experiment_id = ?
          AND cycle_id = ?
        ORDER BY id
        """,
        (int(experiment_id), int(cycle_id)),
    ).fetchall()
    return tuple(int(row["id"]) for row in rows)


def _progress_snapshot_at_cycle_boundary(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    problem: str,
    cycle_id: int,
    include_cycle: bool,
) -> CycleSnapshot:
    return CycleSnapshot(
        frontier_value=query_frontier(
            conn,
            experiment_id=experiment_id,
            problem=problem,
            cycle_id=cycle_id,
            include_cycle=include_cycle,
        ),
        feasible_count=query_feasible_count(
            conn,
            experiment_id,
            problem,
            cycle_id=cycle_id,
            include_cycle=include_cycle,
        ),
        progress_is_multi_objective=problem == "p3",
        pareto_hypervolume=(
            query_pareto_hypervolume(
                conn,
                experiment_id,
                cycle_id=cycle_id,
                include_cycle=include_cycle,
            )
            if problem == "p3"
            else None
        ),
        pending_count=0,
        running_count=0,
        done_count=0,
        best_feasibility=query_best_feasibility(
            conn,
            experiment_id=experiment_id,
            problem=problem,
            cycle_id=cycle_id,
            include_cycle=include_cycle,
        ),
    )


def _update_harness_cycle_eval_state(
    conn: sqlite3.Connection,
    *,
    experiment_id: int,
    problem: str,
    cycle_id: int,
    candidate_ids: tuple[int, ...],
    eval_state: str,
    attribution_completed: bool,
) -> None:
    evaluated, feasible, failed = _query_cycle_outcome_counts(conn, candidate_ids)
    pre_snapshot = _progress_snapshot_at_cycle_boundary(
        conn,
        experiment_id=experiment_id,
        problem=problem,
        cycle_id=cycle_id,
        include_cycle=False,
    )
    post_snapshot = _progress_snapshot_at_cycle_boundary(
        conn,
        experiment_id=experiment_id,
        problem=problem,
        cycle_id=cycle_id,
        include_cycle=True,
    )
    progress = _progress_audit(pre_snapshot, post_snapshot)
    progress_kind = progress.kind if eval_state == "completed" else eval_state
    conn.execute(
        """
        UPDATE harness_cycles
        SET evaluated_count = ?,
            feasible_count_cycle = ?,
            failed_count_cycle = ?,
            frontier_pre = ?,
            frontier_post = ?,
            frontier_delta = ?,
            progress_kind = ?,
            progress_metric = ?,
            feasibility_delta = ?,
            eval_state = ?,
            eval_terminal_at = ?,
            attribution_completed = ?
        WHERE experiment_id = ?
          AND cycle_id = ?
        """,
        (
            int(evaluated),
            int(feasible),
            int(failed),
            pre_snapshot.progress_value,
            post_snapshot.progress_value,
            progress.frontier_delta,
            progress_kind,
            post_snapshot.progress_metric,
            progress.feasibility_delta,
            str(eval_state),
            utc_now_iso(),
            int(attribution_completed),
            int(experiment_id),
            int(cycle_id),
        ),
    )


def _mark_candidates_aborted_by_stop(
    conn: sqlite3.Connection,
    *,
    candidate_ids: tuple[int, ...],
) -> int:
    """Terminalize uncompleted candidates on STOP without committing.

    Includes never-claimed pending rows so no abandoned queue survives a
    restart. Operators can distinguish cancellation from a completed metric
    or worker failure, and workers cannot reclaim a cancelled row.
    """
    if not candidate_ids:
        return 0
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    placeholders = ",".join("?" for _ in candidate_ids)
    cur = conn.execute(
        f"UPDATE candidates SET status = 'aborted_by_stop:' || ? "
        f"WHERE id IN ({placeholders}) "
        "AND (status = 'pending' OR status LIKE 'running:%')",
        (now, *(int(cid) for cid in candidate_ids)),
    )
    return int(cur.rowcount or 0)


def _mark_unfinished_candidates_terminal(
    conn: sqlite3.Connection,
    candidate_ids: tuple[int, ...],
    eval_state: str,
) -> int:
    """Close abandoned claims after worker teardown; caller owns the transaction."""
    if eval_state == "aborted_by_stop":
        return _mark_candidates_aborted_by_stop(conn, candidate_ids=candidate_ids)
    if not candidate_ids or eval_state not in ("timed_out", "worker_exited_incomplete"):
        return 0
    placeholders = ",".join("?" for _ in candidate_ids)
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    cur = conn.execute(
        f"UPDATE candidates SET status = ? WHERE id IN ({placeholders}) "
        "AND (status = 'pending' OR status LIKE 'running:%')",
        (f"failed:eval_{eval_state}:{now}", *candidate_ids),
    )
    return int(cur.rowcount or 0)


class EvalSupervisor:
    """Decouple VMEC worker ownership from cycle generation.

    The supervisor owns subprocess handles only while the governor process is
    alive. Durable recovery comes from ``harness_cycles`` + candidate statuses:
    pending eval rows can be re-polled or re-spawned on restart, and
    ``attribution_completed`` prevents duplicate Strategy Archive updates.
    """

    def __init__(
        self,
        config: GovernorConfig,
        *,
        registry: "ProcessRegistry | None" = None,
    ) -> None:
        self._config = config
        self._active: dict[int, EvalCycleHandle] = {}
        self._registry = registry

    @property
    def active_cycle_count(self) -> int:
        return len(self._active)

    @property
    def registry(self) -> "ProcessRegistry | None":
        return self._registry

    def register_cycle(
        self,
        *,
        cycle_id: int,
        candidate_ids: tuple[int, ...],
    ) -> bool:
        """Own workers for a cycle, returning whether any worker was started."""
        if (
            self._config.workers <= 0
            or not candidate_ids
            or _operator_stop_requested(self._config)
        ):
            return False
        workers = _spawn_eval_workers(
            self._config,
            cycle_id=cycle_id,
            candidate_ids=candidate_ids,
            registry=self._registry,
        )
        if not workers:
            return False
        self._active[int(cycle_id)] = EvalCycleHandle(
            cycle_id=int(cycle_id),
            candidate_ids=tuple(candidate_ids),
            started_at=time.monotonic(),
            timeout_sec=float(self._config.eval_timeout_sec),
            workers=workers,
        )
        return True

    def recover_from_db(self, conn: sqlite3.Connection) -> None:
        self._close_legacy_abandoned_pending(conn)
        for cycle_id in self._unattributed_cycle_ids(conn):
            if _operator_stop_requested(self._config):
                break
            candidate_ids = _candidate_ids_for_cycle(
                conn,
                experiment_id=self._config.experiment_id,
                cycle_id=cycle_id,
            )
            unfinished, total = _count_unfinished(conn, candidate_ids)
            if total > 0 and unfinished == 0:
                self._finalize_incomplete_cycle(
                    conn, cycle_id, candidate_ids, eval_state="completed"
                )
            elif cycle_id not in self._active:
                self.register_cycle(cycle_id=cycle_id, candidate_ids=candidate_ids)
        if self._config.strategy_archive.enabled and not _operator_stop_requested(
            self._config
        ):
            _restore_saved_strategy_search(conn, self._config)

    def _close_legacy_abandoned_pending(self, conn: sqlite3.Connection) -> None:
        """Close old attributed queue rows without replaying their evidence.

        A running claim may still belong to a live external worker. Leave it
        untouched and report it, since old rows lack a durable attribution
        ledger that could safely accept a later result.
        """
        rows = conn.execute(
            "SELECT c.id, c.cycle_id, c.status, hc.eval_state "
            "FROM candidates c JOIN harness_cycles hc "
            "ON hc.experiment_id = c.experiment_id AND hc.cycle_id = c.cycle_id "
            "WHERE c.experiment_id = ? AND hc.attribution_completed = 1 "
            "AND hc.eval_state IN ('timed_out', 'worker_exited_incomplete') "
            "AND (c.status = 'pending' OR c.status LIKE 'running:%')",
            (int(self._config.experiment_id),),
        ).fetchall()
        changed_cycles: dict[int, str] = {}
        with conn:
            for row in rows:
                if row["status"] != "pending":
                    log.warning(
                        "Legacy attributed incomplete cycle %d has running candidate %d; "
                        "ownership is unverified, leaving its claim untouched",
                        row["cycle_id"],
                        row["id"],
                    )
                    continue
                cur = conn.execute(
                    "UPDATE candidates SET status = ? WHERE id = ? AND status = 'pending'",
                    (
                        f"failed:eval_{row['eval_state']}:legacy_recovery",
                        int(row["id"]),
                    ),
                )
                if cur.rowcount:
                    changed_cycles[int(row["cycle_id"])] = str(row["eval_state"])
            for cycle_id, eval_state in changed_cycles.items():
                _update_harness_cycle_eval_state(
                    conn,
                    experiment_id=self._config.experiment_id,
                    problem=self._config.problem,
                    cycle_id=cycle_id,
                    candidate_ids=_candidate_ids_for_cycle(
                        conn,
                        experiment_id=self._config.experiment_id,
                        cycle_id=cycle_id,
                    ),
                    eval_state=eval_state,
                    attribution_completed=True,
                )

    def poll(self, conn: sqlite3.Connection) -> None:
        for cycle_id, handle in tuple(self._active.items()):
            self._poll_handle(conn, handle)
            if cycle_id not in self._active:
                continue
        self._finalize_ready_db_cycles(conn)

    def drain(self, conn: sqlite3.Connection) -> None:
        while self._active:
            self.poll(conn)
            if self._active:
                time.sleep(_EVAL_POLL_SEC)

    def wait_for_capacity(
        self,
        conn: sqlite3.Connection,
        *,
        max_active_cycles: int,
    ) -> None:
        while self.active_cycle_count >= max_active_cycles:
            if _operator_stop_requested(self._config):
                return
            log.info(
                "Governor waiting: supervised eval lag=%d >= %d",
                self.active_cycle_count,
                max_active_cycles,
            )
            self.poll(conn)
            if (
                self.active_cycle_count >= max_active_cycles
                and not _operator_stop_requested(self._config)
            ):
                time.sleep(_EVAL_POLL_SEC)

    def close(self) -> None:
        handles = tuple(self._active.values())
        workers = tuple(worker for handle in handles for worker in handle.workers)
        try:
            _terminate_eval_workers(workers, registry=self._registry)
        finally:
            for handle in handles:
                if all(worker.settled for worker in handle.workers):
                    _close_eval_worker_logs(handle.workers)
                    del self._active[handle.cycle_id]

    def abort(
        self,
        conn: sqlite3.Connection,
        *,
        # Tighter than the registry's 10s _DEFAULT_GRACE_SEC on purpose:
        # abort() answers an operator STOP, where fast escalation beats
        # giving in-flight VMEC a longer graceful window.
        grace_sec: float = 5.0,
    ) -> int:
        """Force-stop every active eval-worker group; mark in-flight rows aborted.

        Distinct from ``drain()``: this does **not** wait for in-flight VMEC to
        finish. SIGTERM → bounded grace → SIGKILL on each worker pgid, then any
        candidate row left ``running:%`` is rewritten to ``aborted_by_stop:%`` so
        operators (and the analyzer) can distinguish operator-initiated aborts
        from VMEC ``Inf``, timeouts, or worker crashes. Returns the number of
        candidate rows transitioned.
        """
        active_handles = tuple(self._active.values())
        workers = tuple(
            worker for handle in active_handles for worker in handle.workers
        )
        _terminate_eval_workers(workers, registry=self._registry, grace_sec=grace_sec)
        _close_eval_worker_logs(workers)
        aborted_total = 0
        for handle in active_handles:
            unfinished, _total = _count_unfinished(conn, handle.candidate_ids)
            if handle.candidate_ids:
                self._finalize_incomplete_cycle(
                    conn,
                    handle.cycle_id,
                    handle.candidate_ids,
                    eval_state="aborted_by_stop",
                )
            aborted_total += unfinished
            del self._active[handle.cycle_id]
        return aborted_total

    def _finalize_ready_db_cycles(self, conn: sqlite3.Connection) -> None:
        for cycle_id in self._unattributed_cycle_ids(conn):
            if cycle_id in self._active:
                continue
            candidate_ids = _candidate_ids_for_cycle(
                conn,
                experiment_id=self._config.experiment_id,
                cycle_id=cycle_id,
            )
            unfinished, total = _count_unfinished(conn, candidate_ids)
            if total > 0 and unfinished == 0:
                self._finalize_incomplete_cycle(
                    conn, cycle_id, candidate_ids, eval_state="completed"
                )

    def _unattributed_cycle_ids(self, conn: sqlite3.Connection) -> list[int]:
        """Cycle ids that produced candidates but have not yet been attributed.

        Single source for both ``recover_from_db`` (startup) and
        ``_finalize_ready_db_cycles`` (per-poll), so the recoverable
        eval-state set stays unified.
        """
        placeholders = ",".join("?" * len(_RECOVERABLE_EVAL_STATES))
        rows = conn.execute(
            f"""
            SELECT cycle_id
            FROM harness_cycles
            WHERE experiment_id = ?
              AND inserted > 0
              AND attribution_completed = 0
              AND eval_state IN ({placeholders})
            ORDER BY cycle_id
            """,
            (int(self._config.experiment_id), *_RECOVERABLE_EVAL_STATES),
        ).fetchall()
        return [int(row["cycle_id"]) for row in rows]

    def _poll_handle(
        self,
        conn: sqlite3.Connection,
        handle: EvalCycleHandle,
    ) -> None:
        unfinished, total = _count_unfinished(conn, handle.candidate_ids)
        if total > 0 and unfinished == 0:
            self._finalize_incomplete_cycle(
                conn,
                handle.cycle_id,
                handle.candidate_ids,
                eval_state="completed",
            )
            self._close_handle(handle)
            return
        if all(_eval_worker_exited(worker) for worker in handle.workers):
            _terminate_eval_workers(handle.workers, registry=self._registry)
            bad = [
                (i, worker.process.returncode)
                for i, worker in enumerate(handle.workers)
                if worker.process.returncode != 0
            ]
            if bad:
                log.warning(
                    "Cycle %d: %d supervised worker(s) exited non-zero: %s",
                    handle.cycle_id,
                    len(bad),
                    bad,
                )
            self._finalize_incomplete_cycle(
                conn,
                handle.cycle_id,
                handle.candidate_ids,
                eval_state="worker_exited_incomplete",
            )
            self._close_handle(handle)
            return
        if time.monotonic() - handle.started_at >= handle.timeout_sec:
            log.warning(
                "Cycle %d: supervised eval timeout (%.0fs), recording partial results",
                handle.cycle_id,
                handle.timeout_sec,
            )
            _terminate_eval_workers(handle.workers)
            self._finalize_incomplete_cycle(
                conn,
                handle.cycle_id,
                handle.candidate_ids,
                eval_state="timed_out",
            )
            self._close_handle(handle)

    def _close_handle(self, handle: EvalCycleHandle) -> None:
        _terminate_eval_workers(handle.workers, registry=self._registry)
        _close_eval_worker_logs(handle.workers)
        del self._active[handle.cycle_id]

    def _finalize_incomplete_cycle(
        self,
        conn: sqlite3.Connection,
        cycle_id: int,
        candidate_ids: tuple[int, ...],
        *,
        eval_state: str,
    ) -> None:
        """Attribute the evaluated subset and persist ``eval_state``.

        Completed cycles pass ``eval_state="completed"``. Timed-out /
        worker-exited cycles pass their incomplete state so diagnostics keep
        the distinction while still folding whatever was evaluated.
        """
        _attribute_cycle_evidence(
            self._config,
            conn,
            cycle_id,
            candidate_ids,
            eval_state=eval_state,
        )


# ---------------------------------------------------------------------------
# Stop controller
# ---------------------------------------------------------------------------


def _check_stop(
    config: GovernorConfig, cycle_result: CycleResult | None
) -> StopDecision:
    """Two kernel-level stop conditions: agent ``stop_run`` then STOP file.

    Precedence matters: the agent's ``stop_run`` tool also writes the STOP
    file (``tools.py``), so if the file is checked first the recorded reason
    collapses to ``stop_file`` and the agent's ``stop_reason`` is lost. The
    bare STOP-file check is therefore reserved for operator-initiated kills.
    """
    if cycle_result is not None and cycle_result.stop_run:
        return StopDecision(
            should_stop=True,
            reason=f"agent_stop_run:{cycle_result.stop_reason or ''}",
        )
    stop_file = config.run_dir / "STOP"
    if stop_file.exists():
        return StopDecision(should_stop=True, reason="stop_file")
    return StopDecision(should_stop=False, reason=None)


# ---------------------------------------------------------------------------
# Cycle execution
# ---------------------------------------------------------------------------


def _staging_dir(run_dir: Path, cycle_id: int) -> Path:
    """Return a fresh, empty staging dir for ``cycle_id``.

    Wipes any pre-existing dir so candidates from an aborted prior run can't
    leak into the current cycle's audit row (B2 — staging-dir reuse).
    """
    path = run_dir / f"cycle_{cycle_id:04d}_staging"
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def _seeds_present(run_dir: Path) -> bool:
    return bool(validate_staged_seeds(run_dir))


# ---------------------------------------------------------------------------
# Strategy Archive — guide LLM adapter (W2 §6.9 c)
# ---------------------------------------------------------------------------


def _build_guide_llm(config: GovernorConfig) -> GuideLLM:
    """Wrap the governor's decision client to satisfy the :class:`GuideLLM` protocol.

    The same Codex transport that drives the agent's multi-turn loop is
    re-used for surprise elicitation — separate guide-model deployment
    is out of scope for W2. The decision client is rate-limited at the
    ``invoke`` boundary.
    """
    return CodexGuideLLM(client=config.decision_client)


def _restore_saved_strategy_search(
    conn: sqlite3.Connection,
    config: GovernorConfig,
) -> None:
    """Repair search keys for existing prose without generating any text."""
    compat_key = experiment_compatibility(conn, config.experiment_id)
    for sha in sorted(compatible_strategy_shas(conn, compat_key)):
        if _operator_stop_requested(config):
            return
        with conn:
            restore_strategy_summary(conn, sha)


# ---------------------------------------------------------------------------
# Strategy Archive — cycle-0 setup (W2 §6.9 a/b)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImportPriorsResult:
    """Summary of schema-aware cross-run Strategy Archive imports."""

    strategies: int
    edges: int
    compatible_source_experiments: int


@dataclass(frozen=True)
class _SourceExperimentSnapshot:
    id: int
    started_at: str
    config_json: str
    git_sha: str
    constellaration_sha: str
    notes: str | None


@dataclass(frozen=True)
class _SourceStrategyCandidate:
    source_path: Path
    source_db_fingerprint: str
    source_experiment: _SourceExperimentSnapshot
    sha: str
    reward_ema: float


def _fingerprint_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _main_db_path(conn: sqlite3.Connection) -> Path | None:
    rows = conn.execute("PRAGMA database_list").fetchall()
    for row in rows:
        if row["name"] == "main" and row["file"]:
            return Path(str(row["file"]))
    return None


@contextmanager
def _prior_database(path: Path) -> Iterator[sqlite3.Connection]:
    """Close the read-only source even on skipped schemas and failed imports."""
    quoted_path = quote(str(path.resolve()), safe="/")
    with closing(sqlite3.connect(f"file:{quoted_path}?mode=ro", uri=True)) as source:
        source.row_factory = sqlite3.Row
        yield source


def _source_table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table' AND name = ?
        LIMIT 1
        """,
        (table_name,),
    ).fetchone()
    return row is not None


def _source_column_exists(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return any(str(row["name"]) == column_name for row in rows)


def _get_or_create_imported_experiment(
    conn: sqlite3.Connection,
    *,
    source_db_fingerprint: str,
    source_db_path: Path,
    source_experiment: sqlite3.Row | _SourceExperimentSnapshot,
) -> int:
    source_experiment_id = _source_experiment_id(source_experiment)
    mapped = conn.execute(
        """
        SELECT local_experiment_id
        FROM imported_run_experiments
        WHERE source_db_fingerprint = ?
          AND source_experiment_id = ?
        """,
        (source_db_fingerprint, source_experiment_id),
    ).fetchone()
    if mapped is not None:
        conn.execute(
            """
            UPDATE imported_run_experiments
            SET source_db_path_last_seen = ?
            WHERE source_db_fingerprint = ?
              AND source_experiment_id = ?
            """,
            (
                str(source_db_path),
                source_db_fingerprint,
                source_experiment_id,
            ),
        )
        return int(mapped["local_experiment_id"])

    cursor = conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            _source_experiment_value(source_experiment, "started_at"),
            _source_experiment_value(source_experiment, "config_json"),
            _source_experiment_value(source_experiment, "git_sha"),
            _source_experiment_value(source_experiment, "constellaration_sha"),
            _source_experiment_notes(source_experiment),
        ),
    )
    local_experiment_id = cursor.lastrowid
    if local_experiment_id is None:
        raise sqlite3.IntegrityError("failed to allocate local imported experiment")
    conn.execute(
        """
        INSERT INTO imported_run_experiments
            (source_db_fingerprint, source_db_path_last_seen,
             source_experiment_id, local_experiment_id,
             source_constellaration_sha, imported_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            source_db_fingerprint,
            str(source_db_path),
            source_experiment_id,
            int(local_experiment_id),
            _source_experiment_value(source_experiment, "constellaration_sha"),
            utc_now_iso(),
        ),
    )
    return int(local_experiment_id)


def _source_experiment_id(
    source_experiment: sqlite3.Row | _SourceExperimentSnapshot,
) -> int:
    if isinstance(source_experiment, sqlite3.Row):
        return int(source_experiment["id"])
    return source_experiment.id


def _snapshot_source_experiment(row: sqlite3.Row) -> _SourceExperimentSnapshot:
    return _SourceExperimentSnapshot(
        id=int(row["id"]),
        started_at=str(row["started_at"]),
        config_json=str(row["config_json"]),
        git_sha=str(row["git_sha"]),
        constellaration_sha=str(row["constellaration_sha"]),
        notes=row["notes"],
    )


def _source_experiment_value(
    source_experiment: sqlite3.Row | _SourceExperimentSnapshot,
    field_name: str,
) -> str:
    if isinstance(source_experiment, sqlite3.Row):
        return str(source_experiment[field_name])
    return str(getattr(source_experiment, field_name))


def _source_experiment_notes(
    source_experiment: sqlite3.Row | _SourceExperimentSnapshot,
) -> str | None:
    if isinstance(source_experiment, sqlite3.Row):
        return source_experiment["notes"]
    return source_experiment.notes


def _import_source_strategies(
    conn: sqlite3.Connection,
    source_conn: sqlite3.Connection,
    *,
    source_experiment_id: int,
    local_experiment_id: int,
    k: int | None = None,
    shas: tuple[str, ...] | None = None,
) -> int:
    if k is not None and k <= 0:
        return 0
    if shas is not None and not shas:
        return 0
    content_sha_expr = (
        "COALESCE(content_sha, sha) AS content_sha"
        if _source_column_exists(source_conn, "strategies", "content_sha")
        else "sha AS content_sha"
    )
    compat_key = experiment_compatibility(conn, local_experiment_id)
    has_behavior_descriptor = _source_column_exists(
        source_conn,
        "strategies",
        "behavior_descriptor_json",
    )
    has_feasibility_distance = _source_column_exists(
        source_conn,
        "strategies",
        "feasibility_distance_ema",
    )
    has_feasible_count = _source_column_exists(
        source_conn,
        "strategies",
        "feasible_count",
    )
    has_constraint_overshoot = _source_column_exists(
        source_conn,
        "strategies",
        "constraint_overshoot_json",
    )
    has_summary_md = _source_column_exists(source_conn, "strategies", "summary_md")
    has_summary_generated_at = _source_column_exists(
        source_conn,
        "strategies",
        "summary_generated_at",
    )
    has_summary_evidence_version = _source_column_exists(
        source_conn,
        "strategies",
        "summary_evidence_version",
    )
    has_summary_at_version = _source_column_exists(
        source_conn,
        "strategies",
        "summary_at_version",
    )
    descriptor_expr = (
        "behavior_descriptor_json"
        if has_behavior_descriptor
        else "NULL AS behavior_descriptor_json"
    )
    feasibility_distance_expr = (
        "feasibility_distance_ema"
        if has_feasibility_distance
        else "NULL AS feasibility_distance_ema"
    )
    feasible_count_expr = (
        "feasible_count" if has_feasible_count else "0 AS feasible_count"
    )
    constraint_overshoot_expr = (
        "constraint_overshoot_json"
        if has_constraint_overshoot
        else "'{}' AS constraint_overshoot_json"
    )
    summary_md_expr = "summary_md" if has_summary_md else "NULL AS summary_md"
    summary_generated_at_expr = (
        "summary_generated_at"
        if has_summary_generated_at
        else "NULL AS summary_generated_at"
    )
    summary_evidence_version_expr = (
        "summary_evidence_version"
        if has_summary_evidence_version
        else "0 AS summary_evidence_version"
    )
    summary_at_version_expr = (
        "summary_at_version" if has_summary_at_version else "-1 AS summary_at_version"
    )
    reward_filter = "AND reward_ema IS NOT NULL" if k is not None else ""
    limit_clause = "LIMIT ?" if k is not None else ""
    sha_filter = ""
    sha_params: tuple[object, ...] = ()
    if shas is not None:
        placeholders = ", ".join("?" for _ in shas)
        sha_filter = f"AND sha IN ({placeholders})"
        sha_params = tuple(shas)
    params: tuple[object, ...] = (int(source_experiment_id), *sha_params)
    if k is not None:
        params = (*params, int(k))
    rows = source_conn.execute(
        f"""
        SELECT
          sha, {content_sha_expr}, summary, kind, provenance,
          reward_ema, {feasibility_distance_expr}, {feasible_count_expr},
          {constraint_overshoot_expr}, surprise_ema, visits, {descriptor_expr},
          {summary_md_expr}, {summary_generated_at_expr},
          {summary_evidence_version_expr}, {summary_at_version_expr},
          created_at
        FROM strategies
        WHERE experiment_id = ?
          {reward_filter}
          {sha_filter}
        ORDER BY
          CASE WHEN reward_ema IS NULL THEN 1 ELSE 0 END,
          reward_ema DESC,
          sha
        {limit_clause}
        """,
        params,
    ).fetchall()
    imported = 0
    eligible = compatible_strategy_shas(
        source_conn, experiment_compatibility(source_conn, source_experiment_id)
    )
    for row in rows:
        if str(row["sha"]) not in eligible:
            continue
        content_sha = str(row["content_sha"])
        local_sha = strategy_archive_sha(conn, content_sha, compat_key)
        # Numeric evidence transfers unchanged; prose with old source markers is
        # regenerated locally when portable content needs a different archive key.
        summary_md = row["summary_md"] if local_sha == str(row["sha"]) else None
        if summary_md is not None and _source_table_exists(
            source_conn, "strategy_edges"
        ):
            neighbors = source_conn.execute(
                f"""SELECT sha, {content_sha_expr}, e.constellaration_sha, e.config_json
                FROM strategies s JOIN experiments e ON e.id = s.experiment_id
                WHERE sha IN (
                    SELECT parent_sha FROM strategy_edges WHERE child_sha = ?
                    UNION SELECT child_sha FROM strategy_edges WHERE parent_sha = ?
                )""",
                (str(row["sha"]), str(row["sha"])),
            ).fetchall()
            for neighbor in neighbors:
                if archive_compatibility(
                    str(neighbor["constellaration_sha"]), str(neighbor["config_json"])
                ) != compat_key or strategy_archive_sha(
                    conn, str(neighbor["content_sha"]), compat_key
                ) != str(neighbor["sha"]):
                    summary_md = None
                    break
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO strategies
                (sha, content_sha, experiment_id, summary, kind, provenance,
                 reward_ema, feasibility_distance_ema, feasible_count,
                 constraint_overshoot_json, surprise_ema, visits,
                 behavior_descriptor_json,
                 summary_md, summary_generated_at, summary_evidence_version,
                 summary_at_version,
                 created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                local_sha,
                content_sha,
                int(local_experiment_id),
                str(row["summary"]),
                str(row["kind"]),
                str(row["provenance"]),
                row["reward_ema"],
                row["feasibility_distance_ema"],
                int(row["feasible_count"]),
                str(row["constraint_overshoot_json"]),
                row["surprise_ema"],
                int(row["visits"]),
                normalize_behavior_descriptor_json(row["behavior_descriptor_json"]),
                summary_md,
                row["summary_generated_at"] if summary_md is not None else None,
                int(row["summary_evidence_version"]),
                int(row["summary_at_version"]) if summary_md is not None else -1,
                str(row["created_at"]),
            ),
        )
        imported += int(cursor.rowcount)
        if summary_md is not None and str(summary_md).strip():
            if int(cursor.rowcount) == 0:
                conn.execute(
                    """
                    UPDATE strategies
                    SET summary_md = ?,
                        summary_generated_at = ?,
                        summary_evidence_version = ?,
                        summary_at_version = ?
                    WHERE sha = ?
                      AND (summary_md IS NULL OR TRIM(summary_md) = '')
                    """,
                    (
                        row["summary_md"],
                        row["summary_generated_at"],
                        int(row["summary_evidence_version"]),
                        int(row["summary_at_version"]),
                        local_sha,
                    ),
                )
            index_strategy_summary(conn, local_sha)
    return imported


def _import_source_strategy_edges(
    conn: sqlite3.Connection,
    source_conn: sqlite3.Connection,
    constellaration_sha: str,
) -> int:
    if not _source_table_exists(source_conn, "strategy_edges"):
        return 0
    rows = source_conn.execute(
        "SELECT parent_sha, child_sha FROM strategy_edges "
        "ORDER BY parent_sha, child_sha"
    ).fetchall()
    imported = 0
    content_expr = (
        "COALESCE(s.content_sha, s.sha)"
        if _source_column_exists(source_conn, "strategies", "content_sha")
        else "s.sha"
    )

    def local_key(source_sha: str) -> tuple[str, str] | None:
        source = source_conn.execute(
            f"""SELECT {content_expr}, e.constellaration_sha, e.config_json
            FROM strategies s JOIN experiments e ON e.id = s.experiment_id
            WHERE s.sha = ?""",
            (source_sha,),
        ).fetchone()
        if (
            source is None
            or archive_compatibility(str(source[1]), str(source[2]))
            != constellaration_sha
        ):
            return None
        compat_key = archive_compatibility(str(source[1]), str(source[2]))
        local_sha = compatible_strategy_sha(conn, str(source[0]), compat_key)
        return None if local_sha is None else (local_sha, compat_key)

    for row in rows:
        parent = local_key(str(row["parent_sha"]))
        child = local_key(str(row["child_sha"]))
        if parent is None or child is None or parent[1] != child[1]:
            continue
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO strategy_edges (parent_sha, child_sha)
            SELECT ?, ?
            WHERE EXISTS (SELECT 1 FROM strategies WHERE sha = ?)
              AND EXISTS (SELECT 1 FROM strategies WHERE sha = ?)
            """,
            (
                parent[0],
                child[0],
                parent[0],
                child[0],
            ),
        )
        imported += int(cursor.rowcount)
    return imported


def _compatible_source_experiments(
    source_conn: sqlite3.Connection,
    constellaration_sha: str,
) -> list[sqlite3.Row]:
    register_archive_compatibility(source_conn)
    return source_conn.execute(
        """
        SELECT id, started_at, config_json, git_sha,
               constellaration_sha, notes
        FROM experiments
        WHERE archive_compatibility(constellaration_sha, config_json) = ?
        ORDER BY id
        """,
        (constellaration_sha,),
    ).fetchall()


def _collect_global_source_strategy_candidates(
    source_conn: sqlite3.Connection,
    *,
    source_path: Path,
    source_db_fingerprint: str,
    source_experiments: list[sqlite3.Row],
) -> list[_SourceStrategyCandidate]:
    candidates: list[_SourceStrategyCandidate] = []
    for source_experiment in source_experiments:
        rows = source_conn.execute(
            """
            SELECT sha, reward_ema
            FROM strategies
            WHERE experiment_id = ?
              AND reward_ema IS NOT NULL
            ORDER BY reward_ema DESC, sha
            """,
            (int(source_experiment["id"]),),
        ).fetchall()
        experiment_snapshot = _snapshot_source_experiment(source_experiment)
        eligible = compatible_strategy_shas(
            source_conn,
            experiment_compatibility(source_conn, int(source_experiment["id"])),
        )
        for row in rows:
            if str(row["sha"]) not in eligible:
                continue
            candidates.append(
                _SourceStrategyCandidate(
                    source_path=source_path,
                    source_db_fingerprint=source_db_fingerprint,
                    source_experiment=experiment_snapshot,
                    sha=str(row["sha"]),
                    reward_ema=float(row["reward_ema"]),
                )
            )
    return candidates


def _import_top_priors(
    conn: sqlite3.Connection,
    all_candidates: list[_SourceStrategyCandidate],
    constellaration_sha: str,
    *,
    k: int,
    compatible_source_experiments: int,
) -> ImportPriorsResult:
    """Import the global top k, reopening only the selected source databases."""
    selected = sorted(
        all_candidates,
        key=lambda candidate: (candidate.reward_ema, candidate.sha),
        reverse=True,
    )[: max(0, int(k))]
    selected_by_source_experiment: dict[
        tuple[Path, int], list[_SourceStrategyCandidate]
    ] = {}
    for candidate in selected:
        key = (candidate.source_path, candidate.source_experiment.id)
        selected_by_source_experiment.setdefault(key, []).append(candidate)

    imported_strategies = 0
    imported_edges = 0
    for (source_path, _source_experiment_id), candidates in sorted(
        selected_by_source_experiment.items(),
        key=lambda item: (str(item[0][0]), item[0][1]),
    ):
        with _prior_database(source_path) as source_conn:
            first = candidates[0]
            local_experiment_id = _get_or_create_imported_experiment(
                conn,
                source_db_fingerprint=first.source_db_fingerprint,
                source_db_path=source_path,
                source_experiment=first.source_experiment,
            )
            imported_strategies += _import_source_strategies(
                conn,
                source_conn,
                source_experiment_id=first.source_experiment.id,
                local_experiment_id=local_experiment_id,
                shas=tuple(candidate.sha for candidate in candidates),
            )
            imported_edges += _import_source_strategy_edges(
                conn, source_conn, constellaration_sha
            )

    return ImportPriorsResult(
        strategies=imported_strategies,
        edges=imported_edges,
        compatible_source_experiments=compatible_source_experiments,
    )


def import_priors_from_compatible_run_dbs(
    conn: sqlite3.Connection,
    prior_runs_glob: str,
    constellaration_sha: str,
    *,
    k: int | None = None,
    experiment_id: int | None = None,
) -> ImportPriorsResult:
    """Import compatible Strategy Archive rows from prior wm.sqlite files.

    Source DB experiment IDs are remapped through ``imported_run_experiments``
    before strategies are copied, preserving the FK contract on
    ``strategies.experiment_id`` and making relaunches idempotent by source
    DB fingerprint rather than path.
    """
    if experiment_id is None:
        contexts = conn.execute(
            "SELECT id, config_json FROM experiments WHERE constellaration_sha=?",
            (constellaration_sha,),
        ).fetchall()
        keys = {
            archive_compatibility(constellaration_sha, str(row[1])) for row in contexts
        }
        if len(keys) > 1:
            raise ValueError("archive import requires an unambiguous target experiment")
        # Solver-only imports into an empty archive can still ingest legacy
        # records. Explicit problem records need a qualified target context.
        constellaration_sha = next(iter(keys), constellaration_sha)
    else:
        constellaration_sha = experiment_compatibility(conn, experiment_id)

    all_candidates: list[_SourceStrategyCandidate] = []
    active_db_path = _main_db_path(conn)
    imported_strategies = 0
    imported_edges = 0
    compatible_source_experiments = 0

    for source_name in sorted(glob_module.glob(prior_runs_glob)):
        source_path = Path(source_name).resolve()
        if active_db_path is not None and source_path == active_db_path.resolve():
            continue

        source_db_fingerprint = _fingerprint_file(source_path)
        with _prior_database(source_path) as source_conn:
            if not (
                _source_table_exists(source_conn, "experiments")
                and _source_table_exists(source_conn, "strategies")
            ):
                continue
            source_experiments = _compatible_source_experiments(
                source_conn,
                constellaration_sha,
            )
            compatible_source_experiments += len(source_experiments)
            if k is not None:
                all_candidates.extend(
                    _collect_global_source_strategy_candidates(
                        source_conn,
                        source_path=source_path,
                        source_db_fingerprint=source_db_fingerprint,
                        source_experiments=source_experiments,
                    )
                )
                continue

            for source_experiment in source_experiments:
                local_experiment_id = _get_or_create_imported_experiment(
                    conn,
                    source_db_fingerprint=source_db_fingerprint,
                    source_db_path=source_path,
                    source_experiment=source_experiment,
                )
                imported_strategies += _import_source_strategies(
                    conn,
                    source_conn,
                    source_experiment_id=int(source_experiment["id"]),
                    local_experiment_id=local_experiment_id,
                )
            if source_experiments:
                imported_edges += _import_source_strategy_edges(
                    conn, source_conn, constellaration_sha
                )

    if k is not None:
        return _import_top_priors(
            conn,
            all_candidates,
            constellaration_sha,
            k=k,
            compatible_source_experiments=compatible_source_experiments,
        )

    log.info(
        "import_priors: imported %d strategies and %d edges from %d "
        "compatible source experiments",
        imported_strategies,
        imported_edges,
        compatible_source_experiments,
    )
    return ImportPriorsResult(
        strategies=imported_strategies,
        edges=imported_edges,
        compatible_source_experiments=compatible_source_experiments,
    )


def _read_constellaration_sha(conn: sqlite3.Connection, experiment_id: int) -> str:
    """Look up ``experiments.constellaration_sha`` for ``experiment_id``.

    This SHA is the cross-run pivot — every Strategy Archive query is
    scoped to "experiments matching this physics oracle", so the
    governor reads it once at startup and threads it into the per-cycle
    state message + the cycle-0 prior transfer. Missing row is a hard
    error (the experiment-existence check in
    :func:`_verify_experiment_exists` should already have failed).
    """
    row = conn.execute(
        "SELECT constellaration_sha FROM experiments WHERE id = ?", (experiment_id,)
    ).fetchone()
    if row is None:
        raise SystemExit(
            f"experiment_id={experiment_id} disappeared after startup check."
        )
    return str(row["constellaration_sha"])


def transfer_priors_to_archive(
    conn: sqlite3.Connection,
    current_experiment_id: int,
    constellaration_sha: str,
    k: int = 8,
) -> tuple[str, ...]:
    """At cycle 0, surface top-K strategies from compatible prior runs.

    Implements Strategy Archive Plan §6.9(a). "Compatible" means the
    prior run shares ``experiments.constellaration_sha`` with the
    current run — same physics oracle, so its measured rewards are
    interpretable on this run's frontier.

    **Schema interaction.** ``strategies.sha`` is the archive primary key;
    ``content_sha`` preserves portable text identity when incompatible solver
    revisions require separate keys. Within one solver revision, a prior
    strategy already lives at exactly one row. The
    state-message renderer (:func:`harness.observation._render_strategy_block`)
    already pulls every compatible-SHA strategy via its
    ``WHERE s.experiment_id IN (SELECT id FROM experiments WHERE
    constellaration_sha = ?)`` filter, so the priors are visible to
    the agent without any row duplication.

    What this function does:

      * Selects the top-K compatible prior SHAs (filtered by
        ``reward_ema IS NOT NULL`` per the plan's "only candidates with
        proven measurements migrate" rule). The filter is intentionally
        ``IS NOT NULL`` rather than ``>= 0``: the P1 objective is
        ``-max_elongation`` (stored higher-is-better but always
        negative under the optimizer-sign convention in
        ``ai_scientist/memory/schema.py``), so any ``>= 0`` filter
        would silently exclude every P1 strategy. ``IS NOT NULL``
        captures the "ever measured" intent without imposing a
        sign-dependent floor.
      * Re-stamps each row's ``provenance`` to ``transferred_from_exp_<N>``
        — but only if the row originated in a DIFFERENT experiment.
        Rows already authored under ``current_experiment_id`` are left
        untouched (no UPDATE = idempotent re-run, no halving the
        reward_ema or zero-ing visits of in-progress strategies).

    The function does NOT reset ``visits`` or EMAs to zero/NULL: in this
    schema a strategy has one canonical row across compatible runs, and
    wiping its real measurements would destroy data the agent (and any
    future cross-run analysis) depends on. The "fresh statistics"
    language in the plan was written against a (sha, experiment_id)
    composite-PK design that W0 deliberately rejected for content-
    addressable simplicity.

    Returns the tuple of SHAs that were surfaced (newly re-stamped on
    this call; already-stamped rows are not re-emitted). Idempotent;
    safe to call every cycle but conventionally invoked only at
    cycle 0. Does NOT commit; caller owns the transaction boundary.
    """
    if k <= 0:
        return ()
    constellaration_sha = experiment_compatibility(conn, current_experiment_id)
    transfer_like = f"{PROVENANCE_TRANSFER_PREFIX}%"
    rows = conn.execute(
        f"""
        SELECT s.sha, s.experiment_id
        FROM strategies s
        JOIN experiments e ON s.experiment_id = e.id
        WHERE archive_compatibility(e.constellaration_sha, e.config_json) = ?
          AND e.id != ?
          AND s.reward_ema IS NOT NULL
          AND s.provenance NOT LIKE ?
          AND {CLEAN_STRATEGY_SQL}
        ORDER BY s.reward_ema DESC
        LIMIT ?
        """,
        (constellaration_sha, int(current_experiment_id), transfer_like, int(k)),
    ).fetchall()
    if not rows:
        return ()
    transferred: list[str] = []
    for sha, src_exp in rows:
        cursor = conn.execute(
            """
            UPDATE strategies
            SET provenance = ?
            WHERE sha = ?
              AND provenance NOT LIKE ?
            """,
            (
                f"{PROVENANCE_TRANSFER_PREFIX}{int(src_exp)}",
                str(sha),
                transfer_like,
            ),
        )
        if cursor.rowcount > 0:
            transferred.append(str(sha))
    if transferred:
        log.info(
            "transfer_priors_to_archive: surfaced %d prior strategy/ies (sha=%s)",
            len(transferred),
            constellaration_sha,
        )
    return tuple(transferred)


def _dump_session(
    run_dir: Path,
    *,
    cycle_id: int,
    lineage_id: int | None = None,
    session: CycleSession,
    cycle_result: CycleResult | None,
    error_type: str | None,
) -> None:
    """Write the full multi-turn message log to RUN_DIR/sessions/.

    Critical for diagnosis when the agent's tool_calls don't translate
    into observable side-effects (e.g., ``done`` claims candidates were
    written but ``candidates_written=0``). Captures the full conversation
    so a postmortem can read what the model said and what tool_results
    came back. Best-effort — a dump failure must not mask the cycle's
    actual result.
    """
    try:
        sessions_dir = run_dir / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        filename = (
            f"cycle_{cycle_id:04d}_session.json"
            if lineage_id is None
            else f"cycle_{cycle_id:04d}_l{lineage_id}_session.json"
        )
        path = sessions_dir / filename
        payload: dict[str, object] = {
            "cycle_id": cycle_id,
            "lineage_id": lineage_id,
            "turn_count": session.turn_count,
            "token_usage": session.token_usage,
            "reported_token_usage": session.reported_token_usage,
            "error_type": error_type,
            "messages": session.messages,
        }
        if cycle_result is not None:
            payload["candidates_written"] = [str(p) for p in cycle_result.candidates]
            payload["done_reason"] = cycle_result.done_reason
            payload["stop_run"] = cycle_result.stop_run
            payload["stop_reason"] = cycle_result.stop_reason
        elif session.ctx is not None:
            payload["candidates_written"] = [
                str(p) for p in session.ctx.candidates_written
            ]
        path.write_text(json.dumps(payload, default=str), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 — diagnostic best-effort
        log.warning("session dump failed for cycle %d: %s", cycle_id, exc)


def _render_native_tool_call(call: ToolCallMessage) -> str:
    """Render one native tool call as the ``tool_call`` fence the loop parses.

    ``turn_loop._TOOL_CALL_FENCE`` expects a JSON object
    ``{"name": <tool>, "args": <obj>}`` inside each fence. We project the
    native call's name plus its decoded ``arguments`` object onto that shape.
    When ``arguments`` is not valid JSON (or not a JSON object), we degrade to
    an empty ``args`` body — a member of ``TOOL_NAMES`` with no args, which the
    dispatcher rejects per-tool rather than crashing the cycle.
    """
    try:
        decoded = json.loads(call.arguments)
    except json.JSONDecodeError:
        decoded = {}
    if not isinstance(decoded, dict):
        decoded = {}
    if not decoded and call.arguments not in ("{}", ""):
        log.warning(
            "native tool call %r degraded to empty args: arguments=%r",
            call.name,
            call.arguments[:512],
        )
    body = json.dumps({"name": call.name, "args": decoded})
    return f"```tool_call\n{body}\n```"


def _llm_invoke_factory(
    client: DecisionClient,
    *,
    cycle_id: int,
    log_label: str,
    alm_refine_enabled: bool,
    eval_probe_enabled: bool,
    qualified_design_inputs: bool = False,
    require_strategy_tags: bool = False,
):
    """Adapter so ``run_cycle`` can call ``client.invoke(messages)`` cheaply.

    For a :class:`SakanaFuguClient` (which freelances the text-fence protocol
    but emits clean schema-valid native tool calls), the returned ``invoke``
    drives native tool-calling and renders the resulting calls back into the
    exact ``tool_call`` fence text ``turn_loop`` already parses, so dispatch is
    unchanged. Other clients keep the plain ``invoke`` text path unchanged —
    they do not support native tools.
    """
    full_log_label = f"{log_label}_cycle_{cycle_id:04d}"
    unwrapped = unwrap_decision_client(client)
    if isinstance(unwrapped, SakanaFuguClient):
        if not isinstance(client, ToolCallingDecisionClient):
            raise TypeError(
                "Sakana decision client must preserve native tool-calling support"
            )
        tools = leaf_tool_schemas(
            alm_refine_enabled=alm_refine_enabled,
            eval_probe_enabled=eval_probe_enabled,
            qualified_design_inputs=qualified_design_inputs,
            require_strategy_tags=require_strategy_tags,
        )

        def invoke_native(messages: list[dict]) -> LlmTurnResponse:
            resp = client.invoke_with_tools(
                messages,
                tools=tools,
                tool_choice="auto",
                log_label=full_log_label,
            )
            if not resp.tool_calls:
                return LlmTurnResponse(resp.content, total_tokens=resp.total_tokens)
            return LlmTurnResponse(
                "\n".join(_render_native_tool_call(tc) for tc in resp.tool_calls),
                total_tokens=resp.total_tokens,
            )

        return invoke_native

    def invoke(messages: list[dict]) -> str:
        return client.invoke(messages, log_label=full_log_label)

    return invoke


def _summarize_factory(client: DecisionClient, *, cycle_id: int):
    """Compaction summarizer — runs through the same client with no tools.

    Receives the slice of older messages to compress and returns the
    summary text. The rendered window joins each message as
    ``[role] content`` lines so the summarizer can preserve query
    results and hypothesis verdicts (per
    :data:`harness.compaction._SUMMARIZATION_PROMPT`).
    """

    def _render(window) -> str:
        lines: list[str] = []
        for msg in window:
            role = msg.get("role", "?")
            content = msg.get("content", "")
            if isinstance(content, str):
                lines.append(f"[{role}] {content}")
        return "\n\n".join(lines)

    def summarize(window) -> str:
        rendered = _render(window)
        return client.invoke(
            [{"role": "user", "content": rendered}],
            instructions=summarization_prompt(),
            log_label=f"compact_cycle_{cycle_id:04d}",
        )

    return summarize


def _build_leaf_spec(
    config: GovernorConfig,
    *,
    cycle_id: int,
    constellaration_sha: str,
    lineage_id: int,
    lineage_count: int,
    parent_strategy_sha: str,
    target_nfp: int | None = None,
    operator: str = "algorithmic",
    directive: str | None = None,
) -> LeafSpec:
    decision_client = unwrap_decision_client(config.decision_client)
    decision_read_timeout_sec: float | None = None
    if isinstance(decision_client, FileClient):
        decision_client_kind = "file"
        decision_model = "file"
        decision_file: Path | None = decision_client.script_path
        decision_reasoning_effort: ReasoningEffort | None = None
    elif isinstance(decision_client, OpenAICodexClient):
        decision_client_kind = "openai-codex"
        decision_model = decision_client.model
        decision_file = None
        decision_reasoning_effort = decision_client.reasoning_effort
        decision_read_timeout_sec = decision_client.read_timeout_sec
    elif isinstance(decision_client, SakanaFuguClient):
        decision_client_kind = "sakana-fugu"
        decision_model = decision_client.model
        decision_file = None
        decision_reasoning_effort = None
        decision_read_timeout_sec = decision_client.read_timeout_sec
    else:
        raise TypeError(
            "parallel leaf execution requires FileClient, OpenAICodexClient, "
            f"or SakanaFuguClient; got {type(decision_client).__name__}"
        )
    return LeafSpec(
        problem=config.problem,
        db_path=config.db_path,
        experiment_id=config.experiment_id,
        run_dir=config.run_dir,
        repo_root=config.repo_root,
        cycle_id=cycle_id,
        lineage_id=lineage_id,
        lineage_count=lineage_count,
        parent_strategy_sha=parent_strategy_sha,
        target_nfp=(
            _target_nfp_for_parallel_leaf(
                lineage_id, config.strategy_archive.target_nfp_domain
            )
            if target_nfp is None
            else target_nfp
        ),
        decision_client_kind=decision_client_kind,
        decision_model=decision_model,
        decision_reasoning_effort=decision_reasoning_effort,
        decision_file=decision_file,
        decision_context_window_tokens=_decision_context_window_tokens(
            config.decision_client
        ),
        decision_read_timeout_sec=decision_read_timeout_sec,
        llm_log_mode=config.llm_log_mode,
        activity_trace=config.activity_trace,
        strategy_archive=config.strategy_archive,
        compact_token_limit=config.compact_token_limit,
        compact_headroom_frac=config.compact_headroom_frac,
        max_turns=config.max_turns,
        prior_runs_glob=_prior_lessons_glob(config),
        prior_meta_lessons_path=_prior_meta_lessons_path(config, constellaration_sha),
        operator=operator,
        directive=directive,
        qualified_design_inputs=config.qualified_design_inputs,
        allowed_field_periods=config.allowed_field_periods,
    )


@overload
def _decision_client_model(client: DecisionClient, *, default: str) -> str: ...
@overload
def _decision_client_model(
    client: DecisionClient, *, default: None = None
) -> str | None: ...
def _decision_client_model(
    client: DecisionClient,
    *,
    default: str | None = None,
) -> str | None:
    client = unwrap_decision_client(client)
    try:
        model = getattr(client, "model")
    except AttributeError:
        return default
    if model is None:
        return default
    return str(model)


def _decision_context_window_tokens(client: DecisionClient) -> int | None:
    unwrapped = unwrap_decision_client(client)
    if not isinstance(unwrapped, (FileClient, OpenAICodexClient, SakanaFuguClient)):
        return None
    value = unwrapped.context_window_tokens
    if value is None:
        return None
    return value


def _leaf_staging_dir(spec: LeafSpec) -> Path:
    return spec.run_dir / f"cycle_{spec.cycle_id:04d}_l{spec.lineage_id}_staging"


def _target_nfp_for_parallel_leaf(
    lineage_id: int,
    domain: tuple[int, ...] = StrategyArchiveConfig.target_nfp_domain,
) -> int:
    return domain[int(lineage_id) % len(domain)]


def _compute_alm_max_workers(
    *,
    eval_worker_count: int,
    active_leaf_count: int,
) -> int:
    """Governor-supplied ALM pool cap for the tool boundary.

    Splits ``max(1, cpu_count - eval_worker_count)`` evenly across
    ``active_leaf_count`` concurrent leaves so ``k × cpu`` blowup is
    impossible even when every leaf calls ``refine_with_alm_ngopt``
    simultaneously. ``active_leaf_count`` must be >= 1; callers are
    responsible for not invoking ALM with zero active leaves.
    """
    leaf_count = max(1, int(active_leaf_count))
    available = max(1, int(os.cpu_count() or 1) - max(0, int(eval_worker_count)))
    return max(1, available // leaf_count)


def _build_leaf_decision_client(spec: LeafSpec) -> DecisionClient:
    client = _build_decision_client(
        spec.decision_client_kind,
        model=spec.decision_model,
        reasoning_effort=spec.decision_reasoning_effort,
        decision_file=spec.decision_file,
        llm_log_mode=spec.llm_log_mode,
        run_dir=spec.run_dir,
        activity_trace=spec.activity_trace,
        read_timeout_sec=spec.decision_read_timeout_sec,
    )
    return RateLimitedDecisionClient(
        client,
        max_concurrent=spec.strategy_archive.llm_max_concurrency,
    )


def _rate_limit_decision_client(
    client: DecisionClient,
    *,
    config: StrategyArchiveConfig,
) -> DecisionClient:
    if isinstance(client, RateLimitedDecisionClient):
        if client.max_concurrent == config.llm_max_concurrency:
            return client
        client = unwrap_decision_client(client)
    return RateLimitedDecisionClient(
        client,
        max_concurrent=config.llm_max_concurrency,
    )


def _prior_meta_lessons_path(
    config: GovernorConfig | LeafSpec,
    constellaration_sha: str,
) -> Path | None:
    if config.prior_runs_glob is None:
        return None
    if config.strategy_archive.prior_channel not in ("lessons", "both"):
        return None
    db_paths = matched_prior_db_paths(
        config.prior_runs_glob, exclude_db_path=config.db_path
    )
    report_path = prior_lessons_cache_path(
        config.run_dir,
        db_paths,
        constellaration_sha=constellaration_sha,
        problem=config.problem,
    )
    if report_path.is_file():
        return report_path
    return prior_lessons_cache_path(
        config.run_dir,
        db_paths,
        constellaration_sha=constellaration_sha,
    )


def _prior_lessons_glob(config: GovernorConfig | LeafSpec) -> str | None:
    if config.strategy_archive.prior_channel not in ("lessons", "both"):
        return None
    return config.prior_runs_glob


def _explicit_lesson_sources(
    run_dir: Path,
    prior_meta_lessons_path: Path | None,
) -> tuple[ExplicitLessonSource, ...]:
    sources: list[ExplicitLessonSource] = []
    if prior_meta_lessons_path is not None:
        sources.append(
            ExplicitLessonSource("cached prior-set lessons", prior_meta_lessons_path)
        )
    sources.append(ExplicitLessonSource("current run lessons", run_dir / "lessons.md"))
    return tuple(sources)


@dataclass(frozen=True)
class _PreparedCycle:
    ctx: ToolContext
    session: CycleSession
    render_state_message: Callable[[], str]
    latest_observation: deque[str]


def _prepare_cycle_session(
    config: GovernorConfig | LeafSpec,
    conn: sqlite3.Connection,
    profile: ProblemProfile,
    *,
    cycle_id: int,
    staging_dir: Path,
    constellaration_sha: str | None,
    prior_meta_lessons_path: Path | None,
) -> _PreparedCycle:
    """Own context, prompt and refreshed state assembly for either runner.

    Both runners record seed availability at session start and verify seeds
    when read. Parallel leaves isolate workspaces and refresh the solver
    identity each turn.
    """
    leaf = config if isinstance(config, LeafSpec) else None
    archive_enabled = config.strategy_archive.enabled
    workspace_dir = config.run_dir / "workspace"
    if leaf is not None:
        workspace_dir /= f"lineage_{leaf.lineage_id}"
    workspace_dir.mkdir(parents=True, exist_ok=True)
    archive_sha = (
        _read_constellaration_sha(conn, config.experiment_id)
        if leaf is not None and archive_enabled
        else constellaration_sha
    )
    p1_parent_directive = None
    p1_policy = config.strategy_archive.p1_search_policy
    if leaf is None and archive_enabled and is_candidate_search_policy(p1_policy):
        (parent,) = assign_p1_parents(
            conn,
            experiment_id=config.experiment_id,
            cycle_id=cycle_id,
            k=1,
            use_surprise=uses_surprise(p1_policy),
            ancestry_signal=p1_ancestry_signal(p1_policy),
            target_nfp_domain=config.strategy_archive.target_nfp_domain,
        )
        p1_parent_directive = p1_parent_instruction(parent)
    ctx = ToolContext(
        run_dir=config.run_dir,
        staging_dir=staging_dir,
        db_path=config.db_path,
        workspace_dir=workspace_dir,
        problem=config.problem,
        prioritize_candidate_index=leaf is not None
        or (
            isinstance(config, GovernorConfig)
            and (
                config.single_lineage_candidate_cap is not None
                or config.max_promoted_per_cycle is not None
            )
        ),
        experiment_id=config.experiment_id,
        require_strategy_tags=config.problem == "p1"
        and (
            (is_candidate_search_policy(p1_policy) and uses_surprise(p1_policy))
            or "parent_trial" in experiment_config(conn, config.experiment_id)
        ),
        qualified_design_inputs=config.qualified_design_inputs,
        allowed_field_periods=config.allowed_field_periods,
        prior_runs_glob=_prior_lessons_glob(config),
        constellaration_sha=archive_sha if archive_enabled else None,
        strategy_archive=config.strategy_archive,
        alm_max_workers=_compute_alm_max_workers(
            eval_worker_count=config.workers
            if isinstance(config, GovernorConfig)
            else 0,
            active_leaf_count=max(1, leaf.lineage_count) if leaf is not None else 1,
        ),
    )
    system_prompt = build_system_prompt(
        profile,
        memory_md_path=None
        if config.qualified_design_inputs
        else config.repo_root / "harness" / "DOMAIN.md",
        qualified_design_inputs=config.qualified_design_inputs,
        require_strategy_tags=ctx.require_strategy_tags,
        alm_refine_enabled=config.strategy_archive.alm_refine_enabled,
        eval_probe_enabled=config.strategy_archive.eval_probe_enabled,
        prompt_strictness=config.strategy_archive.prompt_strictness,
        library_load_mode=config.strategy_archive.library_load_mode
        if archive_enabled
        else "off",
    )
    seeds_available = not config.qualified_design_inputs and _seeds_present(
        config.run_dir
    )
    latest_observation: deque[str] = deque(maxlen=1)

    def render_state_message() -> str:
        current_snapshot = read_snapshot(conn, config.experiment_id, config.problem)
        message = build_state_message(
            qualified_design_inputs=config.qualified_design_inputs,
            cycle_id=cycle_id,
            snapshot=current_snapshot,
            run_dir=config.run_dir,
            staging_dir=staging_dir,
            candidates_emitted=len(ctx.candidates_written),
            seeds_available=seeds_available,
            profile=profile,
            experiment_id=config.experiment_id,
            conn=conn if archive_enabled else None,
            constellaration_sha=_read_constellaration_sha(conn, config.experiment_id)
            if leaf is not None and archive_enabled
            else archive_sha,
            archive_config=config.strategy_archive if archive_enabled else None,
            p1_parent_directive=p1_parent_directive,
            prior_runs_glob=_prior_lessons_glob(config),
            active_db_path=config.db_path,
            explicit_lesson_sources=_explicit_lesson_sources(
                config.run_dir, prior_meta_lessons_path
            ),
        )
        if leaf is not None:
            message += (
                "\n\n" + _leaf_nfp_directive_text(leaf) + _leaf_directive_text(leaf)
            )
        latest_observation.append(message)
        return message

    session = CycleSession(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": render_state_message()},
        ],
        ctx=ctx,
    )
    return _PreparedCycle(ctx, session, render_state_message, latest_observation)


def run_cycle_leaf_process(spec: LeafSpec) -> LeafResult:
    """Run one process-isolated turn-loop leaf and leave outputs in staging."""
    staging_dir = _leaf_staging_dir(spec)
    conn: sqlite3.Connection | None = None
    client: DecisionClient | None = None
    session: CycleSession | None = None
    ctx: ToolContext | None = None
    cycle_result: CycleResult | None = None
    error_type: str | None = None
    try:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True)
        conn = sqlite3.connect(str(spec.db_path), timeout=60.0)
        conn.row_factory = sqlite3.Row
        configure_writable_connection(conn)
        ensure_harness_table(conn)
        profile = get_problem_profile(spec.problem)
        prepared = _prepare_cycle_session(
            spec,
            conn,
            profile,
            cycle_id=spec.cycle_id,
            staging_dir=staging_dir,
            constellaration_sha=None,
            prior_meta_lessons_path=spec.prior_meta_lessons_path,
        )
        session = prepared.session
        session.checkpoint_prefix = f"cycle_{spec.cycle_id:04d}_l{spec.lineage_id}"
        ctx = prepared.ctx
        client = _build_leaf_decision_client(spec)
        cycle_result = run_cycle(
            session,
            _llm_invoke_factory(
                client,
                cycle_id=spec.cycle_id,
                log_label=f"leaf_{spec.lineage_id}",
                alm_refine_enabled=spec.strategy_archive.alm_refine_enabled,
                eval_probe_enabled=spec.strategy_archive.eval_probe_enabled,
                qualified_design_inputs=spec.qualified_design_inputs,
                require_strategy_tags=ctx.require_strategy_tags,
            ),
            summarize=_summarize_factory(client, cycle_id=spec.cycle_id),
            refresh_state=prepared.render_state_message,
            max_turns=spec.max_turns,
            token_budget=compact_token_budget(
                context_window_tokens=spec.decision_context_window_tokens,
                explicit_token_limit=spec.compact_token_limit,
                headroom_frac=spec.compact_headroom_frac,
            ),
        )
        error_type = cycle_result.error
        terminal_reason = cycle_result.done_reason or cycle_result.stop_reason
        return LeafResult(
            lineage_id=spec.lineage_id,
            parent_strategy_sha=spec.parent_strategy_sha,
            staging_dir=staging_dir,
            turn_count=cycle_result.turn_count,
            token_usage=cycle_result.token_usage,
            error_type=cycle_result.error,
            terminal_reason=terminal_reason,
            stop_run=cycle_result.stop_run,
            stop_reason=cycle_result.stop_reason,
            eval_probe_count=sum(ctx.eval_probe_calls.values()),
            directive_deviation=_extract_directive_deviation(cycle_result.done_reason),
        )
    except Exception as exc:  # noqa: BLE001 - serializable leaf failure boundary
        error_type = type(exc).__name__
        return LeafResult(
            lineage_id=spec.lineage_id,
            parent_strategy_sha=spec.parent_strategy_sha,
            staging_dir=staging_dir,
            turn_count=session.turn_count if session is not None else 0,
            token_usage=session.token_usage if session is not None else 0,
            error_type=error_type,
            terminal_reason=str(exc)[:2000],
            stop_run=False,
            stop_reason=None,
            eval_probe_count=sum(ctx.eval_probe_calls.values())
            if ctx is not None
            else 0,
            retryable_transient=isinstance(exc, TransientAPIError),
        )
    finally:
        if session is not None:
            _dump_session(
                spec.run_dir,
                cycle_id=spec.cycle_id,
                lineage_id=spec.lineage_id,
                session=session,
                cycle_result=cycle_result,
                error_type=error_type,
            )
        if conn is not None:
            conn.close()
        if client is not None:
            close = getattr(client, "close", None)
            if callable(close):
                close()


_DEVIATION_PREFIX = "DEVIATION:"


def _leaf_nfp_directive_text(spec: LeafSpec) -> str:
    """Render the per-leaf NFP steering directive.

    ``prompt_strictness="strict"`` (the default) emits the hard-contract
    wording byte-for-byte. ``"relaxed"`` (P6, opt-in) frames the target
    NFP as a default the leaf may deviate from, provided it flags the
    deviation via the ``DEVIATION:`` ``done(reason)`` prefix that
    :func:`_extract_directive_deviation` parses back for the recorder.
    """
    parent_label = (
        "assigned parent strategy"
        if not is_candidate_search_policy(spec.strategy_archive.p1_search_policy)
        else "assigned parent"
    )
    if spec.strategy_archive.prompt_strictness == "relaxed" and (
        spec.allowed_field_periods is None or len(spec.allowed_field_periods) > 1
    ):
        allowed = (
            f" Allowed experiment field periods: {spec.allowed_field_periods}."
            if spec.allowed_field_periods
            else ""
        )
        return (
            f"You are leaf {spec.lineage_id} of {spec.lineage_count}; "
            f"{parent_label}: {spec.parent_strategy_sha}. "
            f"Default target: n_field_periods={spec.target_nfp} for this leaf. "
            "You may deviate to a different NFP family if you have good reason — "
            "if you do, prefix done(reason) with 'DEVIATION: <why>' so the "
            f"conductor can see it.{allowed}"
        )
    return (
        f"You are leaf {spec.lineage_id} of {spec.lineage_count}; "
        f"{parent_label}: {spec.parent_strategy_sha}. "
        "Hard diversity contract: write every candidate in this leaf "
        f"with n_field_periods={spec.target_nfp}. "
        "If the assigned parent uses another NFP, treat it as context "
        "and author a new approach in the target NFP family."
    )


def _extract_directive_deviation(done_reason: str | None) -> str | None:
    """Parse a ``DEVIATION:``-prefixed ``done(reason)`` into the audit note.

    Returns the text after the prefix (stripped) when the leaf flagged an
    NFP deviation under relaxed steering, else ``None`` — including when the
    reason is empty after the prefix.
    """
    if done_reason is None or not done_reason.strip().startswith(_DEVIATION_PREFIX):
        return None
    return done_reason.strip()[len(_DEVIATION_PREFIX) :].strip() or None


def _leaf_directive_text(spec: LeafSpec) -> str:
    parts: list[str] = []
    if spec.operator != "algorithmic":
        parts.append(f"Conductor operator: {spec.operator}.")
    if spec.directive is not None:
        parts.append(f"Conductor directive: {spec.directive}")
    if not parts:
        return ""
    return "\n\n" + " ".join(parts)


def _leaf_failure_result(
    spec: LeafSpec,
    *,
    error_type: str,
    terminal_reason: str,
) -> LeafResult:
    return LeafResult(
        lineage_id=spec.lineage_id,
        parent_strategy_sha=spec.parent_strategy_sha,
        staging_dir=_leaf_staging_dir(spec),
        turn_count=0,
        token_usage=0,
        error_type=error_type,
        terminal_reason=terminal_reason,
        stop_run=False,
        stop_reason=None,
    )


def _run_leaf_process_and_send(
    spec: LeafSpec,
    result_conn: Connection,
    owner_pid: int,
    inherited_parent_conn: Connection | None,
) -> None:
    # Forked leaves must not turn the governor's per-leaf SIGTERM into a
    # campaign-wide STOP through an inherited governor handler.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    # Promote the leaf to its own session/process group so the governor can
    # ``os.killpg`` the entire leaf subtree (including any multiprocessing
    # forkserver pool ALM spawns) on STOP/timeout. Without this, terminating
    # the leaf leaves grandchildren orphaned to init — the original
    # ``leaf_ultra_bigto/fugu_1`` load-459 leak path.
    try:
        if inherited_parent_conn is not None:
            inherited_parent_conn.close()
        os.setsid()
        # Other forked leaves may retain copies of the gate's parent endpoint.
        # Observe parent loss independently so a hard governor exit cannot hang
        # an unreleased leaf even when those copies prevent EOF.
        while os.getppid() == owner_pid:
            if not result_conn.poll(0.25):
                continue
            try:
                result_conn.recv_bytes()
            except EOFError:
                return
            if os.getppid() == owner_pid:
                result_conn.send(run_cycle_leaf_process(spec))
            return
    finally:
        result_conn.close()


def _start_leaf_process(
    spec: LeafSpec,
    *,
    registry: ProcessRegistry | None = None,
    defer_run: bool = False,
) -> LeafProcessHandle:
    if not hasattr(os, "waitid") and signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        raise RuntimeError(
            "Portable leaf supervision requires default SIGCHLD handling"
        )
    # Direct spawn honors macOS's fork safety and explicit spawn selections.
    # Forkserver's children belong to the server, outside our reap ownership.
    method = mp.get_start_method()
    if sys.platform == "darwin" or method == "forkserver":
        method = "spawn"
    context = mp.get_context(method)
    parent_conn, child_conn = context.Pipe()
    process = None
    try:
        child = context.Process(
            target=_run_leaf_process_and_send,
            args=(
                spec,
                child_conn,
                os.getpid(),
                parent_conn if method == "fork" else None,
            ),
        )
        child.start()
        pid = child.pid
        if pid is None:
            raise RuntimeError("Leaf process did not acquire a PID")
        process = _OwnedLeafProcess(child, pid)
        child_id = ""
        if registry is not None:
            # The child makes its own process group with setsid().
            child_id = registry.register_child(
                kind="leaf",
                pid=pid,
                pgid=pid,
                cmd=(
                    sys.executable,
                    f"leaf:lineage_{spec.lineage_id}_cycle_{spec.cycle_id}",
                ),
                label=f"cycle_{spec.cycle_id}_l{spec.lineage_id}",
            )
    except BaseException:
        parent_conn.close()
        if process is not None:
            try:
                _terminate_leaf_process(LeafProcessHandle(spec, process, parent_conn))
            except OSError:
                log.exception(
                    "Could not settle leaf %d after failed startup", spec.lineage_id
                )
        raise
    finally:
        child_conn.close()
    handle = LeafProcessHandle(
        spec=spec,
        process=process,
        result_conn=parent_conn,
        registry_child_id=child_id,
        start_conn=parent_conn,
    )
    if not defer_run:
        _release_leaf_process(handle)
    return handle


def _release_leaf_process(handle: LeafProcessHandle) -> None:
    process = handle.process
    if isinstance(process, _OwnedLeafProcess) and handle.start_conn is not None:
        try:
            handle.start_conn.send_bytes(b"")
        except OSError:
            # Collection resolves an early child exit or broken transport.
            return
        process.released = True


def _receive_leaf_result(handle: LeafProcessHandle) -> LeafResult:
    payload = handle.result_conn.recv()
    if isinstance(payload, LeafResult):
        return payload
    return _leaf_failure_result(
        handle.spec,
        error_type="leaf_ipc_payload_error",
        terminal_reason=f"unexpected payload type: {type(payload).__name__}",
    )


def _leaf_process_exit_result(handle: LeafProcessHandle) -> LeafResult:
    return _leaf_failure_result(
        handle.spec,
        error_type="leaf_process_exit",
        terminal_reason=(
            f"leaf exited without result; exitcode={handle.process.exitcode}"
        ),
    )


def _leaf_timeout_result(spec: LeafSpec, timeout_sec: float) -> LeafResult:
    return _leaf_failure_result(
        spec,
        error_type="leaf_timeout",
        terminal_reason=f"leaf exceeded {timeout_sec}s",
    )


def _leaf_results_observation(leaf_results: tuple[LeafResult, ...]) -> str:
    return json.dumps(
        [
            {
                "lineage_id": result.lineage_id,
                "parent_strategy_sha": result.parent_strategy_sha,
                "error_type": result.error_type,
                "terminal_reason": result.terminal_reason,
                "turn_count": result.turn_count,
                "token_usage": result.token_usage,
                "stop_run": result.stop_run,
                "stop_reason": result.stop_reason,
                "retryable_transient": result.retryable_transient,
            }
            for result in leaf_results
        ],
        sort_keys=True,
    )


def _terminate_leaf_process(
    handle: LeafProcessHandle,
    *,
    registry: ProcessRegistry | None = None,
    exit_grace_sec: float = 0.0,
) -> None:
    process = handle.process
    if isinstance(process, _OwnedLeafProcess):
        if process.settled:
            return
        try:
            exited = process.wait_for_exit(exit_grace_sec)
            if not exited:
                if not process.released or not _signal_leaf_group(
                    process.pid, signal.SIGTERM
                ):
                    # Before setsid() neither its group nor its inherited
                    # SIGTERM handler is safe to use.
                    try:
                        os.kill(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                exited = process.wait_for_exit(5.0)
            # After release, setsid() is required before the child starts its
            # work. The unreaped leader's PID reserves its group ID, including
            # on Darwin where getpgid() cannot find an exited leader.
            if process.released:
                _signal_leaf_group(process.pid, signal.SIGKILL)
            if not exited and not process.wait_for_exit(5.0):
                raise TimeoutError(f"Could not settle leaf process {process.pid}")
        except ChildProcessError as exc:
            if process.released:
                raise ChildProcessError(
                    f"Lost process-group ownership for released leaf {process.pid}"
                ) from exc
        process.join()
        process.settled = True
    elif process.is_alive():
        process.terminate()
        process.join(timeout=5.0)
        if process.is_alive():
            process.kill()
            process.join(timeout=5.0)
    _unregister_leaf_process(handle, registry)


def _signal_leaf_group(pid: int, signum: signal.Signals) -> bool:
    try:
        os.killpg(pid, signum)
    except ProcessLookupError:
        return False
    return True


def _unregister_leaf_process(
    handle: LeafProcessHandle, registry: ProcessRegistry | None
) -> None:
    if registry is not None and handle.registry_child_id:
        try:
            registry.unregister_child(handle.registry_child_id)
        except OSError as exc:
            log.warning(
                "Could not update process registry after leaf %d exited: %s",
                handle.spec.lineage_id,
                exc,
            )


def _settle_leaf_result(
    handle: LeafProcessHandle,
    result: LeafResult | None,
    registry: ProcessRegistry | None,
    *,
    exit_grace_sec: float = 0.0,
) -> LeafResult:
    try:
        _terminate_leaf_process(
            handle, registry=registry, exit_grace_sec=exit_grace_sec
        )
    except OSError as exc:
        return _leaf_failure_result(
            handle.spec,
            error_type="leaf_cleanup_failed",
            terminal_reason=f"{type(exc).__name__}: {exc}"[:2000],
        )
    finally:
        handle.result_conn.close()
    return result if result is not None else _leaf_process_exit_result(handle)


def _collect_leaf_process_results(
    handles: tuple[LeafProcessHandle, ...],
    *,
    timeout_sec: float,
    run_dir: Path | None = None,
    registry: ProcessRegistry | None = None,
    stop_poll_sec: float = 0.25,
) -> tuple[LeafResult, ...]:
    deadline = time.monotonic() + timeout_sec
    pending = list(handles)
    results: list[LeafResult] = []
    stop_file = (run_dir / "STOP") if run_dir is not None else None
    last_stop_poll = 0.0
    while pending and time.monotonic() < deadline:
        if (
            stop_file is not None
            and (time.monotonic() - last_stop_poll) >= stop_poll_sec
        ):
            last_stop_poll = time.monotonic()
            if stop_file.exists():
                log.warning(
                    "STOP detected mid-leaf-collection — killpg %d live leaf(s)",
                    len(pending),
                )
                for handle in pending:
                    failed = _leaf_failure_result(
                        handle.spec,
                        error_type="leaf_aborted_by_stop",
                        terminal_reason="operator STOP during leaf collection",
                    )
                    results.append(_settle_leaf_result(handle, failed, registry))
                pending = []
                break
        for handle in tuple(pending):
            result = None
            try:
                if handle.result_conn.poll():
                    result = _receive_leaf_result(handle)
                elif handle.process.is_alive():
                    continue
                elif handle.result_conn.poll():
                    # The child may have sent its result after the first poll.
                    result = _receive_leaf_result(handle)
            except EOFError:
                pass
            except Exception as exc:  # noqa: BLE001 - leaf IPC failure boundary
                result = _leaf_failure_result(
                    handle.spec,
                    error_type=type(exc).__name__,
                    terminal_reason=str(exc)[:2000],
                )
            results.append(
                _settle_leaf_result(handle, result, registry, exit_grace_sec=0.1)
            )
            pending.remove(handle)
        if pending:
            time.sleep(min(0.05, max(deadline - time.monotonic(), 0.0)))

    for handle in pending:
        timed_out = _leaf_timeout_result(handle.spec, timeout_sec)
        results.append(_settle_leaf_result(handle, timed_out, registry))

    return tuple(sorted(results, key=lambda result: result.lineage_id))


def _run_parallel_leaves(
    config: GovernorConfig,
    conn: sqlite3.Connection,
    *,
    cycle_id: int,
    constellaration_sha: str,
    registry: ProcessRegistry | None = None,
) -> tuple[LeafResult, ...]:
    if _operator_stop_requested(config):
        return ()
    lineage_count = config.strategy_archive.parallel_lineages_k
    request = ConductorRequest(
        experiment_id=config.experiment_id,
        constellaration_sha=constellaration_sha,
        k=lineage_count,
        cycle_id=cycle_id,
        archive_config=config.strategy_archive,
    )
    conductor = AlgorithmicConductor(
        lambda lid: _target_nfp_for_parallel_leaf(
            lid, config.strategy_archive.target_nfp_domain
        )
    )
    t0 = time.monotonic()
    policy = request.archive_config.p1_search_policy or "archive"
    shadow_policy = p1_shadow_policy(policy)
    signal_shadow_policy = p1_signal_shadow_policy(policy)
    shadow_plan = signal_shadow_plan = None

    def select(policy: P1SearchPolicy) -> LineagePlan:
        return conductor.select(
            conn,
            replace(
                request,
                archive_config=replace(request.archive_config, p1_search_policy=policy),
            ),
        )

    if config.qualified_design_inputs and shadow_policy is not None:
        # Read every counterfactual in the chosen plan's SQLite snapshot.
        conn.execute("SAVEPOINT p1_selection_snapshot")
        try:
            request = replace(
                request,
                measurements=load_candidate_measurements(conn, request.experiment_id),
            )
            directives = conductor.select(conn, request)
            shadow_plan = select(shadow_policy)
            if signal_shadow_policy is not None:
                signal_shadow_plan = select(signal_shadow_policy)
        finally:
            conn.execute("RELEASE p1_selection_snapshot")
    else:
        directives = conductor.select(conn, request)
    latency_ms = int((time.monotonic() - t0) * 1000)
    record_conductor_decision(
        conn,
        cycle_id=cycle_id,
        experiment_id=config.experiment_id,
        plan=directives,
        shadow_plan=shadow_plan,
        signal_shadow_plan=signal_shadow_plan,
        latency_ms=latency_ms,
    )
    cap = (
        config.max_promoted_per_cycle
        if config.bounded_proposal_width and config.qualified_design_inputs
        else None
    )
    active_ids = frozenset(active_lineage_ids(lineage_count, cycle_id, cap))
    specs = [
        _build_leaf_spec(
            config,
            cycle_id=cycle_id,
            constellaration_sha=constellaration_sha,
            lineage_id=lineage_id,
            lineage_count=lineage_count,
            parent_strategy_sha=directive.parent_sha,
            target_nfp=directive.target_nfp,
            operator=directive.operator,
            directive=directive.directive,
        )
        for lineage_id, directive in enumerate(directives)
        if lineage_id in active_ids
    ]
    handles: list[LeafProcessHandle] = []
    startup_failures: list[LeafResult] = []
    for spec in specs:
        if _operator_stop_requested(config):
            break
        try:
            handles.append(_start_leaf_process(spec, registry=registry, defer_run=True))
        except Exception as exc:  # noqa: BLE001 - leaf startup failure boundary
            startup_failures.append(
                _leaf_failure_result(
                    spec,
                    error_type="leaf_start_failed",
                    terminal_reason=f"{type(exc).__name__}: {exc}"[:2000],
                )
            )
    # Process.start() may reap earlier children. Keep every leaf behind its
    # start pipe until launching stops, so no such child has descendants yet.
    if not _operator_stop_requested(config):
        for handle in handles:
            _release_leaf_process(handle)
    collected = _collect_leaf_process_results(
        tuple(handles),
        timeout_sec=config.strategy_archive.leaf_timeout_sec,
        run_dir=config.run_dir,
        registry=registry,
    )
    return tuple(
        sorted((*startup_failures, *collected), key=lambda result: result.lineage_id)
    )


def _stopping_leaf_cycle_result(
    leaf_results: tuple[LeafResult, ...],
) -> CycleResult | None:
    """Synthesize a stop-bearing ``CycleResult`` for ``_check_stop``.

    Returns the first leaf whose ``stop_run=True`` (results arrive sorted by
    ``lineage_id``, so this is deterministic and earliest-lineage-wins). If a
    later leaf also stopped with a different reason, that reason is dropped —
    one stop is enough to terminate the run; the leaf observation JSON
    preserves the per-leaf detail for postmortem.
    """
    for result in leaf_results:
        if result.stop_run:
            return CycleResult(
                candidates=[],
                notes=None,
                done_reason=result.terminal_reason,
                stop_run=True,
                stop_reason=result.stop_reason,
                turn_count=sum(leaf.turn_count for leaf in leaf_results),
                token_usage=sum(leaf.token_usage for leaf in leaf_results),
            )
    return None


@dataclass(frozen=True)
class _CycleEvidence:
    """Runner-owned generation facts, unchanged by evaluation completion."""

    snapshot_hash: str
    candidate_count: int
    enqueue_result: EnqueueResult | None
    stop_result: CycleResult | None
    error_type: str | None
    error_context: str | None
    error_class: type[BaseException] | None
    observation: str
    eval_probe_count: int
    directive_deviation: str | None = None
    activity_candidate_count: int | None = None


def _attribute_cycle_evidence(
    config: GovernorConfig,
    conn: sqlite3.Connection,
    cycle_id: int,
    candidate_ids: tuple[int, ...],
    *,
    eval_state: str,
) -> None:
    """Atomically fold measured evidence and its durable completion marker.

    Guide predictions are prepared before the write lock. Under the lock,
    the marker prevents replay or concurrent completion from double-counting.
    """
    row = conn.execute(
        "SELECT attribution_completed FROM harness_cycles "
        "WHERE experiment_id = ? AND cycle_id = ?",
        (int(config.experiment_id), int(cycle_id)),
    ).fetchone()
    if row is None:
        raise ValueError(f"cycle {cycle_id} must be recorded before attribution")
    if row["attribution_completed"]:
        return
    prepared_surprises: tuple[tuple[str, float], ...] = ()
    if (
        config.strategy_archive.enabled
        and candidate_ids
        and eval_state != "aborted_by_stop"
        and not _operator_stop_requested(config)
        and uses_surprise(config.strategy_archive.p1_search_policy)
    ):
        prepared_surprises = asyncio.run(
            prepare_cycle_surprises(
                conn,
                cycle_id=cycle_id,
                experiment_id=config.experiment_id,
                guide_llm=_build_guide_llm(config),
                problem=config.problem,
                repo_root=config.repo_root,
                run_dir=config.run_dir,
            )
        )
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT attribution_completed FROM harness_cycles "
            "WHERE experiment_id = ? AND cycle_id = ?",
            (int(config.experiment_id), int(cycle_id)),
        ).fetchone()
        if row["attribution_completed"]:
            return
        _mark_unfinished_candidates_terminal(conn, candidate_ids, eval_state)
        if config.strategy_archive.enabled and candidate_ids:
            attribute_rewards(
                conn,
                cycle_id=cycle_id,
                experiment_id=config.experiment_id,
                problem=config.problem,
            )
            populate_behavior_descriptors(
                conn, cycle_id=cycle_id, experiment_id=config.experiment_id
            )
            if uses_surprise(config.strategy_archive.p1_search_policy):
                apply_cycle_surprises(conn, prepared_surprises)
        _update_harness_cycle_eval_state(
            conn,
            experiment_id=config.experiment_id,
            problem=config.problem,
            cycle_id=cycle_id,
            candidate_ids=candidate_ids,
            eval_state=eval_state,
            attribution_completed=True,
        )


def _complete_cycle(
    config: GovernorConfig,
    conn: sqlite3.Connection,
    cycle_id: int,
    evidence: _CycleEvidence,
    *,
    staging_dirs: tuple[Path, ...],
    mirror_strategy_markdown: bool,
    eval_supervisor: EvalSupervisor | None,
) -> CycleOutcome:
    """Commit generation, own evaluation/attribution and persist its audit row.

    Both execution modes commit a pending audit row with generation before
    workers can claim it. Staging survives any failed commit.
    """
    candidate_ids = (
        evidence.enqueue_result.candidate_ids if evidence.enqueue_result else ()
    )
    supervised = (
        eval_supervisor is not None and config.workers > 0 and bool(candidate_ids)
    )
    eval_awaited = False
    stop = _check_stop(config, evidence.stop_result)
    needs_finalization = bool(candidate_ids) and (
        config.workers > 0 or stop.should_stop
    )
    eval_state = "pending" if needs_finalization else "not_started"

    def finalize_staging() -> None:
        if mirror_strategy_markdown:
            for staging_dir in staging_dirs:
                mirror_strategies_to_run_dir(staging_dir, config.run_dir)
        for staging_dir in staging_dirs:
            wipe_staging(staging_dir)

    progress_pre = _progress_snapshot_at_cycle_boundary(
        conn,
        experiment_id=config.experiment_id,
        problem=config.problem,
        cycle_id=cycle_id,
        include_cycle=False,
    )
    progress_post = _progress_snapshot_at_cycle_boundary(
        conn,
        experiment_id=config.experiment_id,
        problem=config.problem,
        cycle_id=cycle_id,
        include_cycle=True,
    )
    progress = _progress_audit(progress_pre, progress_post)
    record_cycle(
        conn,
        cycle_id=cycle_id,
        experiment_id=config.experiment_id,
        snapshot_hash=evidence.snapshot_hash,
        proposal_source=None,
        script_hash=None,
        model=_decision_client_model(config.decision_client),
        latency_ms=None,
        candidate_count=evidence.candidate_count,
        enqueue_result=evidence.enqueue_result,
        eval_state=eval_state,
        attribution_completed=not needs_finalization,
        eval_probe_count=evidence.eval_probe_count,
        directive_deviation=evidence.directive_deviation,
        frontier_pre=progress_pre.progress_value,
        frontier_post=progress_post.progress_value,
        frontier_delta=progress.frontier_delta,
        progress_kind=progress.kind,
        progress_metric=progress_post.progress_metric,
        feasibility_delta=progress.feasibility_delta,
        error_type=evidence.error_type,
        error_context=evidence.error_context,
        stop_decision=stop.should_stop,
        stop_reason=stop.reason,
        observation=evidence.observation,
        harness_version=_HARNESS_VERSION,
    )
    conn.commit()
    finalize_staging()
    if needs_finalization and _check_stop(config, evidence.stop_result).should_stop:
        _attribute_cycle_evidence(
            config, conn, cycle_id, candidate_ids, eval_state="aborted_by_stop"
        )
    elif supervised and eval_supervisor is not None:
        registered = eval_supervisor.register_cycle(
            cycle_id=cycle_id, candidate_ids=candidate_ids
        )
        if not registered and _operator_stop_requested(config):
            _attribute_cycle_evidence(
                config, conn, cycle_id, candidate_ids, eval_state="aborted_by_stop"
            )
    elif needs_finalization:
        eval_state = _await_cycle_evaluations(config, conn, cycle_id, candidate_ids)
        eval_awaited = True
        _attribute_cycle_evidence(
            config, conn, cycle_id, candidate_ids, eval_state=eval_state
        )
    stop = _check_stop(config, evidence.stop_result)
    with conn:
        conn.execute(
            "UPDATE harness_cycles SET stop_decision = ?, stop_reason = ? "
            "WHERE experiment_id = ? AND cycle_id = ?",
            (
                int(stop.should_stop),
                stop.reason,
                int(config.experiment_id),
                int(cycle_id),
            ),
        )
    post_snapshot = read_snapshot(conn, config.experiment_id, config.problem)
    if evidence.activity_candidate_count is not None:
        _trace_activity(
            config,
            f"Recorded cycle {cycle_id}",
            (
                f"candidate_count={evidence.activity_candidate_count}",
                "inserted="
                f"{evidence.enqueue_result.inserted if evidence.enqueue_result else 0}",
                f"error_type={evidence.error_type or ''}",
                f"stop_reason={stop.reason or ''}",
            ),
        )
    return CycleOutcome(
        stop=stop,
        snapshot=post_snapshot,
        eval_awaited=eval_awaited,
        error_type=evidence.error_type,
        error_class=evidence.error_class,
    )


def _run_parallel_lineage_cycle(
    config: GovernorConfig,
    conn: sqlite3.Connection,
    cycle_id: int,
    constellaration_sha: str,
    *,
    snapshot_hash: str,
    eval_supervisor: EvalSupervisor | None = None,
) -> CycleOutcome:
    registry = eval_supervisor.registry if eval_supervisor is not None else None
    leaf_results = _run_parallel_leaves(
        config,
        conn,
        cycle_id=cycle_id,
        constellaration_sha=constellaration_sha,
        registry=registry,
    )
    stop_result = _stopping_leaf_cycle_result(leaf_results)
    successful_leaf_dirs = [
        (result.lineage_id, result.staging_dir)
        for result in leaf_results
        if result.error_type is None
    ]
    successful_staging_dirs = [
        staging_dir for _lineage_id, staging_dir in successful_leaf_dirs
    ]
    candidate_count = sum(
        len(collect_candidate_json_files(staging_dir))
        for staging_dir in successful_staging_dirs
        if staging_dir.is_dir()
    )
    error_type: str | None = None
    error_context: str | None = None
    error_class: type[BaseException] | None = None
    enqueue_result: EnqueueResult | None = None

    failed = tuple(result for result in leaf_results if result.error_type is not None)
    if failed:
        error_type = (
            "partial_parallel_leaves_failed"
            if successful_staging_dirs
            else "all_parallel_leaves_failed"
        )
        error_context = _leaf_results_observation(failed)
        if len(failed) == len(leaf_results) and all(
            result.retryable_transient for result in failed
        ):
            error_class = TransientAPIError

    promotion = None
    if successful_staging_dirs:
        try:
            promotion = promote_atomic_multi(
                conn=conn,
                run_dir=config.run_dir,
                staging_dirs=successful_staging_dirs,
                lineage_ids_by_staging_dir={
                    staging_dir: lineage_id
                    for lineage_id, staging_dir in successful_leaf_dirs
                },
                max_candidates_per_lineage=(
                    config.strategy_archive.max_candidates_per_cycle_per_lineage
                ),
                experiment_id=config.experiment_id,
                problem=config.problem,
                cycle_id=cycle_id,
                model=_decision_client_model(
                    config.decision_client, default="decision_client"
                ),
                promote_strategies=(
                    config.strategy_archive.promote_strategies_post_cycle
                ),
                allowed_field_periods=config.allowed_field_periods,
                qualified_design_inputs=config.qualified_design_inputs,
                max_promoted_per_cycle=config.max_promoted_per_cycle,
            )
            enqueue_result = EnqueueResult(
                inserted=len(promotion.inserted_ids),
                skipped=max(candidate_count - len(promotion.inserted_ids), 0),
                candidate_ids=promotion.inserted_ids,
                skipped_duplicate_count=promotion.duplicate_count,
                skipped_invalid_count=promotion.invalid_count,
                skipped_trim_count=promotion.trim_count,
                lineage_trim_counts_json=promotion.lineage_trim_counts_json,
            )
        except CandidateValidationError as exc:
            error_type = "candidate_validation_failed"
            error_context = str(exc)[:2000]
            invalid_count = max(candidate_count - exc.trim_count, 0)
            enqueue_result = EnqueueResult(
                inserted=0,
                skipped=candidate_count,
                candidate_ids=(),
                skipped_invalid_count=invalid_count,
                skipped_trim_count=exc.trim_count,
                lineage_trim_counts_json=exc.lineage_trim_counts_json,
            )

    return _complete_cycle(
        config,
        conn,
        cycle_id,
        _CycleEvidence(
            snapshot_hash=snapshot_hash,
            candidate_count=candidate_count,
            enqueue_result=enqueue_result,
            stop_result=stop_result,
            error_type=error_type,
            error_context=error_context,
            error_class=error_class,
            observation=_leaf_results_observation(leaf_results),
            eval_probe_count=sum(r.eval_probe_count for r in leaf_results),
            directive_deviation=(
                "; ".join(d for d in (r.directive_deviation for r in leaf_results) if d)
                or None
            ),
        ),
        staging_dirs=promotion.staging_dirs if promotion is not None else (),
        mirror_strategy_markdown=config.strategy_archive.promote_strategies_post_cycle,
        eval_supervisor=eval_supervisor,
    )


@dataclass(frozen=True)
class CycleOutcome:
    """Outcome of one governor cycle, surfaced to the outer loop.

    The outer ``run_governor`` loop needs to apply Codex-outage exponential
    backoff when transient API failures are sustained — that requires
    knowing both *that* an error happened and which CLASS of error it was
    (so non-retryable :class:`CodexAuthError` does not trigger backoff).
    Previously ``run_one_cycle`` returned only ``(stop, snapshot, eval_awaited)``
    and the error was visible only inside the recorder row.
    """

    stop: StopDecision
    snapshot: CycleSnapshot
    eval_awaited: bool
    error_type: str | None
    error_class: type[BaseException] | None


def run_one_cycle(
    config: GovernorConfig,
    conn: sqlite3.Connection,
    profile: ProblemProfile,
    cycle_id: int,
    constellaration_sha: str,
    eval_supervisor: EvalSupervisor | None = None,
) -> CycleOutcome:
    """Execute one governor cycle.

    Returns :class:`CycleOutcome`. The snapshot is re-read from the DB on every
    call, so the outer loop does not need to thread the previous snapshot
    through.

    ``constellaration_sha`` is the physics-oracle pivot read once at
    startup by ``run_governor`` (it is immutable for the lifetime of the
    experiment) and threaded in here so the per-turn state-message render
    does not re-read it from the DB on every cycle.

    Strategy Archive (W2) is wired in four places when
    ``config.strategy_archive.enabled``:

      * Cycle 0 setup: ``prior_channel`` selects the cross-run path.
        ``lessons`` exposes saved meta-lessons without importing raw prior
        strategies; ``strategies``/``both`` copy only the top-K compatible
        prior strategies. ``maybe_load_library`` ingests hand-authored
        entries when mode == "active". All setup paths are idempotent.
      * State message: ``conn`` + ``constellaration_sha`` are passed to
        ``build_state_message`` so the agent sees the UCT-ranked
        archive block re-rendered each turn.
      * Post-cycle: ``sweep_strategies`` runs INSIDE the
        ``promote_atomic`` transaction (so YAML failures cannot orphan
        candidate INSERTs). Blocking eval attributes rewards/surprise
        before this function records the final cycle row; supervised eval
        records ``eval_state='pending'`` first, then
        :class:`EvalSupervisor` attributes after workers land metrics.
      * Parallel lineage execution: ``parallel_lineages_k > 1`` routes the
        cycle through ``_run_parallel_lineage_cycle``.
    """
    config = _bind_design_policy(conn, config)
    snapshot = read_snapshot(conn, config.experiment_id, config.problem)
    snap_hash = _snapshot_hash(snapshot)

    archive_enabled = config.strategy_archive.enabled
    library_load_mode = (
        config.strategy_archive.library_load_mode if archive_enabled else "off"
    )
    archive_sha = constellaration_sha if archive_enabled else None
    parallel = archive_enabled and config.strategy_archive.parallel_lineages_k > 1
    prior_meta_lessons_path = (
        _prior_meta_lessons_path(config, constellaration_sha)
        if archive_enabled and not parallel
        else None
    )

    # Restarts must validate saved seeds even after evaluated candidates exist.
    # Qualified trials use registered database parents, not filesystem seeds.
    admitted_seeds = (
        []
        if config.qualified_design_inputs
        else validate_staged_seeds(config.run_dir, problem=config.problem)
    )

    cold_start_required = snapshot.done_count == 0
    if cold_start_required and config.qualified_design_inputs:
        raise ValueError(
            "qualified search requires evaluated registered seeds before its first cycle"
        )
    if cold_start_required and not admitted_seeds:
        admitted_seeds = stage_cold_start_seeds(config.run_dir, config.problem)
        _trace_activity(
            config,
            f"Staged cold-start seeds for cycle {cycle_id}",
            (f"problem={config.problem}",),
        )
    seeds_available = bool(admitted_seeds)

    publish_library_references(config.repo_root, config.run_dir, library_load_mode)

    # Cycle-0 Strategy Archive setup (idempotent — INSERT OR IGNORE).
    # Runs inside its own committed transaction BEFORE the cycle's main
    # work starts, so transferred priors / library entries are visible
    # to the very first state-message render of cycle 0.
    if archive_enabled and cycle_id == 0:
        imported = ImportPriorsResult(
            strategies=0,
            edges=0,
            compatible_source_experiments=0,
        )
        if (
            config.prior_runs_glob is not None
            and config.strategy_archive.prior_channel in ("strategies", "both")
        ):
            imported = import_priors_from_compatible_run_dbs(
                conn,
                config.prior_runs_glob,
                constellaration_sha,
                k=CROSS_RUN_TRANSFER_K,
                experiment_id=config.experiment_id,
            )
        transferred: tuple[str, ...] = ()
        if config.strategy_archive.prior_channel in ("strategies", "both"):
            transferred = transfer_priors_to_archive(
                conn,
                current_experiment_id=config.experiment_id,
                constellaration_sha=constellaration_sha,
                k=CROSS_RUN_TRANSFER_K,
            )
        library_loaded = maybe_load_library(
            conn,
            experiment_id=config.experiment_id,
            mode=config.strategy_archive.library_load_mode,
            repo_root=config.repo_root,
        )
        if imported.strategies or imported.edges or transferred or library_loaded:
            conn.commit()
            _trace_activity(
                config,
                "Strategy archive cycle-0 setup",
                (
                    f"imported_strategies={imported.strategies}",
                    f"imported_edges={imported.edges}",
                    "compatible_source_experiments="
                    f"{imported.compatible_source_experiments}",
                    f"transferred={len(transferred)}",
                    f"prior_channel={config.strategy_archive.prior_channel}",
                    f"library_loaded={len(library_loaded)}",
                    f"library_mode={config.strategy_archive.library_load_mode}",
                ),
            )

    if parallel:
        return _run_parallel_lineage_cycle(
            config,
            conn,
            cycle_id,
            constellaration_sha,
            snapshot_hash=snap_hash,
            eval_supervisor=eval_supervisor,
        )

    staging_dir = _staging_dir(config.run_dir, cycle_id)
    prepared = _prepare_cycle_session(
        config,
        conn,
        profile,
        cycle_id=cycle_id,
        staging_dir=staging_dir,
        constellaration_sha=archive_sha,
        prior_meta_lessons_path=prior_meta_lessons_path,
    )
    session = prepared.session
    ctx = prepared.ctx

    cycle_result: CycleResult | None = None
    error_type: str | None = None
    error_context: str | None = None
    error_class: type[BaseException] | None = None
    enqueue_result: EnqueueResult | None = None
    candidate_count = 0
    recorded_candidate_count = 0

    try:
        _trace_activity(
            config,
            f"Started multi-turn cycle {cycle_id}",
            (
                f"problem={config.problem}",
                f"seeds_available={seeds_available}",
            ),
        )
        cycle_result = run_cycle(
            session,
            _llm_invoke_factory(
                config.decision_client,
                cycle_id=cycle_id,
                log_label="invoke",
                alm_refine_enabled=config.strategy_archive.alm_refine_enabled,
                eval_probe_enabled=config.strategy_archive.eval_probe_enabled,
                qualified_design_inputs=config.qualified_design_inputs,
                require_strategy_tags=ctx.require_strategy_tags,
            ),
            summarize=_summarize_factory(config.decision_client, cycle_id=cycle_id),
            refresh_state=prepared.render_state_message,
            max_turns=config.max_turns,
            token_budget=compact_token_budget(
                context_window_tokens=_decision_context_window_tokens(
                    config.decision_client
                ),
                explicit_token_limit=config.compact_token_limit,
                headroom_frac=config.compact_headroom_frac,
            ),
        )
        if cycle_result.error is not None:
            error_type = cycle_result.error
            error_context = cycle_result.error
        candidate_count = len(cycle_result.candidates)
        recorded_candidate_count = candidate_count
        _trace_activity(
            config,
            f"Cycle {cycle_id} turn loop finished",
            (
                f"turns={cycle_result.turn_count}",
                f"candidates={candidate_count}",
                f"done_reason={cycle_result.done_reason or ''}",
                f"stop_run={cycle_result.stop_run}",
                f"tokens={cycle_result.token_usage}",
                f"error={error_type or ''}",
            ),
        )
    except TransientAPIError as exc:
        # Subclass name (CodexConnectError / CodexDNSError / CodexStreamError)
        # so the outer governor loop can correlate with local network state.
        error_type = type(exc).__name__
        error_context = str(exc)[:2000]
        error_class = type(exc)
        log.warning("Cycle %d transient API error (no penalty): %s", cycle_id, exc)
    except CodexAuthError as exc:
        # Auth failure AFTER refresh is non-retryable per Codex parity
        # (protocol/src/error.rs:170). Outer loop must NOT apply outage backoff.
        error_type = type(exc).__name__
        error_context = str(exc)[:2000]
        error_class = type(exc)
        log.error("Cycle %d Codex auth error (non-retryable): %s", cycle_id, exc)
    except Exception as exc:  # noqa: BLE001 — surface all unexpected errors
        error_type = type(exc).__name__
        error_context = str(exc)[:2000]
        error_class = type(exc)
        log.error("Cycle %d turn loop error: %s: %s", cycle_id, error_type, exc)

    _dump_session(
        config.run_dir,
        cycle_id=cycle_id,
        session=session,
        cycle_result=cycle_result,
        error_type=error_type,
    )

    promotion: PromotionResult | None = None
    if error_type is None and candidate_count > 0:
        candidate_cap = config.single_lineage_candidate_cap
        if candidate_cap is None and is_candidate_search_policy(
            config.strategy_archive.p1_search_policy
        ):
            candidate_cap = config.strategy_archive.max_candidates_per_cycle_per_lineage
        try:
            promotion = promote_atomic(
                conn=conn,
                staging_dir=staging_dir,
                run_dir=config.run_dir,
                experiment_id=config.experiment_id,
                problem=config.problem,
                cycle_id=cycle_id,
                model=_decision_client_model(
                    config.decision_client, default="decision_client"
                ),
                promote_strategies=(
                    not archive_enabled
                    or config.strategy_archive.promote_strategies_post_cycle
                ),
                sweep=(
                    archive_enabled
                    and config.strategy_archive.promote_strategies_post_cycle
                ),
                allowed_field_periods=config.allowed_field_periods,
                qualified_design_inputs=config.qualified_design_inputs,
                max_promoted_per_cycle=config.max_promoted_per_cycle,
                max_candidates_per_lineage=candidate_cap or 0,
            )
            if promotion.sweep_inserted or promotion.sweep_skipped:
                _trace_activity(
                    config,
                    f"sweep_strategies cycle {cycle_id}",
                    (
                        f"inserted={len(promotion.sweep_inserted)}",
                        f"skipped={len(promotion.sweep_skipped)}",
                    ),
                )
            inserted = len(promotion.inserted_ids)
            enqueue_result = EnqueueResult(
                inserted=inserted,
                skipped=candidate_count - inserted,
                candidate_ids=promotion.inserted_ids,
                skipped_duplicate_count=promotion.duplicate_count,
                skipped_invalid_count=promotion.invalid_count,
                skipped_trim_count=promotion.trim_count,
                lineage_trim_counts_json=promotion.lineage_trim_counts_json,
            )
        except CandidateValidationError as exc:
            error_type = "candidate_validation_failed"
            error_context = str(exc)[:2000]
            log.warning("Cycle %d: candidate validation failed: %s", cycle_id, exc)
            recorded_candidate_count = 0
            enqueue_result = EnqueueResult(
                inserted=0,
                skipped=candidate_count,
                candidate_ids=(),
                skipped_invalid_count=candidate_count - exc.trim_count,
                skipped_trim_count=exc.trim_count,
                lineage_trim_counts_json=exc.lineage_trim_counts_json,
            )

    return _complete_cycle(
        config,
        conn,
        cycle_id,
        _CycleEvidence(
            snapshot_hash=snap_hash,
            candidate_count=recorded_candidate_count,
            enqueue_result=enqueue_result,
            stop_result=cycle_result,
            error_type=error_type,
            error_context=error_context,
            error_class=error_class,
            observation=prepared.latest_observation[0],
            eval_probe_count=sum(ctx.eval_probe_calls.values()),
            activity_candidate_count=candidate_count,
        ),
        staging_dirs=(promotion.staging_dir,)
        if promotion is not None
        and error_type is None
        and promotion.staging_dir is not None
        else (),
        mirror_strategy_markdown=archive_enabled
        and config.strategy_archive.promote_strategies_post_cycle,
        eval_supervisor=eval_supervisor,
    )


# ---------------------------------------------------------------------------
# Outer governor loop
# ---------------------------------------------------------------------------


def _verify_experiment_exists(conn: sqlite3.Connection, experiment_id: int) -> None:
    """Fail-fast if ``experiments.id=experiment_id`` is absent.

    The governor's ``--experiment-id`` argument is a foreign-key reference into
    the ``experiments`` table, but SQLite does not enforce foreign keys unless
    ``PRAGMA foreign_keys=ON`` is set per-connection. Without this check, the
    governor happily writes ``harness_cycles`` and ``candidates`` rows pointing
    at a non-existent experiment while every worker subprocess crashes silently
    with ``experiment_id N not found in DB`` — producing a run that looks
    healthy from the governor's perspective but evaluates zero candidates.

    The recovery is always the same (run ``scripts/p3_init_run.py`` to create
    the row), so the failure message names it directly.
    """
    row = conn.execute(
        "SELECT 1 FROM experiments WHERE id = ?", (experiment_id,)
    ).fetchone()
    if row is None:
        raise SystemExit(
            f"experiment_id={experiment_id} not found in experiments table. "
            f"Run `scripts/p3_init_run.py` first to create the experiments row."
        )


def _next_cycle_id(conn: sqlite3.Connection, experiment_id: int) -> int:
    row = conn.execute(
        """
        SELECT COALESCE(MAX(cycle_id), -1) + 1 AS next_cycle_id
        FROM harness_cycles
        WHERE experiment_id = ?
        """,
        (int(experiment_id),),
    ).fetchone()
    return int(row["next_cycle_id"])


# Module-scoped shutdown flag for signal-safe STOP. Handlers MUST NOT do work;
# they only set this flag (and best-effort touch ``RUN_DIR/STOP``), then return.
# All real teardown happens in normal frames (``finally`` blocks, signal-driven
# unwind through the run loop's STOP checks).
_shutdown_requested: bool = False
_atexit_registry: "ProcessRegistry | None" = None


def _shutdown_evals(
    eval_supervisor: EvalSupervisor,
    conn: sqlite3.Connection,
    *,
    graceful_drain: bool,
    reason: str,
) -> None:
    """Tear down active eval workers on STOP.

    Default fast path: ``abort()`` — SIGTERM → SIGKILL the worker pgids,
    mark in-flight ``running:%`` candidate rows as ``aborted_by_stop:%`` so
    they are distinguishable from VMEC ``Inf`` / timeout / completed rows.
    Slow path (``graceful_drain=True``, opt-in): wait for in-flight VMEC to
    finish before exiting.
    """
    if graceful_drain:
        eval_supervisor.drain(conn)
        return
    aborted = eval_supervisor.abort(conn)
    if aborted > 0:
        log.warning(
            "governor shutdown (%s): aborted %d in-flight candidate(s)",
            reason,
            aborted,
        )


def _install_governor_signal_handlers(run_dir: Path) -> None:
    """Signal-safe shutdown plumbing. SIGTERM/SIGINT → flag + write STOP only."""
    global _shutdown_requested
    _shutdown_requested = False
    stop_file = run_dir / "STOP"

    def _handler(signum: int, _frame: object) -> None:
        global _shutdown_requested
        del signum, _frame
        _shutdown_requested = True
        try:
            stop_file.touch(exist_ok=True)
        except OSError:
            pass

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


def _install_governor_atexit(registry: "ProcessRegistry") -> None:
    """Best-effort process-tree cleanup on normal interpreter exit.

    Does NOT run on ``SIGKILL``, ``os._exit``, or default-handler fatal
    signals; for those, ``scripts/harness_stop.py --abort`` is the documented
    out-of-process recovery path.
    """
    global _atexit_registry
    _atexit_registry = registry

    def _cleanup() -> None:
        active = _atexit_registry
        if active is None:
            return
        try:
            outcomes = active.killpg_all_children(grace_sec=5.0)
        except Exception as exc:  # noqa: BLE001 - last-resort path
            log.warning("atexit registry cleanup raised: %s", exc)
            return
        if any(count > 0 for count in outcomes.values()):
            log.warning("atexit registry cleanup outcomes: %s", outcomes)

    atexit.register(_cleanup)


def _operator_stop_requested(config: GovernorConfig) -> bool:
    return _shutdown_requested or (config.run_dir / "STOP").exists()


def _bind_design_policy(
    conn: sqlite3.Connection, config: GovernorConfig
) -> GovernorConfig:
    """Register constraints before the first proposal, or restore them on restart."""
    stored = experiment_config(conn, config.experiment_id)
    registered_problem = stored.get("problem")
    if registered_problem is not None and registered_problem != config.problem:
        raise ValueError(
            f"requested problem {config.problem!r} conflicts with registered problem "
            f"{registered_problem!r} for experiment {config.experiment_id}"
        )
    requested = (config.allowed_field_periods, config.qualified_design_inputs)
    if "design_input_policy" not in stored and requested != (None, False):
        # One conditional update also arbitrates concurrent first launches.
        # json_set retains registration fields installed by other queue owners.
        with conn:
            conn.execute(
                """UPDATE experiments
                   SET config_json=json_set(config_json, '$.design_input_policy', json(?))
                   WHERE id=? AND json_type(config_json, '$.design_input_policy') IS NULL
                   AND NOT EXISTS (SELECT 1 FROM candidates WHERE experiment_id=?)""",
                (
                    json.dumps(design_input_policy_payload(*requested)),
                    config.experiment_id,
                    config.experiment_id,
                ),
            )
            stored = experiment_config(conn, config.experiment_id)
            if "design_input_policy" not in stored:
                raise ValueError(
                    "cannot retroactively register a design policy after candidates exist"
                )
            return _restore_design_policy(conn, config, stored)
    return _restore_design_policy(conn, config, stored)


def _restore_design_policy(
    conn: sqlite3.Connection,
    config: GovernorConfig,
    stored: dict,
) -> GovernorConfig:
    domain, qualified = read_design_input_policy(stored)
    if (
        config.allowed_field_periods is not None
        and config.allowed_field_periods != domain
    ) or (config.qualified_design_inputs and not qualified):
        raise ValueError(
            "requested design policy conflicts with the registered experiment"
        )
    if qualified:
        require_isolated_experiment(conn, config.experiment_id, config.problem)
        hashes = [
            r[0]
            for r in conn.execute(
                "SELECT design_hash FROM candidates WHERE experiment_id=? AND problem=?",
                (config.experiment_id, config.problem),
            )
        ]
        validate_qualified_design_ancestry(
            conn,
            experiment_id=config.experiment_id,
            problem=config.problem,
            parent_hashes=hashes,
            config=stored,
        )
        validate_registered_run_dir(stored, config.run_dir)
    if (domain, qualified) != (
        config.allowed_field_periods,
        config.qualified_design_inputs,
    ):
        config = replace(
            config, allowed_field_periods=domain, qualified_design_inputs=qualified
        )
    return _bind_search_policy(conn, config, stored)


def _bind_search_policy(
    conn: sqlite3.Connection, config: GovernorConfig, stored: dict
) -> GovernorConfig:
    """Choose the parent policy once and restore it on subsequent launches."""
    archive = config.strategy_archive
    requested = archive.p1_search_policy
    trial = (stored.get("parent_trial") or {}).get("policy")
    if config.problem != "p1" or (not archive.enabled and trial is None):
        if requested is not None:
            return config
        return replace(
            config, strategy_archive=replace(archive, p1_search_policy="archive")
        )
    saved = stored.get("p1_search_policy")
    policy = requested or saved
    if trial is not None:
        policy = arm_policy(trial)
        if requested is not None and requested != policy:
            raise ValueError(
                "requested search policy conflicts with the registered trial"
            )
    elif policy is None:
        # Seed replays have negative cycle IDs. Migrated candidates can have
        # no cycle ID, and a crash can precede the first recorded cycle.
        legacy = (
            conn.execute(
                """SELECT 1 FROM harness_cycles WHERE experiment_id=? AND cycle_id>=0
               UNION ALL
               SELECT 1 FROM candidates WHERE experiment_id=?
                   AND (cycle_id IS NULL OR cycle_id>=0) LIMIT 1""",
                (config.experiment_id, config.experiment_id),
            ).fetchone()
            is not None
        )
        policy = "archive" if legacy else DEFAULT_P1_SEARCH_POLICY
    if policy not in P1_SEARCH_POLICIES:
        raise ValueError(f"invalid registered P1 search policy: {policy!r}")
    if requested != policy:
        config = replace(
            config,
            strategy_archive=replace(
                archive, p1_search_policy=cast(P1SearchPolicy, policy)
            ),
        )
    if trial is None and saved != policy:
        with conn:
            updated = conn.execute(
                """UPDATE experiments SET config_json=json_set(config_json, '$.p1_search_policy', ?)
                   WHERE id=? AND json_extract(config_json, '$.p1_search_policy') IS ?""",
                (policy, config.experiment_id, saved),
            )
            if (
                not updated.rowcount
                and experiment_config(conn, config.experiment_id).get(
                    "p1_search_policy"
                )
                != policy
            ):
                raise ValueError("another launch selected a different P1 search policy")
    return config


def run_governor(config: GovernorConfig) -> None:
    """Run the governor loop until a stop condition is met."""
    init_db(config.db_path)
    # timeout=60.0: governor and 4 workers all contend for the same DB
    # writer; default timeout=0 makes any concurrent BEGIN IMMEDIATE
    # crash the governor instead of waiting. Matches the worker side
    # (scripts/p3_worker.py:_connect uses 60.0 too).
    conn = sqlite3.connect(str(config.db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    ensure_harness_table(conn)
    _verify_experiment_exists(conn, config.experiment_id)
    try:
        config = _bind_design_policy(conn, config)
    except (ValueError, sqlite3.Error):
        conn.close()
        raise
    # Immutable for the experiment's lifetime; read once so the per-turn
    # state-message render does not re-query for it on every cycle.
    constellaration_sha = _read_constellaration_sha(conn, config.experiment_id)
    if config.skip_preflight:
        log.warning("startup preflight SKIPPED by --skip-preflight")
    else:
        run_startup_preflight(
            run_dir=config.run_dir,
            decision_client=config.decision_client,
        )

    # Process-tree SSOT: every spawned eval-worker/leaf/ALM pool is recorded
    # in ``RUN_DIR/processes.json`` so ``scripts/harness_stop.py --abort`` and
    # the atexit fallback can ``killpg`` the whole tree without relying on
    # fragile ``pgrep -f`` regex (the false-negative that hid the
    # ``leaf_ultra_bigto/fugu_1`` orphan leak).
    registry = ProcessRegistry(config.run_dir)
    registry.register_governor(cmd=sys.argv)
    _install_governor_signal_handlers(config.run_dir)
    _install_governor_atexit(registry)

    profile = get_problem_profile(config.problem)
    eval_supervisor = EvalSupervisor(config, registry=registry)
    eval_supervisor.recover_from_db(conn)

    if (
        config.strategy_archive.enabled
        and config.strategy_archive.parallel_lineages_k > 1
        and config.prior_runs_glob is None
    ):
        log.warning(
            "parallel-lineages-k=%d without --prior-runs-glob: cycle-0 "
            "cross-run Strategy Archive import will not run.",
            config.strategy_archive.parallel_lineages_k,
        )

    log.info(
        "Governor starting: problem=%s experiment=%d search_policy=%s (loop runs until "
        "agent stop_run or run_dir/STOP exists)",
        config.problem,
        config.experiment_id,
        config.strategy_archive.p1_search_policy,
    )
    _trace_activity(
        config,
        "Ran governor",
        (
            f"problem={config.problem}",
            f"experiment_id={config.experiment_id}",
            f"workers={config.workers}",
        ),
    )

    cycle_id = _next_cycle_id(conn, config.experiment_id)
    log.info("Governor cycle cursor initialized at cycle %d", cycle_id)
    consecutive_transients = 0
    try:
        while True:
            eval_supervisor.poll(conn)
            if _operator_stop_requested(config):
                log.info(
                    "Governor stopping: operator stop requested at cycle %d top",
                    cycle_id,
                )
                _trace_activity(
                    config,
                    "Governor stopping",
                    ("reason=stop_file", "where=cycle_top"),
                )
                _shutdown_evals(
                    eval_supervisor,
                    conn,
                    graceful_drain=config.graceful_drain,
                    reason="stop_file_cycle_top",
                )
                break
            if config.max_cycles is not None and cycle_id >= config.max_cycles:
                log.info(
                    "Governor stopping: --max-cycles=%d reached",
                    config.max_cycles,
                )
                _trace_activity(
                    config,
                    "Governor stopping",
                    (
                        "reason=max_cycles",
                        f"max_cycles={config.max_cycles}",
                    ),
                )
                eval_supervisor.drain(conn)
                break

            eval_supervisor.wait_for_capacity(
                conn,
                max_active_cycles=_MAX_SUPERVISED_EVAL_LAG_CYCLES,
            )
            if _operator_stop_requested(config):
                log.info(
                    "Governor stopping: operator stop requested "
                    "after eval-capacity wait"
                )
                _trace_activity(
                    config,
                    "Governor stopping",
                    ("reason=stop_file", "where=eval_capacity_wait"),
                )
                _shutdown_evals(
                    eval_supervisor,
                    conn,
                    graceful_drain=config.graceful_drain,
                    reason="stop_file_eval_capacity_wait",
                )
                break

            log.info("--- Cycle %d ---", cycle_id)
            outcome = run_one_cycle(
                config,
                conn,
                profile,
                cycle_id,
                constellaration_sha,
                eval_supervisor,
            )
            eval_supervisor.poll(conn)

            if outcome.stop.should_stop:
                log.info("Governor stopping: %s", outcome.stop.reason)
                _trace_activity(
                    config,
                    "Governor stopping",
                    (f"reason={outcome.stop.reason}",),
                )
                _shutdown_evals(
                    eval_supervisor,
                    conn,
                    graceful_drain=config.graceful_drain,
                    reason=outcome.stop.reason or "stop_request",
                )
                break

            # Codex-outage exponential backoff. Apply ONLY for retryable transient
            # errors (CodexConnectError / CodexDNSError / CodexStreamError). Non-
            # retryable failures — auth, sandbox, code bugs — fall through to the
            # normal sleep_sec cadence so the operator sees them quickly.
            is_retryable_transient = outcome.error_class is not None and issubclass(
                outcome.error_class, TransientAPIError
            )
            if is_retryable_transient:
                consecutive_transients += 1
                backoff_s = _outage_backoff_seconds(consecutive_transients)
                log.warning(
                    "Cycle %d transient (%s); %d consecutive — "
                    "sleeping %ds before next cycle",
                    cycle_id,
                    outcome.error_type,
                    consecutive_transients,
                    backoff_s,
                )
                _trace_activity(
                    config,
                    "Outage backoff",
                    (
                        f"consecutive={consecutive_transients}",
                        f"error_type={outcome.error_type}",
                        f"backoff_s={backoff_s}",
                    ),
                )
                time.sleep(backoff_s)
                cycle_id += 1
                continue

            # Productive cycle (or non-retryable error) — reset transient counter.
            consecutive_transients = 0

            if outcome.eval_awaited:
                log.info(
                    "Cycle %d complete. Frontier: %s.",
                    cycle_id,
                    outcome.snapshot.frontier_value,
                )
            else:
                log.info(
                    "Cycle %d complete. Frontier: %s. Sleeping %ds.",
                    cycle_id,
                    outcome.snapshot.frontier_value,
                    config.sleep_sec,
                )
                time.sleep(config.sleep_sec)

            cycle_id += 1
    finally:
        eval_supervisor.close()
        conn.close()
    log.info("Governor exited.")
    _trace_activity(config, "Governor exited")


# Outage-backoff ladder for run_governor — separate from the inner per-call
# retry budget in decision_client. The inner layer matches Codex CLI's
# ``backoff = 200ms * 2^n * jitter`` (total ~6 s); the outer layer here is the
# autonomous-loop equivalent that absorbs minute-to-hour outages so a multi-
# minute DNS hiccup or Codex backend degradation doesn't burn 20+ cycle slots
# in a tight loop. Values picked from operations experience: the first
# retryable-error cycle is no penalty; further consecutive failures escalate
# exponentially with a 30-min cap (matching typical DNS / proxy outage SLAs).
_OUTAGE_BACKOFF_SCHEDULE: tuple[int, ...] = (30, 60, 300, 1800, 1800, 1800)


def _outage_backoff_seconds(consecutive_transients: int) -> int:
    if consecutive_transients <= 0:
        return 0
    idx = min(consecutive_transients - 1, len(_OUTAGE_BACKOFF_SCHEDULE) - 1)
    return _OUTAGE_BACKOFF_SCHEDULE[idx]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_decision_client(
    client_kind: str,
    *,
    model: str,
    reasoning_effort: ReasoningEffort | None,
    decision_file: Path | None,
    llm_log_mode: LlmLogMode,
    run_dir: Path,
    activity_trace: bool,
    read_timeout_sec: float | None = None,
) -> DecisionClient:
    if client_kind == "openai-codex":
        return OpenAICodexClient(
            model=model,
            llm_log_mode=llm_log_mode,
            run_dir=run_dir,
            activity_trace=activity_trace,
            reasoning_effort=reasoning_effort,
            read_timeout_sec=read_timeout_sec,
        )
    if client_kind == "sakana-fugu":
        return SakanaFuguClient(
            model=model,
            llm_log_mode=llm_log_mode,
            run_dir=run_dir,
            activity_trace=activity_trace,
            read_timeout_sec=read_timeout_sec,
        )
    if client_kind == "file":
        if decision_file is None:
            raise ValueError("--decision-file is required when --decision-client=file")
        return FileClient(decision_file)
    raise ValueError(f"Unknown decision client: {client_kind}")


def _positive_int_arg(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_int_arg(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _positive_float_arg(value: str) -> float:
    parsed = float(value)
    if not (parsed > 0.0 and math.isfinite(parsed)):
        raise argparse.ArgumentTypeError("must be positive and finite")
    return parsed


def _headroom_frac_arg(value: str) -> float:
    parsed = float(value)
    if not (0.0 <= parsed < 1.0) or not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be finite and in [0, 1)")
    return parsed


def _resolve_worker_count(
    requested_workers: int | None,
    *,
    parallel_lineages_k: int,
) -> int:
    if requested_workers is not None:
        return int(requested_workers)
    if parallel_lineages_k > 1:
        return int(parallel_lineages_k)
    return 1


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the multi-turn harness governor.")
    parser.add_argument("--problem", required=True, choices=("p1", "p2", "p3"))
    parser.add_argument(
        "--db",
        dest="db_path",
        type=Path,
        required=True,
        help="Path to SQLite world-model database.",
    )
    parser.add_argument(
        "--experiment-id",
        type=int,
        required=True,
        help="Experiment ID in the world-model DB.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory (per-cycle staging + worker logs live here).",
    )
    parser.add_argument(
        "--decision-client",
        choices=("openai-codex", "sakana-fugu", "file"),
        default="openai-codex",
        help="LLM transport for proposal turns.",
    )
    parser.add_argument(
        "--decision-model",
        default=DEFAULT_CODEX_MODEL,
        help="Model name for OpenAICodexClient.",
    )
    parser.add_argument(
        "--decision-reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh"),
        help="Optional Codex reasoning effort.",
    )
    parser.add_argument(
        "--decision-file",
        type=Path,
        help="Script file for FileClient (required when --decision-client=file).",
    )
    parser.add_argument(
        "--decision-read-timeout-sec",
        type=float,
        default=None,
        help=(
            "Override the HTTP read-timeout ceiling (seconds) for the decision "
            "LLM clients; applies to whichever client is built "
            "(openai-codex / sakana-fugu). Default: each client's built-in "
            "ceiling (Codex 300s, Fugu 1800s). Raise for fugu-ultra's longer "
            "single-response coordination."
        ),
    )
    parser.add_argument(
        "--compact-token-limit",
        type=_positive_int_arg,
        default=None,
        help=(
            "Absolute token threshold for message compaction. Overrides any "
            "per-client context-window-derived threshold."
        ),
    )
    parser.add_argument(
        "--compact-headroom-frac",
        type=_headroom_frac_arg,
        default=DEFAULT_COMPACT_HEADROOM_FRAC,
        help=(
            "Fraction of a provider-verified context window reserved as "
            "headroom when --compact-token-limit is omitted. Unknown client "
            "windows fall back to the conservative 200000-token threshold."
        ),
    )
    parser.add_argument(
        "--max-turns",
        type=_positive_int_arg,
        default=GovernorConfig.max_turns,
        help=(
            "Hard cap on multi-turn dispatch iterations per cycle. Recommend "
            "50+ for Fugu (900k compaction budget makes 25 turns the binding "
            "limit)."
        ),
    )
    parser.add_argument("--sleep-sec", type=float, default=30.0)
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Stop cleanly before starting cycle N once N cycles have run.",
    )
    parser.add_argument(
        "--graceful-drain",
        action="store_true",
        default=False,
        help=(
            "On STOP, drain in-flight VMEC evaluations to completion before "
            "exiting (slow). Default: abort in-flight workers and mark their "
            "candidate rows ``aborted_by_stop`` for fast shutdown."
        ),
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help=(
            "Skip the startup preflight (disk/load/orphan/auth checks). "
            "Escape hatch for intentionally overlapping runs, where a "
            "concurrent daemonized governor would be flagged as an orphan."
        ),
    )
    parser.add_argument(
        "--workers",
        type=_nonnegative_int_arg,
        default=None,
        help=(
            "Number of parallel VMEC eval worker processes per cycle. "
            "Omitted resolves to parallel-lineages-k when k>1, otherwise 1. "
            "0 = fire-and-forget (no eval wait)."
        ),
    )
    parser.add_argument(
        "--reclaim-after-sec",
        type=float,
        default=600.0,
        help="Reset running candidates older than this many seconds back to pending.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
    )
    parser.add_argument(
        "--llm-log-mode",
        choices=("none", "verbose", "files"),
        default="none",
        help="LLM visibility mode.",
    )
    parser.add_argument(
        "--activity-trace",
        action="store_true",
        help="Append a tail-friendly run activity trace to run_dir/activity_trace.md.",
    )
    parser.add_argument(
        "--prior-runs-glob",
        help=(
            "Glob of prior wm.sqlite files used by --prior-channel for "
            "saved prior lessons and/or bounded raw Strategy Archive imports."
        ),
    )
    parser.add_argument(
        "--prior-channel",
        choices=("lessons", "strategies", "both"),
        default=StrategyArchiveConfig.prior_channel,
        help=(
            "Cross-run prior channel. 'lessons' reads previously generated "
            "lessons. Use analysis.distill_run_lessons to generate them."
        ),
    )
    parser.add_argument(
        "--parallel-lineages-k",
        type=_positive_int_arg,
        default=StrategyArchiveConfig.parallel_lineages_k,
        help=(
            "Strategy-archive lineage leaf count. Values >1 run parallel "
            "lineage leaves; 1 keeps the normal single-cycle path."
        ),
    )
    parser.add_argument(
        "--leaf-timeout-sec",
        type=_positive_float_arg,
        default=StrategyArchiveConfig.leaf_timeout_sec,
        help="Seconds before a parallel lineage leaf is terminated.",
    )
    parser.add_argument(
        "--llm-max-concurrency",
        type=_positive_int_arg,
        default=StrategyArchiveConfig.llm_max_concurrency,
        help=(
            "Maximum concurrent DecisionClient.invoke calls per process. "
            "Caps concurrent Strategy Archive model calls."
        ),
    )
    parser.add_argument(
        "--max-candidates-per-lineage",
        type=_nonnegative_int_arg,
        default=None,
        help=(
            "Per-lineage promoted candidate cap. An explicit value also caps single "
            "lineage cycles; omission preserves the uncapped single archive control "
            "and a default cap of 8 for parallel or candidate-policy cycles. "
            "0 disables trim before validation for the archive control."
        ),
    )
    parser.add_argument(
        "--p1-search-policy",
        choices=P1_SEARCH_POLICIES,
        help=(
            f"New P1 runs default to {DEFAULT_P1_SEARCH_POLICY}; restarts use their saved policy. "
            "archive preserves strategy-based search; candidate "
            "allocates evaluated candidate parents; candidate-ancestry discounts "
            "exploration surprise by a strategy's direct child count; "
            "candidate-ancestry-physics discounts a physics percentile instead; "
            "candidate-no-surprise disables surprise elicitation and selection. "
            "archive-no-ancestry disables the archive's child-count penalty."
        ),
    )
    parser.add_argument(
        "--alm-refine",
        choices=("on", "off"),
        default="on" if StrategyArchiveConfig.alm_refine_enabled else "off",
        help=(
            "Register the refine_with_alm_ngopt tool (on) or hide it entirely "
            "(off). 'off' is the clean control arm: the agent never sees the "
            "tool in its catalog and any call to it is rejected."
        ),
    )
    parser.add_argument(
        "--eval-probe",
        choices=("on", "off"),
        default="on" if StrategyArchiveConfig.eval_probe_enabled else "off",
        help=(
            "Register the evaluate_boundary probe tool (on) or hide it entirely "
            "(off). 'off' is the clean control arm: the agent never sees the "
            "tool in its catalog and any call to it is rejected."
        ),
    )
    parser.add_argument(
        "--prompt-strictness",
        choices=("strict", "relaxed"),
        default=StrategyArchiveConfig.prompt_strictness,
        help=(
            "Workflow/leaf-directive wording (P6). 'strict' (default) keeps the "
            "hard NFP contract and 'REQUIRED — execute every cycle' heading; "
            "'relaxed' frames the NFP target as a deviatable default and asks "
            "the leaf to flag deviations via a DEVIATION: done(reason) prefix."
        ),
    )
    parser.add_argument(
        "--eval-timeout-sec",
        type=_positive_float_arg,
        default=GovernorConfig.eval_timeout_sec,
        help="Seconds before cycle evaluation is timed out.",
    )
    parser.add_argument(
        "--allowed-field-periods",
        type=_parse_field_periods,
        help="Comma-separated field periods admitted for this experiment.",
    )
    parser.add_argument(
        "--qualified-design-inputs",
        action="store_true",
        help="Use only registered seeds and descendants derived inside this experiment.",
    )
    parser.add_argument(
        "--max-promoted-per-cycle",
        type=int,
        help="Maximum new designs across all tracks in this cycle.",
    )
    parser.add_argument(
        "--bounded-proposal-width", action="store_true", help=argparse.SUPPRESS
    )
    return parser


def _parse_field_periods(text: str) -> tuple[int, ...]:
    try:
        return field_period_domain([int(part) for part in text.split(",")])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _configure_logging(
    *,
    log_level: str,
    run_dir: Path,
    llm_log_mode: LlmLogMode,
) -> None:
    level = getattr(logging, log_level)
    formatter = logging.Formatter(_LOG_FORMAT)
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    for handler in list(root_logger.handlers):
        if getattr(handler, _HARNESS_LOG_HANDLER_ATTR, False):
            root_logger.removeHandler(handler)
            handler.close()

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    setattr(stream_handler, _HARNESS_LOG_HANDLER_ATTR, True)
    root_logger.addHandler(stream_handler)

    if llm_log_mode != "none":
        run_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(run_dir / "governor.log", encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        setattr(file_handler, _HARNESS_LOG_HANDLER_ATTR, True)
        root_logger.addHandler(file_handler)


def main(argv: list[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    llm_log_mode = cast(LlmLogMode, args.llm_log_mode)
    decision_reasoning_effort = cast(
        ReasoningEffort | None,
        args.decision_reasoning_effort,
    )

    _configure_logging(
        log_level=args.log_level,
        run_dir=args.run_dir,
        llm_log_mode=llm_log_mode,
    )
    workers = _resolve_worker_count(
        args.workers,
        parallel_lineages_k=args.parallel_lineages_k,
    )
    if (
        workers > 0
        and args.parallel_lineages_k > 1
        and workers < args.parallel_lineages_k
    ):
        parser.error(
            "--workers must be 0 or at least --parallel-lineages-k when "
            f"parallel lineage eval is enabled; got workers={workers}, "
            f"parallel-lineages-k={args.parallel_lineages_k}"
        )
    if args.p1_search_policy not in (None, "archive") and args.problem != "p1":
        parser.error("experimental --p1-search-policy arms require --problem p1")
    if (
        is_candidate_search_policy(args.p1_search_policy)
        and args.max_candidates_per_lineage == 0
    ):
        parser.error(
            "--p1-search-policy candidate arms require a positive candidate cap"
        )

    strategy_archive = StrategyArchiveConfig(
        prior_channel=args.prior_channel,
        parallel_lineages_k=args.parallel_lineages_k,
        max_candidates_per_cycle_per_lineage=(
            args.max_candidates_per_lineage
            if args.max_candidates_per_lineage is not None
            else StrategyArchiveConfig.max_candidates_per_cycle_per_lineage
        ),
        p1_search_policy=cast(P1SearchPolicy | None, args.p1_search_policy),
        leaf_timeout_sec=args.leaf_timeout_sec,
        llm_max_concurrency=args.llm_max_concurrency,
        alm_refine_enabled=(args.alm_refine == "on"),
        eval_probe_enabled=(args.eval_probe == "on"),
        prompt_strictness=args.prompt_strictness,
    )
    client = _rate_limit_decision_client(
        _build_decision_client(
            args.decision_client,
            model=args.decision_model,
            reasoning_effort=decision_reasoning_effort,
            decision_file=args.decision_file,
            llm_log_mode=llm_log_mode,
            run_dir=args.run_dir,
            activity_trace=args.activity_trace,
            read_timeout_sec=args.decision_read_timeout_sec,
        ),
        config=strategy_archive,
    )
    config = GovernorConfig(
        problem=args.problem,
        db_path=args.db_path,
        experiment_id=args.experiment_id,
        run_dir=args.run_dir,
        decision_client=client,
        sleep_sec=args.sleep_sec,
        workers=workers,
        max_cycles=args.max_cycles,
        reclaim_after_sec=args.reclaim_after_sec,
        eval_timeout_sec=args.eval_timeout_sec,
        llm_log_mode=llm_log_mode,
        activity_trace=args.activity_trace,
        prior_runs_glob=args.prior_runs_glob,
        strategy_archive=strategy_archive,
        graceful_drain=bool(args.graceful_drain),
        skip_preflight=bool(args.skip_preflight),
        compact_token_limit=args.compact_token_limit,
        compact_headroom_frac=args.compact_headroom_frac,
        max_turns=args.max_turns,
        single_lineage_candidate_cap=args.max_candidates_per_lineage,
        allowed_field_periods=args.allowed_field_periods,
        qualified_design_inputs=args.qualified_design_inputs,
        max_promoted_per_cycle=args.max_promoted_per_cycle,
        bounded_proposal_width=args.bounded_proposal_width,
    )

    try:
        run_governor(config)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    main()
