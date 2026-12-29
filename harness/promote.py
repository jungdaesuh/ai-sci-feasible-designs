"""Atomic all-or-none promotion of agent staging artefacts.

The agent's multi-turn cycle writes ``candidate_<n>.json`` files to
``RUN_DIR/cycle_<N>_staging/``. When the cycle ends, the governor must:

  1. Validate each candidate JSON using the shared boundary sanitizer
     and configured admission rules.
  2. Admission or shared budget controls reject invalid proposals
     individually. Legacy validation rejects the batch and preserves
     staging if any retained proposal is invalid.
  3. Enqueue eligible proposals within the caller's transaction and
     clean up staging after it commits.

This module owns the validate-then-promote contract. The actual
``enqueue_candidate`` call sits in :mod:`ai_scientist.p3_enqueue` and
runs inside the caller's open SQLite transaction so it remains
transactionally atomic with the rest of the cycle's DB writes.

Notes (``RUN_DIR/notes.md``) are NOT promoted here. They are an agent
scratchpad written directly to RUN_DIR by ``harness.tools._write_notes``
so they survive every cycle outcome (including all error paths and
zero-candidate cycles).

Strategy archive (Strategy Archive Plan W1B):

  * ``sweep_strategies`` parses ``staging/strategies/*.md`` after
    candidate validation succeeds. Malformed YAML on individual files
    is logged and skipped; valid files are inserted into the
    ``strategies`` + ``strategy_edges`` tables within the caller's
    transaction. Same-cycle atomicity: a strategy-sweep crash (other
    than a per-file YAML skip) rolls back candidate INSERTs too.
  * ``attribute_rewards`` counts one visit per ``operator_family`` (=
    strategy SHA) that emitted candidates this cycle. It writes the
    strategy-evidence record from the same candidate/metric rows:
    objective EMA, feasibility-distance EMA, feasible count, and
    cumulative per-constraint overshoot stats. Objective-less emissions
    leave ``reward_ema`` unchanged but still update feasibility evidence
    when workers measured a violation distance.
  * ``attribute_surprise`` (W2) is the async sibling of
    ``attribute_rewards``: it elicits the guide LLM's pre/post belief
    about each emitted strategy's feasible-candidate fraction, then
    updates ``surprise_ema`` via the same Welford-then-EMA helper.
    Surprise calls fire concurrently via ``asyncio.gather``; DB writes
    for each strategy's EMA happen sequentially after the gather to
    preserve SQLite WAL single-writer discipline.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import sqlite3
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypeVar

import yaml

from ai_scientist.memory import hash_payload
from ai_scientist.p3_enqueue import (
    enqueue_candidate,
    experiment_config,
    sanitize_candidate_boundary,
    sanitize_qualified_boundary,
    validate_field_periods,
    validate_qualified_design_ancestry,
)
from harness._archive.store import wrap_existing
from harness.archive_proxima import (
    compatible_strategy_sha,
    experiment_compatibility,
    strategy_archive_sha,
)
from harness.beliefs import GuideLLM, bayesian_surprise
from harness.canonicalize import canonicalize_boundary
from harness.proposal_helpers import read_candidate_parent_hashes
from harness.strategy_config import (
    EMA_ALPHA,
    KIND_CROSSOVER,
    KIND_MUTATE,
    KIND_NOVEL,
    PROVENANCE_AGENT,
    PROVENANCE_LIBRARY,
    SURPRISE_N_SAMPLES,
    LibraryLoadMode,
    StrategyKind,
)
from harness.strategy_evidence import (
    CycleCandidateMeasurement,
    StrategyCycleEvidence,
    collect_cycle_candidate_measurements,
    collect_cycle_strategy_evidence,
    experiment_evidence_problem,
    merge_constraint_overshoot_json,
)
from harness.types import (
    collect_candidate_json_files,
    collect_strategy_files,
    read_operator_family_sidecar,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LineageTrimCount:
    """Number of proposals removed to stay within the promotion budget."""

    lineage_id: int
    trimmed: int


def _total_trim_count(counts: tuple[LineageTrimCount, ...]) -> int:
    return sum(count.trimmed for count in counts)


def _lineage_trim_counts_json(counts: tuple[LineageTrimCount, ...]) -> str:
    return json.dumps(
        {str(count.lineage_id): count.trimmed for count in counts},
        sort_keys=True,
    )


class CandidateValidationError(Exception):
    """Raised when one or more staged candidate JSONs fail canonicalisation.

    Legacy parallel promotion trims before validation. Carry the trim counts
    so the governor can record them without rescanning staging.
    """

    def __init__(
        self,
        message: str,
        *,
        trim_count: int = 0,
        lineage_trim_counts: tuple[LineageTrimCount, ...] = (),
    ) -> None:
        super().__init__(message)
        self.trim_count = trim_count
        self.lineage_trim_counts = lineage_trim_counts

    @property
    def lineage_trim_counts_json(self) -> str:
        """JSON object mapping trimmed lineage IDs to dropped candidate counts."""
        return _lineage_trim_counts_json(self.lineage_trim_counts)


class FrontmatterError(ValueError):
    """Raised when a strategy ``.md`` file has malformed YAML frontmatter.

    Distinct from ``ValueError`` so ``sweep_strategies`` can catch
    parser failures without swallowing unrelated errors.
    """


@dataclass(frozen=True)
class PromotionResult:
    """What ``promote_atomic`` returns to the governor.

    ``staging_dir`` is the directory the caller MUST wipe via
    :func:`wipe_staging` *after* a successful ``conn.commit()`` — keeping
    it on disk until the cycle is durably recorded preserves forensic
    state if the commit (or any later step) fails. ``None`` only when
    promotion produced no work to clean up.
    """

    inserted_ids: tuple[int, ...]
    duplicate_count: int = 0
    staging_dir: Path | None = None
    sweep_inserted: tuple[str, ...] = ()
    sweep_skipped: tuple[tuple[str, str], ...] = ()
    invalid_count: int = 0
    trim_count: int = 0
    lineage_trim_counts: tuple[LineageTrimCount, ...] = ()

    @property
    def lineage_trim_counts_json(self) -> str:
        return _lineage_trim_counts_json(self.lineage_trim_counts)


@dataclass(frozen=True)
class SweepResult:
    """What ``sweep_strategies`` returns to the caller.

    ``inserted`` lists strategy SHAs newly added to the archive this
    sweep. ``skipped`` is a tuple of ``(filename, reason)`` for each
    ``.md`` that failed to parse (per-file YAML errors only — other
    exceptions propagate). Both are deterministic-ordered by filename.
    """

    inserted: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class MultiPromotionResult:
    """Promotion result for a union sweep across multiple staging dirs."""

    inserted_ids: tuple[int, ...]
    duplicate_count: int
    staging_dirs: tuple[Path, ...]
    sweep_inserted: tuple[str, ...]
    sweep_skipped: tuple[tuple[str, str], ...]
    trim_count: int = 0
    lineage_trim_counts: tuple[LineageTrimCount, ...] = ()
    invalid_count: int = 0

    @property
    def lineage_trim_counts_json(self) -> str:
        """JSON object mapping trimmed lineage IDs to dropped candidate counts."""
        return _lineage_trim_counts_json(self.lineage_trim_counts)


def _local_strategy_shas(staging_dirs: tuple[Path, ...]) -> frozenset[str]:
    shas: set[str] = set()
    for staging_dir in staging_dirs:
        for md_path in collect_strategy_files(staging_dir):
            shas.add(compute_strategy_sha(md_path.read_text(encoding="utf-8")))
    return frozenset(shas)


def _candidate_operator_family(
    candidate_path: Path,
    *,
    promote_strategies: bool,
    local_strategy_shas: frozenset[str],
) -> str:
    operator_family = read_operator_family_sidecar(candidate_path)
    if not promote_strategies and operator_family in local_strategy_shas:
        return ""
    return operator_family


@dataclass(frozen=True)
class _StagedCandidate:
    path: Path
    boundary: dict
    lineage_id: int
    parent_hashes: tuple[str, ...]


_Candidate = TypeVar("_Candidate")
_LineageGroup = tuple[int, Path | None]


def _allocate_candidates(
    entries: list[_Candidate],
    *,
    group_for: Callable[[_Candidate], _LineageGroup],
    try_candidate: Callable[[_Candidate, int], bool],
    cycle_id: int,
    max_promoted_per_cycle: int | None,
    max_candidates_per_lineage: int,
) -> tuple[LineageTrimCount, ...]:
    """Visit ranked entries until successful choices fill the active budgets."""
    if max_promoted_per_cycle is None and max_candidates_per_lineage <= 0:
        for index, entry in enumerate(entries):
            try_candidate(entry, index)
        return ()

    grouped: dict[_LineageGroup, deque[_Candidate]] = {}
    for entry in entries:
        grouped.setdefault(group_for(entry), deque()).append(entry)
    work = deque(grouped.items())
    if work and max_promoted_per_cycle is not None:
        work.rotate(-(cycle_id % len(work)))

    accepted = 0
    accepted_by_group: Counter[_LineageGroup] = Counter()
    index = 0
    while work and (
        max_promoted_per_cycle is None or accepted < max_promoted_per_cycle
    ):
        group, backlog = work.popleft()
        took_slot = try_candidate(backlog.popleft(), index)
        index += 1
        if took_slot:
            accepted += 1
            accepted_by_group[group] += 1
        if not backlog or (
            max_candidates_per_lineage > 0
            and accepted_by_group[group] == max_candidates_per_lineage
        ):
            continue
        if took_slot and max_promoted_per_cycle is not None:
            work.append((group, backlog))
        else:
            work.appendleft((group, backlog))

    trimmed_by_lineage: Counter[int] = Counter()
    for (lineage_id, _), backlog in grouped.items():
        if backlog:
            trimmed_by_lineage[lineage_id] += len(backlog)
    return tuple(
        LineageTrimCount(lineage_id=lineage_id, trimmed=trimmed)
        for lineage_id, trimmed in sorted(trimmed_by_lineage.items())
    )


def _enqueue_promoted_boundaries(
    conn: sqlite3.Connection,
    *,
    entries: list[_StagedCandidate],
    run_dir: Path,
    experiment_id: int,
    problem: str,
    cycle_id: int,
    model: str,
    promote_strategies: bool,
    local_strategy_shas: frozenset[str],
    max_promoted_per_cycle: int | None,
    max_candidates_per_lineage: int = 0,
) -> tuple[list[int], int, tuple[LineageTrimCount, ...]]:
    """Queue in staging order or allocate a shared cap one lineage at a time."""
    inserted_ids: list[int] = []
    duplicate_count = 0

    def enqueue(candidate: _StagedCandidate, index: int) -> bool:
        nonlocal duplicate_count
        record = enqueue_candidate(
            conn,
            experiment_id=experiment_id,
            problem=problem,
            run_dir=run_dir,
            batch_id=cycle_id,
            boundary=candidate.boundary,
            seed=cycle_id * 1_000 + index,
            move_family="harness_gen",
            parents=list(candidate.parent_hashes),
            knobs={"cycle": cycle_id, "index": index},
            novelty_score=None,
            operator_family=_candidate_operator_family(
                candidate.path,
                promote_strategies=promote_strategies,
                local_strategy_shas=local_strategy_shas,
            ),
            model_route=f"harness/{model}/{cycle_id}",
            cycle_id=cycle_id,
            lineage_id=candidate.lineage_id,
        )
        if record is None:
            duplicate_count += 1
            return False
        inserted_ids.append(record.candidate_id)
        return True

    trims = _allocate_candidates(
        entries,
        group_for=lambda candidate: (candidate.lineage_id, None),
        try_candidate=enqueue,
        cycle_id=cycle_id,
        max_promoted_per_cycle=max_promoted_per_cycle,
        max_candidates_per_lineage=max_candidates_per_lineage,
    )
    return inserted_ids, duplicate_count, trims


def _sweep_staging_strategies(
    conn: sqlite3.Connection,
    staging_dirs: tuple[Path, ...],
    experiment_id: int,
    *,
    promote_strategies: bool,
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    if not promote_strategies:
        return (), ()
    inserted: list[str] = []
    skipped: list[tuple[str, str]] = []
    for staging_dir in staging_dirs:
        sweep = sweep_strategies(conn, staging_dir, experiment_id)
        inserted.extend(sweep.inserted)
        skipped.extend(sweep.skipped)
    return tuple(inserted), tuple(skipped)


def _read_candidate(
    path: Path,
    *,
    allowed_field_periods: tuple[int, ...] | None,
    qualified_design_inputs: bool = False,
) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise CandidateValidationError(
            f"{path.name}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise CandidateValidationError(f"{path.name}: not a JSON object")
    try:
        validate_field_periods(raw, allowed_field_periods)
        if qualified_design_inputs:
            return sanitize_qualified_boundary(raw)
        return sanitize_candidate_boundary(canonicalize_boundary(raw))
    except (ValueError, TypeError, IndexError, OverflowError) as exc:
        raise CandidateValidationError(
            f"{path.name}: boundary validation failed: {exc}"
        ) from exc


def _claimed_parents(
    conn: sqlite3.Connection,
    path: Path,
    *,
    experiment_id: int,
    problem: str,
    qualified_config: dict | None,
) -> tuple[str, ...]:
    try:
        parents = read_candidate_parent_hashes(path)
        if qualified_config is not None:
            if not parents:
                raise ValueError("Qualified proposal must declare a design parent.")
            validate_qualified_design_ancestry(
                conn,
                experiment_id=experiment_id,
                problem=problem,
                parent_hashes=parents,
                config=qualified_config,
            )
    except (OSError, ValueError, RecursionError, TypeError, OverflowError) as exc:
        raise CandidateValidationError(f"{path.name}: {exc}") from exc
    # Legacy queue rows use [] for both unrecorded ancestry and no parents.
    return parents or ()


def _read_staged_candidate(
    conn: sqlite3.Connection,
    entry: tuple[int, Path],
    *,
    experiment_id: int,
    problem: str,
    allowed_field_periods: tuple[int, ...] | None,
    qualified_config: dict | None,
) -> _StagedCandidate:
    lineage_id, path = entry
    boundary = _read_candidate(
        path,
        allowed_field_periods=allowed_field_periods,
        qualified_design_inputs=qualified_config is not None,
    )
    parents = _claimed_parents(
        conn,
        path,
        experiment_id=experiment_id,
        problem=problem,
        qualified_config=qualified_config,
    )
    return _StagedCandidate(path, boundary, lineage_id, parents)


def _eligible_staged_candidates(
    conn: sqlite3.Connection,
    entries: list[tuple[int, Path]],
    *,
    experiment_id: int,
    problem: str,
    allowed_field_periods: tuple[int, ...] | None,
    qualified_design_inputs: bool,
    skip_invalid: bool,
) -> tuple[list[_StagedCandidate], int]:
    qualified_config = (
        experiment_config(conn, experiment_id) if qualified_design_inputs else None
    )
    candidates: list[_StagedCandidate] = []
    failures: list[str] = []
    for entry in entries:
        try:
            candidate = _read_staged_candidate(
                conn,
                entry,
                experiment_id=experiment_id,
                problem=problem,
                allowed_field_periods=allowed_field_periods,
                qualified_config=qualified_config,
            )
        except CandidateValidationError as exc:
            lineage_id, path = entry
            failures.append(f"lineage {lineage_id}: {exc}")
            if skip_invalid:
                log.warning("Promotion rejected %s/%s", path.parent.name, exc)
            continue
        candidates.append(candidate)
    if failures and not skip_invalid:
        raise CandidateValidationError("; ".join(failures))
    return candidates, len(failures)


def promote_atomic(
    *,
    conn: sqlite3.Connection,
    staging_dir: Path,
    run_dir: Path,
    experiment_id: int,
    problem: str,
    cycle_id: int,
    model: str,
    promote_strategies: bool = True,
    sweep: bool | None = None,
    allowed_field_periods: tuple[int, ...] | None = None,
    qualified_design_inputs: bool = False,
    max_promoted_per_cycle: int | None = None,
    max_candidates_per_lineage: int = 0,
) -> PromotionResult:
    """Validate then atomically promote staged candidates.

    Workflow:
      * Validate every ``candidate_<n>.json`` in ``staging_dir`` first.
      * Without admission or budget controls, if any fail, raise
        :class:`CandidateValidationError` (caller logs
        and records ``error_type="candidate_validation_failed"``; staging
        stays in place for debugging).
      * With admission or budget controls, reject each invalid proposal
        and apply the budget to unique eligible proposals.
      * A nonzero ``max_candidates_per_lineage`` selects numeric ordering,
        matching multi promotion; positive values cap unique insertions.
      * Enqueue accepted boundaries inside the caller's transaction.
        ``operator_family`` is read from each candidate's sidecar file
        (``candidate_<n>.operator_family``); missing sidecar yields an
        empty string (untagged, backwards-compatible).
      * ``promote_strategies`` controls sidecar tagging (strip local SHAs
        when False). Sweeping markdown into the archive is a separate
        switch: ``sweep`` defaults to ``promote_strategies`` so tests and
        archive-on runs still sweep in-transaction; the governor passes
        ``sweep=False`` when the archive is off so tagging can stay on
        without inserting strategy rows.
      * **Staging dir is preserved.** The caller MUST invoke
        :func:`wipe_staging` on ``PromotionResult.staging_dir`` *after* a
        successful ``conn.commit()`` so an interrupted commit (lock,
        disk-full, IO error) leaves staging on disk for recovery instead
        of losing the only forensic record of what the agent emitted.

    Notes (``RUN_DIR/notes.md``) are persisted by
    ``harness.tools._write_notes`` directly to RUN_DIR and are not
    handled here.
    """
    result = _promote_staging(
        conn=conn,
        run_dir=run_dir,
        ordered_leaf_dirs=((0, staging_dir),),
        experiment_id=experiment_id,
        problem=problem,
        cycle_id=cycle_id,
        model=model,
        promote_strategies=promote_strategies,
        sweep=sweep,
        allowed_field_periods=allowed_field_periods,
        qualified_design_inputs=qualified_design_inputs,
        max_promoted_per_cycle=max_promoted_per_cycle,
        max_candidates_per_lineage=max_candidates_per_lineage,
        legacy_filename_order=not max_candidates_per_lineage,
    )
    log.info(
        "promote_atomic: cycle=%d enqueued=%d duplicates=%d "
        "invalid=%d trimmed=%d strategies_inserted=%d strategies_skipped=%d "
        "(staging preserved for caller to wipe after commit)",
        cycle_id,
        len(result.inserted_ids),
        result.duplicate_count,
        result.invalid_count,
        result.trim_count,
        len(result.sweep_inserted),
        len(result.sweep_skipped),
    )
    return PromotionResult(
        inserted_ids=result.inserted_ids,
        duplicate_count=result.duplicate_count,
        staging_dir=staging_dir,
        sweep_inserted=result.sweep_inserted,
        sweep_skipped=result.sweep_skipped,
        invalid_count=result.invalid_count,
        trim_count=result.trim_count,
        lineage_trim_counts=result.lineage_trim_counts,
    )


def _ordered_lineage_staging_dirs(
    staging_dirs: list[Path],
    *,
    lineage_ids_by_staging_dir: dict[Path, int] | None,
) -> tuple[tuple[int, Path], ...]:
    lineage_ids = lineage_ids_by_staging_dir or {}
    return tuple(
        sorted(
            (
                (int(lineage_ids.get(staging_dir, 0)), staging_dir)
                for staging_dir in staging_dirs
            ),
            key=lambda item: (item[0], item[1]),
        )
    )


def _validate_legacy_capped_candidates(
    conn: sqlite3.Connection,
    entries: list[tuple[int, Path]],
    *,
    experiment_id: int,
    problem: str,
    cycle_id: int,
    max_candidates_per_lineage: int,
) -> tuple[list[_StagedCandidate], tuple[LineageTrimCount, ...]]:
    """Plan enough unique attempts without validating files beyond filled caps.

    The legacy batch still fails atomically when a required file is invalid.
    Reserve that file's slot for trim accounting, without enqueueing anything.
    """
    candidates: list[_StagedCandidate] = []
    failures: list[str] = []
    seen: set[str] = set()

    def plan(entry: tuple[int, Path], _index: int) -> bool:
        try:
            candidate = _read_staged_candidate(
                conn,
                entry,
                experiment_id=experiment_id,
                problem=problem,
                allowed_field_periods=None,
                qualified_config=None,
            )
        except CandidateValidationError as exc:
            failures.append(f"lineage {entry[0]}: {exc}")
            return True
        candidates.append(candidate)
        digest = hash_payload(candidate.boundary)
        if digest in seen:
            return False
        seen.add(digest)
        return (
            conn.execute(
                "SELECT 1 FROM candidates WHERE experiment_id = ? AND design_hash = ? LIMIT 1",
                (experiment_id, digest),
            ).fetchone()
            is None
        )

    trims = _allocate_candidates(
        entries,
        group_for=lambda entry: (entry[0], entry[1].parent),
        try_candidate=plan,
        cycle_id=cycle_id,
        max_promoted_per_cycle=None,
        max_candidates_per_lineage=max_candidates_per_lineage,
    )
    if failures:
        raise CandidateValidationError(
            "; ".join(failures),
            trim_count=_total_trim_count(trims),
            lineage_trim_counts=trims,
        )
    return candidates, trims


def promote_atomic_multi(
    *,
    conn: sqlite3.Connection,
    run_dir: Path,
    staging_dirs: list[Path],
    lineage_ids_by_staging_dir: dict[Path, int] | None = None,
    max_candidates_per_lineage: int = 0,
    experiment_id: int,
    problem: str,
    cycle_id: int,
    model: str,
    promote_strategies: bool = True,
    sweep: bool | None = None,
    allowed_field_periods: tuple[int, ...] | None = None,
    qualified_design_inputs: bool = False,
    max_promoted_per_cycle: int | None = None,
) -> MultiPromotionResult:
    """Validate and promote the union of K leaf staging directories.

    The caller owns the transaction and wipes ``staging_dirs`` only after its
    commit succeeds. Caps count unique insertions. Admission or shared budget
    controls reject invalid proposals individually. The shared cap rotates
    first pick by cycle.
    """
    result = _promote_staging(
        conn=conn,
        run_dir=run_dir,
        ordered_leaf_dirs=_ordered_lineage_staging_dirs(
            staging_dirs, lineage_ids_by_staging_dir=lineage_ids_by_staging_dir
        ),
        experiment_id=experiment_id,
        problem=problem,
        cycle_id=cycle_id,
        model=model,
        promote_strategies=promote_strategies,
        sweep=sweep,
        allowed_field_periods=allowed_field_periods,
        qualified_design_inputs=qualified_design_inputs,
        max_promoted_per_cycle=max_promoted_per_cycle,
        max_candidates_per_lineage=max_candidates_per_lineage,
    )
    log.info(
        "promote_atomic_multi: cycle=%d staging_dirs=%d enqueued=%d duplicates=%d "
        "invalid=%d trimmed=%d strategies_inserted=%d strategies_skipped=%d",
        cycle_id,
        len(result.staging_dirs),
        len(result.inserted_ids),
        result.duplicate_count,
        result.invalid_count,
        result.trim_count,
        len(result.sweep_inserted),
        len(result.sweep_skipped),
    )
    return result


def _promote_staging(
    *,
    conn: sqlite3.Connection,
    run_dir: Path,
    ordered_leaf_dirs: tuple[tuple[int, Path], ...],
    experiment_id: int,
    problem: str,
    cycle_id: int,
    model: str,
    promote_strategies: bool,
    sweep: bool | None,
    allowed_field_periods: tuple[int, ...] | None,
    qualified_design_inputs: bool,
    max_promoted_per_cycle: int | None,
    max_candidates_per_lineage: int = 0,
    legacy_filename_order: bool = False,
) -> MultiPromotionResult:
    """Validate and publish ordered staging leaves in the caller's transaction.

    Only the legacy single-directory path uses lexicographic candidate order;
    admission controls use numeric priority and reject invalid files individually.
    """
    ordered_staging_dirs = tuple(path for _lineage_id, path in ordered_leaf_dirs)
    skip_invalid = (
        allowed_field_periods is not None
        or qualified_design_inputs
        or max_promoted_per_cycle is not None
    )
    candidate_entries = [
        (lineage_id, path)
        for lineage_id, staging_dir in ordered_leaf_dirs
        for path in collect_candidate_json_files(
            staging_dir, by_index=skip_invalid or not legacy_filename_order
        )
    ]
    lineage_trim_counts: tuple[LineageTrimCount, ...] = ()
    invalid_count = 0
    if max_candidates_per_lineage > 0 and not skip_invalid:
        candidates, lineage_trim_counts = _validate_legacy_capped_candidates(
            conn,
            candidate_entries,
            experiment_id=experiment_id,
            problem=problem,
            cycle_id=cycle_id,
            max_candidates_per_lineage=max_candidates_per_lineage,
        )
    else:
        candidates, invalid_count = _eligible_staged_candidates(
            conn,
            candidate_entries,
            experiment_id=experiment_id,
            problem=problem,
            allowed_field_periods=allowed_field_periods,
            qualified_design_inputs=qualified_design_inputs,
            skip_invalid=skip_invalid,
        )
    local_strategy_shas = _local_strategy_shas(ordered_staging_dirs)
    inserted_ids, duplicate_count, shared_cap_trims = _enqueue_promoted_boundaries(
        conn,
        entries=candidates,
        run_dir=run_dir,
        experiment_id=experiment_id,
        problem=problem,
        cycle_id=cycle_id,
        model=model,
        promote_strategies=promote_strategies,
        local_strategy_shas=local_strategy_shas,
        max_promoted_per_cycle=max_promoted_per_cycle,
        max_candidates_per_lineage=max_candidates_per_lineage if skip_invalid else 0,
    )
    lineage_trim_counts += shared_cap_trims
    sweep_inserted, sweep_skipped = _sweep_staging_strategies(
        conn,
        ordered_staging_dirs,
        experiment_id,
        promote_strategies=promote_strategies if sweep is None else sweep,
    )

    return MultiPromotionResult(
        inserted_ids=tuple(inserted_ids),
        duplicate_count=duplicate_count,
        staging_dirs=ordered_staging_dirs,
        sweep_inserted=sweep_inserted,
        sweep_skipped=sweep_skipped,
        trim_count=_total_trim_count(lineage_trim_counts),
        lineage_trim_counts=lineage_trim_counts,
        invalid_count=invalid_count,
    )


def mirror_strategies_to_run_dir(staging_dir: Path, run_dir: Path) -> tuple[str, ...]:
    """Copy ``staging_dir/strategies/<sha>.md`` into ``run_dir/strategies/``.

    The Bayesian-surprise pipeline (:func:`_load_strategy_md`) reads
    rationale text from ``run_dir/strategies/<sha>.md`` when scoring
    each cycle's strategies. Sandbox writes the rationale into the
    per-cycle staging dir, which is wiped after a successful commit;
    without this mirror step the surprise pipeline would fall back to
    the one-line ``strategies.summary`` for every agent-authored
    strategy as soon as the cycle that emitted it ended.

    Idempotent: overwrites any pre-existing ``run_dir/strategies/<sha>.md``
    (content is deterministic given the SHA — re-write yields identical
    bytes). Returns the tuple of filenames mirrored in deterministic order.
    Safe to call before :func:`wipe_staging` even on cycles with no
    strategy files (returns an empty tuple).
    """
    strategies_src = staging_dir / "strategies"
    if not strategies_src.is_dir():
        return ()
    target_dir = run_dir / "strategies"
    target_dir.mkdir(parents=True, exist_ok=True)
    mirrored: list[str] = []
    for md_path in sorted(strategies_src.glob("*.md")):
        shutil.copy2(md_path, target_dir / md_path.name)
        mirrored.append(md_path.name)
    return tuple(mirrored)


def wipe_staging(staging_dir: Path) -> None:
    """Recursively remove ``staging_dir`` contents then the dir itself.

    Idempotent — safe to call when the directory is already missing.
    Call **only after** the cycle's transaction is durably committed,
    otherwise commit failure leaves an unrecoverable filesystem state
    (orphan ``candidates/`` JSONs without DB rows, no staging to retry
    from).
    """
    if not staging_dir.exists():
        return
    for child in sorted(staging_dir.rglob("*"), reverse=True):
        if child.is_file() or child.is_symlink():
            child.unlink(missing_ok=True)
        elif child.is_dir():
            child.rmdir()
    staging_dir.rmdir()


# ---------------------------------------------------------------------------
# Strategy archive — sweep + reward attribution (W1B).
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def compute_strategy_sha(md_text: str) -> str:
    """12-char SHA-256 prefix of the full markdown file (frontmatter + body).

    Content-only hashing means the SHA is deterministic given the file
    contents alone — no path salt — so the harness can re-key any
    agent-emitted ``strategies/<stem>.md`` into ``strategies/<sha>.md``
    after the sandbox returns and the sidecar attribution still resolves
    to the same row. Including the YAML frontmatter in the hash means
    edits to ``parents:`` produce a new SHA (so DAG edits never silently
    overwrite history).

    Archive ingestion resolves this text identity to a compatible solver's row.
    Identical text under different solver revisions has independent evidence.
    """
    return hashlib.sha256(md_text.encode("utf-8")).hexdigest()[:12]


def infer_kind(parents: list[str]) -> StrategyKind:
    """Derive ``kind`` from ``parents`` length for agent-authored entries.

    ``library`` and ``transferred`` entries supply ``kind`` explicitly in
    the frontmatter; this fallback only triggers when the agent omits
    the field.
    """
    if not parents:
        return KIND_NOVEL
    if len(parents) == 1:
        return KIND_MUTATE
    return KIND_CROSSOVER


def parse_yaml_frontmatter(md_text: str) -> tuple[dict, str]:
    """Split a markdown string into (frontmatter dict, body string).

    Contract per Strategy Archive Plan §5: the input MUST start with a
    fenced YAML block delimited by ``---\\n``::

        ---
        summary: "..."
        parents: [...]
        kind: "..."         # optional
        ---
        <body>

    Raises :class:`FrontmatterError` on:
      * missing opening fence
      * missing closing fence
      * unparseable YAML
      * frontmatter that is not a mapping
      * missing required ``summary`` key
    """
    if not md_text.startswith("---\n"):
        raise FrontmatterError("missing opening '---' fence")

    end_marker = md_text.find("\n---\n", 4)
    if end_marker < 0:
        raise FrontmatterError("missing closing '---' fence")

    yaml_text = md_text[4:end_marker]
    body = md_text[end_marker + len("\n---\n") :]

    try:
        frontmatter = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise FrontmatterError(f"YAML parse error: {exc}") from exc

    if not isinstance(frontmatter, dict):
        raise FrontmatterError(
            f"frontmatter must be a YAML mapping, got {type(frontmatter).__name__}"
        )

    if "summary" not in frontmatter or not isinstance(frontmatter["summary"], str):
        raise FrontmatterError("frontmatter missing required string 'summary'")

    return frontmatter, body


def _coerce_parents(value: Any) -> list[str]:
    """Coerce a parents YAML value into a list of SHA strings.

    The contract is ``parents: ["sha1", "sha2"]`` or ``parents: []`` or
    omitted (treated as empty). Anything else is a frontmatter error.
    """
    if value is None:
        return []
    if not isinstance(value, list):
        raise FrontmatterError(f"'parents' must be a list, got {type(value).__name__}")
    parents: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise FrontmatterError(
                f"'parents' items must be strings, got {type(item).__name__}"
            )
        parents.append(item)
    return parents


def _resolve_compatible_parents(
    conn: sqlite3.Connection,
    parents: list[str],
    compat_key: str,
    earlier_declarations: dict[str, str] | None = None,
) -> list[str]:
    resolved: list[str] = []
    earlier = earlier_declarations or {}
    for parent in parents:
        compatible = earlier.get(parent) or compatible_strategy_sha(
            conn, parent, compat_key
        )
        if compatible is None:
            raise FrontmatterError(f"parent sha not in compatible archive: {parent}")
        resolved.append(compatible)
    return resolved


def admit_strategy_declaration(
    conn: sqlite3.Connection,
    markdown: str,
    compat_key: str,
    *,
    earlier_declarations: dict[str, str] | None = None,
) -> tuple[dict, list[str]]:
    """Parse a declaration and resolve parents in the compatible archive.

    A read-only batch may supply earlier admitted content/archive identities;
    callers retain filename ordering and publish only after admission succeeds.
    """
    frontmatter, _ = parse_yaml_frontmatter(markdown)
    parents = _coerce_parents(frontmatter.get("parents"))
    return frontmatter, _resolve_compatible_parents(
        conn, parents, compat_key, earlier_declarations
    )


def _insert_strategy_row(
    conn: sqlite3.Connection,
    *,
    sha: str,
    content_sha: str,
    experiment_id: int,
    summary: str,
    kind: str,
    parents: list[str],
    provenance: str,
) -> bool:
    """Atomically insert one strategy row + its parent edges.

    Returns True on a fresh insert, False when the row was already
    present (PK conflict masked by ``INSERT OR IGNORE``). Edge inserts
    only run on fresh inserts — the parent rows must already exist
    (FK enforced under PRAGMA foreign_keys=ON).
    """
    cursor = conn.execute(
        """
        INSERT OR IGNORE INTO strategies
            (sha, content_sha, experiment_id, summary, kind, provenance,
             reward_ema, surprise_ema, visits, created_at)
        VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, 0, ?)
        """,
        (
            sha,
            content_sha,
            int(experiment_id),
            summary,
            kind,
            provenance,
            utc_now_iso(),
        ),
    )
    if cursor.rowcount == 0:
        return False
    for parent_sha in parents:
        conn.execute(
            "INSERT OR IGNORE INTO strategy_edges (parent_sha, child_sha) "
            "VALUES (?, ?)",
            (parent_sha, sha),
        )
    return True


def _resolve_kind(frontmatter: dict, parents: list[str]) -> str:
    """Explicit ``kind:`` from frontmatter, else inferred from parents length."""
    explicit_kind = frontmatter.get("kind")
    if isinstance(explicit_kind, str) and explicit_kind:
        return explicit_kind
    return infer_kind(parents)


def sweep_strategies(
    conn: sqlite3.Connection,
    staging_dir: Path,
    experiment_id: int,
) -> SweepResult:
    """Parse ``staging/strategies/*.md`` and INSERT rows + edges.

    Runs in the caller's open transaction (same atomicity boundary as
    ``promote_atomic``). Per-file YAML errors are caught, logged at
    INFO, and recorded in ``SweepResult.skipped``; all other errors
    propagate to the caller, which rolls back the cycle.

    Idempotent: a SHA already present in the ``strategies`` table is
    silently skipped (not counted as either inserted or skipped — the
    archive already has it).
    """
    strategies_dir = staging_dir / "strategies"
    if not strategies_dir.is_dir():
        return SweepResult(inserted=(), skipped=())

    inserted: list[str] = []
    skipped: list[tuple[str, str]] = []

    for md_path in sorted(strategies_dir.glob("*.md")):
        try:
            md_text = md_path.read_text(encoding="utf-8")
            compat_key = experiment_compatibility(conn, experiment_id)
            frontmatter, parents = admit_strategy_declaration(conn, md_text, compat_key)
        except OSError as exc:
            log.info(
                "sweep_strategies: skipping %s — unreadable: %s",
                md_path.name,
                exc,
            )
            skipped.append((md_path.name, f"frontmatter: unreadable file: {exc}"))
            continue
        except FrontmatterError as exc:
            log.info(
                "sweep_strategies: skipping %s — frontmatter error: %s",
                md_path.name,
                exc,
            )
            skipped.append((md_path.name, f"frontmatter: {exc}"))
            continue

        content_sha = compute_strategy_sha(md_text)
        sha = strategy_archive_sha(conn, content_sha, compat_key)

        fresh = _insert_strategy_row(
            conn,
            sha=sha,
            content_sha=content_sha,
            experiment_id=experiment_id,
            summary=str(frontmatter["summary"]),
            kind=_resolve_kind(frontmatter, parents),
            parents=parents,
            provenance=PROVENANCE_AGENT,
        )
        if fresh:
            inserted.append(sha)

    if inserted or skipped:
        log.info(
            "sweep_strategies: inserted=%d skipped=%d",
            len(inserted),
            len(skipped),
        )
    return SweepResult(inserted=tuple(inserted), skipped=tuple(skipped))


def publish_library_references(
    repo_root: Path, run_dir: Path, mode: LibraryLoadMode
) -> None:
    """Publish complete Markdown copies without replacing existing run snapshots.

    Missing/off libraries are optional. Source and destination symlink escapes
    are excluded; archive ingestion remains a separate, mode-gated operation.
    """
    if mode == "off":
        return
    library_root = repo_root.resolve() / "strategies" / "library"
    if not library_root.is_dir() or library_root.resolve() != library_root:
        return
    run_root = run_dir.resolve()
    for source in sorted(library_root.rglob("*.md")):
        if (
            source.is_symlink()
            or not source.is_file()
            or not source.resolve().is_relative_to(library_root)
        ):
            continue
        destination = (
            run_root / "strategies" / "library" / source.relative_to(library_root)
        )
        if (
            destination.exists()
            or destination.is_symlink()
            or not destination.resolve().is_relative_to(run_root)
        ):
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="wb", dir=destination.parent) as snapshot:
            snapshot.write(source.read_bytes())
            snapshot.flush()
            try:
                os.link(snapshot.name, destination)
            except FileExistsError:
                # A concurrently published snapshot remains the run's reference.
                continue


def maybe_load_library(
    conn: sqlite3.Connection,
    experiment_id: int,
    mode: LibraryLoadMode,
    repo_root: Path,
) -> tuple[str, ...]:
    """Conditionally ingest ``strategies/library/**/*.md`` into the archive.

    Implements Strategy Archive Plan §6.9(b). Only ``mode="active"``
    causes the library to land in the active archive — the default
    ``"reference_only"`` mode does not ingest archive rows. Reference-file
    access is prepared separately by :func:`publish_library_references`.

    Skips ``INDEX.md`` at every directory level. Each library entry is
    inserted with ``provenance='hand_authored'`` so the agent can
    distinguish them in queries. Returns the tuple of newly-inserted
    SHAs (idempotent — re-runs return an empty tuple). Does NOT commit;
    caller owns the transaction boundary.
    """
    if mode != "active":
        return ()
    library_root = repo_root / "strategies" / "library"
    if not library_root.is_dir():
        return ()
    inserted: list[str] = []
    for md_path in sorted(library_root.rglob("*.md")):
        if md_path.name == "INDEX.md":
            continue
        md_text = md_path.read_text(encoding="utf-8")
        frontmatter, _body = parse_yaml_frontmatter(md_text)
        parents = _coerce_parents(frontmatter.get("parents"))
        content_sha = compute_strategy_sha(md_text)
        compat_key = experiment_compatibility(conn, experiment_id)
        sha = strategy_archive_sha(conn, content_sha, compat_key)
        parents = _resolve_compatible_parents(conn, parents, compat_key)
        fresh = _insert_strategy_row(
            conn,
            sha=sha,
            content_sha=content_sha,
            experiment_id=int(experiment_id),
            summary=str(frontmatter["summary"]),
            kind=_resolve_kind(frontmatter, parents),
            parents=parents,
            provenance=PROVENANCE_LIBRARY,
        )
        if fresh:
            inserted.append(sha)
    if inserted:
        log.info("maybe_load_library: ingested %d library entry/ies", len(inserted))
    return tuple(inserted)


def attribute_rewards(
    conn: sqlite3.Connection,
    cycle_id: int,
    experiment_id: int,
    *,
    problem: str | None = None,
) -> None:
    """Update strategy evidence for strategies emitted this cycle.

    Per strategy, count one visit when at least one tagged candidate has a
    measured result this cycle. From the same candidate/metric rows,
    record objective EMA, feasibility-distance EMA, feasible count, and
    cumulative per-constraint positive overshoot stats. This keeps the archive's
    learning signal constrained-optimization aware without introducing a second
    metrics parser in selection or observation.

    Scoping uses ``candidates.cycle_id`` (M4 fix). The original
    ``seed BETWEEN cycle_id*1000 AND cycle_id*1000 + 999`` window
    aliased across cycles once a single cycle emitted more than 1000
    candidates (25 turns × the former MAX_CANDIDATES=128 allowed 3200
    per cycle), polluting the next cycle's reward attribution with the
    overflow from the previous one. The explicit ``cycle_id`` column
    eliminates the aliasing entirely; legacy rows pre-M4 have
    ``cycle_id IS NULL`` and are excluded from attribution (they
    pre-date strategy authorship anyway).

    Untagged candidates (``operator_family = ''``) do not contribute.
    Evaluated failures increment ``visits`` while pending candidates do not.
    Objective-less results leave ``reward_ema`` as-is until a real objective exists.

    Does NOT commit — caller controls the transaction boundary.
    """
    # Staging tags identify text; archive keys also distinguish solver revisions.
    # Unknown or incompatible tags remain untagged rather than acquiring evidence.
    problem = experiment_evidence_problem(conn, experiment_id, problem=problem)
    if problem is None:
        return
    compat_key = experiment_compatibility(conn, experiment_id)
    tags = conn.execute(
        """
        SELECT DISTINCT operator_family FROM candidates
        WHERE experiment_id = ?
          AND cycle_id = ? AND problem = ?
          AND operator_family != ''
        """,
        (int(experiment_id), int(cycle_id), problem),
    ).fetchall()
    for row in tags:
        tag = str(row[0])
        resolved = compatible_strategy_sha(conn, tag, compat_key) or ""
        if tag != resolved:
            conn.execute(
                """UPDATE candidates SET operator_family = ?
                WHERE experiment_id = ? AND cycle_id = ?
                  AND problem = ? AND operator_family = ?""",
                (resolved, experiment_id, cycle_id, problem, tag),
            )
    strategy_evidence = collect_cycle_strategy_evidence(
        conn,
        experiment_id=experiment_id,
        cycle_id=cycle_id,
        problem=problem,
    )
    updated_count = 0
    null_reward_count = 0
    feasibility_updated_count = 0
    for evidence in strategy_evidence:
        if evidence.best_objective is None:
            _increment_strategy_visit(conn, evidence.sha)
            null_reward_count += 1
        else:
            _update_running_mean(
                conn,
                table="strategies",
                col="reward_ema",
                sha=evidence.sha,
                new_value=evidence.best_objective,
                alpha=EMA_ALPHA,
                visits_increment=1,
            )
            updated_count += 1
        if evidence.best_feasibility_distance is not None:
            _update_running_mean(
                conn,
                table="strategies",
                col="feasibility_distance_ema",
                sha=evidence.sha,
                new_value=evidence.best_feasibility_distance,
                alpha=EMA_ALPHA,
                visits_increment=0,
                bump_summary=False,
            )
            feasibility_updated_count += 1
        _update_strategy_evidence(conn, evidence)
    log.info(
        "attribute_rewards: cycle=%d visited=%d updated=%d "
        "feasibility_updated=%d null_reward=%d strategies",
        cycle_id,
        len(strategy_evidence),
        updated_count,
        feasibility_updated_count,
        null_reward_count,
    )


def _update_strategy_evidence(
    conn: sqlite3.Connection,
    evidence: StrategyCycleEvidence,
) -> None:
    store = wrap_existing(conn)
    node = store.get_node(evidence.sha)
    if node is None:
        raise ValueError(f"strategies row {evidence.sha!r} not found")
    merged_overshoots = merge_constraint_overshoot_json(
        node.constraint_overshoot_json,
        evidence.constraint_overshoots,
    )
    store.put_node(
        replace(
            node,
            feasible_count=node.feasible_count + int(evidence.feasible_count),
            constraint_overshoot_json=merged_overshoots,
        )
    )


def _sign(value: float) -> int:
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def _iota_band(iota_edge: float) -> str:
    if iota_edge < 0.15:
        return "lt_0p15"
    if iota_edge < 0.20:
        return "0p15_0p20"
    if iota_edge < 0.30:
        return "0p20_0p30"
    return "gte_0p30"


def _aspect_band(aspect_ratio: float) -> str:
    if aspect_ratio < 7.0:
        return "lt_7p0"
    if aspect_ratio < 10.0:
        return "7p0_10p0"
    return "gte_10p0"


def _elongation_band(max_elongation: float) -> str:
    if max_elongation < 2.5:
        return "lt_2p5"
    if max_elongation < 4.0:
        return "2p5_4p0"
    return "gte_4p0"


def _build_behavior_descriptor(params: dict, metrics: dict) -> dict[str, int | str]:
    """Build the Strategy Archive behavior descriptor from evaluated metrics."""
    return {
        "nfp": int(params["n_field_periods"]),
        "aspect_band": _aspect_band(float(metrics["aspect_ratio"])),
        "triangularity_sign": _sign(float(metrics["average_triangularity"])),
        "iota_band": _iota_band(float(metrics["iota_edge"])),
        "elongation_band": _elongation_band(float(metrics["max_elongation"])),
    }


_BEHAVIOR_DESCRIPTOR_KEYS = frozenset(
    {"nfp", "aspect_band", "triangularity_sign", "iota_band", "elongation_band"}
)


def _behavior_descriptor_is_current(descriptor_json: str | None) -> bool:
    if descriptor_json is None:
        return False
    descriptor = json.loads(descriptor_json)
    return isinstance(descriptor, dict) and _BEHAVIOR_DESCRIPTOR_KEYS.issubset(
        descriptor
    )


def normalize_behavior_descriptor_json(descriptor_json: str | None) -> str | None:
    """Keep only behavior descriptors that match the current descriptor schema."""
    return descriptor_json if _behavior_descriptor_is_current(descriptor_json) else None


def populate_behavior_descriptors(
    conn: sqlite3.Connection,
    *,
    cycle_id: int,
    experiment_id: int,
) -> tuple[str, ...]:
    """Populate missing or stale strategy descriptors from measured candidates.

    Descriptors are lazy and first-observation based. Rows carrying an older
    descriptor schema are recomputed from the same measured candidate surface
    instead of being hidden from MAP-Elites selection.
    """
    rows = conn.execute(
        """
        SELECT
          c.operator_family AS sha,
          c.params_json,
          m.raw_json,
          m.objective_value,
          m.feasibility,
          s.behavior_descriptor_json
        FROM candidates c
        JOIN metrics m ON m.candidate_id = c.id
        JOIN strategies s ON s.sha = c.operator_family
        JOIN experiments se ON se.id = s.experiment_id
        JOIN experiments ce ON ce.id = c.experiment_id
        WHERE c.experiment_id = ?
          AND c.cycle_id = ?
          AND c.operator_family != ''
          AND se.constellaration_sha = ce.constellaration_sha
        ORDER BY
          c.operator_family ASC,
          CASE WHEN m.objective_value IS NULL THEN 1 ELSE 0 END,
          m.objective_value DESC,
          m.feasibility ASC
        """,
        (int(experiment_id), int(cycle_id)),
    ).fetchall()
    updated: list[str] = []
    seen: set[str] = set()
    for row in rows:
        sha = str(row["sha"])
        if sha in seen:
            continue
        seen.add(sha)
        if _behavior_descriptor_is_current(row["behavior_descriptor_json"]):
            continue
        params = json.loads(str(row["params_json"]))
        raw = json.loads(str(row["raw_json"]))
        metrics = raw.get("metrics")
        if not isinstance(params, dict) or not isinstance(metrics, dict):
            continue
        required = {
            "n_field_periods": params,
            "aspect_ratio": metrics,
            "average_triangularity": metrics,
            "iota_edge": metrics,
            "max_elongation": metrics,
        }
        if any(name not in mapping for name, mapping in required.items()):
            continue
        descriptor = _build_behavior_descriptor(params, metrics)
        cursor = conn.execute(
            """
            UPDATE strategies
            SET behavior_descriptor_json = ?
            WHERE sha = ?
            """,
            (json.dumps(descriptor, sort_keys=True), sha),
        )
        if cursor.rowcount > 0:
            updated.append(sha)
    return tuple(updated)


def _increment_strategy_visit(conn: sqlite3.Connection, sha: str) -> None:
    """Record one strategy attempt without changing reward statistics."""
    store = wrap_existing(conn)
    node = store.get_node(sha)
    if node is None:
        raise ValueError(f"strategies row {sha!r} not found")
    store.put_node(
        replace(
            node,
            visits=node.visits + 1,
            summary_evidence_version=node.summary_evidence_version + 1,
        )
    )


_EMA_FIELDS = frozenset({"reward_ema", "surprise_ema", "feasibility_distance_ema"})


def _update_running_mean(
    conn: sqlite3.Connection,
    *,
    table: str,
    col: str,
    sha: str,
    new_value: float,
    alpha: float,
    visits_increment: int = 0,
    bump_summary: bool = True,
) -> None:
    """Welford on first observation, EMA afterwards.

    Generic over ``(table, col)`` so W1D's surprise attribution can
    reuse the same helper for ``strategies.surprise_ema`` without
    duplicating the cold-start formula.

    First observation = ``current IS NULL`` OR ``visits == 0`` → store
    ``new_value`` directly (avoids the ``0.5 * new + 0.5 * 0`` halving
    bias). Subsequent observations: ``alpha * new + (1-alpha) * current``.

    ``visits_increment`` lets callers update the visit counter alongside
    a metric observation. Surprise attribution leaves it at the default
    (0) because visits accumulate on the reward side only.

    Raises :class:`ValueError` if the row does not exist — strategy
    rows must be inserted by ``sweep_strategies`` before any reward or
    surprise attribution attempts to update them.
    """
    if table != "strategies" or col not in _EMA_FIELDS:
        raise ValueError(f"unsupported archive EMA target {table}.{col}")
    store = wrap_existing(conn)
    node = store.get_node(sha)
    if node is None:
        raise ValueError(f"{table} row {sha!r} not found")
    current = getattr(node, col)
    visits = node.visits
    if current is None or visits == 0:
        new = float(new_value)
    else:
        new = alpha * float(new_value) + (1.0 - alpha) * float(current)
    store.put_node(
        replace(
            node,
            **{
                col: new,
                "visits": visits + int(visits_increment),
                "summary_evidence_version": node.summary_evidence_version
                + (1 if bump_summary else 0),
            },
        )
    )


# ---------------------------------------------------------------------------
# Strategy archive — Bayesian-surprise attribution (W2).
# ---------------------------------------------------------------------------


_LIBRARY_SHA_INDEX: dict[Path, dict[str, str]] = {}


def _get_library_sha_index(repo_root: Path) -> dict[str, str]:
    """Lazy-cache the (sha → md_text) mapping for one library tree.

    Library files are content-addressed and committed to git: they do
    not mutate within one process. Re-scanning + re-hashing every
    strategies/library/**/*.md on every surprise call wastes ~11 file
    reads + 11 SHA-256 hashes per cycle. Build once per ``repo_root``,
    reuse forever.
    """
    cached = _LIBRARY_SHA_INDEX.get(repo_root)
    if cached is not None:
        return cached
    index: dict[str, str] = {}
    library_root = repo_root / "strategies" / "library"
    if library_root.is_dir():
        for md_path in sorted(library_root.rglob("*.md")):
            if md_path.name == "INDEX.md":
                continue
            md_text = md_path.read_text(encoding="utf-8")
            index[compute_strategy_sha(md_text)] = md_text
    _LIBRARY_SHA_INDEX[repo_root] = index
    return index


def _load_strategy_md(
    repo_root: Path,
    run_dir: Path,
    sha: str,
    *,
    summary_fallback: str,
    content_sha: str | None = None,
) -> str:
    """Return the rationale text for the strategy SHA.

    Lookup order (per Strategy Archive Plan §5):

      1. Agent-authored: ``run_dir/strategies/<sha>.md``
      2. Library (hand-authored): cached (sha → md_text) index built by
         :func:`_get_library_sha_index` from
         ``repo_root/strategies/library/**/*.md`` — files are
         content-addressed so the cache never invalidates within a run.
      3. ``summary_fallback`` — the ``strategies.summary`` column for
         this row, used when the rationale file isn't on disk (typical
         for transferred-prior rows whose source run's filesystem is
         gone). The fallback preserves the surprise pipeline's contract
         without requiring every prior run's strategies/ to be archived.

    ``read_file`` semantics: explicit ``is_file()`` checks, no
    try/except. If the agent-authored file is unreadable for OS-level
    reasons, the error propagates (same discipline as the rest of the
    harness).
    """
    agent_path = run_dir / "strategies" / f"{content_sha or sha}.md"
    if agent_path.is_file():
        return agent_path.read_text(encoding="utf-8")
    library_md = _get_library_sha_index(repo_root).get(content_sha or sha)
    if library_md is not None:
        return library_md
    return summary_fallback


def _summarize_vmec_results(
    sha: str,
    cycle_id: int,
    rows: Sequence[CycleCandidateMeasurement],
) -> str:
    """Render one strategy's latest candidate measurements for a guide prompt."""
    emitted = len(rows)
    if emitted == 0:
        return f"Strategy {sha}: no candidates emitted this cycle."

    measured = [row for row in rows if row.metric_id is not None]
    feasible_count = sum(1 for r in measured if r.is_feasible == 1)
    objs = [r.objective_value for r in measured if r.objective_value is not None]
    mean_obj_text = (
        f"mean objective_value={sum(objs) / len(objs):.4f}"
        if objs
        else "no objective measured"
    )

    failure_counts: dict[str, int] = {}
    for row in rows:
        raw_json = row.raw_json
        if not raw_json:
            continue
        try:
            raw = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        error_text = raw.get("error") if isinstance(raw, dict) else None
        if isinstance(error_text, str) and error_text:
            failure_counts[error_text] = failure_counts.get(error_text, 0) + 1
    top_failures = sorted(failure_counts.items(), key=lambda kv: -kv[1])[:3]
    failures_text = (
        ", ".join(f"{err!r}={n}" for err, n in top_failures)
        if top_failures
        else "no VMEC errors"
    )

    return (
        f"Strategy {sha}, cycle {cycle_id}:\n"
        f"- candidates emitted: {emitted}\n"
        f"- candidates evaluated: {len(measured)}; awaiting results: {emitted - len(measured)}\n"
        f"- feasible: {feasible_count}/{len(measured)} evaluated\n"
        f"- {mean_obj_text}\n"
        f"- top failure strings: {failures_text}"
    )


async def prepare_cycle_surprises(
    conn: sqlite3.Connection,
    cycle_id: int,
    experiment_id: int,
    guide_llm: GuideLLM,
    *,
    repo_root: Path,
    run_dir: Path,
    n_samples: int = SURPRISE_N_SAMPLES,
    problem: str | None = None,
) -> tuple[tuple[str, float], ...]:
    """Measure surprise from evaluated candidates without writing archive state."""
    measurements = collect_cycle_candidate_measurements(
        conn, experiment_id=experiment_id, cycle_id=cycle_id, problem=problem
    )
    grouped: dict[str, list[CycleCandidateMeasurement]] = {}
    for measurement in measurements:
        grouped.setdefault(measurement.sha, []).append(measurement)
    strategies = {
        sha: rows
        for sha, rows in grouped.items()
        if any(row.metric_id is not None for row in rows)
    }
    if not strategies:
        log.info(
            "attribute_surprise: cycle=%d computed=0 failed=0 strategies=0",
            cycle_id,
        )
        return ()

    # Prepare evidence + prior text per strategy (synchronous DB reads).
    prepared: list[tuple[str, str, str]] = []
    for sha, rows in sorted(strategies.items()):
        row = conn.execute(
            "SELECT content_sha, summary FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()
        strategy_md = _load_strategy_md(
            repo_root,
            run_dir,
            sha,
            summary_fallback=str(row[1]),
            content_sha=row[0],
        )
        vmec_summary = _summarize_vmec_results(sha, cycle_id, rows)
        prepared.append((sha, strategy_md, vmec_summary))

    # Fire all LLM-driven surprise computations in parallel.
    # ``return_exceptions=True`` per M3: a single guide-LLM failure must
    # not crash the governor process. Failures are logged + skipped per
    # strategy so the surviving strategies' EMAs still update; the
    # failing strategy's row is left untouched until the next cycle that
    # emits it.
    surprises = await asyncio.gather(
        *(
            bayesian_surprise(strategy_md, vmec_summary, guide_llm, n=n_samples)
            for _, strategy_md, vmec_summary in prepared
        ),
        return_exceptions=True,
    )

    # Separate model measurement from the caller's atomic SQLite update.
    measured: list[tuple[str, float]] = []
    failed_count = 0
    for (sha, _md, _summary), surprise_value in zip(prepared, surprises, strict=True):
        if isinstance(surprise_value, BaseException):
            failed_count += 1
            log.warning(
                "attribute_surprise: guide LLM failed for sha=%s: %s: %s",
                sha,
                type(surprise_value).__name__,
                surprise_value,
            )
            continue
        measured.append((sha, float(surprise_value)))
    log.info(
        "attribute_surprise: cycle=%d computed=%d failed=%d strategies=%d",
        cycle_id,
        len(measured),
        failed_count,
        len(strategies),
    )
    return tuple(measured)


def apply_cycle_surprises(
    conn: sqlite3.Connection,
    prepared: tuple[tuple[str, float], ...],
    *,
    alpha: float = EMA_ALPHA,
) -> None:
    """Apply measured surprises in the caller's archive-attribution transaction."""
    for sha, surprise in prepared:
        _update_running_mean(
            conn,
            table="strategies",
            col="surprise_ema",
            sha=sha,
            new_value=surprise,
            alpha=alpha,
        )


async def attribute_surprise(
    conn: sqlite3.Connection,
    cycle_id: int,
    experiment_id: int,
    guide_llm: GuideLLM,
    *,
    repo_root: Path,
    run_dir: Path,
    n_samples: int = SURPRISE_N_SAMPLES,
    alpha: float = EMA_ALPHA,
    problem: str | None = None,
) -> None:
    """Update ``strategies.surprise_ema`` for strategies emitted this cycle.

    Per Strategy Archive Plan §6.9(c). For each distinct
    ``operator_family`` (= strategy SHA) that emitted at least one
    candidate with metrics this cycle:

      1. Look up the rationale text via :func:`_load_strategy_md`
         (agent-authored → library → ``summary`` fallback).
      2. Build a compact VMEC result summary for THIS cycle's
         candidates via :func:`_summarize_vmec_results`.
      3. Compute graded :func:`harness.beliefs.bayesian_surprise`.

    All per-strategy surprise computations are scheduled concurrently via
    ``asyncio.gather``; the governor's decision client enforces the shared
    LLM concurrency budget used by both surprise and distillation calls.

    DB writes happen sequentially after the gather to preserve SQLite
    WAL single-writer discipline. Caller controls the transaction
    boundary (no commit here).

    Strategies without any measured candidate this cycle are skipped
    (no surprise contribution, no visits increment — visits accumulate
    only on the reward-attribution side).
    """
    prepared = await prepare_cycle_surprises(
        conn,
        cycle_id,
        experiment_id,
        guide_llm,
        repo_root=repo_root,
        run_dir=run_dir,
        n_samples=n_samples,
        problem=problem,
    )
    apply_cycle_surprises(conn, prepared, alpha=alpha)


__all__ = [
    "CandidateValidationError",
    "FrontmatterError",
    "LineageTrimCount",
    "MultiPromotionResult",
    "PromotionResult",
    "SweepResult",
    "apply_cycle_surprises",
    "attribute_rewards",
    "attribute_surprise",
    "compute_strategy_sha",
    "infer_kind",
    "maybe_load_library",
    "mirror_strategies_to_run_dir",
    "parse_yaml_frontmatter",
    "populate_behavior_descriptors",
    "prepare_cycle_surprises",
    "promote_atomic",
    "promote_atomic_multi",
    "publish_library_references",
    "sweep_strategies",
    "utc_now_iso",
    "wipe_staging",
]
