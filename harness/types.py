"""Shared frozen dataclasses for the harness package.

Leaf module with no internal dependencies. Prevents circular imports
between state_reader, governor, and observation.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, overload

LlmLogMode = Literal["none", "verbose", "files"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]


def summary_excerpt(summary: str, *, cap: int) -> str:
    """Collapse whitespace in an archive summary and clip it for display."""
    compact = " ".join(summary.split())
    return compact if len(compact) <= cap else compact[:cap].rstrip() + "..."


def short_hash(text: str) -> str:
    """16-hex truncated SHA-256 — the harness's canonical short hash."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


_CANDIDATE_FILENAME_RE = re.compile(r"^candidate_[0-9]+\.json$")


def is_candidate_json_name(name: str) -> bool:
    """Return true when ``name`` matches the candidate boundary contract."""
    return _CANDIDATE_FILENAME_RE.fullmatch(name) is not None


def _is_candidate_json_file(path: Path) -> bool:
    """Return true for harness-owned candidate boundary JSON files."""
    return path.is_file() and is_candidate_json_name(path.name)


def collect_candidate_json_files(
    directory: Path, *, by_index: bool = False
) -> list[Path]:
    """Return candidate files in filename order or numeric proposal priority."""
    paths = [path for path in directory.iterdir() if _is_candidate_json_file(path)]
    if by_index:
        return sorted(
            paths,
            key=lambda path: (int(path.stem.removeprefix("candidate_")), path.name),
        )
    return sorted(paths)


def collect_strategy_files(staging: Path) -> list[Path]:
    """Markdown files written under ``staging/strategies/`` by sandboxed scripts.

    The agent may emit ``strategies/<sha>.md`` (rationale + YAML frontmatter)
    alongside its ``candidate_<n>.json`` boundaries. These are swept and
    persisted into ``RUN_DIR/strategies/`` at promote-time so the cross-cycle
    archive can attribute candidates to their authoring strategy.

    Returns an empty list when ``strategies/`` does not exist — the normal
    case for a cycle in which the agent did not author any new strategy.
    Real IO errors propagate.
    """
    strategies_dir = staging / "strategies"
    if not strategies_dir.is_dir():
        return []
    return sorted(strategies_dir.glob("*.md"))


def read_operator_family_sidecar(candidate_path: Path) -> str:
    """Read the sidecar that attributes a candidate to its authoring strategy.

    Convention: for each ``candidate_<n>.json``, the agent may write a
    sibling ``candidate_<n>.operator_family`` file whose single line
    contains either (a) the agent-chosen stem of a ``strategies/<stem>.md``
    file written in the same sandbox call, or (b) a bare 12-char SHA
    referencing a strategy already in the archive. Case (a) is re-keyed
    to the canonical content SHA by :func:`harness.sandbox._collect_and_validate`
    after the sandbox returns, so the value persisted in
    ``candidates.operator_family`` is always the canonical SHA. The
    sidecar is optional: an absent sidecar represents an untagged
    ("legacy") candidate and returns ``""``.

    The promote step (see :mod:`harness.promote`) is responsible for
    validating that the SHA, when non-empty, references a real row in
    the ``strategies`` table; this helper only reads the bytes.
    """
    sidecar = candidate_path.with_suffix(".operator_family")
    if not sidecar.is_file():
        return ""
    return sidecar.read_text(encoding="utf-8").strip()


@dataclass(frozen=True)
class CycleSnapshot:
    """DB-derived state at the start of a cycle.

    ``frontier_value`` and ``best_infeasible_objective_value`` are both stored
    in the optimizer-convention direction (higher = better). The renderer in
    :mod:`harness.observation` un-negates them to problem-native units using
    the active profile's direction. P3 progression instead uses the official
    two-axis set score in ``pareto_hypervolume``; the scalar remains a display
    value for compatibility with existing snapshot consumers.
    """

    frontier_value: float | None
    pending_count: int
    running_count: int
    done_count: int
    best_feasibility: float | None = None
    feasible_count: int = 0
    best_infeasible_objective_value: float | None = None
    prior_experiment_count: int = 0
    pareto_hypervolume: float | None = None
    progress_is_multi_objective: bool = False

    @property
    def progress_metric(self) -> Literal["scalar_objective", "pareto_hypervolume"]:
        """Units of the frontier progress fields persisted in cycle audits."""
        return (
            "pareto_hypervolume"
            if self.progress_is_multi_objective or self.pareto_hypervolume is not None
            else "scalar_objective"
        )

    @property
    def progress_value(self) -> float | None:
        """Higher-is-better score: the P3 set score or P1/P2 scalar objective."""
        return (
            self.pareto_hypervolume
            if self.progress_metric == "pareto_hypervolume"
            else self.frontier_value
        )


@overload
def _deep_freeze(obj: dict) -> MappingProxyType: ...


@overload
def _deep_freeze(obj: list) -> tuple: ...


@overload
def _deep_freeze(obj: object) -> object: ...


def _deep_freeze(obj: object) -> object:
    """Recursively freeze a nested structure of dicts/lists/scalars.

    - dict  → MappingProxyType (keys/values recursively frozen)
    - list  → tuple            (elements recursively frozen)
    - other → returned as-is   (ints, floats, strings are already immutable)
    """
    if isinstance(obj, dict):
        return MappingProxyType({k: _deep_freeze(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_deep_freeze(item) for item in obj)
    return obj


@dataclass(frozen=True)
class CandidateBundle:
    """A validated candidate boundary plus minimal source metadata.

    Both fields are deeply frozen (dicts → MappingProxyType, lists → tuples).
    Construct via :py:meth:`CandidateBundle.of`. The metadata mapping is
    intentionally minimal — it only carries the source-file basename so the
    governor can correlate candidates to the staging artefact they came from.
    """

    boundary: MappingProxyType
    metadata: MappingProxyType

    @staticmethod
    def of(
        boundary: dict,
        metadata: dict,
    ) -> CandidateBundle:
        return CandidateBundle(
            boundary=_deep_freeze(boundary),
            metadata=_deep_freeze(metadata),
        )


@dataclass(frozen=True)
class EnqueueResult:
    """Summary of enqueue outcomes for a cycle."""

    inserted: int
    skipped: int
    candidate_ids: tuple[int, ...] = ()
    skipped_duplicate_count: int = 0
    skipped_invalid_count: int = 0
    skipped_trim_count: int = 0
    lineage_trim_counts_json: str = "{}"


@dataclass(frozen=True)
class StopDecision:
    """Governor stop controller output."""

    should_stop: bool
    reason: str | None
