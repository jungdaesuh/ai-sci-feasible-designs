"""Strategy records and scoring inputs for the harness's SQLite archive.

The harness owns the schema and transaction. Only the selection and archive
operations used by the harness are retained from this project's earlier archive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ArchiveConfig:
    reward_alpha: float = 1.0
    surprise_beta: float = 0.0
    uct_exploration_constant: float = 1.414
    feasibility_gamma: float = 1.0
    behavior_novelty_weight: float = 0.25
    map_elites_cell_bonus: float = 1.0
    ema_alpha: float = 0.5
    compat_key: str = ""
    child_penalty_mode: Literal["on", "off"] = "on"
    lineage_weight: float = 0.0

    def __post_init__(self) -> None:
        if not math.isclose(self.reward_alpha + self.surprise_beta, 1.0):
            raise ValueError("reward_alpha + surprise_beta must equal 1.0")
        if self.child_penalty_mode not in ("on", "off"):
            raise ValueError("child_penalty_mode must be on or off")
        if self.lineage_weight != 0.0:
            raise ValueError("lineage credit is disabled in the harness")


@dataclass(frozen=True)
class Node:
    sha: str
    summary: str = ""
    kind: str = "novel"
    reward_ema: float | None = None
    surprise_ema: float | None = None
    visits: int = 0
    feasibility_distance_ema: float | None = None
    feasible_count: int = 0
    children_count: int = 0
    eligible: bool = True
    compat_key: str = ""
    cell: tuple[object, ...] | None = None
    behavior_vector: tuple[float, ...] | None = None
    summary_md: str | None = None
    experiment_id: int | None = None
    summary_evidence_version: int = 0
    constraint_overshoot_json: str = "{}"


@dataclass(frozen=True)
class SearchHit:
    kind: str
    sha: str
    snippet: str
    rank: float


@dataclass(frozen=True)
class SampleResult:
    parents: tuple[str, ...]
    context: tuple[str, ...]
