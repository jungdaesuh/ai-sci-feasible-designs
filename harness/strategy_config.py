"""Strategy Archive runtime configuration.

W2 of STRATEGY_ARCHIVE_PLAN.md, §10. A single frozen dataclass that
gates every Strategy-Archive feature in :mod:`harness.governor`. When
``enabled=False`` the governor skips the archive code paths
(``sweep_strategies``, ``attribute_rewards``, ``attribute_surprise``,
``transfer_priors_to_archive``, ``maybe_load_library``) and does NOT
pass ``conn`` / ``constellaration_sha`` to
:func:`harness.observation.build_state_message`. The system remains
backwards-compatible with the archive turned off — a single
``StrategyArchiveConfig(enabled=False)`` returns the governor to its
pre-W2 behaviour.

``MEMORY.md`` injection is independent of this switch: the durable
laws (NFP self-consistency, VMEC failure modes, seed provenance) are
facts about the physics, not the archive, so ordinary runs load them into
the system prompt regardless of ``enabled``. See ``governor.run_one_cycle``
for the qualified-input exception and the ``memory_md_path`` passed to
``build_system_prompt``.

Only deployment resources, feature switches and compatibility policies are
configurable. Archive scoring, elicitation and display budgets are owned here
as named constants so callers share one default policy.

Internal deps: harness.canonicalize
External deps: math, dataclasses, typing
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal, get_args

from harness.canonicalize import field_period_domain

LibraryLoadMode = Literal["off", "reference_only", "active"]
StrategyKind = Literal["novel", "mutate", "crossover", "library"]
PriorChannel = Literal["lessons", "strategies", "both"]
PromptStrictness = Literal["strict", "relaxed"]
P1AncestrySignal = Literal["surprise", "physics"]
P1SearchPolicy = Literal[
    "archive",
    "archive-no-ancestry",
    "candidate",
    "candidate-ancestry",
    "candidate-ancestry-physics",
    "candidate-no-surprise",
]

_VALID_LIBRARY_MODES: Final[tuple[LibraryLoadMode, ...]] = get_args(LibraryLoadMode)
_VALID_PRIOR_CHANNELS: Final[tuple[PriorChannel, ...]] = get_args(PriorChannel)
_VALID_PROMPT_STRICTNESS: Final[tuple[PromptStrictness, ...]] = get_args(
    PromptStrictness
)
P1_SEARCH_POLICIES: Final[tuple[P1SearchPolicy, ...]] = get_args(P1SearchPolicy)
DEFAULT_P1_SEARCH_POLICY: Final[P1SearchPolicy] = "candidate-ancestry"
SERIAL_ARM: Final = "candidate-no-surprise-serial"


def arm_policy(arm_name: str) -> str:
    """The serial comparison uses the same selection policy as its parallel arm."""
    return "candidate-no-surprise" if arm_name == SERIAL_ARM else arm_name


def is_candidate_search_policy(policy: str | None) -> bool:
    """Whether the policy assigns concrete measured P1 candidates as parents."""
    return policy in ("candidate", "candidate-no-surprise") or (
        p1_ancestry_signal(policy) is not None
    )


def p1_measurement_issue(
    status: str, objective: object, feasibility: object
) -> str | None:
    """Use the same result domain for parent selection and trial verification.

    The distance to feasibility is nonnegative even when individual constraints
    have negative slack. Legacy failures can carry a done:fail prefix.
    """
    status = status.lower()
    if not status.startswith("done:") or status.startswith("done:fail"):
        return "status"
    if (
        not (type(objective) is float or type(objective) is int)
        or not 0 < objective < math.inf
    ):
        return "objective"
    if (
        not (type(feasibility) is float or type(feasibility) is int)
        or not 0 <= feasibility < math.inf
    ):
        return "feasibility"
    return None


def uses_surprise(policy: str | None) -> bool:
    """Whether the search collects guide judgments after evaluation."""
    return policy != "candidate-no-surprise"


def p1_ancestry_signal(policy: str | None) -> P1AncestrySignal | None:
    """Return the numerator of the child-discounted exploration score."""
    if policy == "candidate-ancestry":
        return "surprise"
    if policy == "candidate-ancestry-physics":
        return "physics"
    return None


def p1_shadow_policy(policy: P1SearchPolicy) -> P1SearchPolicy | None:
    """Return the single-feature control used for a qualified policy's shadow."""
    if p1_ancestry_signal(policy) is not None:
        return "candidate"
    if policy == "candidate":
        return "candidate-no-surprise"
    return None


def p1_signal_shadow_policy(policy: P1SearchPolicy) -> P1SearchPolicy | None:
    """Return the ancestry policy that swaps only the exploration numerator."""
    if policy == "candidate-ancestry":
        return "candidate-ancestry-physics"
    if policy == "candidate-ancestry-physics":
        return "candidate-ancestry"
    return None


# Constructor checks retain the deployment controls' historical domains,
# including rejecting bool for integer resource limits.
# Fields that must be a non-negative int, rejecting bool explicitly.
_NON_NEGATIVE_INT_FIELDS: Final[tuple[str, ...]] = (
    "alm_refine_max_scout_calls_per_cycle",
    "alm_refine_max_refine_calls_per_cycle",
    "alm_refine_max_thorough_calls_per_cycle",
    "eval_probe_max_low_calls_per_cycle",
    "eval_probe_max_high_calls_per_cycle",
    "max_candidates_per_cycle_per_lineage",
)

# Fields that must be a positive int, rejecting bool explicitly.
_POSITIVE_INT_FIELDS: Final[tuple[str, ...]] = ("llm_max_concurrency",)

# Fields that must be a member of a fixed `_VALID_*` tuple of allowed values.
_MEMBERSHIP_FIELDS: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("library_load_mode", _VALID_LIBRARY_MODES),
    ("prior_channel", _VALID_PRIOR_CHANNELS),
    ("prompt_strictness", _VALID_PROMPT_STRICTNESS),
)

# Internal archive policy. These values preserve the historical defaults;
# deployment resource limits and feature switches remain in the dataclass.
UCT_EXPLORATION_CONSTANT: Final[float] = 1.414
REWARD_ALPHA: Final[float] = 0.7
SURPRISE_BETA: Final[float] = 0.3
SURPRISE_N_SAMPLES: Final[int] = 5
CROSS_RUN_TRANSFER_K: Final[int] = 8
ARCHIVE_INDEX_TOP_K: Final[int] = 15
FEASIBILITY_GAMMA: Final[float] = 1.0
BEHAVIOR_NOVELTY_WEIGHT: Final[float] = 0.25
MAP_ELITES_CELL_BONUS: Final[float] = 1.0
EMA_ALPHA: Final[float] = 0.5

# Provenance values written into strategies.provenance. These also flow
# through transfer_priors_to_archive's WHERE LIKE filter so the prefix
# string is load-bearing across multiple modules — keep it canonical.
PROVENANCE_AGENT: Final = "agent_authored"
PROVENANCE_LIBRARY: Final = "hand_authored"
PROVENANCE_TRANSFER_PREFIX: Final = "transferred_from_exp_"

# Kind values returned by infer_kind() and accepted as explicit overrides
# in strategy markdown frontmatter. "library" is set explicitly by the
# library ingest; the other three are derived from the parents list.
KIND_NOVEL: Final = "novel"
KIND_MUTATE: Final = "mutate"
KIND_CROSSOVER: Final = "crossover"
KIND_LIBRARY: Final = "library"


@dataclass(frozen=True)
class StrategyArchiveConfig:
    """Frozen configuration for the Strategy Archive subsystem.

    Defaults reflect plan §10. ``promote_strategies_post_cycle`` toggles
    the post-promote ``sweep_strategies`` call independently of the
    master ``enabled`` switch so an operator can disable strategy
    authoring without dropping the state-message archive block (useful
    for read-only debugging of an inherited DB).
    """

    enabled: bool = True
    library_load_mode: LibraryLoadMode = "reference_only"
    prior_channel: PriorChannel = "lessons"
    parallel_lineages_k: int = 1
    # Per-leaf promotion budget for parallel-lineage runs. Guidance:
    # choose roughly (eval_workers * per_worker_eval_throughput) / k.
    # 0 disables trimming.
    max_candidates_per_cycle_per_lineage: int = 8
    leaf_timeout_sec: float = 3600.0
    llm_max_concurrency: int = 6
    promote_strategies_post_cycle: bool = True
    # Registers the refine_with_alm_ngopt tool. True advertises it in the
    # system-prompt tool catalog AND lets the handler run; False hides it from
    # the catalog AND rejects any call -- a clean control arm where the agent
    # has no knowledge the tool exists. Independent of the per-mode caps below,
    # which only limit call count once the tool is enabled.
    alm_refine_enabled: bool = True
    alm_refine_max_scout_calls_per_cycle: int = 3
    alm_refine_max_refine_calls_per_cycle: int = 1
    alm_refine_max_thorough_calls_per_cycle: int = 1
    # Registers the evaluate_boundary probe tool. True advertises it in the
    # system-prompt tool catalog AND lets the handler run; False hides it AND
    # rejects any call -- a clean control arm (mirror of alm_refine_enabled).
    # The per-fidelity caps below only limit call count once the tool is on.
    eval_probe_enabled: bool = True
    eval_probe_max_low_calls_per_cycle: int = 10
    eval_probe_max_high_calls_per_cycle: int = 1
    # Advisory-steering (P6) scaffolding. Defaults reproduce today's live
    # behavior exactly: "strict" leaf/workflow wording and the historical
    # {3,4,5,6} NFP domain. "relaxed" and non-default domains are opt-in overrides
    # reserved for future matched-cycle A/B, not silent live flips.
    prompt_strictness: PromptStrictness = "strict"
    target_nfp_domain: tuple[int, ...] = (3, 4, 5, 6)
    # Matched P1 experiment arms compare archive and measured-candidate parent
    # selection, with separate controls for ancestry and surprise.
    # None lets the governor restore the experiment's policy at startup.
    p1_search_policy: P1SearchPolicy | None = None

    def __post_init__(self) -> None:
        for field in _NON_NEGATIVE_INT_FIELDS:
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"{field} must be a non-negative integer; got {value!r}"
                )
        for field in _POSITIVE_INT_FIELDS:
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field} must be a positive integer; got {value!r}")
        for field, valid_values in _MEMBERSHIP_FIELDS:
            value = getattr(self, field)
            if value not in valid_values:
                raise ValueError(
                    f"{field} must be one of {valid_values!r}; got {value!r}"
                )
        if (
            self.p1_search_policy is not None
            and self.p1_search_policy not in P1_SEARCH_POLICIES
        ):
            raise ValueError(f"invalid p1_search_policy: {self.p1_search_policy!r}")
        if self.p1_search_policy not in (None, "archive") and not self.enabled:
            raise ValueError(
                "experimental P1 search policies require the archive enabled"
            )
        if (
            is_candidate_search_policy(self.p1_search_policy)
            and self.max_candidates_per_cycle_per_lineage == 0
        ):
            raise ValueError(
                "candidate P1 search policies require a positive candidate cap"
            )
        if self.parallel_lineages_k <= 0:
            raise ValueError(
                f"parallel_lineages_k must be positive; got {self.parallel_lineages_k}"
            )
        if not (math.isfinite(self.leaf_timeout_sec) and self.leaf_timeout_sec > 0.0):
            raise ValueError(
                "leaf_timeout_sec must be positive and finite; "
                f"got {self.leaf_timeout_sec}"
            )
        field_period_domain(self.target_nfp_domain, name="target_nfp_domain")


__all__ = [
    "ARCHIVE_INDEX_TOP_K",
    "BEHAVIOR_NOVELTY_WEIGHT",
    "CROSS_RUN_TRANSFER_K",
    "DEFAULT_P1_SEARCH_POLICY",
    "EMA_ALPHA",
    "FEASIBILITY_GAMMA",
    "KIND_CROSSOVER",
    "KIND_LIBRARY",
    "KIND_MUTATE",
    "KIND_NOVEL",
    "MAP_ELITES_CELL_BONUS",
    "P1_SEARCH_POLICIES",
    "PROVENANCE_AGENT",
    "PROVENANCE_LIBRARY",
    "PROVENANCE_TRANSFER_PREFIX",
    "REWARD_ALPHA",
    "SERIAL_ARM",
    "SURPRISE_BETA",
    "SURPRISE_N_SAMPLES",
    "UCT_EXPLORATION_CONSTANT",
    "LibraryLoadMode",
    "P1SearchPolicy",
    "PriorChannel",
    "PromptStrictness",
    "StrategyArchiveConfig",
    "StrategyKind",
    "arm_policy",
    "is_candidate_search_policy",
    "uses_surprise",
    "p1_shadow_policy",
]
