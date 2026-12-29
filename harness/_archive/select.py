"""Rank parent strategies by UCT, descriptor novelty and cell elites."""

from __future__ import annotations

import math
from collections.abc import Sequence

from harness._archive import ArchiveConfig, Node, SampleResult

NOVEL_LINEAGE_TOKEN = "novel"


def _normalise(
    value: float | None,
    lo: float | None,
    hi: float | None,
    *,
    cold_start: float,
) -> float:
    if value is None or lo is None or hi is None:
        return cold_start
    if hi <= lo:
        return cold_start
    return (value - lo) / (hi - lo)


def _cosine_distance(lhs: tuple[float, ...], rhs: tuple[float, ...]) -> float | None:
    if len(lhs) != len(rhs):
        return None
    dot = sum(a * b for a, b in zip(lhs, rhs, strict=True))
    lhs_norm = math.sqrt(sum(a * a for a in lhs))
    rhs_norm = math.sqrt(sum(b * b for b in rhs))
    if lhs_norm == 0.0 or rhs_norm == 0.0:
        return 0.0
    return 1.0 - dot / (lhs_norm * rhs_norm)


def _novelty(
    node: Node,
    nodes: Sequence[Node],
) -> float:
    if node.behavior_vector is None:
        return 0.0
    distances: list[float] = []
    # A different strategy in the same cell is a real zero-distance neighbor.
    for other in nodes:
        if other.sha == node.sha or other.behavior_vector is None:
            continue
        distance = _cosine_distance(node.behavior_vector, other.behavior_vector)
        if distance is not None:
            distances.append(distance)
    if not distances:
        return 0.0
    distances.sort()
    nearest = distances[:4]
    return sum(nearest) / len(nearest)


def _elite_key(node: Node) -> tuple[int, float, float, str]:
    distance_score = (
        -node.feasibility_distance_ema
        if node.feasibility_distance_ema is not None
        else -math.inf
    )
    reward = node.reward_ema if node.reward_ema is not None else -math.inf
    return (node.feasible_count, distance_score, reward, node.sha)


def _cell_elites(nodes: Sequence[Node]) -> set[str]:
    elites: dict[tuple[object, ...], Node] = {}
    for node in nodes:
        if node.cell is None:
            continue
        current = elites.get(node.cell)
        if current is None or _elite_key(node) > _elite_key(current):
            elites[node.cell] = node
    return {node.sha for node in elites.values()}


def sample_parents(
    nodes: Sequence[Node],
    *,
    k: int,
    n_context: int,
    config: ArchiveConfig,
) -> SampleResult:
    """Rank eligible nodes; pad parents with novel:<index> tokens."""
    eligible_nodes = [node for node in nodes if node.eligible]
    if k <= 0:
        return SampleResult(parents=(), context=())
    if not eligible_nodes:
        return SampleResult(
            parents=tuple(f"{NOVEL_LINEAGE_TOKEN}:{idx}" for idx in range(k)),
            context=(),
        )

    rewards = [n.reward_ema for n in eligible_nodes if n.reward_ema is not None]
    distances = [
        n.feasibility_distance_ema
        for n in eligible_nodes
        if n.feasibility_distance_ema is not None
    ]
    surprises = [n.surprise_ema for n in eligible_nodes if n.surprise_ema is not None]
    reward_lo = min(rewards) if rewards else None
    reward_hi = max(rewards) if rewards else None
    distance_lo = min(distances) if distances else None
    distance_hi = max(distances) if distances else None
    surprise_lo = min(surprises) if surprises else None
    surprise_hi = max(surprises) if surprises else None
    total_visits = max(sum(n.visits for n in eligible_nodes), 1)
    max_feasible_count = max((n.feasible_count for n in eligible_nodes), default=0)
    vectors_by_sha = {n.sha: n.behavior_vector for n in eligible_nodes}
    cells_by_sha = {n.sha: n.cell for n in eligible_nodes}

    base_scores: dict[str, float] = {}
    for node in eligible_nodes:
        reward_norm = _normalise(node.reward_ema, reward_lo, reward_hi, cold_start=0.5)
        surprise_norm = _normalise(
            node.surprise_ema, surprise_lo, surprise_hi, cold_start=0.0
        )
        if max_feasible_count > 0:
            feasibility_pressure = node.feasible_count / max_feasible_count
        else:
            distance_norm = _normalise(
                node.feasibility_distance_ema,
                distance_lo,
                distance_hi,
                cold_start=1.0,
            )
            feasibility_pressure = 1.0 - distance_norm
        exploration = config.uct_exploration_constant * math.sqrt(
            math.log(float(total_visits)) / (node.visits + 1)
        )
        uct_score = (
            config.reward_alpha * reward_norm
            + config.surprise_beta * surprise_norm
            + config.feasibility_gamma * feasibility_pressure
            + exploration
        )
        novelty_bonus = config.behavior_novelty_weight * _novelty(node, eligible_nodes)
        child_penalty = (
            1.0 / (1.0 + node.children_count)
            if config.child_penalty_mode == "on"
            else 1.0
        )
        base_scores[node.sha] = (uct_score + novelty_bonus) * child_penalty

    remaining = {node.sha for node in eligible_nodes}
    selected: list[str] = []
    selected_vectors: list[tuple[float, ...]] = []
    elite_shas = _cell_elites(eligible_nodes)
    while remaining and len(selected) < k:
        scored: list[tuple[float, str]] = []
        for sha in remaining:
            selected_bonus = 0.0
            vector = vectors_by_sha[sha]
            if vector is not None and selected_vectors:
                pair_distances: list[float] = []
                for chosen in selected_vectors:
                    distance = _cosine_distance(vector, chosen)
                    if distance is not None:
                        pair_distances.append(distance)
                if pair_distances:
                    selected_bonus = config.behavior_novelty_weight * (
                        sum(pair_distances) / len(pair_distances)
                    )
            map_elites_bonus = (
                config.map_elites_cell_bonus if sha in elite_shas else 0.0
            )
            scored.append((base_scores[sha] + selected_bonus + map_elites_bonus, sha))
        _score, chosen_sha = min(scored, key=lambda item: (-item[0], item[1]))
        selected.append(chosen_sha)
        remaining.remove(chosen_sha)
        chosen_cell = cells_by_sha[chosen_sha]
        if chosen_cell is not None:
            elite_shas = {sha for sha in elite_shas if cells_by_sha[sha] != chosen_cell}
        chosen_vector = vectors_by_sha[chosen_sha]
        if chosen_vector is not None:
            selected_vectors.append(chosen_vector)

    while len(selected) < k:
        selected.append(f"{NOVEL_LINEAGE_TOKEN}:{len(selected)}")

    leftover = sorted(remaining, key=lambda sha: (-base_scores[sha], sha))
    context = tuple(leftover[: max(0, n_context)])
    return SampleResult(parents=tuple(selected), context=context)
