"""Off-path distillation for Strategy Archive summaries."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

from harness._archive.store import wrap_existing
from harness.archive_proxima import (
    compatible_lineage,
    compatible_neighbors,
    compatible_strategy_sha,
    compatible_strategy_shas,
    experiment_compatibility,
)
from harness.strategy_evidence import float_or_none

_STRATEGY_PROSE_CHAR_CAP = 500
_LINEAGE_QUERY_DEPTH = 6


class SummaryLLM(Protocol):
    """Synchronous one-shot prose model used by off-path distillation."""

    def invoke(
        self,
        messages: list[dict[str, str]],
        *,
        instructions: str | None = None,
        log_label: str | None = None,
    ) -> str: ...


@dataclass(frozen=True)
class StrategySummaryFacts:
    """SQL-owned facts that must not be supplied by the prose model."""

    sha: str
    archive_compatibility: str
    summary: str
    kind: str
    visits: int
    reward_ema: float | None
    surprise_ema: float | None
    candidate_count: int
    best_violation: float | None
    best_objective: float | None
    parent_shas: tuple[str, ...]
    child_shas: tuple[str, ...]
    summary_evidence_version: int
    summary_at_version: int
    summary_md: str | None


@dataclass(frozen=True)
class LineageSummaryFacts:
    """SQL-owned facts for one constellaration-scoped strategy lineage."""

    constellaration_sha: str
    root_sha: str
    member_shas: tuple[str, ...]
    member_count: int
    best_violation: float | None
    max_depth: int
    branch_count: int
    feasible_hits: int
    feasible_misses: int
    max_member_cycle: int | None
    max_archive_cycle: int | None
    version: int

    def is_terminal(self, quiet_cycles: int) -> bool:
        if self.max_member_cycle is None or self.max_archive_cycle is None:
            return False
        return self.max_archive_cycle - self.max_member_cycle >= quiet_cycles


def report_archive_summaries(
    conn: sqlite3.Connection, experiment_id: int, guide_llm: SummaryLLM
) -> tuple[str, ...]:
    """Store and return prose for measured strategies and their terminal lineages."""
    compat_key = experiment_compatibility(conn, experiment_id)
    eligible = compatible_strategy_shas(conn, compat_key)
    measured = {
        sha
        for row in conn.execute(
            """
            SELECT DISTINCT c.operator_family
            FROM candidates c
            JOIN metrics m ON m.candidate_id = c.id
            JOIN harness_cycles hc ON hc.experiment_id = c.experiment_id
                AND hc.cycle_id = c.cycle_id AND hc.attribution_completed = 1
            WHERE c.experiment_id = ?
            """,
            (experiment_id,),
        ).fetchall()
        if (sha := compatible_strategy_sha(conn, str(row[0]), compat_key)) is not None
    }
    summaries: list[str] = []
    for sha in sorted(measured):
        with conn:
            summaries.append(summarize_strategy(conn, sha, guide_llm))
    if not measured:
        return tuple(summaries)
    for root_sha in sorted(eligible):
        if compatible_neighbors(conn, root_sha, compat_key, direction="parents"):
            continue
        members = compatible_lineage(
            conn, root_sha, compat_key, direction="children", depth=_LINEAGE_QUERY_DEPTH
        )
        if measured.isdisjoint(row["sha"] for row in members):
            continue
        with conn:
            summary = summarize_lineage(conn, compat_key, root_sha, guide_llm)
        if summary is not None:
            summaries.append(summary)
    return tuple(summaries)


def summarize_strategy(
    conn: sqlite3.Connection,
    sha: str,
    guide_llm: SummaryLLM,
) -> str:
    """Regenerate one strategy summary only when its evidence changed.

    The first line is SQL-filled evidence with source markers. The LLM writes
    only the bounded qualitative paragraph below that line. Caller owns the
    transaction boundary.
    """
    facts = _strategy_summary_facts(conn, sha)
    if (
        facts.summary_md is not None
        and facts.summary_evidence_version <= facts.summary_at_version
        and restore_strategy_summary(conn, sha)
    ):
        return facts.summary_md

    prompt = _strategy_prompt(facts)
    prose = _one_paragraph(
        guide_llm.invoke(
            [{"role": "user", "content": prompt}],
            instructions=(
                "Write one qualitative paragraph for a strategy archive entry. "
                "Do not invent metrics; use no Markdown table."
            ),
            log_label="strategy_summary",
        )
    )
    summary_md = _render_strategy_summary(facts, prose)
    now = datetime.now(timezone.utc).isoformat()
    updated = conn.execute(
        """
        UPDATE strategies
        SET summary_md = ?,
            summary_generated_at = ?,
            summary_at_version = ?
        WHERE sha = ?
          AND summary_at_version <= ?
        """,
        (
            summary_md,
            now,
            facts.summary_evidence_version,
            sha,
            facts.summary_evidence_version,
        ),
    )
    if not updated.rowcount:
        return str(
            conn.execute(
                "SELECT summary_md FROM strategies WHERE sha = ?", (sha,)
            ).fetchone()[0]
        )
    _upsert_search_doc(
        conn,
        kind="strategy",
        constellaration_sha=_strategy_compatibility(conn, sha),
        sha=sha,
        summary=summary_md,
    )
    return summary_md


def summarize_lineage(
    conn: sqlite3.Connection,
    constellaration_sha: str,
    root_sha: str,
    guide_llm: SummaryLLM,
    *,
    min_members: int = 3,
    quiet_cycles: int = 2,
) -> str | None:
    """Summarize a terminal lineage subtree, or return ``None`` while active."""
    facts = _lineage_summary_facts(conn, constellaration_sha, root_sha)
    root_sha = facts.root_sha
    if facts.member_count < min_members or not facts.is_terminal(quiet_cycles):
        return None

    existing = conn.execute(
        """
        SELECT summary_md, evidence_version
        FROM strategy_lineage_summaries
        WHERE constellaration_sha = ? AND root_sha = ?
        """,
        (constellaration_sha, root_sha),
    ).fetchone()
    if existing is not None and int(existing["evidence_version"]) == facts.version:
        summary_md = str(existing["summary_md"])
        _upsert_search_doc(
            conn,
            kind="lineage",
            constellaration_sha=constellaration_sha,
            sha=root_sha,
            summary=summary_md,
        )
        return summary_md

    prose = _one_paragraph(
        guide_llm.invoke(
            [{"role": "user", "content": _lineage_prompt(facts)}],
            instructions=(
                "Write one qualitative paragraph for a terminal strategy "
                "lineage. Do not invent metrics; use no Markdown table."
            ),
            log_label="lineage_summary",
        )
    )
    summary_md = _render_lineage_summary(facts, prose)
    now = datetime.now(timezone.utc).isoformat()
    updated = conn.execute(
        """
        INSERT INTO strategy_lineage_summaries
            (constellaration_sha, root_sha, summary_md, member_count,
             best_violation, terminal_state, generated_at, evidence_version)
        VALUES (?, ?, ?, ?, ?, 'terminal_quiet', ?, ?)
        ON CONFLICT(constellaration_sha, root_sha) DO UPDATE SET
            summary_md = excluded.summary_md,
            member_count = excluded.member_count,
            best_violation = excluded.best_violation,
            terminal_state = excluded.terminal_state,
            generated_at = excluded.generated_at,
            evidence_version = excluded.evidence_version
        WHERE excluded.evidence_version >= strategy_lineage_summaries.evidence_version
        """,
        (
            constellaration_sha,
            root_sha,
            summary_md,
            facts.member_count,
            facts.best_violation,
            now,
            facts.version,
        ),
    )
    if not updated.rowcount:
        return str(
            conn.execute(
                """SELECT summary_md FROM strategy_lineage_summaries
               WHERE constellaration_sha = ? AND root_sha = ?""",
                (constellaration_sha, root_sha),
            ).fetchone()[0]
        )
    _upsert_search_doc(
        conn,
        kind="lineage",
        constellaration_sha=constellaration_sha,
        sha=root_sha,
        summary=summary_md,
    )
    return summary_md


def _strategy_summary_facts(
    conn: sqlite3.Connection,
    sha: str,
) -> StrategySummaryFacts:
    row = conn.execute(
        """
        SELECT summary, kind, visits, reward_ema, surprise_ema,
               summary_evidence_version, summary_at_version, summary_md
        FROM strategies
        WHERE sha = ?
        """,
        (sha,),
    ).fetchone()
    if row is None:
        raise ValueError(f"strategy {sha!r} not found")

    metric_row = conn.execute(
        """
        SELECT
          COUNT(c.id) AS candidate_count,
          MIN(m.feasibility) AS best_violation,
          MAX(CASE WHEN m.is_feasible = 1 THEN m.objective_value END)
            AS best_objective
        FROM candidates c
        LEFT JOIN metrics m ON m.candidate_id = c.id
        JOIN experiments e ON e.id = c.experiment_id
        WHERE c.operator_family IN (
            ?, COALESCE((SELECT content_sha FROM strategies WHERE sha = ?), ?)
        )
          AND archive_compatibility(e.constellaration_sha, e.config_json) = ?
        """,
        (sha, sha, sha, _strategy_compatibility(conn, sha)),
    ).fetchone()
    compat_key = _strategy_compatibility(conn, sha)
    parent_shas = tuple(
        parent
        for parent, _ in compatible_neighbors(
            conn, sha, compat_key, direction="parents"
        )
    )
    child_shas = tuple(
        child
        for child, _ in compatible_neighbors(
            conn, sha, compat_key, direction="children"
        )
    )
    return StrategySummaryFacts(
        sha=sha,
        archive_compatibility=compat_key,
        summary=str(row["summary"]),
        kind=str(row["kind"]),
        visits=int(row["visits"]),
        reward_ema=float_or_none(row["reward_ema"]),
        surprise_ema=float_or_none(row["surprise_ema"]),
        candidate_count=int(metric_row["candidate_count"]),
        best_violation=float_or_none(metric_row["best_violation"]),
        best_objective=float_or_none(metric_row["best_objective"]),
        parent_shas=parent_shas,
        child_shas=child_shas,
        summary_evidence_version=int(row["summary_evidence_version"]),
        summary_at_version=int(row["summary_at_version"]),
        summary_md=row["summary_md"],
    )


def _strategy_prompt(facts: StrategySummaryFacts) -> str:
    return "\n".join(
        [
            "Summarize the strategy's character, productivity, and lineage role.",
            "Use these SQL-owned facts; do not restate unsupported numbers.",
            f"sha: {facts.sha}",
            f"archive_compatibility: {facts.archive_compatibility}",
            f"one_line_summary: {facts.summary}",
            f"kind: {facts.kind}",
            f"visits: {facts.visits}",
            f"candidate_count: {facts.candidate_count}",
            f"best_violation: {_fmt_float(facts.best_violation)}",
            f"reward_ema: {_fmt_float(facts.reward_ema)}",
            f"surprise_ema: {_fmt_float(facts.surprise_ema)}",
            f"parents: {', '.join(facts.parent_shas) or '(root)'}",
            f"children: {', '.join(facts.child_shas) or '(leaf)'}",
        ]
    )


def _render_strategy_summary(facts: StrategySummaryFacts, prose: str) -> str:
    markers = " ".join(
        [f"[strategy:{facts.sha}]"]
        + [f"[strategy:{parent}]" for parent in facts.parent_shas]
        + [f"[strategy:{child}]" for child in facts.child_shas]
    )
    header = (
        f"{markers} candidates={facts.candidate_count} "
        f"best_violation={_fmt_float(facts.best_violation)} "
        f"best_objective={_fmt_float(facts.best_objective)} "
        f"visits={facts.visits} reward_ema={_fmt_float(facts.reward_ema)} "
        f"surprise_ema={_fmt_float(facts.surprise_ema)}"
    )
    return f"{header}\n{prose}"


def _lineage_summary_facts(
    conn: sqlite3.Connection,
    constellaration_sha: str,
    root_sha: str,
) -> LineageSummaryFacts:
    resolved = compatible_strategy_sha(conn, root_sha, constellaration_sha)
    if resolved is None:
        raise ValueError(
            f"lineage root {root_sha!r} not found for {constellaration_sha!r}"
        )
    root_sha = resolved
    members = compatible_lineage(
        conn,
        root_sha,
        constellaration_sha,
        direction="children",
        depth=_LINEAGE_QUERY_DEPTH,
    )
    if not members:
        raise ValueError(
            f"lineage root {root_sha!r} not found for {constellaration_sha!r}"
        )
    member_shas = tuple(str(row["sha"]) for row in members)
    placeholders = ", ".join("?" for _ in member_shas)
    metric_row = conn.execute(
        f"""
        SELECT
          MIN(m.feasibility) AS best_violation,
          SUM(CASE WHEN m.is_feasible = 1 THEN 1 ELSE 0 END) AS feasible_hits,
          SUM(CASE WHEN m.is_feasible = 0 THEN 1 ELSE 0 END) AS feasible_misses,
          MAX(c.cycle_id) AS max_member_cycle
        FROM candidates c
        LEFT JOIN metrics m ON m.candidate_id = c.id
        JOIN experiments e ON e.id = c.experiment_id
        WHERE c.operator_family IN (
            SELECT COALESCE(s.content_sha, s.sha) FROM strategies s
            WHERE s.sha IN ({placeholders})
            UNION SELECT sha FROM strategies WHERE sha IN ({placeholders})
        )
          AND archive_compatibility(e.constellaration_sha, e.config_json) = ?
        """,
        (*member_shas, *member_shas, constellaration_sha),
    ).fetchone()
    max_archive_cycle = conn.execute(
        """
        SELECT MAX(h.cycle_id) AS max_cycle
        FROM harness_cycles h
        JOIN experiments e ON e.id = h.experiment_id
        WHERE archive_compatibility(e.constellaration_sha, e.config_json) = ?
        """,
        (constellaration_sha,),
    ).fetchone()
    branch_count = int(
        conn.execute(
            f"""
            SELECT COUNT(*) AS count
            FROM strategy_edges
            WHERE parent_sha IN ({placeholders})
              AND child_sha IN ({placeholders})
            """,
            (*member_shas, *member_shas),
        ).fetchone()["count"]
    )
    return LineageSummaryFacts(
        constellaration_sha=constellaration_sha,
        root_sha=root_sha,
        member_shas=member_shas,
        member_count=len(member_shas),
        best_violation=float_or_none(metric_row["best_violation"]),
        max_depth=max(int(row["depth"]) for row in members),
        branch_count=branch_count,
        feasible_hits=int(metric_row["feasible_hits"] or 0),
        feasible_misses=int(metric_row["feasible_misses"] or 0),
        max_member_cycle=_int_or_none(metric_row["max_member_cycle"]),
        max_archive_cycle=_int_or_none(max_archive_cycle["max_cycle"]),
        version=len(member_shas)
        + sum(int(row["summary_evidence_version"]) for row in members),
    )


def _lineage_prompt(facts: LineageSummaryFacts) -> str:
    return "\n".join(
        [
            "Summarize this terminal strategy lineage.",
            f"archive_compatibility: {facts.constellaration_sha}",
            f"root_sha: {facts.root_sha}",
            f"members: {', '.join(facts.member_shas)}",
            f"member_count: {facts.member_count}",
            f"best_violation: {_fmt_float(facts.best_violation)}",
            f"max_depth: {facts.max_depth}",
            f"branch_count: {facts.branch_count}",
            f"feasible_hits: {facts.feasible_hits}",
            f"feasible_misses: {facts.feasible_misses}",
        ]
    )


def _render_lineage_summary(facts: LineageSummaryFacts, prose: str) -> str:
    markers = " ".join(f"[strategy:{sha}]" for sha in facts.member_shas)
    header = (
        f"{markers} lineage_root={facts.root_sha} "
        f"member_count={facts.member_count} "
        f"best_violation={_fmt_float(facts.best_violation)} "
        f"max_depth={facts.max_depth} branch_count={facts.branch_count} "
        f"feasible_hits={facts.feasible_hits} "
        f"feasible_misses={facts.feasible_misses}"
    )
    return f"{header}\n{prose}"


def _strategy_compatibility(conn: sqlite3.Connection, sha: str) -> str:
    row = conn.execute(
        """
        SELECT e.id
        FROM strategies s
        JOIN experiments e ON e.id = s.experiment_id
        WHERE s.sha = ?
        """,
        (sha,),
    ).fetchone()
    if row is None:
        raise ValueError(f"strategy {sha!r} not found")
    return experiment_compatibility(conn, int(row["id"]))


def index_strategy_summary(conn: sqlite3.Connection, sha: str) -> bool:
    """Ensure one existing ``summary_md`` row is present in archive search."""
    store = wrap_existing(conn)
    node = store.get_node(sha)
    if node is None:
        raise ValueError(f"strategy {sha!r} not found")
    summary = node.summary_md
    if summary is None or not str(summary).strip():
        return False
    _upsert_search_doc(
        conn,
        kind="strategy",
        constellaration_sha=_strategy_compatibility(conn, sha),
        sha=sha,
        summary=str(summary),
    )
    return True


def restore_strategy_summary(conn: sqlite3.Connection, sha: str) -> bool:
    """Restore a saved summary only when its former solver-wide inputs were safe.

    Historical summaries have no recorded scoring scope. Keep ambiguous bytes
    unchanged; normal scoped generation and explicit indexing remain available.
    """
    row = conn.execute(
        "SELECT summary_md FROM strategies WHERE sha = ?", (sha,)
    ).fetchone()
    if row is None:
        raise ValueError(f"strategy {sha!r} not found")
    if row[0] is None or not str(row[0]).strip():
        return False
    compat_key = _strategy_compatibility(conn, sha)
    if (
        conn.execute(
            """
        SELECT 1 FROM strategy_search_docs
        WHERE kind = 'strategy' AND constellaration_sha = ? AND sha = ? AND summary = ?
        """,
            (compat_key, sha, row[0]),
        ).fetchone()
        is not None
    ):
        return True
    ambiguous = conn.execute(
        """
        SELECT EXISTS (
            SELECT 1 FROM strategies s
            JOIN experiments owner ON owner.id = s.experiment_id
            JOIN candidates c ON c.operator_family IN (s.sha, COALESCE(s.content_sha, s.sha))
            JOIN experiments source ON source.id = c.experiment_id
            WHERE s.sha = ?
              AND source.constellaration_sha = owner.constellaration_sha
              AND archive_compatibility(source.constellaration_sha, source.config_json) != ?
        ) OR EXISTS (
            SELECT 1 FROM strategies s
            JOIN experiments owner ON owner.id = s.experiment_id
            JOIN strategy_edges edge ON edge.parent_sha = s.sha OR edge.child_sha = s.sha
            JOIN strategies neighbor ON neighbor.sha = CASE
                WHEN edge.parent_sha = s.sha THEN edge.child_sha ELSE edge.parent_sha END
            JOIN experiments source ON source.id = neighbor.experiment_id
            WHERE s.sha = ?
              AND source.constellaration_sha = owner.constellaration_sha
              AND archive_compatibility(source.constellaration_sha, source.config_json) != ?
        )
        """,
        (sha, compat_key, sha, compat_key),
    ).fetchone()[0]
    if ambiguous:
        return False
    return index_strategy_summary(conn, sha)


def _upsert_search_doc(
    conn: sqlite3.Connection,
    *,
    kind: str,
    constellaration_sha: str,
    sha: str,
    summary: str,
) -> None:
    # Avoid firing full-text delete/insert triggers for an unchanged document.
    existing = conn.execute(
        """
        SELECT kind, constellaration_sha, sha, summary
        FROM strategy_search_docs WHERE doc_key = ?
        """,
        (f"{kind}:{constellaration_sha}:{sha}",),
    ).fetchone()
    if existing is not None and tuple(existing) == (
        kind,
        constellaration_sha,
        sha,
        summary,
    ):
        return
    wrap_existing(conn).index_doc(
        kind=kind,
        sha=sha,
        summary=summary,
        compat_key=constellaration_sha,
    )


def _one_paragraph(text: str) -> str:
    compact = " ".join(text.split())
    return compact[:_STRATEGY_PROSE_CHAR_CAP]


def _int_or_none(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, int | float | str):
        return int(value)
    raise TypeError(f"expected integer SQLite value, got {type(value).__name__}")


def _fmt_float(value: float | None) -> str:
    return "-" if value is None else f"{value:.4g}"


__all__ = [
    "SummaryLLM",
    "index_strategy_summary",
    "report_archive_summaries",
    "restore_strategy_summary",
    "summarize_lineage",
    "summarize_strategy",
]
