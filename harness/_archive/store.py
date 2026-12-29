"""Read and update the harness archive on a caller-owned SQLite connection."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from harness._archive import ArchiveConfig, Node, SearchHit


class ArchiveError(RuntimeError):
    """The requested archive operation would violate the stored identity."""


def _fts5_phrase(query: str) -> str:
    """Encode a user string as one FTS5 phrase (quotes doubled)."""
    text = query.strip()
    if not text:
        raise ArchiveError("search query is empty")
    return '"' + text.replace('"', '""') + '"'


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None


_SELECT_NODES = """
    SELECT s.sha, s.summary, s.kind, s.reward_ema, s.surprise_ema, s.visits,
           s.feasibility_distance_ema, s.feasible_count, s.summary_md,
           s.experiment_id, s.summary_evidence_version, s.constraint_overshoot_json,
           e.constellaration_sha AS compat_key,
           (SELECT COUNT(*) FROM strategy_edges ed WHERE ed.parent_sha = s.sha)
             AS children_count
    FROM strategies s JOIN experiments e ON e.id = s.experiment_id
"""


@dataclass(frozen=True)
class ArchiveStore:
    _conn: sqlite3.Connection
    _compat_key: str

    def load_nodes(self) -> list[Node]:
        rows = self._conn.execute(
            _SELECT_NODES
            + " WHERE (? = '' OR e.constellaration_sha = ?) ORDER BY s.sha",
            (self._compat_key, self._compat_key),
        )
        return [Node(**row) for row in rows]

    def get_node(self, sha: str) -> Node | None:
        row = self._conn.execute(_SELECT_NODES + " WHERE s.sha = ?", (sha,)).fetchone()
        return None if row is None else Node(**row)

    def put_node(self, node: Node) -> None:
        """Update evidence only if the stored strategy still has the same solver."""
        cursor = self._conn.execute(
            """
            UPDATE strategies
            SET summary = ?, kind = ?, reward_ema = ?, surprise_ema = ?, visits = ?,
                feasibility_distance_ema = ?, feasible_count = ?, summary_md = ?,
                summary_evidence_version = ?, constraint_overshoot_json = ?
            WHERE sha = ? AND experiment_id IN (
                SELECT id FROM experiments WHERE constellaration_sha = ?
            )
            """,
            (
                node.summary,
                node.kind,
                node.reward_ema,
                node.surprise_ema,
                node.visits,
                node.feasibility_distance_ema,
                node.feasible_count,
                node.summary_md,
                node.summary_evidence_version,
                node.constraint_overshoot_json,
                node.sha,
                node.compat_key,
            ),
        )
        if cursor.rowcount != 1:
            raise ArchiveError(f"missing or incompatible strategy {node.sha!r}")

    def lineage_summary(self, sha: str) -> tuple[str, int, float | None, str] | None:
        if not _table_exists(self._conn, "strategy_lineage_summaries"):
            return None
        row = self._conn.execute(
            """
            SELECT summary_md, member_count, best_violation, terminal_state
            FROM strategy_lineage_summaries
            WHERE constellaration_sha = ? AND root_sha = ?
            """,
            (self._compat_key, sha),
        ).fetchone()
        if row is None:
            return None
        violation = row["best_violation"]
        return (
            str(row["summary_md"]),
            int(row["member_count"]),
            None if violation is None else float(violation),
            str(row["terminal_state"]),
        )

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        compat_key = self._compat_key
        match = _fts5_phrase(query)
        rows = self._conn.execute(
            """
            SELECT
              d.kind,
              d.sha,
              snippet(strategy_search, 0, '[', ']', '...', 12) AS snippet,
              bm25(strategy_search) AS rank
            FROM strategy_search
            JOIN strategy_search_docs d ON d.id = strategy_search.rowid
            WHERE strategy_search MATCH ?
              AND (? = '' OR d.constellaration_sha = ?)
            ORDER BY rank ASC
            LIMIT ?
            """,
            (match, compat_key, compat_key, int(k)),
        ).fetchall()
        return [
            SearchHit(
                kind=str(row["kind"]),
                sha=str(row["sha"]),
                snippet=str(row["snippet"]),
                rank=float(row["rank"]),
            )
            for row in rows
        ]

    def index_doc(
        self, *, kind: str, sha: str, summary: str, compat_key: str | None = None
    ) -> None:
        if compat_key is None:
            compat_key = self._compat_key
        doc_key = f"{kind}:{compat_key}:{sha}"
        self._conn.execute(
            """
            INSERT INTO strategy_search_docs
                (doc_key, kind, constellaration_sha, sha, summary)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(doc_key) DO UPDATE SET
                kind = excluded.kind,
                constellaration_sha = excluded.constellaration_sha,
                sha = excluded.sha,
                summary = excluded.summary
            """,
            (doc_key, kind, compat_key, sha, summary),
        )


def wrap_existing(
    conn: sqlite3.Connection, config: ArchiveConfig | None = None
) -> ArchiveStore:
    """Borrow a live connection without initializing, migrating or committing it."""
    conn.row_factory = sqlite3.Row
    return ArchiveStore(conn, config.compat_key if config is not None else "")
