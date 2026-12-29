"""Proxima-only descriptor encoding. The archive package is host-agnostic."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import replace
from typing import Literal

from harness._archive import Node

_IOTA_BAND_VALUES = {
    "lt_0p15": 0.0,
    "0p15_0p20": 1.0,
    "0p20_0p30": 2.0,
    "gte_0p30": 3.0,
}
_ASPECT_BAND_VALUES = {
    "lt_7p0": 0.0,
    "7p0_10p0": 1.0,
    "gte_10p0": 2.0,
}
_ELONGATION_BAND_VALUES = {
    "lt_2p5": 0.0,
    "2p5_4p0": 1.0,
    "gte_4p0": 2.0,
}
_DESCRIPTOR_KEYS = frozenset(
    {"nfp", "aspect_band", "triangularity_sign", "iota_band", "elongation_band"}
)


# Strategy and experiment aliases are shared by the archive queries below.
CLEAN_STRATEGY_SQL = """NOT EXISTS (
    SELECT 1 FROM candidates c JOIN experiments ce ON ce.id=c.experiment_id
    WHERE c.operator_family=s.sha AND
      COALESCE(json_extract(ce.config_json, '$.problem'), '') !=
      COALESCE(json_extract(e.config_json, '$.problem'), ''))"""


def archive_compatibility(solver: str, config_json: str) -> str:
    """Bind numeric archive evidence to the problem and scoring runtime."""
    problem = json.loads(config_json).get("problem")
    return solver if problem is None else f"{solver}|problem:{problem}"


def register_archive_compatibility(conn: sqlite3.Connection) -> None:
    # Replacing a function while another cursor is active fails with SQLITE_BUSY.
    # The function registry belongs to this connection, including read-only opens.
    if conn.execute(
        "SELECT 1 FROM pragma_function_list "
        "WHERE name='archive_compatibility' AND narg=2 AND type='s' LIMIT 1"
    ).fetchone():
        return
    conn.create_function(
        "archive_compatibility", 2, archive_compatibility, deterministic=True
    )


def compatible_strategy_shas(conn: sqlite3.Connection, compat_key: str) -> set[str]:
    """Return clean archive identities for this problem and runtime in one query."""
    register_archive_compatibility(conn)
    return {
        str(row[0])
        for row in conn.execute(
            f"""SELECT s.sha FROM strategies s JOIN experiments e ON e.id=s.experiment_id
        WHERE archive_compatibility(e.constellaration_sha, e.config_json)=?
        AND {CLEAN_STRATEGY_SQL}""",
            (compat_key,),
        )
    }


def compatible_nodes(
    nodes: list[Node], conn: sqlite3.Connection, compat_key: str
) -> list[Node]:
    """Filter package nodes to one host scoring contract before ranking."""
    eligible = compatible_strategy_shas(conn, compat_key)
    return [node for node in nodes if node.sha in eligible]


def experiment_compatibility(conn: sqlite3.Connection, experiment_id: int) -> str:
    """Return the problem and runtime governing an experiment's archive evidence."""
    register_archive_compatibility(conn)
    row = conn.execute(
        "SELECT constellaration_sha, config_json FROM experiments WHERE id = ?",
        (experiment_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"experiment {experiment_id!r} not found")
    return archive_compatibility(str(row[0]), str(row[1]))


def compatible_strategy_sha(
    conn: sqlite3.Connection, sha: str, compat_key: str
) -> str | None:
    """Resolve an archive or content SHA to an existing compatible strategy."""
    register_archive_compatibility(conn)
    row = conn.execute(
        f"""
        SELECT s.sha FROM strategies s JOIN experiments e ON e.id = s.experiment_id
        WHERE (s.sha = ? OR COALESCE(s.content_sha, s.sha) = ?)
          AND archive_compatibility(e.constellaration_sha, e.config_json) = ?
          AND {CLEAN_STRATEGY_SQL}
        ORDER BY CASE WHEN s.sha = ? THEN 0 ELSE 1 END, s.sha LIMIT 1
        """,
        (sha, sha, compat_key, sha),
    ).fetchone()
    return None if row is None else str(row[0])


def compatible_neighbors(
    conn: sqlite3.Connection,
    sha: str,
    compat_key: str,
    *,
    direction: Literal["parents", "children"],
) -> tuple[tuple[str, str], ...]:
    """Expose adjacent strategies with compatible evidence."""
    if direction == "parents":
        node, anchor = "parent_sha", "child_sha"
    else:
        node, anchor = "child_sha", "parent_sha"
    register_archive_compatibility(conn)
    rows = conn.execute(
        f"""SELECT s.sha, s.summary
            FROM strategy_edges edge JOIN strategies s ON s.sha = edge.{node}
            JOIN experiments e ON e.id = s.experiment_id
            WHERE edge.{anchor} = ?
              AND archive_compatibility(e.constellaration_sha, e.config_json) = ?
              AND {CLEAN_STRATEGY_SQL}
            ORDER BY s.sha""",
        (sha, compat_key),
    )
    return tuple((str(row[0]), str(row[1] or "")) for row in rows)


def compatible_lineage(
    conn: sqlite3.Connection,
    sha: str,
    compat_key: str,
    *,
    direction: Literal["parents", "children"],
    depth: int,
) -> list[sqlite3.Row]:
    """Walk only edges within this solver, visiting a shared ancestor or child once."""
    start, end = (
        ("child_sha", "parent_sha")
        if direction == "parents"
        else ("parent_sha", "child_sha")
    )
    register_archive_compatibility(conn)
    return conn.execute(
        f"""WITH RECURSIVE
            compatible AS (
                SELECT s.* FROM strategies s JOIN experiments e ON e.id = s.experiment_id
                WHERE archive_compatibility(e.constellaration_sha, e.config_json) = ?
                  AND {CLEAN_STRATEGY_SQL}
            ),
            walk(sha, depth) AS (
                SELECT sha, 0 FROM compatible WHERE sha = ?
                UNION
                SELECT next.sha, w.depth + 1 FROM walk w
                JOIN strategy_edges edge ON edge.{start} = w.sha
                JOIN compatible next ON next.sha = edge.{end} WHERE w.depth < ?
            )
            SELECT s.sha, MIN(w.depth) AS depth, COALESCE(s.summary_md, s.summary) AS summary,
                   s.kind, s.summary_evidence_version,
                   (SELECT COUNT(*) FROM strategy_edges e JOIN compatible parent ON parent.sha = e.parent_sha
                    WHERE e.child_sha = s.sha) AS parent_count
            FROM walk w JOIN compatible s ON s.sha = w.sha
            GROUP BY s.sha ORDER BY depth, s.sha""",
        (compat_key, sha, depth),
    ).fetchall()


def strategy_archive_sha(
    conn: sqlite3.Connection, content_sha: str, compat_key: str
) -> str:
    """Choose an archive key without mixing identical text across solver revisions.

    Existing content keys remain valid. A collision under another revision gets
    a deterministic 12-hex alias; content_sha preserves portable text identity.
    """
    existing = compatible_strategy_sha(conn, content_sha, compat_key)
    if existing is not None:
        return existing
    occupied = conn.execute(
        "SELECT 1 FROM strategies WHERE sha = ?", (content_sha,)
    ).fetchone()
    if occupied is None:
        return content_sha
    alias = hashlib.sha256(f"{compat_key}\0{content_sha}".encode()).hexdigest()[:12]
    if conn.execute("SELECT 1 FROM strategies WHERE sha = ?", (alias,)).fetchone():
        raise ValueError(f"strategy archive key collision for {content_sha!r}")
    return alias


def _parse_descriptor(
    descriptor_json: str | None,
) -> tuple[tuple[object, ...] | None, tuple[float, ...] | None]:
    if descriptor_json is None:
        return None, None
    descriptor = json.loads(descriptor_json)
    if not isinstance(descriptor, dict) or not _DESCRIPTOR_KEYS.issubset(descriptor):
        return None, None
    cell = (
        int(descriptor["nfp"]),
        str(descriptor["aspect_band"]),
        str(descriptor["iota_band"]),
        str(descriptor["elongation_band"]),
        int(descriptor["triangularity_sign"]),
    )
    vector = (
        float(descriptor["nfp"]) / 10.0,
        _ASPECT_BAND_VALUES[str(descriptor["aspect_band"])],
        float(descriptor["triangularity_sign"]),
        _IOTA_BAND_VALUES[str(descriptor["iota_band"])],
        _ELONGATION_BAND_VALUES[str(descriptor["elongation_band"])],
    )
    return cell, vector


def enrich_nodes(nodes: list[Node], conn: sqlite3.Connection) -> list[Node]:
    rows = conn.execute(
        "SELECT sha, behavior_descriptor_json FROM strategies"
    ).fetchall()
    by_sha = {str(row[0]): row[1] for row in rows}
    enriched: list[Node] = []
    for node in nodes:
        cell, vector = _parse_descriptor(by_sha.get(node.sha))
        if cell is None:
            enriched.append(node)
            continue
        enriched.append(replace(node, cell=cell, behavior_vector=vector))
    return enriched
