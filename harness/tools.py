"""Tool surface for the multi-turn agent.

Tools are exposed via ReAct text protocol. The dispatcher receives a
:class:`ToolCall` parsed from the agent's response and returns a
:class:`ToolResult` to be appended to the message history.

State that persists across tool calls within a cycle lives in
:class:`ToolContext`. The cycle session owns the context.
"""

from __future__ import annotations

import json
import os
import re
import signal
import sqlite3
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ai_scientist.memory.repository import hash_payload
from ai_scientist.p3_enqueue import (
    experiment_config,
    require_isolated_experiment,
    validate_qualified_design_ancestry,
)
from harness._archive import ArchiveConfig
from harness._archive.store import wrap_existing
from harness.archive_proxima import (
    compatible_lineage,
    compatible_neighbors,
    compatible_strategy_sha,
    compatible_strategy_shas,
    experiment_compatibility,
    strategy_archive_sha,
)
from harness.canonicalize import canonicalize_boundary
from harness.cold_start import validate_staged_seeds
from harness.lessons import render_recent_lessons
from harness.promote import (
    FrontmatterError,
    admit_strategy_declaration,
    compute_strategy_sha,
)
from harness.proposal_helpers import stage_candidate, validate_parent_design_hashes
from harness.sandbox import execute_sandboxed
from harness.strategy_config import StrategyArchiveConfig
from harness.types import (
    collect_strategy_files,
    is_candidate_json_name,
    summary_excerpt,
)

# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    """A parsed tool invocation from the agent's response."""

    id: str
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """The dispatcher's response to a single tool call."""

    id: str
    name: str
    ok: bool
    payload: Any  # JSON-serializable


@dataclass
class ToolContext:
    """Per-cycle state the dispatcher mutates as tools run.

    The cycle session owns this and reads :attr:`done`/`stop_run`/
    :attr:`candidates_written`/`notes_content` after the dispatch loop ends.
    """

    run_dir: Path
    staging_dir: Path
    db_path: Path
    # Persistent per-leaf scratch space (governor-computed, like ``staging_dir``).
    # ``write_file`` writes here and the sandbox copies it in/out of each
    # ``run_python`` call so it survives across calls AND cycles. ``None`` on
    # legacy/test paths that never set up a workspace.
    workspace_dir: Path | None = None
    candidates_written: list[Path] = field(default_factory=list)
    notes_content: str | None = None
    done: bool = False
    stop_run: bool = False
    done_reason: str | None = None
    stop_reason: str | None = None
    prior_runs_glob: str | None = None
    constellaration_sha: str | None = None
    # Problem id ("p1"/"p2"/"p3") the leaf is optimizing. Selects the problem
    # instance + constraint names for evaluate_boundary's feasibility probe.
    problem: str = "p1"
    # Count of non-terminal tool calls that returned ok=False in this cycle.
    # Used by ``run_cycle`` to classify ``empty_output_done`` — a cycle that
    # ended with no candidates emitted AND at least one failed tool call,
    # which is distinct from a clean no-improvement cycle (see live evidence
    # in experiment 37 cycle 10: agent emitted run_python with empty cands
    # list; sandbox raised ValueError; agent had already bundled ``done``).
    tool_failure_count: int = 0
    strategy_archive: StrategyArchiveConfig | None = None
    alm_refine_calls: dict[str, int] = field(
        default_factory=lambda: {"scout": 0, "refine": 0, "thorough": 0}
    )
    # Per-fidelity evaluate_boundary call counter, checked against the
    # per-mode cycle budget in StrategyArchiveConfig before each probe.
    eval_probe_calls: dict[str, int] = field(
        default_factory=lambda: {"low": 0, "high": 0}
    )
    # SSOT for ALM pool size, set by the governor at the tool boundary so a
    # leaf-supplied ``args["num_workers"]`` is clamped against the cap that
    # already accounts for active VMEC workers + active leaves. ``None`` =
    # leaf-only / test path → fall back to ``alm_refine``'s built-in
    # ``min(cpu_count(), 48)`` ceiling.
    alm_max_workers: int | None = None
    experiment_id: int | None = None
    qualified_design_inputs: bool = False
    allowed_field_periods: tuple[int, ...] | None = None
    prioritize_candidate_index: bool = False
    # Validate attribution before publishing candidates or qualified source receipts.
    require_strategy_tags: bool = False

    @property
    def can_author_strategies(self) -> bool:
        archive = self.strategy_archive
        return (
            archive is not None
            and archive.enabled
            and archive.promote_strategies_post_cycle
        )


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ToolError(Exception):
    """Raised by individual tool handlers; converted to ``ok=False`` by dispatcher."""


class _QualifiedParentAdmissionError(ToolError):
    """The qualified ancestry gate failed before launching proposal Python."""


class _ProposalTagError(ToolError):
    """A proposal batch needs corrected strategy attribution before retrying."""


PAYLOAD_KEY_PRE_EXECUTION_REJECTION = "rejected_before_execution"
QUALIFIED_PARENT_ADMISSION_REJECTION = "qualified_parent_admission"
PAYLOAD_KEY_PROPOSAL_TAG_REJECTED = "proposal_tag_rejected"


_UNQUALIFIED_TOOLS = frozenset(
    {
        "evaluate_boundary",
        "list_files",
        "list_recent_lessons",
        "read_file",
        "refine_with_alm_ngopt",
        "write_candidate",
        "write_file",
    }
)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def dispatch(call: ToolCall, ctx: ToolContext) -> ToolResult:
    """Run a single tool call against the context and return its result."""
    handler = _HANDLERS.get(call.name)
    if handler is None:
        return ToolResult(
            id=call.id,
            name=call.name,
            ok=False,
            payload={"error": f"unknown tool: {call.name}"},
        )
    try:
        if ctx.qualified_design_inputs and call.name in _UNQUALIFIED_TOOLS:
            raise ToolError(f"{call.name} is unavailable in a qualified design trial")
        payload = handler(call.args, ctx)
    except ToolError as exc:
        error_payload: dict[str, object] = {"error": str(exc)}
        if isinstance(exc, _ProposalTagError):
            error_payload[PAYLOAD_KEY_PROPOSAL_TAG_REJECTED] = True
        if isinstance(exc, _QualifiedParentAdmissionError):
            error_payload[PAYLOAD_KEY_PRE_EXECUTION_REJECTION] = (
                QUALIFIED_PARENT_ADMISSION_REJECTION
            )
        return ToolResult(id=call.id, name=call.name, ok=False, payload=error_payload)
    return ToolResult(id=call.id, name=call.name, ok=True, payload=payload)


# ---------------------------------------------------------------------------
# Path safety (used by read_file, list_files, write_candidate, write_notes)
# ---------------------------------------------------------------------------


def _resolve_under(root: Path, raw: str) -> Path:
    """Resolve ``raw`` against ``root`` and verify the result is contained.

    Uses ``os.path.realpath`` so symlinks are followed and case-folded compare
    handles macOS case-insensitive filesystems. Raises :class:`ToolError` on
    any escape attempt or on a symlinked path component.
    """
    if not raw:
        raise ToolError("path is required")
    candidate = (root / raw) if not Path(raw).is_absolute() else Path(raw)
    real_root = os.path.realpath(root)
    real_path = os.path.realpath(candidate)
    if not _path_contains(real_root, real_path):
        raise ToolError(f"path escapes RUN_DIR: {raw}")
    return Path(real_path)


def _path_contains(parent: str, child: str) -> bool:
    parent_norm = os.path.normcase(os.path.normpath(parent)) + os.sep
    child_norm = os.path.normcase(os.path.normpath(child))
    return child_norm == parent_norm[:-1] or child_norm.startswith(parent_norm)


# ---------------------------------------------------------------------------
# query_db: read-only SELECT against wm.sqlite
# ---------------------------------------------------------------------------


# Statement-type allowlist. Defense in depth on top of read-only URI mode.
_SQL_PREFIX_ALLOWED = re.compile(
    r"^\s*(?:--[^\n]*\n|/\*.*?\*/|\s)*"
    r"(SELECT|WITH|EXPLAIN)\b",
    re.IGNORECASE | re.DOTALL,
)
_SQL_FORBIDDEN_TOKENS = re.compile(
    r"\b(?:PRAGMA|ATTACH|DETACH|VACUUM|REINDEX|LOAD_EXTENSION|"
    r"EVAL|INSERT|UPDATE|DELETE|REPLACE|CREATE|DROP|ALTER|TRUNCATE)\b",
    re.IGNORECASE,
)
_SQL_QUERY_TIMEOUT_S = 30
_SQL_RESULT_BYTES_CAP = 256 * 1024
_SQL_DEFAULT_LIMIT = 1000
_DRILLDOWN_BYTES_CAP = 4 * 1024


def _connect_db_readonly(ctx: ToolContext) -> sqlite3.Connection:
    uri = f"file:{quote(str(ctx.db_path.resolve()), safe='/')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    if ctx.qualified_design_inputs:
        try:
            conn.execute("BEGIN")
            if ctx.experiment_id is None:
                raise ValueError("qualified design trial requires an experiment_id")
            require_isolated_experiment(conn, ctx.experiment_id, ctx.problem)
        except (sqlite3.Error, ValueError) as exc:
            conn.close()
            raise ToolError(str(exc)) from None
    return conn


def _hide_conductor_shadows(
    action: int,
    table: str | None,
    column: str | None,
    _database: str | None,
    _inner: str | None,
) -> int:
    # SQLite substitutes NULL for protected columns, including SELECT *.
    if (
        action == sqlite3.SQLITE_READ
        and table == "conductor_decisions"
        and column
        in (
            "shadow_plan_json",
            "signal_shadow_plan_json",
        )
    ):
        return sqlite3.SQLITE_IGNORE
    return sqlite3.SQLITE_OK


def _query_db(args: dict, ctx: ToolContext) -> dict:
    sql_raw = args.get("sql", "")
    if not isinstance(sql_raw, str) or not sql_raw.strip():
        raise ToolError("sql is required (non-empty string)")
    sql = sql_raw.strip().rstrip(";")
    if ";" in sql:
        raise ToolError("only single-statement queries allowed")
    if not _SQL_PREFIX_ALLOWED.match(sql):
        raise ToolError("only SELECT, WITH, EXPLAIN statements allowed")
    if _SQL_FORBIDDEN_TOKENS.search(sql):
        raise ToolError("forbidden token in SQL (DML/DDL/PRAGMA/ATTACH/extension)")

    if "limit" not in sql.lower():
        sql = f"{sql} LIMIT {_SQL_DEFAULT_LIMIT}"

    conn = _connect_db_readonly(ctx)
    try:
        if ctx.qualified_design_inputs:
            conn.set_authorizer(_hide_conductor_shadows)
        with _alarm_timeout(_SQL_QUERY_TIMEOUT_S):
            cursor = conn.execute(sql)
            cols = [c[0] for c in cursor.description] if cursor.description else []
            rows = cursor.fetchall()
    except sqlite3.OperationalError as exc:
        raise ToolError(f"sqlite error: {exc}") from None
    finally:
        conn.close()

    payload = {"columns": cols, "rows": [list(r) for r in rows]}
    encoded = json.dumps(payload, default=_json_default)
    if len(encoded.encode()) > _SQL_RESULT_BYTES_CAP:
        raise ToolError(
            f"result exceeds {_SQL_RESULT_BYTES_CAP} bytes; tighten the query"
        )
    return payload


def _json_default(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    raise TypeError(f"unserialisable type: {type(value).__name__}")


# ---------------------------------------------------------------------------
# Strategy Archive drill-down tools
# ---------------------------------------------------------------------------


def _bounded_markdown(text: str) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= _DRILLDOWN_BYTES_CAP:
        return text
    clipped = encoded[:_DRILLDOWN_BYTES_CAP].decode("utf-8", errors="ignore").rstrip()
    return clipped + "\n\n[truncated]"


def _expand_strategy(args: dict, ctx: ToolContext) -> dict:
    sha_arg = args.get("sha", "")
    if not isinstance(sha_arg, str) or not sha_arg.strip():
        raise ToolError("sha is required (non-empty string)")
    sha = sha_arg.strip()
    include_candidates = bool(args.get("include_candidates", True))
    n_candidates = int(args.get("n_candidates", 5))

    conn = _connect_db_readonly(ctx)
    try:
        constellaration_sha = _active_constellaration_sha(conn, ctx)
        sha = _resolve_archive_sha(conn, sha, constellaration_sha)
        store = wrap_existing(conn)
        node = store.get_node(sha)
        if node is None:
            raise ToolError(f"strategy not found: {sha}")
        parents = compatible_neighbors(
            conn, sha, constellaration_sha, direction="parents"
        )
        children = compatible_neighbors(
            conn, sha, constellaration_sha, direction="children"
        )
        candidates = (
            _recent_strategy_candidates(
                conn, sha, constellaration_sha, n=max(0, n_candidates)
            )
            if include_candidates
            else ()
        )
        content_sha = conn.execute(
            "SELECT COALESCE(content_sha, sha) FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()[0]
        provenance = (
            _strategy_import_provenance(conn, int(node.experiment_id))
            if node.experiment_id is not None
            else ""
        )
    finally:
        conn.close()

    summary_text = node.summary_md or node.summary
    lines = [
        f"## Strategy {sha}",
        "",
        str(summary_text),
        "",
        f"- kind: {node.kind}",
        f"- visits: {node.visits}",
        f"- reward_ema: {_fmt_metric(node.reward_ema)}",
        f"- surprise_ema: {_fmt_metric(node.surprise_ema)}",
        f"- parents: {_format_sha_list(parents)}",
        f"- children: {_format_sha_list(children)}",
        (
            "- provenance: "
            f"experiment_id={node.experiment_id} -> "
            f"constellaration_sha={constellaration_sha}"
            f"{provenance}"
        ),
    ]
    rationale = Path("strategies") / f"{content_sha}.md"
    if (ctx.run_dir / rationale).is_file():
        lines.append(f"- rationale: {rationale.as_posix()}")
    if include_candidates:
        lines.extend(["", "### Recent candidates"])
        if candidates:
            lines.extend(candidates)
        else:
            lines.append("- no candidates recorded for this strategy")
    return {"markdown": _bounded_markdown("\n".join(lines))}


def _resolve_archive_sha(conn: sqlite3.Connection, sha: str, compat_key: str) -> str:
    resolved = compatible_strategy_sha(conn, sha, compat_key)
    if resolved is None:
        raise ToolError(f"strategy not found: {sha}")
    return resolved


def _recent_strategy_candidates(
    conn: sqlite3.Connection,
    sha: str,
    constellaration_sha: str,
    *,
    n: int,
) -> tuple[str, ...]:
    rows = conn.execute(
        """
        SELECT
          c.id, c.status,
          json_extract(c.params_json, '$.n_field_periods') AS nfp,
          m.is_feasible,
          m.feasibility,
          json_extract(m.raw_json, '$.metrics.max_elongation') AS max_elongation
        FROM candidates c
        LEFT JOIN metrics m ON m.candidate_id = c.id
        JOIN experiments ex ON ex.id = c.experiment_id
        WHERE c.operator_family = ? AND archive_compatibility(ex.constellaration_sha, ex.config_json) = ?
        ORDER BY c.id DESC
        LIMIT ?
        """,
        (sha, constellaration_sha, int(n)),
    ).fetchall()
    return tuple(
        "- "
        f"candidate_id={row['id']} status={row['status']} "
        f"feasible={row['is_feasible']} violation={_fmt_metric(row['feasibility'])} "
        f"max_elongation={_fmt_metric(row['max_elongation'])} nfp={row['nfp']}"
        for row in rows
    )


def _strategy_import_provenance(conn: sqlite3.Connection, experiment_id: int) -> str:
    row = conn.execute(
        """
        SELECT source_db_fingerprint, source_db_path_last_seen
        FROM imported_run_experiments
        WHERE local_experiment_id = ?
        ORDER BY imported_at DESC
        LIMIT 1
        """,
        (int(experiment_id),),
    ).fetchone()
    if row is None:
        return ""
    return (
        f" -> source_db_fingerprint={row['source_db_fingerprint']} "
        f"source_db_path_last_seen={row['source_db_path_last_seen']}"
    )


def _format_sha_list(items: tuple[tuple[str, str], ...]) -> str:
    if not items:
        return "(none)"
    return ", ".join(f"{sha}: {summary}" for sha, summary in items)


def _fmt_metric(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, int | float | str):
        return f"{float(value):.4g}"
    raise TypeError(f"expected numeric SQLite value, got {type(value).__name__}")


def _list_recent_lessons(args: dict, ctx: ToolContext) -> dict:
    n = int(args.get("n", 3))
    return {
        "markdown": render_recent_lessons(
            ctx.prior_runs_glob,
            n=n,
            exclude_db_path=ctx.db_path,
        )
    }


def _search_archive(args: dict, ctx: ToolContext) -> dict:
    query_arg = args.get("query", "")
    if not isinstance(query_arg, str) or not query_arg.strip():
        raise ToolError("query is required (non-empty string)")
    k = int(args.get("k", 5))
    conn = _connect_db_readonly(ctx)
    try:
        compat_key = _active_constellaration_sha(conn, ctx)
        store = wrap_existing(conn, replace(ArchiveConfig(), compat_key=compat_key))
        # A strategy can own both a strategy and a lineage document. Read the
        # scoped hits before trimming so excluded evidence cannot occupy slots.
        doc_count = conn.execute(
            "SELECT COUNT(*) FROM strategy_search_docs WHERE constellaration_sha = ?",
            (compat_key,),
        ).fetchone()[0]
        hits = store.search(query_arg.strip(), k=doc_count)
        eligible = compatible_strategy_shas(conn, compat_key)
        hits = [hit for hit in hits if hit.sha in eligible][: max(0, k)]
    except sqlite3.OperationalError as exc:
        raise ToolError(f"sqlite search error: {exc}") from None
    finally:
        conn.close()
    if not hits:
        return {"markdown": "No archive search results."}
    lines = ["## Archive search results"]
    lines.extend(
        f"- {hit.kind} {hit.sha} rank={hit.rank:.4g}: {hit.snippet}" for hit in hits
    )
    return {"markdown": _bounded_markdown("\n".join(lines))}


def _expand_lineage(args: dict, ctx: ToolContext) -> dict:
    root_arg = args.get("root_sha", "")
    if not isinstance(root_arg, str) or not root_arg.strip():
        raise ToolError("root_sha is required (non-empty string)")
    root_sha = root_arg.strip()
    depth = int(args.get("depth", 3))
    conn = _connect_db_readonly(ctx)
    try:
        constellaration_sha = _active_constellaration_sha(conn, ctx)
        store = wrap_existing(
            conn,
            replace(ArchiveConfig(), compat_key=constellaration_sha),
        )
        root_sha = _resolve_archive_sha(conn, root_sha, constellaration_sha)
        summary = store.lineage_summary(root_sha)
        tree_rows = compatible_lineage(
            conn,
            root_sha,
            constellaration_sha,
            direction="children",
            depth=max(0, depth),
        )
    finally:
        conn.close()
    if not tree_rows:
        raise ToolError(f"lineage root not found: {root_sha}")
    lines = [f"## Lineage {root_sha}"]
    if summary is not None:
        summary_md, member_count, best_violation, terminal_state = summary
        lines.extend(
            [
                "",
                summary_md,
                "",
                (
                    "- lineage_summary: "
                    f"members={member_count} "
                    f"best_violation={_fmt_metric(best_violation)} "
                    f"terminal_state={terminal_state}"
                ),
            ]
        )
    lines.extend(["", "### Tree"])
    for row in tree_rows:
        indent = "  " * row["depth"]
        lines.append(
            f"- {indent}{row['sha']}: {summary_excerpt(row['summary'], cap=160)}"
        )
    return {"markdown": _bounded_markdown("\n".join(lines))}


def _trace_back(args: dict, ctx: ToolContext) -> dict:
    sha_arg = args.get("sha", "")
    if not isinstance(sha_arg, str) or not sha_arg.strip():
        raise ToolError("sha is required (non-empty string)")
    sha = sha_arg.strip()
    conn = _connect_db_readonly(ctx)
    try:
        constellaration_sha = _active_constellaration_sha(conn, ctx)
        sha = _resolve_archive_sha(conn, sha, constellaration_sha)
        rows = compatible_lineage(
            conn, sha, constellaration_sha, direction="parents", depth=6
        )
    finally:
        conn.close()
    if not rows:
        raise ToolError(f"strategy not found: {sha}")
    lines = [f"## Trace back {sha}"]
    lines.extend(
        "- "
        f"depth={row['depth']} {row['sha']}: {summary_excerpt(str(row['summary']), cap=160)} "
        f"(kind={row['kind']}, parent_count={row['parent_count']})"
        for row in rows
    )
    return {"markdown": _bounded_markdown("\n".join(lines))}


def _active_constellaration_sha(
    conn: sqlite3.Connection,
    ctx: ToolContext,
) -> str:
    if ctx.experiment_id is not None:
        return experiment_compatibility(conn, ctx.experiment_id)
    if ctx.constellaration_sha is not None:
        return ctx.constellaration_sha
    row = conn.execute("SELECT id FROM experiments ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        raise ToolError("no experiments row available to scope archive tool")
    return experiment_compatibility(conn, int(row["id"]))


@contextmanager
def _alarm_timeout(seconds: int) -> Iterator[None]:
    """SIGALRM-based timeout. Main-thread only (governor is single-threaded)."""

    def _handler(_signum: int, _frame: Any) -> None:
        raise ToolError(f"query exceeded {seconds}s timeout")

    prev = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


# ---------------------------------------------------------------------------
# read_file / list_files
# ---------------------------------------------------------------------------


_READ_BYTES_CAP = 256 * 1024


def _admitted_seed_paths(ctx: ToolContext) -> set[Path]:
    """Expose checked seed geometry only; sidecars are verifier inputs."""
    if ctx.qualified_design_inputs:
        raise ToolError("Use registered database parents in a qualified design trial")
    try:
        return {
            seed.boundary_path.resolve()
            for seed in validate_staged_seeds(ctx.run_dir, problem=ctx.problem)
        }
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


def _read_file(args: dict, ctx: ToolContext) -> dict:
    raw = args.get("path", "")
    target = _resolve_under(ctx.run_dir, raw)
    if target.is_relative_to(
        (ctx.run_dir / "seeds").resolve()
    ) and target not in _admitted_seed_paths(ctx):
        raise ToolError("Only verified seed boundary files may be read from seeds/")
    # O_NOFOLLOW prevents symlink-during-resolution attacks.
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(target, flags)
    except OSError as exc:
        raise ToolError(f"cannot open {raw}: {exc}") from None
    try:
        chunks: list[bytes] = []
        total = 0
        while total < _READ_BYTES_CAP + 1:
            chunk = os.read(fd, 8192)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    finally:
        os.close(fd)
    if total > _READ_BYTES_CAP:
        raise ToolError(
            f"file exceeds {_READ_BYTES_CAP} bytes; read a smaller path or slice"
        )
    return {"text": b"".join(chunks).decode("utf-8", errors="replace")}


def _list_files(args: dict, ctx: ToolContext) -> dict:
    raw = args.get("glob", "")
    if not isinstance(raw, str) or not raw:
        raise ToolError("glob is required (non-empty string)")
    if Path(raw).is_absolute():
        raise ToolError("glob must be relative to RUN_DIR")
    matches = []
    admitted_seeds: set[Path] | None = None
    seeds_root = (ctx.run_dir / "seeds").resolve()
    for path in ctx.run_dir.glob(raw):
        if path.is_symlink():
            continue
        try:
            real = os.path.realpath(path)
        except OSError:
            continue
        if _path_contains(os.path.realpath(ctx.run_dir), real):
            resolved = path.resolve()
            if resolved.is_relative_to(seeds_root):
                if admitted_seeds is None:
                    admitted_seeds = _admitted_seed_paths(ctx)
                if resolved not in admitted_seeds:
                    continue
            matches.append(str(path.relative_to(ctx.run_dir)))
    matches.sort()
    return {"paths": matches}


# ---------------------------------------------------------------------------
# run_python: thin wrapper over harness.sandbox.execute_sandboxed
#
# Per-cycle persistence contract enforced here:
#  * candidate_<n>.json files are re-indexed under ctx.staging_dir so they
#    align with write_candidate's numbering scheme.
#  * strategies/<sha>.md files written by the sandbox are mirrored into
#    ctx.staging_dir/strategies/ for the promote sweep.
#  * If the sandbox emitted a ``candidate_<n>.operator_family`` sidecar for
#    a candidate, the corresponding sidecar is written next to the re-indexed
#    candidate JSON so promotion can attribute it to the authoring strategy.
# ---------------------------------------------------------------------------


@contextmanager
def _proposal_parent_inputs(
    ctx: ToolContext, hashes: tuple[str, ...]
) -> Iterator[Path]:
    """Stage only explicitly requested DB boundaries for a parent-aware call."""
    if not hashes:
        legacy_path = ctx.staging_dir / "parents"
        legacy_path.mkdir(exist_ok=True)
        yield legacy_path
        return
    if ctx.experiment_id is None:
        raise ToolError("experiment_id is required to resolve design parents")
    with tempfile.TemporaryDirectory(
        prefix=".proposal-parents-", dir=ctx.staging_dir
    ) as tmp:
        parents_dir = Path(tmp)
        conn = _connect_db_readonly(ctx)
        try:
            if ctx.qualified_design_inputs:
                try:
                    validate_qualified_design_ancestry(
                        conn,
                        experiment_id=ctx.experiment_id,
                        problem=ctx.problem,
                        parent_hashes=hashes,
                        config=experiment_config(conn, ctx.experiment_id),
                    )
                except ValueError as exc:
                    raise _QualifiedParentAdmissionError(str(exc)) from None
            for design_hash in hashes:
                row = conn.execute(
                    "SELECT params_json FROM candidates "
                    "WHERE experiment_id = ? AND problem = ? AND design_hash = ?",
                    (ctx.experiment_id, ctx.problem, design_hash),
                ).fetchone()
                if row is None:
                    raise ToolError(
                        f"unknown design parent for this experiment: {design_hash}"
                    )
                if not ctx.qualified_design_inputs:
                    boundary = json.loads(row["params_json"])
                    if (
                        not isinstance(boundary, dict)
                        or hash_payload(boundary) != design_hash
                    ):
                        raise ToolError(
                            f"stored design parent hash does not match: {design_hash}"
                        )
                (parents_dir / f"{design_hash}.json").write_text(
                    row["params_json"], encoding="utf-8"
                )
        finally:
            conn.close()
        yield parents_dir


def _record_qualified_proposal(
    ctx: ToolContext, code: str, parent_inputs: tuple[str, ...], outputs: list[dict]
) -> str:
    """Retain source and per-output hashes before publishing the staging batch."""
    payload = {
        "experiment_id": ctx.experiment_id,
        "problem": ctx.problem,
        "source": code,
        "parent_inputs": parent_inputs,
        "outputs": outputs,
    }
    name = f"{hash_payload(payload)}.json"
    directory = ctx.run_dir / "qualified_proposals"
    directory.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".proposal-", dir=directory) as tmp:
        temporary = Path(tmp) / name
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(directory / name)
    return f"qualified_proposals/{name}"


def validate_proposal_strategy_tags(
    ctx: ToolContext,
    assignments: list[tuple[str | None, str | None]],
    strategy_files: list[tuple[str, str]],
) -> None:
    """Admit only archive-compatible or sweepable local strategy identities.

    Check the complete batch before publishing candidates or source receipts.
    Earlier staging and this call's Markdown share promotion's sorted sweep.
    """
    if not ctx.require_strategy_tags:
        return
    if strategy_files and not ctx.can_author_strategies:
        raise _ProposalTagError(
            "This run has strategy authoring disabled. Retry with the existing "
            "compatible strategy SHA in operator_family and omit write_strategy."
        )
    if not assignments:
        return
    local_files: dict[str, str] = {}
    if ctx.can_author_strategies:
        local_files.update(
            (path.name, path.read_text(encoding="utf-8"))
            for path in collect_strategy_files(ctx.staging_dir)
        )
        local_files.update(strategy_files)
    if ctx.experiment_id is None:
        raise _ProposalTagError(
            "Strategy admission requires an experiment_id; "
            "retry after fixing the run context."
        )
    conn = _connect_db_readonly(ctx)
    try:
        compat_key = experiment_compatibility(conn, ctx.experiment_id)
        admitted: dict[str, str] = {}
        invalid: dict[str, str] = {}
        for name, markdown in sorted(local_files.items()):
            sha = compute_strategy_sha(markdown)
            try:
                admit_strategy_declaration(
                    conn, markdown, compat_key, earlier_declarations=admitted
                )
            except FrontmatterError as exc:
                invalid[sha] = f"{name}: {exc}"
                continue
            archive_sha = strategy_archive_sha(conn, sha, compat_key)
            admitted[sha] = archive_sha
            admitted[archive_sha] = archive_sha
        errors = []
        for source_name, family in assignments:
            if not family or (
                family not in admitted
                and compatible_strategy_sha(conn, family, compat_key) is None
            ):
                reason = invalid.get(
                    family or "", "missing or unknown compatible strategy"
                )
                errors.append(
                    f"{source_name or 'candidate'}: "
                    f"operator_family {family!r}: {reason}"
                )
        if errors:
            raise _ProposalTagError(
                "; ".join(errors) + ". Retry run_python with write_strategy(name, "
                "markdown) containing YAML summary and compatible parents, and "
                "write_candidate(..., operator_family=name) for every candidate; "
                "or use an existing compatible strategy SHA. No candidates from "
                "this batch were staged."
            )
    finally:
        conn.close()


def _run_python(args: dict, ctx: ToolContext) -> dict:
    """Execute ``code`` in the OS sandbox and persist its outputs.

    Persisted into ``ctx.staging_dir``:
      * every ``candidate_<n>.json`` boundary written by the script
        (re-indexed to align with the cycle's running counter);
      * every ``strategies/<sha>.md`` rationale file written by the script
        (verbatim, under ``staging_dir/strategies/``);
      * a ``candidate_<n>.operator_family`` sidecar next to each candidate
        whose authoring script wrote a sibling sidecar in the sandbox.

    See :class:`harness.sandbox.SandboxResult` for the in-memory carrier.
    """
    code = args.get("code", "")
    if not isinstance(code, str) or not code.strip():
        raise ToolError("code is required (non-empty string)")
    timeout = int(args.get("timeout", 1800))
    try:
        parent_inputs = validate_parent_design_hashes(
            args.get("parent_design_hashes", [])
        )
        if ctx.qualified_design_inputs and not parent_inputs:
            raise ToolError(
                "qualified run_python requires at least one parent_design_hashes entry"
            )
        with _proposal_parent_inputs(ctx, parent_inputs) as parents_dir:
            result = execute_sandboxed(
                code,
                parents_dir,
                timeout=timeout,
                workspace_dir=ctx.workspace_dir,
                qualified_design_inputs=ctx.qualified_design_inputs,
                allowed_field_periods=ctx.allowed_field_periods,
                prioritize_candidate_index=ctx.prioritize_candidate_index,
            )
    except ToolError:
        raise
    except Exception as exc:  # SandboxError tree
        raise ToolError(f"sandbox error: {type(exc).__name__}: {exc}") from None

    rejections = result.candidate_rejections
    if rejections and not result.candidates:
        detail = "; ".join(f"{name}: {reason}" for name, reason in rejections.items())
        raise ToolError(f"all proposal candidates rejected: {detail}")

    staged = []
    for bundle in result.candidates:
        canonical = canonicalize_boundary(dict(bundle.boundary))
        source_name = bundle.metadata.get("source_file")
        parents = bundle.metadata.get("parent_design_hashes")
        if ctx.qualified_design_inputs and (
            not parents or any(parent not in parent_inputs for parent in parents)
        ):
            raise ToolError(
                f"{source_name} declares design parents outside this proposal's inputs"
            )
        family = (
            result.operator_family_assignments.get(source_name)
            if isinstance(source_name, str)
            else None
        )
        staged.append((canonical, source_name, family, parents))

    validate_proposal_strategy_tags(
        ctx,
        [(source, family) for _, source, family, _ in staged],
        result.strategy_files,
    )

    payload = {"candidates_written": [], "stdout": result.stdout_tail}
    if rejections:
        payload["candidates_rejected"] = rejections
    if ctx.qualified_design_inputs and staged:
        with_source = [
            {
                "design_hash": hash_payload(boundary),
                "source_file": source_name,
                "operator_family": family,
                "parent_design_hashes": parents,
            }
            for boundary, source_name, family, parents in staged
        ]
        try:
            payload["source_record"] = _record_qualified_proposal(
                ctx, code, parent_inputs, with_source
            )
        except OSError as exc:
            raise ToolError(
                f"could not record qualified proposal source: {exc}"
            ) from None

    for canonical, _, family, parents in staged:
        target = stage_candidate(
            ctx.staging_dir,
            canonical,
            operator_family=family,
            parent_design_hashes=parents,
        )
        payload["candidates_written"].append(target.name)
        ctx.candidates_written.append(target)

    if result.strategy_files:
        strategies_dir = ctx.staging_dir / "strategies"
        strategies_dir.mkdir(exist_ok=True)
        for name, content in result.strategy_files:
            (strategies_dir / name).write_text(content, encoding="utf-8")

    return payload


# ---------------------------------------------------------------------------
# write_candidate / write_notes
# ---------------------------------------------------------------------------


_NOTES_BYTES_CAP = 256 * 1024
_WORKSPACE_FILE_BYTES_CAP = 1_048_576


def _write_candidate(args: dict, ctx: ToolContext) -> dict:
    filename = args.get("filename", "")
    boundary = args.get("boundary")
    family = args.get("operator_family")
    if family is not None and (not isinstance(family, str) or not family.strip()):
        raise _ProposalTagError(
            "Retry with a non-empty strategy SHA in operator_family."
        )
    validate_proposal_strategy_tags(ctx, [(filename, family)], [])
    if not isinstance(filename, str) or not is_candidate_json_name(filename):
        raise ToolError(
            "filename must match candidate_<n>.json (e.g. candidate_0.json)"
        )
    if not isinstance(boundary, dict):
        raise ToolError("boundary must be a JSON object")
    try:
        parents = (
            validate_parent_design_hashes(args["parent_design_hashes"])
            if "parent_design_hashes" in args
            else None
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    canonical = canonicalize_boundary(boundary)
    target = stage_candidate(
        ctx.staging_dir,
        canonical,
        filename=filename,
        operator_family=family,
        parent_design_hashes=parents,
    )
    if target not in ctx.candidates_written:
        ctx.candidates_written.append(target)
    return {"path": str(target.relative_to(ctx.staging_dir))}


def _write_notes(args: dict, ctx: ToolContext) -> dict:
    """Overwrite ``RUN_DIR/notes.md`` with the agent's scratchpad content.

    Notes are cross-cycle memory — hypotheses, what has been ruled out,
    landmark observations the agent wants its future self to see. They
    are written directly to ``RUN_DIR/notes.md`` and are NOT subject to
    candidate-promotion atomicity: every error path (max_turns_no_output,
    oauth_refresh_failed, candidate_validation_failed, compaction_failed,
    empty_output_done, llm_invoke_failed) and every zero-candidate cycle
    previously dropped the agent's notes when they lived in staging and
    were promoted only on a successful cycle with candidates.
    """
    content = args.get("content", "")
    if not isinstance(content, str):
        raise ToolError("content must be a string")
    if len(content.encode()) > _NOTES_BYTES_CAP:
        raise ToolError(f"notes exceed {_NOTES_BYTES_CAP} bytes")
    ctx.notes_content = content
    (ctx.run_dir / "notes.md").write_text(content)
    return {"bytes": len(content.encode())}


def _write_file(args: dict, ctx: ToolContext) -> dict:
    """Write a UTF-8 file into the agent's persistent workspace.

    The workspace survives across ``run_python`` calls and cycles (the sandbox
    copies it in/out of each call), so the agent can accumulate its own
    helpers, surrogates, and data tables. Writes are scoped under
    ``workspace_dir`` via the same containment check the read tools use.
    """
    if ctx.workspace_dir is None:
        raise ToolError("workspace not configured for this run")
    raw = args.get("path", "")
    if not isinstance(raw, str) or not raw:
        raise ToolError("path is required (non-empty string)")
    content = args.get("content")
    if not isinstance(content, str):
        raise ToolError("content must be a string")
    if len(content.encode()) > _WORKSPACE_FILE_BYTES_CAP:
        raise ToolError(f"file exceeds {_WORKSPACE_FILE_BYTES_CAP} bytes")
    target = _resolve_under(ctx.workspace_dir, raw)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"path": str(target.relative_to(Path(os.path.realpath(ctx.workspace_dir))))}


def _refine_with_alm_ngopt(args: dict, ctx: ToolContext) -> dict:
    # Registration gate (mirror of the catalog omission in observation.py): a
    # control-arm run hides this tool from the prompt, so a call here can only
    # come from a hallucinated invocation. Reject it before any work so the
    # control's behavior matches a world where ALM does not exist.
    if ctx.strategy_archive is not None and not ctx.strategy_archive.alm_refine_enabled:
        raise ToolError("refine_with_alm_ngopt is disabled for this run")
    if ctx.require_strategy_tags and not ctx.can_author_strategies:
        raise _ProposalTagError(
            "Refinement creates a strategy, but this archive is read-only. "
            "Retry with write_candidate and an existing compatible operator_family."
        )

    from harness.alm_refine import refine_with_alm_ngopt

    boundary_sha = args.get("boundary_sha")
    if not isinstance(boundary_sha, str) or not boundary_sha.strip():
        raise ToolError("boundary_sha must be a non-empty string")

    mode = args.get("mode", "refine")
    if mode not in ("scout", "refine", "thorough"):
        raise ToolError(f"unsupported mode: {mode}")

    constraint_priorities = args.get("constraint_priorities")
    if constraint_priorities is not None and not isinstance(
        constraint_priorities, dict
    ):
        raise ToolError("constraint_priorities must be a dictionary or null")

    feasibility_target = args.get("feasibility_target", "any")
    if feasibility_target not in ("any", "minimize_objective"):
        raise ToolError(f"unsupported feasibility_target: {feasibility_target}")

    num_workers = args.get("num_workers")
    if num_workers is not None:
        try:
            num_workers = int(num_workers)
            if num_workers <= 0:
                raise ValueError
        except (ValueError, TypeError):
            raise ToolError("num_workers must be a positive integer or null")
    # Tool-boundary cap. Clamp BOTH the leaf-supplied value and the default
    # so leaves cannot oversubscribe by passing a giant ``num_workers``. The
    # governor sets ``ctx.alm_max_workers`` based on active VMEC workers and
    # active leaves; when unset (tests / one-shot CLI), keep the
    # ``alm_refine`` internal cap as the fallback ceiling.
    cap = ctx.alm_max_workers
    if cap is not None and cap > 0:
        if num_workers is None or num_workers > cap:
            num_workers = cap

    # Check cycle quota/caps
    if ctx.strategy_archive is not None:
        limit = 0
        if mode == "scout":
            limit = ctx.strategy_archive.alm_refine_max_scout_calls_per_cycle
        elif mode == "refine":
            limit = ctx.strategy_archive.alm_refine_max_refine_calls_per_cycle
        elif mode == "thorough":
            limit = ctx.strategy_archive.alm_refine_max_thorough_calls_per_cycle

        current_calls = ctx.alm_refine_calls.get(mode, 0)
        if current_calls >= limit:
            raise ToolError(
                f"cycle limit for {mode} mode reached ({limit} calls allowed)"
            )

    # Increment call count
    ctx.alm_refine_calls[mode] = ctx.alm_refine_calls.get(mode, 0) + 1

    try:
        return refine_with_alm_ngopt(
            boundary_sha=boundary_sha.strip(),
            ctx=ctx,
            mode=mode,
            constraint_priorities=constraint_priorities,
            feasibility_target=feasibility_target,
            num_workers=num_workers,
        )
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"refinement failed: {exc}") from exc


def _evaluate_boundary(args: dict, ctx: ToolContext) -> dict:
    # Registration gate (mirror of _refine_with_alm_ngopt / the catalog
    # omission in observation.py): a control-arm run hides this tool from the
    # prompt, so a call here can only come from a hallucinated invocation.
    if ctx.strategy_archive is not None and not ctx.strategy_archive.eval_probe_enabled:
        raise ToolError("evaluate_boundary is disabled for this run")

    boundary = args.get("boundary")
    if not isinstance(boundary, dict):
        raise ToolError("boundary must be a JSON object")

    fidelity = args.get("fidelity", "low")
    if fidelity not in ("low", "high"):
        raise ToolError(f"unsupported fidelity: {fidelity}")

    if ctx.strategy_archive is not None:
        limit = (
            ctx.strategy_archive.eval_probe_max_low_calls_per_cycle
            if fidelity == "low"
            else ctx.strategy_archive.eval_probe_max_high_calls_per_cycle
        )
        if ctx.eval_probe_calls.get(fidelity, 0) >= limit:
            raise ToolError(
                f"cycle limit for {fidelity} fidelity reached ({limit} calls allowed)"
            )

    ctx.eval_probe_calls[fidelity] = ctx.eval_probe_calls.get(fidelity, 0) + 1

    from harness.eval_probe import evaluate_boundary

    try:
        return evaluate_boundary(boundary, ctx, fidelity=fidelity)
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"evaluate_boundary failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Terminal calls: done / stop_run
# ---------------------------------------------------------------------------


def _done(args: dict, ctx: ToolContext) -> dict:
    ctx.done = True
    ctx.done_reason = args.get("reason", "")
    return {"acknowledged": True}


def _stop_run(args: dict, ctx: ToolContext) -> dict:
    ctx.done = True
    ctx.stop_run = True
    ctx.stop_reason = args.get("reason", "")
    (ctx.run_dir / "STOP").write_text(ctx.stop_reason or "agent requested")
    return {"acknowledged": True, "stop_file": str(ctx.run_dir / "STOP")}


# ---------------------------------------------------------------------------
# Handler registry
# ---------------------------------------------------------------------------


_HANDLERS: dict[str, Callable[[dict, ToolContext], dict]] = {
    "query_db": _query_db,
    "expand_strategy": _expand_strategy,
    "list_recent_lessons": _list_recent_lessons,
    "search_archive": _search_archive,
    "expand_lineage": _expand_lineage,
    "trace_back": _trace_back,
    "read_file": _read_file,
    "list_files": _list_files,
    "run_python": _run_python,
    "write_candidate": _write_candidate,
    "write_notes": _write_notes,
    "write_file": _write_file,
    "refine_with_alm_ngopt": _refine_with_alm_ngopt,
    "evaluate_boundary": _evaluate_boundary,
    "done": _done,
    "stop_run": _stop_run,
}


def is_terminal(name: str) -> bool:
    """True if the named tool ends the cycle when invoked."""
    return name in {"done", "stop_run"}


# ---------------------------------------------------------------------------
# OpenAI function-tool schemas
#
# A tool-calling model (Sakana Fugu) is invoked with enforced schemas rather
# than the ReAct text protocol. The governor adapter consumes these to build
# the ``tools=`` array. The single source of truth for *which* tools exist is
# the handler registry (``_HANDLERS`` / ``TOOL_NAMES``); the single source of
# truth for *what each handler parses* is the matching ``_<name>`` handler
# above. The per-tool ``parameters`` JSON Schemas below mirror those parses
# exactly (required vs optional, type, defaults) — keep them in lockstep with
# the handlers when either changes.
# ---------------------------------------------------------------------------


# The ALM refine tool is gated: it is registered in ``_HANDLERS`` but only
# offered to the model when the run enables ALM refinement (same gate as
# :func:`leaf_tool_schemas` / :func:`leaf_tool_catalog_markdown`).
_ALM_REFINE_TOOL_NAME = "refine_with_alm_ngopt"

# The evaluate_boundary probe is gated the same way, by
# ``StrategyArchiveConfig.eval_probe_enabled``.
_EVAL_PROBE_TOOL_NAME = "evaluate_boundary"

# Two builders keep the per-tool schemas below free of boilerplate: ``_prop``
# writes one property -- ``type`` and ``description`` plus whatever JSON-Schema
# keywords the caller passes (``enum``/``default``/``items``, and for a nested
# object ``properties``/``required``/``additionalProperties``, as
# ``_BOUNDARY_SCHEMA`` does) -- and ``_spec`` writes the
# ``(description, parameters)`` pair, supplying the closed object envelope every
# tool shares. ``_spec`` takes its leading arguments positionally so a tool may
# declare a property named ``description`` or ``required``; ``_prop`` matches
# that shape for symmetry, but note its ``**extra`` merges flat, so passing
# ``type=``/``description=`` as keywords silently overrides the positional
# arguments rather than raising.


def _prop(kind: str | list[str], description: str, /, **extra: Any) -> dict[str, Any]:
    """One JSON-Schema property: ``type``, ``description``, then ``extra``."""
    return {"type": kind, "description": description, **extra}


def _spec(
    description: str, required: list[str], /, **properties: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """A ``_LEAF_TOOL_SPECS`` entry: tool description plus its closed schema."""
    return description, {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


# A reusable boundary-object schema. Matches what ``_write_candidate`` and the
# candidate JSON contract require: a Fourier boundary with r_cos/z_sin mode
# matrices, the field-period count, and the stellarator-symmetry flag.
_BOUNDARY_SCHEMA: dict[str, Any] = _prop(
    "object",
    "Fourier plasma boundary. r_cos[m][col] and z_sin[m][col] are mode "
    "matrices (col = n + ntor); the harness canonicalises redundant "
    "stellarator-symmetric entries before evaluation.",
    properties={
        "r_cos": _prop(
            "array",
            "R cosine Fourier coefficients as a 2D array (rows over m).",
            items={"type": "array", "items": {"type": "number"}},
        ),
        "z_sin": _prop(
            "array",
            "Z sine Fourier coefficients as a 2D array (rows over m).",
            items={"type": "array", "items": {"type": "number"}},
        ),
        "n_field_periods": _prop("integer", "Number of toroidal field periods (N_fp)."),
        "is_stellarator_symmetric": _prop(
            "boolean", "Whether the boundary obeys stellarator symmetry."
        ),
    },
    required=["r_cos", "z_sin", "n_field_periods", "is_stellarator_symmetric"],
    additionalProperties=False,
)

_DESIGN_PARENTS_SCHEMA = _prop(
    "array",
    "Full current-experiment design_hash values. Omit for unknown ancestry, "
    "or provide [] to declare a parentless design.",
    items={"type": "string", "pattern": "^[0-9a-f]{64}$"},
    uniqueItems=True,
)


# Per-tool (description, parameters-JSON-Schema), one entry per registered
# handler. ``leaf_tool_schemas`` wraps each in the OpenAI function envelope and
# applies the ALM-refine and eval-probe gates. The required-arg list passed to
# each ``_spec`` tracks the matching ``_<name>`` handler's ``raise ToolError``
# guards, except where the schema is deliberately stricter than the handler:
# ``done``/``stop_run`` declare ``reason`` and ``write_notes`` declares
# ``content`` required even though those handlers default via ``args.get``.
# Tightening the schema is safe; loosening it below a handler guard is not.
_LEAF_TOOL_SPECS: dict[str, tuple[str, dict[str, Any]]] = {
    "query_db": _spec(
        "Run a read-only SELECT/WITH/EXPLAIN query against the wm.sqlite "
        "world-model database.",
        ["sql"],
        sql=_prop(
            "string",
            "A single read-only SQL statement (SELECT / WITH / EXPLAIN only).",
        ),
    ),
    "expand_strategy": _spec(
        "Show one strategy's summary, lineage neighbours, recent candidates, "
        "and import provenance.",
        ["sha"],
        sha=_prop("string", "Content-addressable strategy SHA to expand."),
        include_candidates=_prop(
            "boolean",
            "Include recent evaluated candidates (default true).",
            default=True,
        ),
        n_candidates=_prop(
            "integer", "Max recent candidates to list (default 5).", default=5
        ),
    ),
    "list_recent_lessons": _spec(
        "Show the most recent prior-run lessons.md files.",
        [],
        n=_prop(
            "integer",
            "Number of recent lessons files to render (default 3).",
            default=3,
        ),
    ),
    "search_archive": _spec(
        "BM25 full-text search over strategy and lineage summaries in the archive.",
        ["query"],
        query=_prop("string", "Full-text search query."),
        k=_prop("integer", "Max results to return (default 5).", default=5),
    ),
    "expand_lineage": _spec(
        "Show one lineage's summary and its descendant tree to a given depth.",
        ["root_sha"],
        root_sha=_prop("string", "Root strategy SHA of the lineage."),
        depth=_prop("integer", "Max descendant depth to walk (default 3).", default=3),
    ),
    "trace_back": _spec(
        "Walk a strategy's parents back toward its lineage roots.",
        ["sha"],
        sha=_prop("string", "Strategy SHA whose ancestry to trace."),
    ),
    "read_file": _spec(
        "Read UTF-8 text from a path contained within RUN_DIR.",
        ["path"],
        path=_prop("string", "Path under RUN_DIR (relative or absolute) to read."),
    ),
    "list_files": _spec(
        "List files under RUN_DIR matching a relative glob.",
        ["glob"],
        glob=_prop("string", "Glob pattern relative to RUN_DIR."),
    ),
    "run_python": _spec(
        "Execute Python in an isolated sandbox; candidate_<n>.json files the "
        "script writes are persisted into the cycle staging dir.",
        ["code"],
        code=_prop("string", "Python source to execute in the sandbox."),
        timeout=_prop(
            "integer", "Wall-clock timeout in seconds (default 1800).", default=1800
        ),
        parent_design_hashes=_DESIGN_PARENTS_SCHEMA,
    ),
    "write_candidate": _spec(
        "Emit or edit a named candidate boundary in the cycle staging dir. "
        "Supply operator_family again when editing to retain strategy attribution.",
        ["filename", "boundary"],
        filename=_prop(
            "string", "Must match candidate_<n>.json (e.g. candidate_0.json)."
        ),
        boundary=_BOUNDARY_SCHEMA,
        operator_family=_prop("string", "SHA of an archived or staged strategy."),
        parent_design_hashes=_DESIGN_PARENTS_SCHEMA,
    ),
    "write_notes": _spec(
        "Overwrite RUN_DIR/notes.md with the agent's cross-cycle scratchpad.",
        ["content"],
        content=_prop("string", "Full notes.md contents to persist."),
    ),
    "write_file": _spec(
        "Write a file into the persistent workspace/ (survives across "
        "run_python calls and cycles) — build your own helpers, surrogates, "
        "and data tables here.",
        ["path", "content"],
        path=_prop("string", "Path under workspace/ (subdirectories allowed)."),
        content=_prop("string", "UTF-8 file contents to persist."),
    ),
    _ALM_REFINE_TOOL_NAME: _spec(
        "Run ALM-NGOpt refinement from a committed boundary SHA and emit the "
        "refined candidate into staging.",
        ["boundary_sha"],
        boundary_sha=_prop("string", "Committed boundary SHA to refine from."),
        mode=_prop(
            "string",
            "Refinement budget tier (default refine).",
            enum=["scout", "refine", "thorough"],
            default="refine",
        ),
        constraint_priorities=_prop(
            ["object", "null"], "Optional per-constraint priority weights, or null."
        ),
        feasibility_target=_prop(
            "string",
            "Whether to stop at any feasible point or keep minimizing the "
            "objective (default any).",
            enum=["any", "minimize_objective"],
            default="any",
        ),
        num_workers=_prop(
            ["integer", "null"], "Positive worker count, or null for the default."
        ),
    ),
    _EVAL_PROBE_TOOL_NAME: _spec(
        "Screen a candidate boundary with a real (but lower-fidelity, "
        "unofficial) VMEC evaluation before emitting it — returns feasibility, "
        "violations, and metrics. Low-fidelity numbers can diverge from the "
        "official high-fidelity worker result; treat probes as screening, not "
        "ground truth.",
        ["boundary"],
        boundary=_BOUNDARY_SCHEMA,
        fidelity=_prop(
            "string",
            "Probe fidelity: 'low' (cheap screen, default) or 'high' (matches "
            "the official worker metric).",
            enum=["low", "high"],
            default="low",
        ),
    ),
    "done": _spec(
        "Mark the current optimization cycle complete.",
        ["reason"],
        reason=_prop("string", "Short reason the cycle is being closed."),
    ),
    "stop_run": _spec(
        "Write the STOP file so the governor exits the outer optimization loop.",
        ["reason"],
        reason=_prop("string", "Short reason the run is being stopped."),
    ),
}


def _enabled_leaf_tool_specs(
    *,
    alm_refine_enabled: bool,
    eval_probe_enabled: bool,
    qualified_design_inputs: bool,
    require_strategy_tags: bool,
) -> Iterator[tuple[str, tuple[str, dict[str, Any]]]]:
    for name, spec in _LEAF_TOOL_SPECS.items():
        if name not in TOOL_NAMES:
            continue
        if name == _ALM_REFINE_TOOL_NAME and not alm_refine_enabled:
            continue
        if name == _EVAL_PROBE_TOOL_NAME and not eval_probe_enabled:
            continue
        if qualified_design_inputs:
            if name in _UNQUALIFIED_TOOLS:
                continue
            if name == "run_python":
                description, parameters = spec
                parents = {
                    **_DESIGN_PARENTS_SCHEMA,
                    "description": "Admitted design hashes from this experiment.",
                    "minItems": 1,
                }
                spec = (
                    description
                    + " Load selected inputs with load_design_parent(hash).",
                    {
                        **parameters,
                        "properties": {
                            **parameters["properties"],
                            "parent_design_hashes": parents,
                        },
                        "required": ["code", "parent_design_hashes"],
                    },
                )
        if name == "write_candidate" and require_strategy_tags:
            description, parameters = spec
            spec = (
                description,
                {
                    **parameters,
                    "required": [*parameters["required"], "operator_family"],
                },
            )
        yield name, spec


def _react_tool_signature(name: str, parameters: dict[str, Any]) -> str:
    properties = parameters.get("properties") or {}
    required = parameters.get("required") or []
    parts: list[str] = []
    for arg_name, schema in properties.items():
        if arg_name in required:
            parts.append(arg_name)
        elif isinstance(schema, dict) and "default" in schema:
            parts.append(f"{arg_name}={json.dumps(schema['default'])}")
    return f"{name}({', '.join(parts)})"


def leaf_tool_schemas(
    *,
    alm_refine_enabled: bool,
    eval_probe_enabled: bool,
    qualified_design_inputs: bool = False,
    require_strategy_tags: bool = False,
) -> list[dict]:
    """OpenAI function-tool schemas for the agent's leaf tool surface.

    Returns one ``{"type": "function", "function": {...}}`` entry per
    registered leaf tool, in ``_LEAF_TOOL_SPECS`` insertion order. The ALM
    refine and evaluate_boundary tools are included only when their
    respective enable flags are true — the same gates as
    :func:`leaf_tool_catalog_markdown`, so the schema surface matches the
    ReAct catalog.

    Every emitted ``name`` is a member of :data:`TOOL_NAMES`. The ``parameters``
    schema of each entry mirrors the required/optional args its ``_<name>``
    handler parses from ``args``.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }
        for name, (description, parameters) in _enabled_leaf_tool_specs(
            alm_refine_enabled=alm_refine_enabled,
            eval_probe_enabled=eval_probe_enabled,
            qualified_design_inputs=qualified_design_inputs,
            require_strategy_tags=require_strategy_tags,
        )
    ]


def leaf_tool_catalog_markdown(
    *,
    alm_refine_enabled: bool,
    eval_probe_enabled: bool,
    qualified_design_inputs: bool = False,
    require_strategy_tags: bool = False,
) -> str:
    """Render ReAct catalog lines from ``_LEAF_TOOL_SPECS``.

    Applies the same ALM-refine and eval-probe gates as
    :func:`leaf_tool_schemas`. Observation splices this into the Tools
    section and keeps calling-protocol prose (fences, caps, sandbox).
    """
    return "\n".join(
        f"- {_react_tool_signature(name, parameters)} — {description}"
        for name, (description, parameters) in _enabled_leaf_tool_specs(
            alm_refine_enabled=alm_refine_enabled,
            eval_probe_enabled=eval_probe_enabled,
            qualified_design_inputs=qualified_design_inputs,
            require_strategy_tags=require_strategy_tags,
        )
    )


def is_write_tool(name: str) -> bool:
    """True if the tool persists agent output at dispatch time.

    Five tools persist agent output:
      - ``write_candidate`` writes one candidate_<n>.json into the cycle
        staging dir.
      - ``write_notes`` overwrites ``RUN_DIR/notes.md`` directly (not
        gated by cycle outcome).
      - ``write_file`` writes one file into the persistent workspace
        (not gated by cycle outcome).
      - ``run_python`` is the bulk-write path: any candidate_<n>.json the
        sandboxed script writes is appended to ``ctx.candidates_written``
        (see :func:`_run_python`).
      - ``refine_with_alm_ngopt`` writes one refined candidate plus a
        strategy sidecar into the cycle staging dir.

    Bundling-with-terminal contract: write tools may share a response
    with ``done``/``stop_run`` only when the response contains no read,
    query, or list tool. If reads are bundled with a terminal, the turn
    loop rejects the whole response before dispatch.
    """
    return name in {
        "write_candidate",
        "write_notes",
        "write_file",
        "run_python",
        "refine_with_alm_ngopt",
    }


TOOL_NAMES: frozenset[str] = frozenset(_HANDLERS.keys())
