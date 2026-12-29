"""Discovery and rendering helpers for per-run ``lessons.md`` files."""

from __future__ import annotations

import glob
import hashlib
from dataclasses import dataclass
from pathlib import Path

_LESSON_INJECTION_BYTES = 2 * 1024
_LESSON_DRILL_AFFORDANCE = (
    "Lessons cite `[strategy:sha]`. Before acting on a lesson, use `query_db` "
    "on `strategies`, `strategy_edges`, `candidates`, and `metrics` to expand "
    "the cited strategy one hop at a time."
)


@dataclass(frozen=True)
class LessonDocument:
    """One discovered run-level lesson document."""

    run_dir: Path
    path: Path
    mtime_ns: int


@dataclass(frozen=True)
class ExplicitLessonSource:
    """One explicit lesson document to inject into the state message."""

    label: str
    path: Path


def matched_prior_db_paths(
    prior_runs_glob: str,
    *,
    exclude_db_path: Path | None,
) -> tuple[Path, ...]:
    excluded = exclude_db_path.resolve() if exclude_db_path is not None else None
    matched = sorted(
        {Path(db_name).resolve() for db_name in glob.glob(prior_runs_glob)}
    )
    return tuple(path for path in matched if path.is_file() and path != excluded)


def prior_lessons_fingerprint(
    prior_runs_glob: str,
    *,
    constellaration_sha: str | None,
    problem: str | None = None,
    exclude_db_path: Path | None = None,
) -> str:
    """Key saved lessons by source paths and SQLite evidence revisions."""
    db_paths = matched_prior_db_paths(prior_runs_glob, exclude_db_path=exclude_db_path)
    return _prior_db_fingerprint(db_paths, constellaration_sha, problem)


def _prior_db_fingerprint(
    db_paths: tuple[Path, ...],
    constellaration_sha: str | None,
    problem: str | None,
) -> str:
    digest = hashlib.sha256()
    digest.update((constellaration_sha or "").encode("utf-8"))
    if problem is not None:
        digest.update(f"|problem:{problem}".encode())
    for path in db_paths:
        evidence_paths = (path, Path(f"{path}-wal"))
        if problem is None:
            # Historical cache keys included reader-dependent shared-memory metadata.
            evidence_paths += (Path(f"{path}-shm"),)
        for tracked_path in evidence_paths:
            digest.update(str(tracked_path).encode("utf-8"))
            if not tracked_path.is_file():
                digest.update(b"missing")
                continue
            stat = tracked_path.stat()
            digest.update(str(stat.st_size).encode("ascii"))
            digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()[:16]


def prior_lessons_cache_path(
    run_dir: Path,
    db_paths: tuple[Path, ...],
    *,
    constellaration_sha: str,
    problem: str | None = None,
) -> Path:
    fingerprint = _prior_db_fingerprint(db_paths, constellaration_sha, problem)
    return run_dir / "priors" / fingerprint / "lessons.md"


def recent_lesson_documents(
    prior_runs_glob: str | None,
    *,
    exclude_db_path: Path | None = None,
) -> tuple[LessonDocument, ...]:
    """Return most-recent unique ``lessons.md`` files from prior ``wm.sqlite`` globs."""
    if prior_runs_glob is None or not prior_runs_glob:
        return ()

    excluded = exclude_db_path.resolve() if exclude_db_path is not None else None
    by_run_dir: dict[Path, LessonDocument] = {}
    for db_name in glob.glob(prior_runs_glob):
        db_path = Path(db_name).resolve()
        if db_path == excluded:
            continue
        run_dir = db_path.parent
        lessons_path = run_dir / "lessons.md"
        if not lessons_path.is_file():
            continue
        stat = lessons_path.stat()
        by_run_dir[run_dir] = LessonDocument(
            run_dir=run_dir,
            path=lessons_path,
            mtime_ns=stat.st_mtime_ns,
        )
    return tuple(
        sorted(by_run_dir.values(), key=lambda item: item.mtime_ns, reverse=True)
    )


def render_recent_lessons(
    prior_runs_glob: str | None,
    *,
    n: int = 3,
    byte_cap: int = _LESSON_INJECTION_BYTES,
    exclude_db_path: Path | None = None,
) -> str:
    """Render up to ``n`` recent lessons documents as bounded Markdown."""
    documents = recent_lesson_documents(
        prior_runs_glob,
        exclude_db_path=exclude_db_path,
    )[: max(0, int(n))]
    if not documents:
        return "No prior lessons found."

    blocks: list[str] = []
    for document in documents:
        text = document.path.read_text(encoding="utf-8").strip()
        rendered = (
            f"### {document.run_dir.name}\n"
            f"Source: `{document.path}`\n\n"
            f"{_cap_text(text, byte_cap)}"
        )
        blocks.append(rendered)
    return "\n\n".join(blocks)


def render_previous_lessons_block(
    prior_runs_glob: str | None,
    *,
    exclude_db_path: Path | None = None,
) -> str:
    """Render the newest prior run lessons for state-message injection."""
    documents = recent_lesson_documents(
        prior_runs_glob,
        exclude_db_path=exclude_db_path,
    )
    if not documents:
        return ""
    document = documents[0]
    text = document.path.read_text(encoding="utf-8").strip()
    capped = _cap_text(text, _LESSON_INJECTION_BYTES)
    return f"## Previous run lessons\nSource: `{document.path}`\n\n{capped}"


def render_explicit_lessons_block(
    sources: tuple[ExplicitLessonSource, ...],
    *,
    byte_cap: int = _LESSON_INJECTION_BYTES,
) -> str:
    """Render bounded lessons from explicit paths, ignoring missing files."""
    blocks: list[str] = []
    seen: set[Path] = set()
    for source in sources:
        path = source.path.resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        blocks.append(
            f"### {source.label}\nSource: `{path}`\n\n{_cap_text(text, byte_cap)}"
        )
    if not blocks:
        return ""
    return "## Lessons context\n\n" + "\n\n".join(blocks)


def join_lesson_blocks(*blocks: str) -> str:
    """Join lesson bodies and prepend the drill sentence once.

    Render helpers emit headings and source text only. Callers that
    concatenate previous-run and explicit lessons must use this so the
    drill cannot appear twice.
    """
    nonempty = tuple(block for block in blocks if block)
    if not nonempty:
        return ""
    return _LESSON_DRILL_AFFORDANCE + "\n\n" + "\n\n".join(nonempty)


def _cap_text(text: str, byte_cap: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= byte_cap:
        return text
    capped = encoded[:byte_cap].decode("utf-8", errors="ignore").rstrip()
    return capped + "\n\n[...more via list_recent_lessons(n)]"


__all__ = [
    "ExplicitLessonSource",
    "LessonDocument",
    "join_lesson_blocks",
    "matched_prior_db_paths",
    "prior_lessons_cache_path",
    "prior_lessons_fingerprint",
    "recent_lesson_documents",
    "render_explicit_lessons_block",
    "render_previous_lessons_block",
    "render_recent_lessons",
]
