"""Generate harness lessons and Strategy Archive prose on demand."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from ai_scientist.memory.schema import configure_writable_connection
from ai_scientist.p3_enqueue import (
    experiment_config,
    read_design_input_policy,
    require_isolated_experiment,
    validate_qualified_design_ancestry,
)
from analysis.lesson_mining import (
    ClaimFact,
    LessonMiningConfig,
    claim_table,
    claim_template_line,
    mine_outcome_separations,
)
from analysis.run_report import (
    _connect_readonly,
    _latest_experiment_id,
    render_markdown_report,
)
from harness.decision_client import (
    DEFAULT_CODEX_MODEL,
    DecisionClient,
    FileClient,
    OpenAICodexClient,
)
from harness.distill import report_archive_summaries
from harness.lessons import (
    matched_prior_db_paths,
    prior_lessons_cache_path,
)
from harness.types import ReasoningEffort
from scripts.p1_past_trial import validate_past_trial_seed
from scripts.p1_trial_inputs import validate_trial_seeds
from scripts.p1_trial_records import read_json

_LESSON_PREFIX_RE = re.compile(r"^(?:[-*]\s*)?(?:L\d{2}\.?\s*)?", re.IGNORECASE)
_NFP3_TOKEN_RE = re.compile(
    r"\bnfp\s*=?\s*3\b|\bn_field_periods\s*=?\s*3\b", re.IGNORECASE
)
_NFP3_POSITIVE_RE = re.compile(
    r"\bconvergent\b|\bfrontier\b|\bbest\b|\bwinning\b", re.IGNORECASE
)
_NFP3_NEGATIVE_RE = re.compile(
    r"\bnot\b|\bnever\b|\bavoid\b|\btrap\b|\bstall(?:s|ed|ing)?\b|\bnegative\b|\bunverified\b",
    re.IGNORECASE,
)
_MAX_RENDERED_LESSONS = 10
_HARNESS_OPERATING_LESSONS: tuple[str, ...] = (
    "Unmatched-cycle A/B comparisons are the primary conductor confound; "
    "treat matched-cycle cumulative best as the headline comparison.",
    "Hard-killing a governor can leak forkserver descendants until process-group "
    "teardown and external abort cleanup are in place.",
    "A candidate described as solvable is not necessarily feasible; feasibility "
    "means evaluated metrics satisfy the official threshold.",
)


@dataclass(frozen=True)
class LessonSources:
    run_id: str
    strategy_shas: tuple[str, ...]
    cycle_ids: tuple[int, ...]
    claim_facts: tuple[ClaimFact, ...] = ()


def _write_lessons(output_path: Path, markdown: str) -> None:
    temporary = output_path.with_name(f".{output_path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(markdown, encoding="utf-8")
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)


def distill_run_lessons(
    run_dir: Path,
    guide_llm: DecisionClient,
    *,
    db_path: Path | None = None,
    experiment_id: int | None = None,
) -> Path:
    """Write ``RUN_DIR/lessons.md`` from the selected run's saved evidence."""
    selected_db_path = run_dir / "wm.sqlite" if db_path is None else db_path
    report = render_markdown_report(
        run_dir,
        db_path=selected_db_path,
        experiment_id=experiment_id,
    )
    sources = _lesson_sources(run_dir, selected_db_path, experiment_id=experiment_id)
    lessons_md = _with_harness_operating_lessons(
        _render_lessons_with_verification(
            guide_llm,
            prompt=_lesson_prompt(report, sources),
            sources=sources,
            instructions=_lesson_instructions(
                "Distill the run into concise reusable lessons."
            ),
            log_label="run_lessons",
        ),
        sources=sources,
    )
    output_path = run_dir / "lessons.md"
    _write_lessons(output_path, lessons_md)
    return output_path


def distill_priors_to_lessons(
    db_paths: tuple[Path, ...],
    guide_llm: DecisionClient,
    *,
    output_dir: Path,
    constellaration_sha: str | None = None,
) -> Path | None:
    """Distill the caller's verified prior-run set into cached meta-lessons."""
    output_path = output_dir / "lessons.md"
    if output_path.is_file():
        return output_path

    sources, report = _prior_lesson_sources_and_report(
        db_paths,
        constellaration_sha=constellaration_sha,
        run_id=f"priors-{output_dir.name}",
    )
    if not sources.strategy_shas:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    lessons_md = _render_lessons_with_verification(
        guide_llm,
        prompt=_lesson_prompt(report, sources),
        sources=sources,
        instructions=_lesson_instructions(
            "Distill prior runs into no more than ten compact advisory lessons."
        ),
        log_label="prior_lessons",
    )
    _write_lessons(output_path, lessons_md)
    return output_path


def _lesson_sources(
    run_dir: Path,
    db_path: Path,
    *,
    experiment_id: int | None,
) -> LessonSources:
    with _connect_readonly(db_path) as conn:
        selected_experiment_id = (
            _latest_experiment_id(conn) if experiment_id is None else experiment_id
        )
        claim_facts = mine_outcome_separations(
            (db_path,),
            experiment_id=selected_experiment_id,
        )
        strategy_shas = _claim_strategy_shas(claim_facts)
        if not strategy_shas:
            strategy_shas = _direct_strategy_shas(conn, selected_experiment_id)
        cycle_ids = tuple(
            int(row["cycle_id"])
            for row in conn.execute(
                """
                SELECT cycle_id
                FROM harness_cycles
                WHERE experiment_id = ?
                ORDER BY cycle_id
                """,
                (selected_experiment_id,),
            )
        )
    return LessonSources(
        run_id=run_dir.name,
        strategy_shas=strategy_shas,
        cycle_ids=cycle_ids,
        claim_facts=claim_facts,
    )


def _prior_lesson_sources_and_report(
    db_paths: tuple[Path, ...],
    *,
    constellaration_sha: str | None,
    run_id: str,
) -> tuple[LessonSources, str]:
    claim_facts = mine_outcome_separations(
        db_paths,
        constellaration_sha=constellaration_sha,
    )
    if (
        not claim_facts
        and _matching_prior_experiment_count(db_paths, constellaration_sha) == 1
    ):
        claim_facts = mine_outcome_separations(
            db_paths,
            constellaration_sha=constellaration_sha,
            config=LessonMiningConfig(min_support=1),
        )
    cycle_ids: set[int] = set()
    for path in db_paths:
        with _connect_readonly(path) as conn:
            cycle_rows = conn.execute(
                """
                SELECT hc.cycle_id
                FROM harness_cycles hc
                JOIN experiments e ON e.id = hc.experiment_id
                WHERE (? IS NULL OR e.constellaration_sha = ?)
                ORDER BY hc.cycle_id
                LIMIT 50
                """,
                (constellaration_sha, constellaration_sha),
            ).fetchall()
            cycle_ids.update(int(row["cycle_id"]) for row in cycle_rows)
    strategy_shas = _claim_strategy_shas(claim_facts)
    report = "\n".join(
        (
            "# Prior Run Mined Claims",
            "",
            claim_table(claim_facts) or "No contrastive prior claims were mined.",
        )
    )
    return (
        LessonSources(
            run_id=run_id,
            strategy_shas=strategy_shas,
            cycle_ids=tuple(sorted(cycle_ids)[:50]),
            claim_facts=claim_facts,
        ),
        report,
    )


def _matching_prior_experiment_count(
    db_paths: tuple[Path, ...],
    constellaration_sha: str | None,
) -> int:
    count = 0
    for path in db_paths:
        with _connect_readonly(path) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS experiment_count
                FROM experiments
                WHERE (? IS NULL OR constellaration_sha = ?)
                """,
                (constellaration_sha, constellaration_sha),
            ).fetchone()
            count += int(row["experiment_count"])
    return count


def _direct_strategy_shas(
    conn: sqlite3.Connection,
    selected_experiment_id: int,
) -> tuple[str, ...]:
    rows = conn.execute(
        """
        SELECT s.sha
        FROM strategies s
        LEFT JOIN candidates c
          ON c.experiment_id = s.experiment_id
         AND c.operator_family = s.sha
        LEFT JOIN metrics m ON m.candidate_id = c.id
        WHERE s.experiment_id = ?
        GROUP BY s.sha
        ORDER BY
          CASE WHEN COUNT(m.id) > 0 THEN 0 ELSE 1 END,
          CASE WHEN MIN(m.feasibility) IS NULL THEN 1 ELSE 0 END,
          MIN(m.feasibility) ASC,
          COALESCE(MAX(s.surprise_ema), -1.0) DESC,
          COALESCE(MAX(s.reward_ema), -1000000000000.0) DESC,
          s.sha
        LIMIT 20
        """,
        (selected_experiment_id,),
    )
    return tuple(str(row["sha"]) for row in rows)


def _claim_strategy_shas(claim_facts: tuple[ClaimFact, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    shas: list[str] = []
    for claim in claim_facts:
        for sha in claim.exemplar_strategy_shas:
            if sha in seen:
                continue
            seen.add(sha)
            shas.append(sha)
    return tuple(shas)


def _lesson_prompt(report: str, sources: LessonSources) -> str:
    strategy_markers = ", ".join(f"[strategy:{sha}]" for sha in sources.strategy_shas)
    cycle_markers = ", ".join(f"[cycle:{cycle_id}]" for cycle_id in sources.cycle_ids)
    claim_block = ""
    if sources.claim_facts:
        claim_block = (
            "## Deterministically mined claims\n\n"
            "Render exactly one lesson per claim. Do not add, drop, merge, "
            "or reweight claims; keep the cited handles verbatim.\n\n"
            f"{claim_table(sources.claim_facts)}\n\n"
        )
    return (
        "Create reusable lessons from this harness evidence. Use stable LNN lesson "
        "identifiers and cite only these source markers.\n\n"
        f"Run marker prefix: [run:{sources.run_id}:LNN]\n"
        f"Strategy markers: {strategy_markers or '(none)'}\n"
        f"Cycle markers: {cycle_markers or '(none)'}\n\n"
        f"{claim_block}"
        f"{report}"
    )


def _lesson_instructions(task: str) -> str:
    return (
        f"{task} Each lesson must cite the provided strategy, cycle, and run "
        "markers. If mined claims are present, act only as a prose renderer: "
        "do not invent, merge, drop, or reorder claims."
    )


def _with_harness_operating_lessons(text: str, *, sources: LessonSources) -> str:
    marker = f"[run:{sources.run_id}:ops]"
    lines = [text.rstrip(), "", "## Harness Operating Lessons", ""]
    lines.extend(f"- {lesson} {marker}" for lesson in _HARNESS_OPERATING_LESSONS)
    return "\n".join(lines) + "\n"


def _render_lessons_with_verification(
    guide_llm: DecisionClient,
    *,
    prompt: str,
    sources: LessonSources,
    instructions: str,
    log_label: str,
) -> str:
    response = guide_llm.invoke(
        [{"role": "user", "content": prompt}],
        instructions=instructions,
        log_label=log_label,
    )
    if not sources.claim_facts or _rendered_claims_verified(response, sources):
        return _format_lessons(response, sources)

    retry_response = guide_llm.invoke(
        [
            {"role": "user", "content": prompt},
            {
                "role": "user",
                "content": (
                    "The prior render did not map one-to-one onto the mined "
                    "claims. Render exactly one line per mined claim and keep "
                    "each claim's strategy handle verbatim."
                ),
            },
        ],
        instructions=instructions,
        log_label=f"{log_label}_retry",
    )
    if _rendered_claims_verified(retry_response, sources):
        return _format_lessons(retry_response, sources)

    return _format_lessons(
        "\n".join(claim_template_line(claim) for claim in sources.claim_facts),
        sources,
    )


def _format_lessons(response: str, sources: LessonSources) -> str:
    raw_lines = [
        line.strip()
        for line in response.splitlines()
        if line.strip() and not _is_poisoned_positive_lesson(line)
    ]
    lesson_lines = raw_lines or [
        "Inspect the run report before reusing this run; no model-written lesson was returned."
    ]
    formatted = [f"# Run Lessons: {sources.run_id}", ""]
    for index, raw_line in enumerate(lesson_lines[:_MAX_RENDERED_LESSONS], start=1):
        lesson_id = f"L{index:02d}"
        body = _LESSON_PREFIX_RE.sub("", raw_line).strip()
        body = _with_required_citations(body, sources, lesson_id)
        formatted.append(f"{lesson_id}. {body}")
    return "\n".join(formatted) + "\n"


def _rendered_claims_verified(response: str, sources: LessonSources) -> bool:
    if not sources.claim_facts:
        return True
    lines = [
        line.strip()
        for line in response.splitlines()
        if line.strip() and not _is_poisoned_positive_lesson(line)
    ]
    if len(lines) != len(sources.claim_facts):
        return False
    unmatched_lines = list(lines)
    for claim in sources.claim_facts:
        match_index = next(
            (
                index
                for index, line in enumerate(unmatched_lines)
                if _rendered_line_matches_claim(line, claim)
            ),
            None,
        )
        if match_index is None:
            return False
        unmatched_lines.pop(match_index)
    return True


def _rendered_line_matches_claim(line: str, claim: ClaimFact) -> bool:
    required_handles = _claim_required_handles(claim)
    if not required_handles:
        return False
    if claim.support_experiments == 1 and "[support:1]" not in line:
        return False
    return all(handle in line for handle in required_handles)


def _claim_required_handles(claim: ClaimFact) -> tuple[str, ...]:
    return (
        *(f"[strategy:{sha}]" for sha in claim.exemplar_strategy_shas[:2]),
        *(f"[cycle:{cycle_id}]" for cycle_id in claim.exemplar_cycle_ids[:2]),
        *(f"[run:{run_id}:LNN]" for run_id in claim.exemplar_run_ids[:1]),
        *claim.parent_handles[:2],
    )


def _is_poisoned_positive_lesson(line: str) -> bool:
    """Reject the documented positive NFP=3 convergence poisoning claim."""
    return (
        _NFP3_TOKEN_RE.search(line) is not None
        and _NFP3_POSITIVE_RE.search(line) is not None
        and _NFP3_NEGATIVE_RE.search(line) is None
    )


def _with_required_citations(
    body: str,
    sources: LessonSources,
    lesson_id: str,
) -> str:
    body = _resolve_run_placeholders(body, lesson_id)
    additions: list[str] = []
    if "[strategy:" not in body and sources.strategy_shas:
        additions.append(f"[strategy:{sources.strategy_shas[0]}]")
    if "[cycle:" not in body and sources.cycle_ids:
        additions.append(f"[cycle:{sources.cycle_ids[0]}]")
    run_marker = f"[run:{sources.run_id}:{lesson_id}]"
    if "[run:" not in body:
        additions.append(run_marker)
    return " ".join([body, *additions]).strip()


def _resolve_run_placeholders(body: str, lesson_id: str) -> str:
    return re.sub(
        r"\[run:([^\]]+):LNN\]",
        lambda match: f"[run:{match.group(1)}:{lesson_id}]",
        body,
    )


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--db-path", type=Path, help="Defaults to the run's database.")
    parser.add_argument("--experiment-id", type=int)
    parser.add_argument(
        "--report",
        choices=("run", "archive", "priors"),
        default="run",
        help="Generate run lessons, archive summaries, or lessons from verified prior runs.",
    )
    parser.add_argument(
        "--prior-runs-glob",
        help="For --report=priors, match database files from verified P1 trial arms.",
    )
    parser.add_argument(
        "--decision-client",
        choices=("openai-codex", "file"),
        default="openai-codex",
    )
    parser.add_argument("--decision-file", type=Path)
    parser.add_argument("--model", default=DEFAULT_CODEX_MODEL)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"))
    return parser


def _build_client(args: argparse.Namespace) -> DecisionClient:
    if args.decision_client == "file":
        if args.decision_file is None:
            raise ValueError("--decision-file is required when --decision-client=file")
        return FileClient(args.decision_file)
    return OpenAICodexClient(
        model=args.model,
        run_dir=args.run_dir,
        reasoning_effort=_reasoning_effort(args.reasoning_effort),
    )


def _reasoning_effort(value: str | None) -> ReasoningEffort | None:
    if value in ("low", "medium", "high"):
        return value
    return None


def _report_scope(args: argparse.Namespace) -> tuple[Path, int, str, dict]:
    """Resolve report inputs against the run registration before reading evidence."""
    run_dir = args.run_dir.resolve(strict=True)
    meta_path = run_dir / "meta.json"
    meta = read_json(meta_path) if meta_path.is_file() else {}
    db_path = args.db_path
    if meta.get("db_path"):
        if not isinstance(meta["db_path"], str):
            raise ValueError("Run metadata has an invalid database path")
        registered_db = Path(meta["db_path"]).resolve()
        if db_path is not None and db_path.resolve() != registered_db:
            raise ValueError(
                "--db-path differs from the database recorded in meta.json"
            )
        db_path = registered_db
    db_path = (db_path or run_dir / "wm.sqlite").resolve(strict=True)
    experiment_id = args.experiment_id
    if meta.get("experiment_id") is not None:
        registered_id = meta["experiment_id"]
        if type(registered_id) is not int or (
            experiment_id is not None and experiment_id != registered_id
        ):
            raise ValueError("--experiment-id differs from the run registration")
        experiment_id = registered_id
    with closing(_connect_readonly(db_path)) as conn:
        if experiment_id is None:
            ids = conn.execute("SELECT id FROM experiments LIMIT 2").fetchall()
            if len(ids) != 1:
                raise ValueError(
                    "Specify --experiment-id for a database without one experiment"
                )
            experiment_id = int(ids[0][0])
        stored = experiment_config(conn, experiment_id)
        if db_path != (run_dir / "wm.sqlite").resolve() and not (
            stored.get("run_dir") or meta.get("run_dir")
        ):
            raise ValueError(
                "External database has no registration for this run directory"
            )
        for registration in (meta, stored):
            registered_dir = registration.get("run_dir")
            if registered_dir and (
                not isinstance(registered_dir, str)
                or Path(registered_dir).resolve() != run_dir
            ):
                raise ValueError("--run-dir differs from the registered run directory")
            if registration.get("run_id") and registration["run_id"] != run_dir.name:
                raise ValueError("--run-dir differs from the registered run ID")
        solver = str(
            conn.execute(
                "SELECT constellaration_sha FROM experiments WHERE id=?",
                (experiment_id,),
            ).fetchone()[0]
        )
        if meta.get("constellaration_sha", solver) != solver:
            raise ValueError(
                "Run metadata and database have different solver identities"
            )
        _, qualified = read_design_input_policy(stored)
        if qualified:
            problem = stored.get("problem")
            if problem not in ("p1", "p2", "p3"):
                raise ValueError("Qualified experiment has no registered problem")
            require_isolated_experiment(conn, experiment_id, problem)
            if args.report == "priors":
                raise ValueError(
                    "Qualified experiments cannot consume cross-run lessons"
                )
            validate_qualified_design_ancestry(
                conn,
                experiment_id=experiment_id,
                problem=problem,
                parent_hashes=[
                    row[0] for row in conn.execute("SELECT design_hash FROM candidates")
                ],
                config=stored,
            )
    return db_path, experiment_id, solver, stored


def _verify_prior_db(db_path: Path, solver: str) -> None:
    """Admit an isolated P1 trial arm through the seed and full-arm audit."""
    with closing(_connect_readonly(db_path)) as conn:
        ids = conn.execute("SELECT id FROM experiments LIMIT 2").fetchall()
        if len(ids) != 1:
            raise ValueError(
                f"Prior database is not an isolated P1 trial arm: {db_path}"
            )
        experiment_id = int(ids[0][0])
        stored = experiment_config(conn, experiment_id)
        require_isolated_experiment(conn, experiment_id, "p1")
        _, qualified = read_design_input_policy(stored)
        trial = stored.get("parent_trial")
        source_solver = str(
            conn.execute(
                "SELECT constellaration_sha FROM experiments WHERE id=?",
                (experiment_id,),
            ).fetchone()[0]
        )
        if (
            not qualified
            or stored.get("problem") != "p1"
            or not isinstance(trial, dict)
        ):
            raise ValueError(
                f"Prior database has no qualified P1 trial registration: {db_path}"
            )
        if source_solver != solver:
            raise ValueError(f"Prior database uses a different solver: {db_path}")
        seed = conn.execute(
            """
            SELECT id, params_json FROM candidates
            WHERE model_route = 'p1_parent_trial/common_seed' ORDER BY id LIMIT 1
            """
        ).fetchone()
        if seed is None:
            raise ValueError(f"Prior database has no registered common seed: {db_path}")

    attempt_dir = db_path.parent
    arm_dir = (
        attempt_dir.parent if attempt_dir.name.startswith("prepare-") else attempt_dir
    )
    manifest_path = arm_dir.parent / "trial.json"
    manifest = read_json(manifest_path)
    arm = manifest.get("arms", {}).get(trial.get("policy"), {})
    if (
        not arm.get("db_path")
        or (manifest_path.parent / arm["db_path"]).resolve() != db_path
    ):
        raise ValueError(
            f"Prior database differs from the registered trial arm: {db_path}"
        )
    validate_past_trial_seed(
        json.loads(seed["params_json"]),
        {
            "past_trial_manifest": str(manifest_path),
            "arm": trial["policy"],
            "candidate_id": int(seed["id"]),
        },
        manifest_path,
        seen=frozenset(),
        validate_seeds=validate_trial_seeds,
    )


def _generate_report(args: argparse.Namespace) -> None:
    db_path, experiment_id, solver, stored = _report_scope(args)
    client = _build_client(args)
    if args.report == "archive":
        uri = f"file:{quote(str(db_path), safe='/')}?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, timeout=60.0)) as conn:
            conn.row_factory = sqlite3.Row
            configure_writable_connection(conn)
            summaries = report_archive_summaries(conn, experiment_id, client)
        print("\n\n".join(summaries) or "No completed strategy or lineage summaries.")
        return
    if args.report == "priors":
        if stored.get("problem") != "p1":
            raise ValueError("Prior lessons require a report target registered for P1")
        prior_paths = matched_prior_db_paths(
            args.prior_runs_glob, exclude_db_path=db_path
        )
        if not prior_paths:
            raise ValueError(
                "--prior-runs-glob matched no databases besides the active run"
            )
        for prior_path in prior_paths:
            _verify_prior_db(prior_path, solver)
        path = prior_lessons_cache_path(
            args.run_dir,
            prior_paths,
            constellaration_sha=solver,
            problem="p1",
        )
        output = distill_priors_to_lessons(
            prior_paths,
            client,
            output_dir=path.parent,
            constellaration_sha=solver,
        )
        if output is None:
            print("No verified prior lessons could be mined from the selected runs.")
            return
    else:
        output = distill_run_lessons(
            args.run_dir,
            client,
            db_path=db_path,
            experiment_id=experiment_id,
        )
    if output is not None:
        print(output)


def main() -> None:
    parser = _argument_parser()
    args = parser.parse_args()
    if (args.report == "priors") != bool(args.prior_runs_glob):
        parser.error("--prior-runs-glob is required exactly when --report=priors")
    try:
        _generate_report(args)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
