"""Markdown report generator for harness run directories."""

from __future__ import annotations

import argparse
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote


@dataclass(frozen=True)
class CycleProgress:
    cycle_id: int
    candidates: int
    evaluated: int
    feasible: int
    best_violation: float | None
    best_objective: float | None
    progress_kind: str | None


@dataclass(frozen=True)
class AcceptanceRow:
    key: str
    criterion: str
    status: str
    evidence: str


@dataclass(frozen=True)
class BaselineSummary:
    run_name: str
    cycles: int
    best_violation: float | None
    feasible_count: int


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{quote(str(db_path), safe='/')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _latest_experiment_id(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT id FROM experiments ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        raise ValueError("wm.sqlite has no experiments rows")
    return int(row["id"])


def _status(passed: bool, *, verifiable: bool = True) -> str:
    if not verifiable:
        return "UNVERIFIED"
    return "PASS" if passed else "FAIL"


def _fmt_float(value: float | None) -> str:
    return "-" if value is None else f"{value:.4g}"


def _cycle_progress(
    conn: sqlite3.Connection, experiment_id: int
) -> list[CycleProgress]:
    cycles: dict[int, CycleProgress] = {}
    for row in conn.execute(
        """
        SELECT cycle_id, candidate_count, evaluated_count,
               feasible_count_cycle, progress_kind
        FROM harness_cycles
        WHERE experiment_id = ?
        ORDER BY cycle_id
        """,
        (experiment_id,),
    ):
        cycle_id = int(row["cycle_id"])
        cycles[cycle_id] = CycleProgress(
            cycle_id=cycle_id,
            candidates=int(row["candidate_count"]),
            evaluated=int(row["evaluated_count"]),
            feasible=int(row["feasible_count_cycle"]),
            best_violation=None,
            best_objective=None,
            progress_kind=row["progress_kind"],
        )

    metric_rows = conn.execute(
        """
        SELECT
          c.cycle_id AS cycle_id,
          COUNT(*) AS candidates,
          COUNT(m.id) AS evaluated,
          SUM(CASE WHEN m.is_feasible = 1 THEN 1 ELSE 0 END) AS feasible,
          MIN(m.feasibility) AS best_violation,
          MAX(CASE WHEN m.is_feasible = 1 THEN m.objective_value END)
            AS best_objective
        FROM candidates c
        LEFT JOIN metrics m ON m.candidate_id = c.id
        WHERE c.experiment_id = ?
          AND c.cycle_id IS NOT NULL
        GROUP BY c.cycle_id
        ORDER BY c.cycle_id
        """,
        (experiment_id,),
    ).fetchall()
    for row in metric_rows:
        cycle_id = int(row["cycle_id"])
        existing = cycles.get(cycle_id)
        best_violation = (
            None if row["best_violation"] is None else float(row["best_violation"])
        )
        best_objective = (
            None if row["best_objective"] is None else float(row["best_objective"])
        )
        if existing is not None:
            cycles[cycle_id] = CycleProgress(
                cycle_id=cycle_id,
                candidates=existing.candidates,
                evaluated=existing.evaluated,
                feasible=existing.feasible,
                best_violation=best_violation,
                best_objective=best_objective,
                progress_kind=existing.progress_kind,
            )
            continue
        cycles[cycle_id] = CycleProgress(
            cycle_id=cycle_id,
            candidates=int(row["candidates"]),
            evaluated=int(row["evaluated"]),
            feasible=int(row["feasible"] or 0),
            best_violation=best_violation,
            best_objective=best_objective,
            progress_kind=None,
        )
    return [cycles[key] for key in sorted(cycles)]


def _rank(values: list[float]) -> list[float]:
    ordered = sorted((value, idx) for idx, value in enumerate(values))
    ranks = [0.0] * len(values)
    pos = 0
    while pos < len(ordered):
        end = pos + 1
        while end < len(ordered) and ordered[end][0] == ordered[pos][0]:
            end += 1
        rank = (pos + end - 1) / 2.0 + 1.0
        for _, idx in ordered[pos:end]:
            ranks[idx] = rank
        pos = end
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(ys) < 2 or len(xs) != len(ys):
        return None
    rx = _rank(xs)
    ry = _rank(ys)
    mean_x = sum(rx) / len(rx)
    mean_y = sum(ry) / len(ry)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(rx, ry, strict=True))
    var_x = sum((x - mean_x) ** 2 for x in rx)
    var_y = sum((y - mean_y) ** 2 for y in ry)
    if var_x == 0.0 or var_y == 0.0:
        return None
    return cov / math.sqrt(var_x * var_y)


def _dag_depth(conn: sqlite3.Connection, experiment_id: int) -> int:
    row = conn.execute(
        """
        SELECT MAX(st.depth) AS depth
        FROM strategy_subtree st
        JOIN strategies root ON root.sha = st.root
        WHERE root.experiment_id = ?
        """,
        (experiment_id,),
    ).fetchone()
    return 0 if row is None or row["depth"] is None else int(row["depth"])


def _crossover_count(conn: sqlite3.Connection, experiment_id: int) -> int:
    row = conn.execute(
        """
        SELECT COUNT(*) AS count
        FROM (
          SELECT e.child_sha
          FROM strategy_edges e
          JOIN strategies child ON child.sha = e.child_sha
          WHERE child.experiment_id = ?
          GROUP BY e.child_sha
          HAVING COUNT(*) >= 2
        )
        """,
        (experiment_id,),
    ).fetchone()
    return 0 if row is None else int(row["count"])


def _strategy_dag(
    conn: sqlite3.Connection, experiment_id: int
) -> list[tuple[str, str]]:
    rows = conn.execute(
        """
        SELECT e.parent_sha, e.child_sha
        FROM strategy_edges e
        JOIN strategies child ON child.sha = e.child_sha
        WHERE child.experiment_id = ?
        ORDER BY e.parent_sha, e.child_sha
        """,
        (experiment_id,),
    ).fetchall()
    return [(str(row["parent_sha"]), str(row["child_sha"])) for row in rows]


def summarize_run(
    run_dir: Path,
    experiment_id: int | None = None,
    *,
    db_path: Path | None = None,
) -> BaselineSummary:
    selected_db_path = run_dir / "wm.sqlite" if db_path is None else db_path
    with _connect_readonly(selected_db_path) as conn:
        selected_experiment_id = (
            _latest_experiment_id(conn) if experiment_id is None else experiment_id
        )
        progress = _cycle_progress(conn, selected_experiment_id)
        best_violation_values = [
            row.best_violation for row in progress if row.best_violation is not None
        ]
        return BaselineSummary(
            run_name=run_dir.name,
            cycles=len(progress),
            best_violation=min(best_violation_values)
            if best_violation_values
            else None,
            feasible_count=sum(row.feasible for row in progress),
        )


def _baseline_dirs(run_dir: Path, explicit: tuple[Path, ...]) -> tuple[Path, ...]:
    del run_dir
    return explicit


def _acceptance_rows(
    conn: sqlite3.Connection,
    experiment_id: int,
    baselines: tuple[BaselineSummary, ...],
) -> list[AcceptanceRow]:
    strategy_count = int(
        conn.execute(
            "SELECT COUNT(*) AS count FROM strategies WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()["count"]
    )
    depth = _dag_depth(conn, experiment_id)
    crossovers = _crossover_count(conn, experiment_id)
    transferred_influenced = int(
        conn.execute(
            """
            SELECT COUNT(DISTINCT parent.sha) AS count
            FROM strategies parent
            JOIN strategy_edges edge ON edge.parent_sha = parent.sha
            JOIN strategies child ON child.sha = edge.child_sha
            WHERE child.experiment_id = ?
              AND parent.provenance LIKE 'transferred_from_exp_%'
              AND child.provenance = 'agent_authored'
            """,
            (experiment_id,),
        ).fetchone()["count"]
    )
    surprise_rows = conn.execute(
        """
        SELECT reward_ema, surprise_ema
        FROM strategies
        WHERE experiment_id = ?
          AND reward_ema IS NOT NULL
          AND surprise_ema IS NOT NULL
        """,
        (experiment_id,),
    ).fetchall()
    rho = _spearman(
        [float(row["reward_ema"]) for row in surprise_rows],
        [float(row["surprise_ema"]) for row in surprise_rows],
    )
    progress = _cycle_progress(conn, experiment_id)
    best_values = [
        row.best_violation for row in progress if row.best_violation is not None
    ]
    best_violation = min(best_values) if best_values else None
    feasible_count = sum(row.feasible for row in progress)
    baseline_values = [
        summary.best_violation
        for summary in baselines
        if summary.best_violation is not None
    ]
    best_baseline = min(baseline_values) if baseline_values else None
    baseline_feasible_count = max(
        (summary.feasible_count for summary in baselines),
        default=0,
    )
    beats_baseline = (
        best_violation is not None
        and best_baseline is not None
        and best_violation < best_baseline
    )
    return [
        AcceptanceRow(
            "M1",
            "Strategies authored >= 5",
            _status(strategy_count >= 5),
            f"{strategy_count} strategies in experiment {experiment_id}",
        ),
        AcceptanceRow(
            "M2",
            "Non-greedy selection >= 30% of cycles",
            _status(False, verifiable=False),
            "selected-parent audit rows are not persisted",
        ),
        AcceptanceRow(
            "M3",
            "DAG depth >= 2",
            _status(depth >= 2),
            f"max strategy_subtree.depth={depth}",
        ),
        AcceptanceRow(
            "M4",
            "At least one crossover strategy",
            _status(crossovers >= 1),
            f"{crossovers} children have >=2 parents",
        ),
        AcceptanceRow(
            "M5",
            "Transferred strategy influences new authoring",
            _status(transferred_influenced >= 1),
            f"{transferred_influenced} transferred strategies cited by new children",
        ),
        AcceptanceRow(
            "M6",
            "Spearman rho(reward_ema, surprise_ema) finite",
            _status(
                rho is not None and math.isfinite(rho),
                verifiable=len(surprise_rows) >= 2,
            ),
            f"rho={_fmt_float(rho)} over {len(surprise_rows)} strategies",
        ),
        AcceptanceRow(
            "M7",
            "Feasibility margin or feasible-count improves vs baseline",
            _status(
                beats_baseline or feasible_count > baseline_feasible_count,
                verifiable=bool(baselines),
            ),
            (
                f"best_violation={_fmt_float(best_violation)}, "
                f"feasible_count={feasible_count}, "
                f"best_baseline={_fmt_float(best_baseline)}, "
                f"baseline_feasible_count={baseline_feasible_count}"
            ),
        ),
    ]


def render_markdown_report(
    run_dir: Path,
    *,
    db_path: Path | None = None,
    experiment_id: int | None = None,
    baseline_run_dirs: tuple[Path, ...] = (),
) -> str:
    selected_db_path = run_dir / "wm.sqlite" if db_path is None else db_path
    baselines = tuple(
        summarize_run(path) for path in _baseline_dirs(run_dir, baseline_run_dirs)
    )
    with _connect_readonly(selected_db_path) as conn:
        selected_experiment_id = (
            _latest_experiment_id(conn) if experiment_id is None else experiment_id
        )
        progress = _cycle_progress(conn, selected_experiment_id)
        acceptance = _acceptance_rows(conn, selected_experiment_id, baselines)
        dag_edges = _strategy_dag(conn, selected_experiment_id)

    lines = [
        f"# Run Report: {run_dir.name}",
        "",
        f"- Run dir: `{run_dir}`",
        f"- Experiment ID: `{selected_experiment_id}`",
        "",
        "## M1-M7 Acceptance",
        "",
        "| Metric | Criterion | Status | Evidence |",
        "|---|---|---|---|",
    ]
    lines.extend(
        f"| {row.key} | {row.criterion} | {row.status} | {row.evidence} |"
        for row in acceptance
    )
    lines.extend(
        [
            "",
            "## Per-Cycle Progression",
            "",
            "| Cycle | Candidates | Evaluated | Feasible | Best violation | Best objective | Progress |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    lines.extend(
        "| "
        f"{row.cycle_id} | {row.candidates} | {row.evaluated} | {row.feasible} | "
        f"{_fmt_float(row.best_violation)} | {_fmt_float(row.best_objective)} | "
        f"{row.progress_kind or '-'} |"
        for row in progress
    )
    if not progress:
        lines.append("| - | 0 | 0 | 0 | - | - | no cycles recorded |")

    lines.extend(["", "## Strategy DAG", ""])
    if dag_edges:
        lines.extend(f"- `{parent}` -> `{child}`" for parent, child in dag_edges)
    else:
        lines.append("- No strategy edges recorded.")

    lines.extend(
        [
            "",
            "## Baseline Comparison",
            "",
            "| Run | Cycles | Best violation | Feasible count |",
            "|---|---:|---:|---:|",
        ]
    )
    current_summary = summarize_run(
        run_dir,
        selected_experiment_id,
        db_path=selected_db_path,
    )
    lines.append(
        f"| {current_summary.run_name} | {current_summary.cycles} | "
        f"{_fmt_float(current_summary.best_violation)} | "
        f"{current_summary.feasible_count} |"
    )
    lines.extend(
        f"| {summary.run_name} | {summary.cycles} | "
        f"{_fmt_float(summary.best_violation)} | {summary.feasible_count} |"
        for summary in baselines
    )
    if not baselines:
        lines.append("| No baseline runs found | 0 | - | 0 |")
    return "\n".join(lines) + "\n"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--experiment-id", type=int)
    parser.add_argument(
        "--baseline-run-dir",
        action="append",
        default=[],
        type=Path,
        help="Optional baseline run directory. May be repeated.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    print(
        render_markdown_report(
            args.run_dir,
            experiment_id=args.experiment_id,
            baseline_run_dirs=tuple(args.baseline_run_dir),
        ),
        end="",
    )


if __name__ == "__main__":
    main()
