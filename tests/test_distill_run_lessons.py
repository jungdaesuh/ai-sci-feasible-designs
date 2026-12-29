from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from ai_scientist.memory.schema import configure_writable_connection, init_db
from analysis.distill_run_lessons import (
    LessonSources,
    _render_lessons_with_verification,
    distill_priors_to_lessons,
    distill_run_lessons,
)
from analysis.lesson_mining import ClaimFact
from harness.lessons import (
    matched_prior_db_paths,
    prior_lessons_cache_path,
    prior_lessons_fingerprint,
)
from harness.recorder import record_cycle


class FakeLessonLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[list[dict[str, str]]] = []

    def invoke(
        self,
        messages: list[dict[str, str]],
        *,
        instructions: str | None = None,
        log_label: str | None = None,
    ) -> str:
        del instructions, log_label
        self.messages.append(messages)
        return self.response


def _seed_run(run_dir: Path) -> int:
    run_dir.mkdir()
    db_path = run_dir / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    try:
        cursor = conn.execute(
            """
            INSERT INTO experiments
                (started_at, config_json, git_sha, constellaration_sha, notes)
            VALUES ('2026-05-21T00:00:00Z', '{}', 'git', 'cs-main', NULL)
            """
        )
        assert cursor.lastrowid is not None
        experiment_id = int(cursor.lastrowid)
        conn.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance, visits, created_at)
            VALUES ('strategy001', ?, 'summary', 'novel', 'agent_authored',
                    3, '2026-05-21T00:00:00Z')
            """,
            (experiment_id,),
        )
        candidate = conn.execute(
            """
            INSERT INTO candidates
                (experiment_id, problem, params_json, seed, status, design_hash,
                 operator_family, cycle_id)
            VALUES (?, 'p1', ?, 0, 'evaluated', 'hash', 'strategy001', 0)
            """,
            (experiment_id, json.dumps({"n_field_periods": 3})),
        )
        assert candidate.lastrowid is not None
        conn.execute(
            """
            INSERT INTO metrics
                (candidate_id, raw_json, feasibility, objective,
                 is_feasible, objective_value)
            VALUES (?, ?, 0.3, 1.0, 0, -1.0)
            """,
            (
                int(candidate.lastrowid),
                json.dumps({"metrics": {"max_elongation": 2.5}}),
            ),
        )
        for cycle_id in range(3):
            record_cycle(
                conn,
                cycle_id=cycle_id,
                experiment_id=experiment_id,
                snapshot_hash=f"snapshot{cycle_id}",
                candidate_count=1,
                evaluated_count=1,
                feasible_count_cycle=0,
                eval_state="completed",
            )
        conn.commit()
        return experiment_id
    finally:
        conn.close()


def _insert_imported_experiment(run_dir: Path) -> int:
    conn = sqlite3.connect(run_dir / "wm.sqlite")
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    try:
        cursor = conn.execute(
            """
            INSERT INTO experiments
                (started_at, config_json, git_sha, constellaration_sha, notes)
            VALUES ('2026-05-22T00:00:00Z', '{}', 'git', 'cs-main',
                    'imported prior')
            """
        )
        assert cursor.lastrowid is not None
        experiment_id = int(cursor.lastrowid)
        conn.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance, visits, created_at)
            VALUES ('imported001', ?, 'imported summary', 'novel',
                    'imported_prior', 9, '2026-05-22T00:00:00Z')
            """,
            (experiment_id,),
        )
        record_cycle(
            conn,
            cycle_id=42,
            experiment_id=experiment_id,
            snapshot_hash="imported-snapshot",
            candidate_count=1,
            evaluated_count=1,
            feasible_count_cycle=0,
            eval_state="completed",
        )
        conn.commit()
        return experiment_id
    finally:
        conn.close()


def _insert_prior_strategy(
    run_dir: Path,
    *,
    experiment_id: int,
    sha: str,
    summary: str,
    feasibility: float,
    reward_ema: float,
    surprise_ema: float,
    n_field_periods: int = 5,
    checkpoint: bool = True,
) -> None:
    conn = sqlite3.connect(run_dir / "wm.sqlite")
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    try:
        conn.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 reward_ema, surprise_ema, visits, created_at)
            VALUES (?, ?, ?, 'novel', 'agent_authored',
                    ?, ?, 0, '2026-05-22T00:00:00Z')
            """,
            (sha, experiment_id, summary, reward_ema, surprise_ema),
        )
        candidate = conn.execute(
            """
            INSERT INTO candidates
                (experiment_id, problem, params_json, seed, status,
                 design_hash, operator_family, cycle_id)
            VALUES (?, 'p1', ?, 0, 'evaluated', ?, ?, 0)
            """,
            (experiment_id, json.dumps({"n_field_periods": n_field_periods}), sha, sha),
        )
        assert candidate.lastrowid is not None
        conn.execute(
            """
            INSERT INTO metrics
                (candidate_id, raw_json, feasibility, objective,
                 is_feasible, objective_value)
            VALUES (?, '{}', ?, 1.0, 0, ?)
            """,
            (int(candidate.lastrowid), feasibility, -feasibility),
        )
        conn.commit()
        if checkpoint:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


def test_distill_run_lessons_writes_resolvable_markers(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-a"
    _seed_run(run_dir)

    output = distill_run_lessons(
        run_dir,
        FakeLessonLLM("Focus productive lineages before widening."),
    )

    assert output == run_dir / "lessons.md"
    text = output.read_text(encoding="utf-8")
    assert "L01." in text
    assert "[strategy:strategy001]" in text
    assert "[cycle:0]" in text
    assert "[run:run-a:L01]" in text
    assert "## Harness Operating Lessons" in text
    assert "Unmatched-cycle A/B comparisons" in text
    assert "forkserver descendants" in text
    assert "solvable is not necessarily feasible" in text


def test_reporting_command_uses_registered_db_and_experiment(tmp_path: Path) -> None:
    run_dir = tmp_path / "registered"
    experiment_id = _seed_run(run_dir)
    imported_id = _insert_imported_experiment(run_dir)
    db_path = tmp_path / "external.sqlite"
    (run_dir / "wm.sqlite").rename(db_path)
    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "run_dir": str(run_dir),
                "db_path": str(db_path),
                "experiment_id": experiment_id,
                "constellaration_sha": "cs-main",
            }
        )
    )
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE harness_cycles SET attribution_completed=1 WHERE experiment_id=?",
            (experiment_id,),
        )
    decision = tmp_path / "prose.txt"
    decision.write_text("Link useful geometry edits to measured outcomes.")
    command = [
        sys.executable,
        "-m",
        "analysis.distill_run_lessons",
        "--run-dir",
        str(run_dir),
        "--decision-client",
        "file",
        "--decision-file",
        str(decision),
    ]
    wrong_id = subprocess.run(
        [*command, "--experiment-id", str(imported_id)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert wrong_id.returncode != 0
    assert "run registration" in wrong_id.stderr
    wrong_db = subprocess.run(
        [*command, "--db-path", str(tmp_path / "other.sqlite")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert wrong_db.returncode != 0
    assert "database recorded in meta.json" in wrong_db.stderr
    assert not (run_dir / "lessons.md").exists()
    lessons = subprocess.run(command, capture_output=True, text=True, check=True)
    assert lessons.stdout.strip() == str(run_dir / "lessons.md")
    assert "[strategy:strategy001]" in (run_dir / "lessons.md").read_text()
    archive = subprocess.run(
        [*command, "--report", "archive"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[strategy:strategy001]" in archive.stdout
    with sqlite3.connect(db_path) as conn:
        saved = conn.execute(
            "SELECT sha FROM strategies WHERE summary_md IS NOT NULL"
        ).fetchall()
    assert saved == [("strategy001",)]


def test_prior_reporting_refuses_unproven_database(tmp_path: Path) -> None:
    run_dir = tmp_path / "target"
    experiment_id = _seed_run(run_dir)
    with sqlite3.connect(run_dir / "wm.sqlite") as conn:
        conn.execute(
            "UPDATE experiments SET config_json=? WHERE id=?",
            (json.dumps({"problem": "p1"}), experiment_id),
        )
    source = tmp_path / "source"
    _seed_run(source)
    decision = tmp_path / "prose.txt"
    decision.write_text("Unverified lessons must not be generated.")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "analysis.distill_run_lessons",
            "--run-dir",
            str(run_dir),
            "--report",
            "priors",
            "--prior-runs-glob",
            str(source / "wm.sqlite"),
            "--decision-client",
            "file",
            "--decision-file",
            str(decision),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "no qualified P1 trial registration" in result.stderr
    assert not (run_dir / "priors").exists()


def test_prior_report_cache_survives_wal_reader_touches(tmp_path: Path) -> None:
    run_dir = tmp_path / "target"
    source = tmp_path / "prior"
    _seed_run(source)
    db_path = source / "wm.sqlite"
    shared_memory = Path(f"{db_path}-shm")
    writer = sqlite3.connect(db_path)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("UPDATE experiments SET notes='new observation'")
        writer.commit()
        arguments = {"constellaration_sha": "cs-main", "problem": "p1"}
        output = prior_lessons_cache_path(run_dir, (db_path,), **arguments)
        output.parent.mkdir(parents=True)
        output.write_text("Saved verified prior lessons.")
        os.utime(shared_memory, ns=(1, 1))
        assert prior_lessons_cache_path(run_dir, (db_path,), **arguments) == output
    finally:
        writer.close()


def test_distill_run_lessons_uses_explicit_active_experiment_when_priors_imported(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run-c"
    active_experiment_id = _seed_run(run_dir)
    _insert_imported_experiment(run_dir)
    llm = FakeLessonLLM("Summarize the active run.")

    output = distill_run_lessons(
        run_dir,
        llm,
        experiment_id=active_experiment_id,
    )

    assert output == run_dir / "lessons.md"
    text = output.read_text(encoding="utf-8")
    prompt = llm.messages[0][0]["content"]
    assert "[strategy:strategy001]" in text
    assert "[cycle:0]" in text
    assert "strategy001" in prompt
    assert "imported001" not in prompt
    assert "| 42 |" not in prompt


def test_explicit_run_lessons_can_use_partial_metrics(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run-d"
    experiment_id = _seed_run(run_dir)
    conn = sqlite3.connect(run_dir / "wm.sqlite")
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    try:
        conn.execute(
            "UPDATE harness_cycles SET eval_state = 'pending' WHERE experiment_id = ?",
            (experiment_id,),
        )
        conn.commit()
    finally:
        conn.close()

    llm = FakeLessonLLM("Use landed metrics even before full cycle completion.")
    output = distill_run_lessons(
        run_dir,
        llm,
        experiment_id=experiment_id,
    )
    assert output == run_dir / "lessons.md"
    text = output.read_text(encoding="utf-8")
    prompt = llm.messages[0][0]["content"]
    assert "Use landed metrics" in text
    assert "[strategy:strategy001]" in text
    assert "Use landed metrics" not in prompt
    assert "Unmatched-cycle A/B comparisons" in text
    assert len(llm.messages) == 1


def test_lesson_source_selection_prefers_outcome_over_visits(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-e"
    experiment_id = _seed_run(run_dir)
    conn = sqlite3.connect(run_dir / "wm.sqlite")
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    try:
        conn.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 reward_ema, surprise_ema, visits, created_at)
            VALUES ('nfp3popular', ?, 'popular weak NFP3', 'novel',
                    'agent_authored', -0.9, 0.1, 100,
                    '2026-05-21T00:00:00Z')
            """,
            (experiment_id,),
        )
        conn.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 reward_ema, surprise_ema, visits, created_at)
            VALUES ('nfp5better0', ?, 'surprising better NFP5', 'novel',
                    'agent_authored', -0.2, 0.9, 1,
                    '2026-05-21T00:00:00Z')
            """,
            (experiment_id,),
        )
        for sha, feasibility, nfp in (
            ("nfp3popular", 0.91, 3),
            ("nfp5better0", 0.20, 5),
        ):
            candidate = conn.execute(
                """
                INSERT INTO candidates
                    (experiment_id, problem, params_json, seed, status,
                     design_hash, operator_family, cycle_id)
                VALUES (?, 'p1', ?, 0, 'evaluated', ?, ?, 0)
                """,
                (experiment_id, json.dumps({"n_field_periods": nfp}), sha, sha),
            )
            assert candidate.lastrowid is not None
            conn.execute(
                """
                INSERT INTO metrics
                    (candidate_id, raw_json, feasibility, objective,
                     is_feasible, objective_value)
                VALUES (?, '{}', ?, 1.0, 0, ?)
                """,
                (int(candidate.lastrowid), feasibility, -feasibility),
            )
        conn.commit()
    finally:
        conn.close()
    llm = FakeLessonLLM("NFP=5 descent was the useful contrast.")

    distill_run_lessons(run_dir, llm, experiment_id=experiment_id)

    prompt = llm.messages[0][0]["content"]
    assert prompt.index("[strategy:nfp5better0]") < prompt.index(
        "[strategy:nfp3popular]"
    )


def test_format_lessons_rejects_positive_nfp3_frontier_claim(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-nfp3-poison"
    experiment_id = _seed_run(run_dir)
    llm = FakeLessonLLM(
        "\n".join(
            (
                "NFP=3 is the convergent frontier [strategy:strategy001]",
                "NFP=5 descent is the useful contrast [strategy:strategy001]",
            )
        )
    )

    output = distill_run_lessons(run_dir, llm, experiment_id=experiment_id)

    assert output is not None
    text = output.read_text(encoding="utf-8")
    assert "NFP=3 is the convergent frontier" not in text
    assert "NFP=5 descent is the useful contrast" in text


def test_distill_priors_to_lessons_uses_fingerprint_cache(tmp_path: Path) -> None:
    for run_index in range(2):
        source_run = tmp_path / f"source-{run_index}"
        experiment_id = _seed_run(source_run)
        for strategy_index in range(3):
            _insert_prior_strategy(
                source_run,
                experiment_id=experiment_id,
                sha=f"nfp5contrast{run_index}{strategy_index}",
                summary="NFP5 contrast",
                feasibility=0.1 + (0.01 * strategy_index),
                reward_ema=0.9,
                surprise_ema=0.8,
            )
    output_dir = tmp_path / "run" / "priors" / "fingerprint"
    llm = FakeLessonLLM("Prior lesson should be cached.")

    first = distill_priors_to_lessons(
        tuple(sorted(tmp_path.glob("source-*/wm.sqlite"))),
        llm,
        output_dir=output_dir,
        constellaration_sha="cs-main",
    )
    second = distill_priors_to_lessons(
        tuple(sorted(tmp_path.glob("source-*/wm.sqlite"))),
        llm,
        output_dir=output_dir,
        constellaration_sha="cs-main",
    )

    assert first == output_dir / "lessons.md"
    assert second == first
    assert len(llm.messages) == 2
    cached_text = first.read_text(encoding="utf-8")
    assert "[strategy:nfp5contrast" in cached_text
    assert "[cycle:" in cached_text
    assert "[run:" in cached_text
    assert "LNN" not in cached_text


def test_distill_priors_to_lessons_uses_advisory_single_run_fallback(
    tmp_path: Path,
) -> None:
    source_run = tmp_path / "single-source"
    experiment_id = _seed_run(source_run)
    for strategy_index in range(5):
        _insert_prior_strategy(
            source_run,
            experiment_id=experiment_id,
            sha=f"single_nfp5_{strategy_index}",
            summary="single prior NFP5 contrast",
            feasibility=0.1 + (0.01 * strategy_index),
            reward_ema=0.9,
            surprise_ema=0.8,
        )
    output_dir = tmp_path / "run" / "priors" / "single-fingerprint"
    llm = FakeLessonLLM("single-run response without required handles")

    output = distill_priors_to_lessons(
        (source_run / "wm.sqlite",),
        llm,
        output_dir=output_dir,
        constellaration_sha="cs-main",
    )

    assert output == output_dir / "lessons.md"
    text = output.read_text(encoding="utf-8")
    assert "[support:1]" in text
    assert "[strategy:single_nfp5_" in text
    assert "LNN" not in text


def test_support_one_render_requires_advisory_marker() -> None:
    claim = ClaimFact(
        feature="nfp_family",
        condition="NFP=5",
        polarity="positive",
        mean_feasibility=0.1,
        contrast_mean_feasibility=0.5,
        outcome_separation=0.4,
        n_condition=5,
        n_other=1,
        support_experiments=1,
        surprise_mean=0.8,
        exemplar_strategy_shas=("strategy-a",),
        exemplar_cycle_ids=(0,),
        exemplar_run_ids=("source-run",),
        exemplar_db_paths=("/tmp/source-run/wm.sqlite",),
        parent_handles=("[parent:parent-a;nfp=5]",),
    )
    sources = LessonSources(
        run_id="target-run",
        strategy_shas=("strategy-a",),
        cycle_ids=(0,),
        claim_facts=(claim,),
    )
    llm = FakeLessonLLM(
        "NFP=5 descends [strategy:strategy-a] [cycle:0] "
        "[run:source-run:LNN] [parent:parent-a;nfp=5]"
    )

    text = _render_lessons_with_verification(
        llm,
        prompt="prompt",
        sources=sources,
        instructions="instructions",
        log_label="test",
    )

    assert len(llm.messages) == 2
    assert "[support:1]" in text
    assert "LNN" not in text


def test_distill_priors_to_lessons_bounds_prompt_and_output(
    tmp_path: Path,
) -> None:
    for run_index in range(3):
        source_run = tmp_path / f"source-{run_index}"
        experiment_id = _seed_run(source_run)
        for strategy_index in range(15):
            _insert_prior_strategy(
                source_run,
                experiment_id=experiment_id,
                sha=f"prior{run_index:02d}{strategy_index:02d}",
                summary=(
                    f"NFP5 descent family {run_index}-{strategy_index} "
                    f"actionable contrast"
                ),
                feasibility=0.1 + (0.01 * strategy_index),
                reward_ema=1.0 - (0.01 * strategy_index),
                surprise_ema=0.5 + (0.01 * run_index),
            )
    response = "\n".join(f"lesson {index}" for index in range(12))
    llm = FakeLessonLLM(response)

    output = distill_priors_to_lessons(
        tuple(sorted(tmp_path.glob("source-*/wm.sqlite"))),
        llm,
        output_dir=tmp_path / "run" / "priors" / "fingerprint",
        constellaration_sha="cs-main",
    )

    assert output is not None
    prompt = llm.messages[0][0]["content"]
    text = output.read_text(encoding="utf-8")
    assert "## Deterministically mined claims" in prompt
    assert "NFP=5" in prompt
    assert "NFP=5 descends" in text
    assert "[strategy:" in text
    assert "[cycle:" in text
    assert "LNN" not in text
    assert "L11." not in text


def test_prior_lessons_fingerprint_tracks_wal_sidecar(tmp_path: Path) -> None:
    source_run = tmp_path / "source-wal"
    experiment_id = _seed_run(source_run)
    db_path = source_run / "wm.sqlite"
    before = prior_lessons_fingerprint(
        str(db_path),
        constellaration_sha="cs-main",
    )

    _insert_prior_strategy(
        source_run,
        experiment_id=experiment_id,
        sha="walvisible1",
        summary="WAL-visible new evidence",
        feasibility=0.2,
        reward_ema=0.8,
        surprise_ema=0.7,
        checkpoint=False,
    )

    after = prior_lessons_fingerprint(
        str(db_path),
        constellaration_sha="cs-main",
    )
    assert after != before


def test_prior_lessons_fingerprint_excludes_active_db_sidecars(tmp_path: Path) -> None:
    source_run = tmp_path / "source"
    source_experiment_id = _seed_run(source_run)
    active_run = tmp_path / "active"
    active_experiment_id = _seed_run(active_run)
    active_db_path = active_run / "wm.sqlite"
    prior_glob = str(tmp_path / "*" / "wm.sqlite")
    before = prior_lessons_fingerprint(
        prior_glob,
        constellaration_sha="cs-main",
        exclude_db_path=active_db_path,
    )

    _insert_prior_strategy(
        active_run,
        experiment_id=active_experiment_id,
        sha="active_should_not_affect_fingerprint",
        summary="active run evidence",
        feasibility=0.05,
        reward_ema=0.95,
        surprise_ema=0.95,
        checkpoint=False,
    )
    after_active_write = prior_lessons_fingerprint(
        prior_glob,
        constellaration_sha="cs-main",
        exclude_db_path=active_db_path,
    )

    _insert_prior_strategy(
        source_run,
        experiment_id=source_experiment_id,
        sha="prior_should_affect_fingerprint",
        summary="prior run evidence",
        feasibility=0.05,
        reward_ema=0.95,
        surprise_ema=0.95,
        checkpoint=False,
    )
    after_prior_write = prior_lessons_fingerprint(
        prior_glob,
        constellaration_sha="cs-main",
        exclude_db_path=active_db_path,
    )

    assert after_active_write == before
    assert after_prior_write != before


def test_distill_priors_to_lessons_excludes_active_db_from_glob(
    tmp_path: Path,
) -> None:
    source_run = tmp_path / "source"
    source_experiment_id = _seed_run(source_run)
    active_run = tmp_path / "active"
    active_experiment_id = _seed_run(active_run)
    for index in range(5):
        _insert_prior_strategy(
            source_run,
            experiment_id=source_experiment_id,
            sha=f"source_nfp5_{index}",
            summary="prior source NFP5 evidence",
            feasibility=0.1 + (0.01 * index),
            reward_ema=0.9,
            surprise_ema=0.8,
        )
        _insert_prior_strategy(
            active_run,
            experiment_id=active_experiment_id,
            sha=f"active_should_not_appear_{index}",
            summary="active run NFP5 evidence",
            feasibility=0.01 + (0.01 * index),
            reward_ema=0.99,
            surprise_ema=0.99,
        )
    output_dir = tmp_path / "target" / "priors" / "fingerprint"
    llm = FakeLessonLLM("model response without required handles")

    output = distill_priors_to_lessons(
        matched_prior_db_paths(
            str(tmp_path / "*" / "wm.sqlite"), exclude_db_path=active_run / "wm.sqlite"
        ),
        llm,
        output_dir=output_dir,
        constellaration_sha="cs-main",
    )

    assert output == output_dir / "lessons.md"
    rendered = output.read_text(encoding="utf-8")
    prompt = llm.messages[0][0]["content"]
    assert "source_nfp5_" in rendered
    assert "active_should_not_appear" not in rendered
    assert "active_should_not_appear" not in prompt
