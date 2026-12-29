from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

from ai_scientist.memory.schema import configure_writable_connection, init_db
from analysis.lesson_mining import (
    ClaimFact,
    LessonMiningConfig,
    claim_template_line,
    has_supporting_rows,
    mine_outcome_separations,
    select_diverse_claims,
)
from harness.tools import ToolCall, ToolContext, dispatch

_WITHIN_RUN_CONFIG = LessonMiningConfig(min_support=1, min_condition_count=1)


def _claim_fact(
    *,
    feature: str,
    condition: str,
    outcome_separation: float,
    surprise_mean: float,
) -> ClaimFact:
    polarity = "positive" if outcome_separation >= 0.0 else "negative"
    return ClaimFact(
        feature=feature,
        condition=condition,
        polarity=polarity,
        mean_feasibility=0.2,
        contrast_mean_feasibility=0.2 + outcome_separation,
        outcome_separation=outcome_separation,
        n_condition=5,
        n_other=5,
        support_experiments=2,
        surprise_mean=surprise_mean,
        exemplar_strategy_shas=(condition,),
        exemplar_cycle_ids=(0,),
        exemplar_run_ids=("run",),
        exemplar_db_paths=("run/wm.sqlite",),
        parent_handles=(),
    )


def _init_run(run_dir: Path) -> int:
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
            VALUES ('2026-05-27T00:00:00Z', '{}', 'git', 'cs-main', NULL)
            """
        )
        assert cursor.lastrowid is not None
        conn.commit()
        return int(cursor.lastrowid)
    finally:
        conn.close()


def _insert_observation(
    run_dir: Path,
    *,
    experiment_id: int,
    sha: str,
    nfp: int,
    feasibility: float,
    surprise: float,
    cycle_id: int = 0,
    kind: str = "novel",
    parent_sha: str | None = None,
    violations: dict[str, float] | None = None,
    aspect_ratio: float = 5.0,
) -> None:
    conn = sqlite3.connect(run_dir / "wm.sqlite")
    conn.row_factory = sqlite3.Row
    configure_writable_connection(conn)
    try:
        if parent_sha is not None:
            conn.execute(
                """
                INSERT OR IGNORE INTO strategies
                    (sha, experiment_id, summary, kind, provenance,
                     surprise_ema, visits, created_at)
                VALUES (?, ?, ?, 'seed', 'agent_authored',
                        0.1, 0, '2026-05-27T00:00:00Z')
                """,
                (parent_sha, experiment_id, f"parent {parent_sha}"),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO candidates
                    (experiment_id, problem, params_json, seed, status,
                     design_hash, operator_family, cycle_id)
                VALUES (?, 'p1', ?, 0, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    json.dumps({"n_field_periods": nfp}),
                    "evaluated",
                    f"{parent_sha}-hash",
                    parent_sha,
                    cycle_id,
                ),
            )
        conn.execute(
            """
            INSERT INTO strategies
                (sha, experiment_id, summary, kind, provenance,
                 reward_ema, surprise_ema, visits, created_at)
            VALUES (?, ?, ?, ?, 'agent_authored',
                    ?, ?, 0, '2026-05-27T00:00:00Z')
            """,
            (sha, experiment_id, f"strategy {sha}", kind, -feasibility, surprise),
        )
        if parent_sha is not None:
            conn.execute(
                "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
                (parent_sha, sha),
            )
        candidate = conn.execute(
            """
            INSERT INTO candidates
                (experiment_id, problem, params_json, seed, status,
                 design_hash, operator_family, cycle_id)
            VALUES (?, 'p1', ?, 0, 'evaluated', ?, ?, ?)
            """,
            (
                experiment_id,
                json.dumps({"n_field_periods": nfp}),
                f"{sha}-hash",
                sha,
                cycle_id,
            ),
        )
        assert candidate.lastrowid is not None
        raw_json = {
            "violations": violations or {"iota_edge": feasibility},
            "metrics": {"aspect_ratio": aspect_ratio},
        }
        conn.execute(
            """
            INSERT INTO metrics
                (candidate_id, raw_json, feasibility, objective,
                 is_feasible, objective_value)
            VALUES (?, ?, ?, 1.0, 0, ?)
            """,
            (int(candidate.lastrowid), json.dumps(raw_json), feasibility, -feasibility),
        )
        conn.commit()
    finally:
        conn.close()


def _seed_contrast_run(run_dir: Path, *, repeat: int = 1) -> int:
    experiment_id = _init_run(run_dir)
    for index in range(repeat):
        _insert_observation(
            run_dir,
            experiment_id=experiment_id,
            sha=f"nfp5good{index}",
            nfp=5,
            feasibility=0.2 + (0.01 * index),
            surprise=0.8,
            parent_sha=f"parent5{index}",
        )
        _insert_observation(
            run_dir,
            experiment_id=experiment_id,
            sha=f"nfp3bad{index}",
            nfp=3,
            feasibility=0.9 + (0.01 * index),
            surprise=0.1,
            parent_sha=f"parent3{index}",
        )
    return experiment_id


def test_mining_is_deterministic_and_selects_outcome_contrast(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _seed_contrast_run(run_dir)
    db_paths = (run_dir / "wm.sqlite",)

    first = mine_outcome_separations(
        db_paths,
        constellaration_sha="cs-main",
        config=_WITHIN_RUN_CONFIG,
    )
    second = mine_outcome_separations(
        db_paths,
        constellaration_sha="cs-main",
        config=_WITHIN_RUN_CONFIG,
    )

    assert first == second
    assert first
    assert first[0].feature == "nfp_family"
    assert first[0].condition == "NFP=5"
    assert first[0].polarity == "positive"
    assert first[0].outcome_separation > 0.0


def test_default_claim_selection_is_outcome_separation_dominant() -> None:
    decisive = _claim_fact(
        feature="nfp_family",
        condition="NFP=5",
        outcome_separation=0.4,
        surprise_mean=0.0,
    )
    surprising = _claim_fact(
        feature="operator_kind",
        condition="operator_kind=mutation",
        outcome_separation=0.05,
        surprise_mean=1.0,
    )

    selected = select_diverse_claims((surprising, decisive), limit=1)

    assert selected == (decisive,)


def test_claim_selection_uses_configured_value_weights() -> None:
    decisive = _claim_fact(
        feature="nfp_family",
        condition="NFP=5",
        outcome_separation=0.4,
        surprise_mean=0.0,
    )
    surprising = _claim_fact(
        feature="operator_kind",
        condition="operator_kind=mutation",
        outcome_separation=0.05,
        surprise_mean=1.0,
    )
    surprise_dominant = LessonMiningConfig(
        outcome_separation_weight=1.0,
        surprise_weight=2.0,
    )

    selected = select_diverse_claims(
        (decisive, surprising),
        limit=1,
        config=surprise_dominant,
    )

    assert selected == (surprising,)


def test_mining_emits_negative_nfp3_stall_claim(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _seed_contrast_run(run_dir)

    claims = mine_outcome_separations(
        (run_dir / "wm.sqlite",),
        config=_WITHIN_RUN_CONFIG,
    )
    nfp3 = next(claim for claim in claims if claim.condition == "NFP=3")
    rendered = claim_template_line(nfp3)

    assert nfp3.polarity == "negative"
    assert "stalls" in rendered
    assert "convergent frontier" not in rendered


def test_mining_deduplicates_same_feature_condition(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    experiment_id = _seed_contrast_run(run_dir)
    _insert_observation(
        run_dir,
        experiment_id=experiment_id,
        sha="nfp5good2",
        nfp=5,
        feasibility=0.25,
        surprise=0.7,
    )

    claims = mine_outcome_separations(
        (run_dir / "wm.sqlite",),
        config=LessonMiningConfig(max_claims=10, min_support=1, min_condition_count=1),
    )
    keys = [(claim.feature, claim.condition) for claim in claims]

    assert len(keys) == len(set(keys))


def test_missing_handle_claim_is_rejected(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _seed_contrast_run(run_dir)
    valid_claim = mine_outcome_separations(
        (run_dir / "wm.sqlite",),
        config=_WITHIN_RUN_CONFIG,
    )[0]
    invalid_claim = ClaimFact(
        feature=valid_claim.feature,
        condition=valid_claim.condition,
        polarity=valid_claim.polarity,
        mean_feasibility=valid_claim.mean_feasibility,
        contrast_mean_feasibility=valid_claim.contrast_mean_feasibility,
        outcome_separation=valid_claim.outcome_separation,
        n_condition=valid_claim.n_condition,
        n_other=valid_claim.n_other,
        support_experiments=valid_claim.support_experiments,
        surprise_mean=valid_claim.surprise_mean,
        exemplar_strategy_shas=("missing-sha",),
        exemplar_cycle_ids=valid_claim.exemplar_cycle_ids,
        exemplar_run_ids=valid_claim.exemplar_run_ids,
        exemplar_db_paths=valid_claim.exemplar_db_paths,
        parent_handles=valid_claim.parent_handles,
    )

    assert not has_supporting_rows((run_dir / "wm.sqlite",), invalid_claim)


def test_missing_cycle_or_parent_handle_claim_is_rejected(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _seed_contrast_run(run_dir)
    valid_claim = mine_outcome_separations(
        (run_dir / "wm.sqlite",),
        config=_WITHIN_RUN_CONFIG,
    )[0]

    assert not has_supporting_rows(
        (run_dir / "wm.sqlite",),
        replace(valid_claim, exemplar_cycle_ids=(99,)),
    )
    assert not has_supporting_rows(
        (run_dir / "wm.sqlite",),
        replace(valid_claim, parent_handles=("[parent:missing-parent;nfp=5]",)),
    )


def test_strategy_handle_traverses_with_query_db(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _seed_contrast_run(run_dir)
    claim = mine_outcome_separations(
        (run_dir / "wm.sqlite",),
        config=_WITHIN_RUN_CONFIG,
    )[0]
    strategy_sha = claim.exemplar_strategy_shas[0]

    result = dispatch(
        ToolCall(
            id="c-test",
            name="query_db",
            args={
                "sql": (
                    "SELECT s.sha, e.parent_sha, c.id, m.feasibility "
                    "FROM strategies s "
                    "LEFT JOIN strategy_edges e ON e.child_sha = s.sha "
                    "LEFT JOIN candidates c ON c.operator_family = s.sha "
                    "LEFT JOIN metrics m ON m.candidate_id = c.id "
                    f"WHERE s.sha = '{strategy_sha}'"
                )
            },
        ),
        ToolContext(
            run_dir=run_dir,
            staging_dir=run_dir,
            db_path=run_dir / "wm.sqlite",
        ),
    )

    assert result.ok
    assert result.payload["rows"]
    assert result.payload["rows"][0][0] == strategy_sha


def test_default_mining_requires_cross_run_sample_support(tmp_path: Path) -> None:
    one_run = tmp_path / "one-run"
    _seed_contrast_run(one_run, repeat=1)

    assert mine_outcome_separations((one_run / "wm.sqlite",)) == ()

    first_run = tmp_path / "first-run"
    second_run = tmp_path / "second-run"
    _seed_contrast_run(first_run, repeat=3)
    _seed_contrast_run(second_run, repeat=3)

    claims = mine_outcome_separations(
        (first_run / "wm.sqlite", second_run / "wm.sqlite"),
        constellaration_sha="cs-main",
    )
    nfp5 = next(claim for claim in claims if claim.condition == "NFP=5")

    assert nfp5.n_condition == 6
    assert nfp5.support_experiments == 2
