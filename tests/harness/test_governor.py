"""Tests for harness.governor — multi-turn cycle wiring."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ai_scientist.problem_profiles import get_problem_profile
from harness.cold_start import stage_cold_start_seeds
from harness.decision_client import RateLimitedDecisionClient
from harness.governor import (
    GovernorConfig,
    LeafSpec,
    _bind_design_policy,
    _check_stop,
    _prepare_cycle_session,
    _progress_audit,
    _seeds_present,
    _staging_dir,
    _verify_experiment_exists,
    run_cycle_leaf_process,
    run_one_cycle,
)
from harness.p1_parent_plan import assign_p1_parents
from harness.strategy_config import StrategyArchiveConfig
from harness.tools import ToolContext
from harness.turn_loop import CycleResult, CycleSession
from harness.types import CycleSnapshot, StopDecision


def _config(tmp_path: Path, **overrides) -> GovernorConfig:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    db_path = tmp_path / "wm.sqlite"
    base: dict = dict(
        problem="p1",
        db_path=db_path,
        experiment_id=1,
        run_dir=run_dir,
        decision_client=MagicMock(),
        sleep_sec=0.0,
        workers=0,
        reclaim_after_sec=0.0,
        llm_log_mode="none",
        activity_trace=False,
    )
    base.update(overrides)
    return GovernorConfig(**base)


def _db_path(harness_db) -> Path:
    return Path(harness_db.execute("PRAGMA database_list").fetchone()[2])


def test_governor_config_wraps_programmatic_decision_clients(tmp_path):
    client = _FakeClient(response="")
    config = _config(
        tmp_path,
        decision_client=client,
        strategy_archive=StrategyArchiveConfig(llm_max_concurrency=1),
    )

    assert isinstance(config.decision_client, RateLimitedDecisionClient)
    assert config.decision_client.inner is client
    assert config.decision_client.max_concurrent == 1


def test_governor_config_rejects_non_positive_max_turns(tmp_path):
    with pytest.raises(ValueError, match="max_turns must be positive"):
        _config(tmp_path, max_turns=0)


@pytest.mark.parametrize("problem", ["p2", "p3"])
@pytest.mark.parametrize("policy", ["candidate", "archive-no-ancestry"])
def test_governor_config_rejects_experimental_policy_outside_p1(
    tmp_path, problem, policy
):
    with pytest.raises(ValueError, match="require problem p1"):
        _config(
            tmp_path,
            problem=problem,
            strategy_archive=StrategyArchiveConfig(p1_search_policy=policy),
        )


def test_governor_config_rejects_uncapped_candidate_policy(tmp_path):
    with pytest.raises(ValueError, match="positive candidate cap"):
        _config(
            tmp_path,
            single_lineage_candidate_cap=0,
            strategy_archive=StrategyArchiveConfig(p1_search_policy="candidate"),
        )


@pytest.mark.parametrize("history", ["completed", "interrupted", "migrated"])
def test_unregistered_legacy_p1_resumes_archive(tmp_path, harness_db, history):
    if history == "completed":
        harness_db.execute(
            "INSERT INTO harness_cycles (cycle_id, experiment_id, snapshot_hash, created_at) "
            "VALUES (0, 1, 'old', 'old')"
        )
    else:
        candidate_id = _seed_done_candidate(harness_db)
        if history == "interrupted":
            harness_db.execute(
                "UPDATE candidates SET cycle_id=0 WHERE id=?", (candidate_id,)
            )
    config = _bind_design_policy(harness_db, _config(tmp_path))
    assert config.strategy_archive.p1_search_policy == "archive"


def test_registered_p1_control_rejects_conflicting_override(tmp_path, harness_db):
    harness_db.execute(
        "UPDATE experiments SET config_json=?",
        (json.dumps({"parent_trial": {"policy": "candidate-no-surprise"}}),),
    )
    config = _config(
        tmp_path,
        strategy_archive=StrategyArchiveConfig(p1_search_policy="candidate-ancestry"),
    )
    with pytest.raises(ValueError, match="conflicts with the registered trial"):
        _bind_design_policy(harness_db, config)


def test_disabling_archive_preserves_saved_p1_policy(tmp_path, harness_db):
    saved = {"p1_search_policy": "candidate-ancestry"}
    harness_db.execute("UPDATE experiments SET config_json=?", (json.dumps(saved),))
    config = _config(tmp_path, strategy_archive=StrategyArchiveConfig(enabled=False))
    assert (
        _bind_design_policy(harness_db, config).strategy_archive.p1_search_policy
        == "archive"
    )
    assert (
        json.loads(
            harness_db.execute("SELECT config_json FROM experiments").fetchone()[0]
        )
        == saved
    )


def _seed_done_candidate(harness_db, problem: str = "p1") -> int:
    """Seed one done+feasible candidate so cold-start path is skipped."""
    from ai_scientist.memory import hash_payload

    boundary = {
        "r_cos": [[0.0, 1.0, 0.0]],
        "z_sin": [[0.0, 0.0, 0.0]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
    design_hash = hash_payload(boundary)
    cursor = harness_db.execute(
        "INSERT INTO candidates "
        "(experiment_id, problem, params_json, seed, status, design_hash, "
        " operator_family, model_route) "
        "VALUES (1, ?, ?, 1, 'done:t', ?, 'test', 'test')",
        (problem, json.dumps(boundary), design_hash),
    )
    candidate_id = int(cursor.lastrowid)
    raw = {"metrics": {"max_elongation": 2.5, "aspect_ratio": 4.0}, "violations": {}}
    obj_val = -2.5  # p1 minimizes -> negate
    harness_db.execute(
        "INSERT INTO metrics "
        "(candidate_id, raw_json, feasibility, objective, hv, "
        " is_feasible, objective_value) "
        "VALUES (?, ?, 0.0, 2.5, NULL, 1, ?)",
        (candidate_id, json.dumps(raw), obj_val),
    )
    harness_db.commit()
    return candidate_id


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------


class TestVerifyExperimentExists:
    """Fail-fast guard against launching the governor against an
    uninitialised experiment_id. SQLite only enforces the foreign key
    when PRAGMA foreign_keys=ON."""

    def test_accepts_existing_experiment(self, harness_db):
        """The harness_db fixture seeds experiments.id=1; this must pass."""
        _verify_experiment_exists(harness_db, 1)

    def test_raises_systemexit_on_missing_experiment(self, harness_db):
        with pytest.raises(SystemExit) as exc_info:
            _verify_experiment_exists(harness_db, 9999)
        msg = str(exc_info.value)
        # The error must name the missing id AND the recovery command —
        # silent failure was the V12 bug we are guarding against.
        assert "9999" in msg
        assert "experiments table" in msg
        assert "p3_init_run.py" in msg


class TestStagingDir:
    def test_creates_per_cycle_dir(self, tmp_path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        result = _staging_dir(run_dir, 3)
        assert result == run_dir / "cycle_0003_staging"
        assert result.is_dir()

    def test_idempotent(self, tmp_path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        a = _staging_dir(run_dir, 1)
        b = _staging_dir(run_dir, 1)
        assert a == b

    def test_wipes_stale_contents(self, tmp_path):
        """B2 regression: a staging dir from a prior aborted cycle must be
        wiped before reuse, otherwise leftover candidates leak into the
        next cycle's audit row."""
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        first = _staging_dir(run_dir, 1)
        (first / "candidate_0.json").write_text('{"r_cos": []}')
        (first / "subdir").mkdir()
        (first / "subdir" / "scratch.txt").write_text("leftover")
        # Second call simulates governor restart on the same cycle id.
        second = _staging_dir(run_dir, 1)
        assert second == first
        assert second.is_dir()
        assert list(second.iterdir()) == []


class TestSeedsPresent:
    def test_returns_false_when_no_seeds_dir(self, tmp_path):
        assert _seeds_present(tmp_path) is False

    @pytest.mark.usefixtures("pinned_seed_source")
    def test_returns_true_when_seed_present(self, tmp_path):
        """Only a staged seed with checked source-row evidence counts as present."""
        stage_cold_start_seeds(tmp_path, "p1", n=1)
        assert _seeds_present(tmp_path) is True

    def test_ignores_meta_files(self, tmp_path):
        seeds = tmp_path / "seeds"
        seeds.mkdir()
        (seeds / "abc.meta.json").write_text("{}")
        assert _seeds_present(tmp_path) is False


# ---------------------------------------------------------------------------
# Stop controller
# ---------------------------------------------------------------------------


class TestCheckStop:
    def test_stop_file_takes_precedence(self, tmp_path):
        config = _config(tmp_path)
        (config.run_dir / "STOP").write_text("kill")
        decision = _check_stop(config, None)
        assert decision == StopDecision(should_stop=True, reason="stop_file")

    def test_agent_stop_run_signals_stop(self, tmp_path):
        config = _config(tmp_path)
        result = CycleResult(
            candidates=[],
            notes=None,
            done_reason="goal hit",
            stop_run=True,
            stop_reason="goal hit",
            turn_count=1,
            token_usage=10,
        )
        decision = _check_stop(config, result)
        assert decision.should_stop is True
        assert "agent_stop_run" in (decision.reason or "")

    def test_agent_stop_run_reason_precedes_written_stop_file(self, tmp_path):
        config = _config(tmp_path)
        (config.run_dir / "STOP").write_text("goal hit")
        result = CycleResult(
            candidates=[],
            notes=None,
            done_reason="goal hit",
            stop_run=True,
            stop_reason="goal hit",
            turn_count=1,
            token_usage=10,
        )

        decision = _check_stop(config, result)

        assert decision == StopDecision(
            should_stop=True,
            reason="agent_stop_run:goal hit",
        )

    def test_no_stop_when_idle(self, tmp_path):
        config = _config(tmp_path)
        decision = _check_stop(config, None)
        assert decision == StopDecision(should_stop=False, reason=None)


class TestProgressAudit:
    def test_first_feasible_is_not_no_progress(self):
        prev = CycleSnapshot(
            frontier_value=None,
            pending_count=0,
            running_count=0,
            done_count=1,
            best_feasibility=0.4,
        )
        curr = CycleSnapshot(
            frontier_value=8.5,
            pending_count=0,
            running_count=0,
            done_count=2,
            best_feasibility=None,
        )

        audit = _progress_audit(prev, curr)

        assert audit.kind == "first_feasible"
        assert audit.frontier_delta == 0.0
        assert audit.feasibility_delta == 0.0

    def test_prefeasible_delta_tracks_margin_improvement(self):
        prev = CycleSnapshot(
            frontier_value=None,
            pending_count=0,
            running_count=0,
            done_count=1,
            best_feasibility=0.5,
        )
        curr = CycleSnapshot(
            frontier_value=None,
            pending_count=0,
            running_count=0,
            done_count=2,
            best_feasibility=0.25,
        )

        audit = _progress_audit(prev, curr)

        assert audit.kind == "feasibility_improved"
        assert audit.frontier_delta == 0.0
        assert audit.feasibility_delta == 0.25


# ---------------------------------------------------------------------------
# run_one_cycle integration
# ---------------------------------------------------------------------------


class _FakeClient:
    """DecisionClient stand-in whose ``invoke`` returns a fixed response."""

    def __init__(self, *, response: str, model: str = "test-model"):
        self._response = response
        self.model = model
        self.calls: list[list[dict]] = []

    def invoke(self, messages, *, instructions=None, log_label=None):
        self.calls.append(list(messages))
        return self._response


@pytest.mark.parametrize(
    ("policy", "explicit_cap", "expected_promoted"),
    [
        ("archive", None, 3),
        ("archive", 1, 1),
        ("archive-no-ancestry", None, 3),
        ("archive-no-ancestry", 0, 3),
        ("archive-no-ancestry", 1, 1),
        ("candidate", None, 2),
        ("candidate-no-surprise", 1, 1),
    ],
)
def test_single_cycle_caps_explicit_trials_without_changing_legacy_default(
    tmp_path,
    harness_db,
    monkeypatch,
    archive_strategy,
    policy,
    explicit_cap,
    expected_promoted,
):
    _seed_done_candidate(harness_db)
    strategy_args = {}
    if policy == "candidate":
        strategy_args["operator_family"] = archive_strategy(harness_db)
    calls = []
    for index in range(3):
        calls.append(
            {
                "name": "write_candidate",
                "args": {
                    "filename": f"candidate_{index}.json",
                    "boundary": {
                        "r_cos": [[0.0, 1.1 + 0.1 * index, 0.0]],
                        "z_sin": [[0.0, 0.0, 0.0]],
                        "n_field_periods": 3,
                        "is_stellarator_symmetric": True,
                    },
                    **strategy_args,
                },
            }
        )
    calls.append({"name": "done", "args": {"reason": "three proposals"}})
    response = "\n".join(f"```tool_call\n{json.dumps(call)}\n```" for call in calls)
    config = _config(
        tmp_path,
        db_path=_db_path(harness_db),
        decision_client=_FakeClient(response=response),
        single_lineage_candidate_cap=explicit_cap,
        strategy_archive=StrategyArchiveConfig(
            p1_search_policy=policy, max_candidates_per_cycle_per_lineage=2
        ),
    )
    rendered = []

    def capture_state(**kwargs):
        rendered.append(kwargs)
        return "## State\nfixture"

    monkeypatch.setattr("harness.governor.build_state_message", capture_state)
    outcome = run_one_cycle(
        config, harness_db, get_problem_profile("p1"), 1, "const_sha"
    )
    assert outcome.error_type is None
    assert rendered[0]["archive_config"].p1_search_policy == policy
    assert bool(rendered[0]["p1_parent_directive"]) == policy.startswith("candidate")
    rows = harness_db.execute(
        "SELECT status, operator_family FROM candidates WHERE cycle_id = 1"
    ).fetchall()
    assert len(rows) == expected_promoted
    assert all(row["status"] == "pending" for row in rows)
    assert {row["operator_family"] for row in rows} == {
        strategy_args.get("operator_family", "")
    }
    audit = harness_db.execute(
        "SELECT candidate_count, inserted, skipped_trim_count FROM harness_cycles WHERE cycle_id = 1"
    ).fetchone()
    assert tuple(audit) == (3, expected_promoted, 3 - expected_promoted)


@pytest.mark.parametrize("policy", ["candidate", "candidate-no-surprise"])
def test_single_candidate_parent_stays_fixed_during_cycle_but_refreshes_next_cycle(
    tmp_path, harness_db, policy
):
    original_parent = _seed_done_candidate(harness_db)
    boundary = {
        "r_cos": [[0.0, 1.2, 0.0]],
        "z_sin": [[0.0, 0.0, 0.0]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
    inserted = harness_db.execute(
        "INSERT INTO candidates "
        "(experiment_id, problem, params_json, seed, status, design_hash, "
        "operator_family, model_route) "
        "VALUES (1, 'p1', ?, 2, 'pending', 'later-better-shape', 'test', 'test')",
        (json.dumps(boundary),),
    )
    later_parent = inserted.lastrowid
    assert later_parent is not None
    harness_db.commit()
    config = _config(
        tmp_path,
        db_path=_db_path(harness_db),
        strategy_archive=StrategyArchiveConfig(p1_search_policy=policy),
    )
    with patch("harness.governor.assign_p1_parents", wraps=assign_p1_parents) as assign:
        prepared = _prepare_cycle_session(
            config,
            harness_db,
            get_problem_profile("p1"),
            cycle_id=0,
            staging_dir=_staging_dir(config.run_dir, 0),
            constellaration_sha="const_sha",
            prior_meta_lessons_path=None,
        )
        initial_message = prepared.session.messages[1]["content"]
        assert f"Start from measured P1 candidate {original_parent} " in initial_message
        assert "Queue: 1 pending /" in initial_message

        harness_db.execute(
            "UPDATE candidates SET status = 'done:later' WHERE id = ?", (later_parent,)
        )
        harness_db.execute(
            "INSERT INTO metrics "
            "(candidate_id, raw_json, feasibility, objective, is_feasible, objective_value) "
            "VALUES (?, ?, 0.0, 1.5, 1, -1.5)",
            (
                later_parent,
                json.dumps({"metrics": {"max_elongation": 1.5}, "violations": {}}),
            ),
        )
        harness_db.commit()
        refreshed_message = prepared.render_state_message()
        prepared.render_state_message()
        assert (
            f"Start from measured P1 candidate {original_parent} " in refreshed_message
        )
        assert (
            f"Start from measured P1 candidate {later_parent} " not in refreshed_message
        )
        assert "Queue: 0 pending /" in refreshed_message
        assert assign.call_count == 1, (
            "a turn refresh must not rescan or reassign its parent"
        )

        next_cycle = _prepare_cycle_session(
            config,
            harness_db,
            get_problem_profile("p1"),
            cycle_id=1,
            staging_dir=_staging_dir(config.run_dir, 1),
            constellaration_sha="const_sha",
            prior_meta_lessons_path=None,
        )
        assert (
            f"Start from measured P1 candidate {later_parent} "
            in next_cycle.session.messages[1]["content"]
        )
        assert assign.call_count == 2


class TestRunOneCycle:
    def test_done_only_response_records_no_candidates(self, tmp_path, harness_db):
        _seed_done_candidate(harness_db)
        client = _FakeClient(
            response='```tool_call\n{"name": "done", "args": {"reason": "ok"}}\n```',
        )
        config = _config(tmp_path, db_path=_db_path(harness_db), decision_client=client)
        profile = get_problem_profile("p1")

        with patch("harness.governor.stage_cold_start_seeds") as mock_stage:
            outcome = run_one_cycle(
                config, harness_db, profile, cycle_id=0, constellaration_sha="const_sha"
            )

        mock_stage.assert_not_called()
        assert outcome.stop.should_stop is False
        assert outcome.eval_awaited is False
        assert isinstance(outcome.snapshot, CycleSnapshot)
        assert outcome.error_type is None
        assert outcome.error_class is None
        assert client.calls

        row = harness_db.execute(
            "SELECT cycle_id, candidate_count, error_type, harness_version, model "
            "FROM harness_cycles ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert row["cycle_id"] == 0
        assert row["candidate_count"] == 0
        assert row["error_type"] is None
        assert row["harness_version"] is not None
        assert row["model"] == "test-model"

    def test_cold_start_pre_stages_seeds(self, tmp_path, harness_db):
        client = _FakeClient(
            response='```tool_call\n{"name": "done", "args": {"reason": "no-op"}}\n```',
        )
        config = _config(tmp_path, db_path=_db_path(harness_db), decision_client=client)
        profile = get_problem_profile("p1")

        with patch("harness.governor.stage_cold_start_seeds") as mock_stage:
            mock_stage.return_value = []
            run_one_cycle(
                config, harness_db, profile, cycle_id=0, constellaration_sha="const_sha"
            )
        mock_stage.assert_called_once()
        call = mock_stage.call_args
        assert call.args[0] == config.run_dir
        assert call.args[1] == "p1"

    def test_validation_failure_records_error_type(self, tmp_path, harness_db):
        from harness.promote import CandidateValidationError

        _seed_done_candidate(harness_db)
        invalid_boundary = json.dumps(
            {"r_cos": [[0.0]], "z_sin": [[0.0]], "n_field_periods": 3}
        )
        agent_text = (
            "I'll write a broken candidate.\n"
            "```tool_call\n"
            '{"name": "write_candidate", "args": '
            f'{{"filename": "candidate_0.json", "boundary": {invalid_boundary}}}}}\n'
            "```\n"
            "```tool_call\n"
            '{"name": "done", "args": {"reason": "submitted"}}\n'
            "```"
        )
        client = _FakeClient(response=agent_text)
        config = _config(tmp_path, db_path=_db_path(harness_db), decision_client=client)
        profile = get_problem_profile("p1")

        with patch(
            "harness.governor.promote_atomic",
            side_effect=CandidateValidationError("bad: missing key"),
        ):
            outcome = run_one_cycle(
                config, harness_db, profile, cycle_id=0, constellaration_sha="const_sha"
            )

        row = harness_db.execute(
            "SELECT error_type, error_context, candidate_count, "
            "skipped_invalid_count FROM harness_cycles "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert row["error_type"] == "candidate_validation_failed"
        assert "missing key" in row["error_context"]
        assert row["candidate_count"] == 0
        assert row["skipped_invalid_count"] == 1
        assert outcome.stop.should_stop is False

    def test_transient_api_error_recorded_no_failure_count(self, tmp_path, harness_db):
        from harness.decision_client import CodexConnectError, TransientAPIError

        _seed_done_candidate(harness_db)
        client = MagicMock()
        client.model = "test-model"
        client.invoke.side_effect = CodexConnectError(
            "Connection failed after 5 attempts"
        )
        config = _config(tmp_path, db_path=_db_path(harness_db), decision_client=client)
        profile = get_problem_profile("p1")

        outcome = run_one_cycle(
            config, harness_db, profile, cycle_id=0, constellaration_sha="const_sha"
        )

        row = harness_db.execute(
            "SELECT error_type FROM harness_cycles ORDER BY id DESC LIMIT 1"
        ).fetchone()
        # The DB row stores the concrete subclass name so postmortem can
        # distinguish DNS/connect/stream causes. The outcome exposes the
        # class so run_governor can apply outage backoff.
        assert row["error_type"] == "CodexConnectError"
        assert outcome.error_type == "CodexConnectError"
        assert outcome.error_class is CodexConnectError
        assert issubclass(outcome.error_class, TransientAPIError)

    def test_codex_auth_error_classified_as_non_retryable(self, tmp_path, harness_db):
        """Auth-after-refresh failure: outage backoff must NOT activate."""
        from harness.decision_client import CodexAuthError, TransientAPIError

        _seed_done_candidate(harness_db)
        client = MagicMock()
        client.model = "test-model"
        client.invoke.side_effect = CodexAuthError("auth rejected after refresh")
        config = _config(tmp_path, db_path=_db_path(harness_db), decision_client=client)
        profile = get_problem_profile("p1")

        outcome = run_one_cycle(
            config, harness_db, profile, cycle_id=0, constellaration_sha="const_sha"
        )

        assert outcome.error_type == "CodexAuthError"
        assert outcome.error_class is CodexAuthError
        # Crucial: CodexAuthError is NOT a TransientAPIError → no outage backoff.
        assert not issubclass(outcome.error_class, TransientAPIError)

    def test_single_cycle_authors_crossover_from_archive_index(
        self, tmp_path, harness_db
    ):
        """Archive-index parents remain available for authored crossovers."""
        _seed_done_candidate(harness_db)
        harness_db.execute(
            "UPDATE experiments SET constellaration_sha = 'cs' WHERE id = 1"
        )
        for sha, summary, reward in (
            ("lowviolat01", "low violation parent", 0.8),
            ("lowelongat1", "low elongation parent", 0.7),
        ):
            harness_db.execute(
                """
                INSERT INTO strategies
                    (sha, experiment_id, summary, kind, provenance,
                     reward_ema, visits, created_at)
                VALUES (?, 1, ?, 'novel', 'agent_authored', ?, 2,
                        '2026-05-21T00:00:00Z')
                """,
                (sha, summary, reward),
            )
        for idx, (sha, feasibility, max_elongation) in enumerate(
            (
                ("lowviolat01", 0.20, 4.0),
                ("lowelongat1", 0.30, 2.0),
            ),
            start=10,
        ):
            candidate = harness_db.execute(
                """
                INSERT INTO candidates
                    (experiment_id, problem, params_json, seed, status,
                     design_hash, operator_family, cycle_id)
                VALUES (1, 'p1', ?, ?, 'done:t', ?, ?, ?)
                """,
                (
                    json.dumps({"n_field_periods": 3}),
                    idx,
                    f"parent-hash-{idx}",
                    sha,
                    idx,
                ),
            )
            harness_db.execute(
                """
                INSERT INTO metrics
                    (candidate_id, raw_json, feasibility, objective,
                     is_feasible, objective_value)
                VALUES (?, ?, ?, 1.0, 0, -1.0)
                """,
                (
                    int(candidate.lastrowid),
                    json.dumps({"metrics": {"max_elongation": max_elongation}}),
                    feasibility,
                ),
            )
        harness_db.commit()

        boundary = {
            "r_cos": [[0.0, 1.1, 0.0]],
            "z_sin": [[0.0, 0.0, 0.0]],
            "n_field_periods": 3,
            "is_stellarator_symmetric": True,
        }
        strategy_md = (
            "---\n"
            'summary: "crossover low violation with low elongation"\n'
            'parents: ["lowviolat01", "lowelongat1"]\n'
            "---\n"
            "Combine the low-violation parent with the low-elongation parent.\n"
        )
        agent_code = (
            "import json\n"
            "from pathlib import Path\n"
            "Path('strategies').mkdir(exist_ok=True)\n"
            f"Path('strategies/cross.md').write_text({strategy_md!r})\n"
            f"Path('candidate_0.json').write_text(json.dumps({boundary!r}))\n"
            "Path('candidate_0.operator_family').write_text('cross')\n"
        )
        python_call = json.dumps(
            {"name": "run_python", "args": {"code": agent_code, "timeout": 30}}
        )
        client = _FakeClient(
            response=(
                "```tool_call\n"
                f"{python_call}\n"
                "```\n"
                "```tool_call\n"
                '{"name": "done", "args": {"reason": "crossover submitted"}}\n'
                "```"
            )
        )
        config = _config(
            tmp_path,
            db_path=_db_path(harness_db),
            decision_client=client,
            workers=0,
            strategy_archive=StrategyArchiveConfig(p1_search_policy="archive"),
        )
        profile = get_problem_profile("p1")

        outcome = run_one_cycle(
            config,
            harness_db,
            profile,
            cycle_id=0,
            constellaration_sha="cs",
        )

        assert outcome.error_type is None
        assert client.calls
        initial_state = client.calls[0][1]["content"]
        assert "lowviolat01" in initial_state
        assert "lowelongat1" in initial_state
        assert "Hint: strategies" not in initial_state
        crossover = harness_db.execute(
            """
            SELECT sha
            FROM strategies
            WHERE kind = 'crossover'
              AND summary = 'crossover low violation with low elongation'
            """
        ).fetchone()
        assert crossover is not None
        cross_sha = str(crossover["sha"])
        edges = {
            tuple(row)
            for row in harness_db.execute(
                """
                SELECT parent_sha, child_sha
                FROM strategy_edges
                WHERE child_sha = ?
                ORDER BY parent_sha
                """,
                (cross_sha,),
            )
        }
        assert edges == {
            ("lowelongat1", cross_sha),
            ("lowviolat01", cross_sha),
        }
        tagged_candidate = harness_db.execute(
            """
            SELECT operator_family
            FROM candidates
            WHERE cycle_id = 0 AND seed = 0
            """
        ).fetchone()
        assert tagged_candidate["operator_family"] == cross_sha


# ---------------------------------------------------------------------------
# Crucible F2 regression: the per-cycle ALM call cap must be live in
# production. The cap in ``harness.tools._refine_with_alm_ngopt`` fires ONLY
# when ``ctx.strategy_archive is not None``. Both production ``ToolContext``
# constructions live inside the governor (single-lineage ``run_one_cycle`` and
# parallel-leaf ``run_cycle_leaf_process``); if either drops the
# ``strategy_archive=`` kwarg the cap silently goes dead while every
# tool-level cap test (which hand-sets ``ctx.strategy_archive``) keeps passing.
#
# These tests intercept the governor's OWN ``ToolContext(...)`` call on the
# real production code path and assert it forwards the SPECIFIC config object
# (identity, not just truthiness). Dropping the kwarg falls back to the
# dataclass default of ``None`` and fails the ``is`` assertion — so a future
# regression of F2 is caught here even though the tool-level cap test is not.
# ---------------------------------------------------------------------------


class TestToolContextCapWiring:
    def test_single_lineage_toolcontext_carries_strategy_archive(
        self, tmp_path, harness_db
    ):
        seed_id = _seed_done_candidate(harness_db)
        harness_db.execute("UPDATE candidates SET cycle_id=-1 WHERE id=?", (seed_id,))
        client = _FakeClient(
            response='```tool_call\n{"name": "done", "args": {"reason": "ok"}}\n```',
        )
        archive = StrategyArchiveConfig(
            alm_refine_max_thorough_calls_per_cycle=3,
            llm_max_concurrency=1,
        )
        config = _config(
            tmp_path,
            db_path=_db_path(harness_db),
            decision_client=client,
            strategy_archive=archive,
        )
        profile = get_problem_profile("p1")

        captured: list[ToolContext] = []
        real_tool_context = ToolContext

        def _capturing_tool_context(*args, **kwargs):
            ctx = real_tool_context(*args, **kwargs)
            captured.append(ctx)
            return ctx

        with patch("harness.governor.ToolContext", side_effect=_capturing_tool_context):
            run_one_cycle(
                config, harness_db, profile, cycle_id=0, constellaration_sha="const_sha"
            )

        assert len(captured) == 1
        effective = captured[0].strategy_archive
        assert effective is not None
        assert effective.alm_refine_max_thorough_calls_per_cycle == 3
        assert effective.p1_search_policy == "candidate-ancestry"

    def test_leaf_process_toolcontext_carries_strategy_archive(
        self, tmp_path, harness_db
    ):
        run_dir = tmp_path / "leaf_run"
        run_dir.mkdir()
        archive = StrategyArchiveConfig(
            alm_refine_max_thorough_calls_per_cycle=1,
            llm_max_concurrency=1,
        )
        spec = LeafSpec(
            problem="p1",
            db_path=_db_path(harness_db),
            experiment_id=1,
            run_dir=run_dir,
            repo_root=tmp_path,
            cycle_id=0,
            lineage_id=0,
            lineage_count=2,
            parent_strategy_sha="parent00",
            target_nfp=3,
            decision_client_kind="file",
            decision_model="file",
            decision_reasoning_effort=None,
            decision_file=tmp_path / "decision.py",
            llm_log_mode="none",
            activity_trace=False,
            strategy_archive=archive,
        )

        captured: list[ToolContext] = []
        real_tool_context = ToolContext

        def _capturing_tool_context(*args, **kwargs):
            ctx = real_tool_context(*args, **kwargs)
            captured.append(ctx)
            return ctx

        # Abort right after ToolContext construction so the leaf never needs a
        # live LLM client; the leaf swallows the error into a LeafResult, but
        # the capture is already recorded.
        sentinel = RuntimeError("stop after ToolContext construction")
        with (
            patch("harness.governor.ToolContext", side_effect=_capturing_tool_context),
            patch(
                "harness.governor._build_leaf_decision_client",
                side_effect=sentinel,
            ),
        ):
            result = run_cycle_leaf_process(spec)

        # Construction happened before the abort point.
        assert len(captured) == 1
        assert captured[0].strategy_archive is spec.strategy_archive
        assert captured[0].strategy_archive is not None
        # The abort was the injected sentinel, confirming we halted right after
        # construction rather than failing earlier (which would make the
        # capture assertion vacuous).
        assert result.error_type == "RuntimeError"


class TestToolContextWiring:
    def test_run_one_cycle_passes_consistent_run_dir(self, tmp_path, harness_db):
        """The ToolContext seen by run_cycle must match config.run_dir."""
        captured: list[ToolContext] = []

        def fake_run_cycle(session: CycleSession, *_, **__):
            assert session.ctx is not None
            captured.append(session.ctx)
            return CycleResult(
                candidates=[],
                notes=None,
                done_reason="empty",
                stop_run=False,
                stop_reason=None,
                turn_count=0,
                token_usage=0,
            )

        _seed_done_candidate(harness_db)
        client = _FakeClient(response="text-only")
        config = _config(tmp_path, db_path=_db_path(harness_db), decision_client=client)
        profile = get_problem_profile("p1")

        with patch("harness.governor.run_cycle", side_effect=fake_run_cycle):
            run_one_cycle(
                config, harness_db, profile, cycle_id=2, constellaration_sha="const_sha"
            )

        assert captured
        ctx = captured[0]
        assert ctx.run_dir == config.run_dir
        assert ctx.staging_dir.name == "cycle_0002_staging"
        assert ctx.staging_dir.parent == config.run_dir


class TestOutageBackoff:
    """run_governor must apply exponential outage backoff on consecutive
    transient errors so a multi-minute DNS/proxy outage doesn't burn cycle
    slots in a tight loop. See ``_outage_backoff_seconds`` schedule in
    ``harness/governor.py``.
    """

    def test_backoff_schedule_is_monotone_capped(self):
        from harness.governor import _outage_backoff_seconds

        # No backoff before any transient.
        assert _outage_backoff_seconds(0) == 0
        assert _outage_backoff_seconds(-3) == 0
        # Monotone non-decreasing.
        seq = [_outage_backoff_seconds(n) for n in range(1, 10)]
        for a, b in zip(seq, seq[1:]):
            assert a <= b
        # Capped at 30 min.
        for n in (5, 6, 7, 50):
            assert _outage_backoff_seconds(n) == 1800

    def test_first_transient_yields_short_backoff(self):
        """First retryable failure: brief backoff, not the full sleep_sec
        cadence (the 22-min DNS outage in v10 burned 9 cycles at 30s each
        precisely because no backoff was applied)."""
        from harness.governor import _outage_backoff_seconds

        first = _outage_backoff_seconds(1)
        assert 1 <= first <= 60, first

    def test_run_governor_applies_outage_backoff_then_resets(
        self, tmp_path, harness_db
    ):
        """Two consecutive transients sleep on the outage schedule; the next
        productive cycle resets the counter to zero."""
        from harness.decision_client import CodexDNSError
        from harness.governor import (
            CycleOutcome,
            StopDecision,
            _outage_backoff_seconds,
            run_governor,
        )
        from harness.types import CycleSnapshot

        _seed_done_candidate(harness_db)

        # Three cycle outcomes: two transient, then one productive that
        # also stops the loop (so the test terminates deterministically).
        snap = CycleSnapshot(
            frontier_value=None,
            pending_count=0,
            running_count=0,
            done_count=1,
            best_feasibility=None,
            feasible_count=0,
        )
        outcomes = [
            CycleOutcome(
                stop=StopDecision(False, None),
                snapshot=snap,
                eval_awaited=False,
                error_type="CodexDNSError",
                error_class=CodexDNSError,
            ),
            CycleOutcome(
                stop=StopDecision(False, None),
                snapshot=snap,
                eval_awaited=False,
                error_type="CodexDNSError",
                error_class=CodexDNSError,
            ),
            CycleOutcome(
                stop=StopDecision(True, "test-stop"),
                snapshot=snap,
                eval_awaited=False,
                error_type=None,
                error_class=None,
            ),
        ]

        config = _config(
            tmp_path,
            db_path=_db_path(harness_db),
            decision_client=_FakeClient(response=""),
        )

        sleep_calls: list[float] = []

        def fake_sleep(seconds: float) -> None:
            sleep_calls.append(seconds)

        with (
            patch("harness.governor.run_startup_preflight"),
            patch("harness.governor.run_one_cycle", side_effect=outcomes),
            patch("harness.governor.time.sleep", side_effect=fake_sleep),
        ):
            run_governor(config)

        # Two transients → two outage-backoff sleeps; third (productive +
        # stop) emits no sleep because stop.should_stop is True before the
        # sleep_sec branch.
        assert sleep_calls == [
            _outage_backoff_seconds(1),
            _outage_backoff_seconds(2),
        ]

    def test_run_governor_skips_backoff_for_codex_auth_error(
        self, tmp_path, harness_db
    ):
        """``CodexAuthError`` is non-retryable per Codex parity — outage
        backoff must NOT activate. The cycle falls through to the normal
        sleep_sec cadence so the operator sees the auth failure quickly."""
        from harness.decision_client import CodexAuthError
        from harness.governor import CycleOutcome, StopDecision, run_governor
        from harness.types import CycleSnapshot

        _seed_done_candidate(harness_db)

        snap = CycleSnapshot(
            frontier_value=None,
            pending_count=0,
            running_count=0,
            done_count=1,
            best_feasibility=None,
            feasible_count=0,
        )
        outcomes = [
            CycleOutcome(
                stop=StopDecision(False, None),
                snapshot=snap,
                eval_awaited=False,
                error_type="CodexAuthError",
                error_class=CodexAuthError,
            ),
            CycleOutcome(
                stop=StopDecision(True, "test-stop"),
                snapshot=snap,
                eval_awaited=False,
                error_type=None,
                error_class=None,
            ),
        ]

        config = _config(
            tmp_path,
            db_path=_db_path(harness_db),
            decision_client=_FakeClient(response=""),
            sleep_sec=7,
        )

        sleep_calls: list[float] = []

        with (
            patch("harness.governor.run_startup_preflight"),
            patch("harness.governor.run_one_cycle", side_effect=outcomes),
            patch(
                "harness.governor.time.sleep",
                side_effect=lambda s: sleep_calls.append(s),
            ),
        ):
            run_governor(config)

        # The non-retryable auth error path uses the normal sleep_sec
        # cadence, not outage backoff.
        assert sleep_calls == [7]

    def test_run_governor_stops_before_cycle_when_max_cycles_reached(
        self, tmp_path, harness_db
    ):
        """``--max-cycles=3`` runs cycles 0, 1, 2 and stops before 3."""
        from harness.governor import CycleOutcome, StopDecision, run_governor
        from harness.types import CycleSnapshot

        _seed_done_candidate(harness_db)
        snap = CycleSnapshot(
            frontier_value=None,
            pending_count=0,
            running_count=0,
            done_count=1,
            best_feasibility=None,
            feasible_count=0,
        )
        outcomes = [
            CycleOutcome(
                stop=StopDecision(False, None),
                snapshot=snap,
                eval_awaited=False,
                error_type=None,
                error_class=None,
            )
            for _ in range(3)
        ]
        config = _config(
            tmp_path,
            db_path=_db_path(harness_db),
            decision_client=_FakeClient(response=""),
            max_cycles=3,
        )

        with (
            patch("harness.governor.run_one_cycle", side_effect=outcomes) as mock_run,
            patch("harness.governor.time.sleep"),
        ):
            run_governor(config)

        assert [call.args[3] for call in mock_run.call_args_list] == [0, 1, 2]

    def test_run_governor_warns_when_parallel_archive_has_no_prior_glob(
        self,
        tmp_path,
        harness_db,
        caplog,
    ):
        from harness.governor import run_governor

        caplog.set_level(logging.WARNING, logger="harness.governor")
        config = _config(
            tmp_path,
            db_path=_db_path(harness_db),
            decision_client=_FakeClient(response=""),
            max_cycles=0,
            prior_runs_glob=None,
            strategy_archive=StrategyArchiveConfig(parallel_lineages_k=4),
        )

        run_governor(config)

        assert "parallel-lineages-k=4 without --prior-runs-glob" in caplog.text

    def test_run_governor_resumes_after_existing_cycle_rows(self, tmp_path, harness_db):
        """A restarted governor must append cycles instead of replaying 0."""
        from harness.governor import CycleOutcome, StopDecision, run_governor
        from harness.recorder import record_cycle
        from harness.types import CycleSnapshot

        _seed_done_candidate(harness_db)
        for existing_cycle_id in (0, 1):
            record_cycle(
                harness_db,
                cycle_id=existing_cycle_id,
                experiment_id=1,
                snapshot_hash=f"existing-{existing_cycle_id}",
                eval_state="completed",
                attribution_completed=True,
            )
        harness_db.commit()

        snap = CycleSnapshot(
            frontier_value=None,
            pending_count=0,
            running_count=0,
            done_count=1,
            best_feasibility=None,
            feasible_count=0,
        )
        outcomes = [
            CycleOutcome(
                stop=StopDecision(False, None),
                snapshot=snap,
                eval_awaited=False,
                error_type=None,
                error_class=None,
            )
            for _ in range(2)
        ]
        config = _config(
            tmp_path,
            db_path=_db_path(harness_db),
            decision_client=_FakeClient(response=""),
            max_cycles=4,
        )

        with (
            patch("harness.governor.run_one_cycle", side_effect=outcomes) as mock_run,
            patch("harness.governor.time.sleep"),
        ):
            run_governor(config)

        assert [call.args[3] for call in mock_run.call_args_list] == [2, 3]

    def test_run_governor_migrates_world_schema_before_resume(self, tmp_path):
        """Resumed legacy DBs must have new queue columns before promotion."""
        from harness.governor import run_governor

        db_path = tmp_path / "legacy.sqlite"
        conn = sqlite3.connect(str(db_path))
        try:
            conn.executescript(
                """
                CREATE TABLE experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    git_sha TEXT NOT NULL,
                    notes TEXT
                );

                CREATE TABLE candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER NOT NULL,
                    problem TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    design_hash TEXT NOT NULL DEFAULT '',
                    lineage_parent_hashes_json TEXT NOT NULL DEFAULT '[]',
                    novelty_score REAL,
                    operator_family TEXT NOT NULL DEFAULT '',
                    model_route TEXT NOT NULL DEFAULT '',
                    cycle_id INTEGER,
                    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
                );

                CREATE TABLE metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candidate_id INTEGER NOT NULL,
                    raw_json TEXT NOT NULL,
                    feasibility REAL NOT NULL,
                    objective REAL,
                    hv REAL,
                    is_feasible INTEGER NOT NULL,
                    FOREIGN KEY(candidate_id) REFERENCES candidates(id)
                );
                """
            )
            conn.execute(
                """
                INSERT INTO experiments (started_at, config_json, git_sha, notes)
                VALUES ('2026-01-01T00:00:00+00:00', '{}', 'sha', NULL)
                """
            )
            conn.commit()
        finally:
            conn.close()

        config = _config(
            tmp_path,
            db_path=db_path,
            decision_client=_FakeClient(response=""),
            max_cycles=0,
        )

        run_governor(config)

        migrated = sqlite3.connect(str(db_path))
        try:
            columns = {
                row[1] for row in migrated.execute("PRAGMA table_info(candidates)")
            }
            assert "lineage_id" in columns
        finally:
            migrated.close()
