from __future__ import annotations

import json
from dataclasses import replace

import pytest

from ai_scientist.p3_enqueue import (
    design_input_policy_payload,
    enqueue_candidate,
    experiment_config,
    read_design_input_policy,
    validate_field_periods,
)
from harness.decision_client import FileClient
from harness.governor import (
    GovernorConfig,
    _bind_design_policy,
    _build_eval_worker_cmd,
    _parse_field_periods,
)


def _config(tmp_path):
    return GovernorConfig(
        problem="p1",
        experiment_id=1,
        db_path=tmp_path / "test_harness.sqlite",
        run_dir=tmp_path,
        decision_client=FileClient(tmp_path / "script.json"),
    )


def _enqueue(conn, tmp_path, boundary, parents=()):
    return enqueue_candidate(
        conn,
        experiment_id=1,
        problem="p1",
        run_dir=tmp_path,
        batch_id=1,
        boundary=boundary,
        parents=list(parents),
        seed=0,
        knobs={},
        novelty_score=None,
        operator_family="test",
        move_family="fixture",
        model_route="test",
    )


def test_restart_restores_registered_field_periods(harness_db, tmp_path):
    original = _config(tmp_path)
    _bind_design_policy(harness_db, replace(original, allowed_field_periods=(3, 5)))
    restored = _bind_design_policy(harness_db, original)
    assert (
        restored.allowed_field_periods
        == restored.strategy_archive.target_nfp_domain
        == (3, 5)
    )
    with pytest.raises(ValueError, match="conflicts"):
        _bind_design_policy(harness_db, replace(original, allowed_field_periods=(6,)))
    assert read_design_input_policy(experiment_config(harness_db, 1)) == ((3, 5), False)


def test_unqualified_history_cannot_be_relabelled(harness_db, tmp_path):
    boundary = {"r_cos": [[1.0]], "z_sin": [[0.0]]}
    assert _enqueue(harness_db, tmp_path, boundary)
    harness_db.commit()
    with pytest.raises(ValueError, match="retroactively"):
        _bind_design_policy(
            harness_db, replace(_config(tmp_path), allowed_field_periods=(3,))
        )
    assert "design_input_policy" not in experiment_config(harness_db, 1)


def test_qualified_start_needs_registration_and_isolates_tools(harness_db, tmp_path):
    config = _config(tmp_path)
    strict = replace(config, qualified_design_inputs=True, allowed_field_periods=(3,))
    with pytest.raises(ValueError, match="seed provenance"):
        _bind_design_policy(harness_db, strict)
    registration = {
        "parent_trial": {"seed_provenance": {"seeds": [{"design_hash": "1" * 64}]}}
    }
    harness_db.execute(
        "UPDATE experiments SET config_json=? WHERE id=1", (json.dumps(registration),)
    )
    harness_db.commit()
    _bind_design_policy(harness_db, strict)
    restored = _bind_design_policy(harness_db, config)
    assert restored.qualified_design_inputs
    assert restored.strategy_archive.library_load_mode == "off"
    assert not restored.strategy_archive.alm_refine_enabled
    assert not restored.strategy_archive.eval_probe_enabled
    with pytest.raises(ValueError, match="registered inputs"):
        _bind_design_policy(harness_db, replace(config, prior_runs_glob="runs/*"))
    boundary = {"n_field_periods": 3, "r_cos": [[1.0]], "z_sin": [[0.0]]}
    assert _enqueue(harness_db, tmp_path, boundary) is None
    assert _enqueue(harness_db, tmp_path, boundary, parents=["2" * 64]) is None
    assert not (tmp_path / "candidates").exists()


@pytest.mark.parametrize("submitted", [None, True, 3.0, "3", 2, 6])
def test_raw_domain_precedes_legacy_coercion(harness_db, tmp_path, submitted):
    boundary = {"r_cos": [[1.0]], "z_sin": [[0.0]]}
    if submitted is not None:
        boundary["n_field_periods"] = submitted
    _bind_design_policy(
        harness_db, replace(_config(tmp_path), allowed_field_periods=(3,))
    )
    assert _enqueue(harness_db, tmp_path, boundary) is None
    assert not (tmp_path / "batches").exists()


def test_invalid_registered_policy_cannot_restore_unrestricted_mode():
    for value in (
        None,
        {},
        {"allowed_field_periods": None},
        {"allowed_field_periods": [], "qualified_design_inputs": False},
        {"allowed_field_periods": [True], "qualified_design_inputs": False},
    ):
        with pytest.raises(ValueError):
            read_design_input_policy({"design_input_policy": value})
    assert read_design_input_policy({}) == (None, False)
    assert _parse_field_periods("3,5") == (3, 5)
    with pytest.raises(ValueError):
        design_input_policy_payload((3, 3), False)
    with pytest.raises(ValueError):
        validate_field_periods([], (3,))


def test_disabled_reclaim_is_forwarded_to_the_real_worker_command(tmp_path):
    config = replace(_config(tmp_path), reclaim_after_sec=0)
    cmd = _build_eval_worker_cmd(config, (17,), 0)
    assert float(cmd[cmd.index("--reclaim-after-sec") + 1]) == 0


def test_reopened_qualified_queue_rejects_an_unregistered_root(harness_db, tmp_path):
    payload = {"n_field_periods": 3, "r_cos": [[1.0]], "z_sin": [[0.0]]}
    assert _enqueue(harness_db, tmp_path, payload)
    config = {
        "design_input_policy": design_input_policy_payload((3,), True),
        "parent_trial": {"seed_provenance": {"seeds": [{"design_hash": "1" * 64}]}},
    }
    harness_db.execute(
        "UPDATE experiments SET config_json=? WHERE id=1", (json.dumps(config),)
    )
    harness_db.commit()
    with pytest.raises(ValueError):
        _bind_design_policy(harness_db, _config(tmp_path))


def test_wrong_problem_rejected_before_registering_design_policy(harness_db, tmp_path):
    harness_db.execute(
        "UPDATE experiments SET config_json=? WHERE id=1", ('{"problem":"p2"}',)
    )
    config = replace(_config(tmp_path), allowed_field_periods=(3,))
    with pytest.raises(ValueError, match="registered problem"):
        _bind_design_policy(harness_db, config)
    assert experiment_config(harness_db, 1) == {"problem": "p2"}
