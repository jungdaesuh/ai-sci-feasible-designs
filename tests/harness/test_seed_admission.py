"""Seed provenance is enforced at governor restart and leaf file boundaries."""

import json
from unittest.mock import patch

import pytest
from test_governor import _config, _db_path, _FakeClient, _seed_done_candidate

from ai_scientist.problem_profiles import get_problem_profile
from harness.cold_start import stage_cold_start_seeds
from harness.governor import _prepare_cycle_session, run_one_cycle
from harness.tools import ToolCall, ToolContext, dispatch


def _context(run):
    return ToolContext(run_dir=run, staging_dir=run / "staging", db_path=run / "db")


@pytest.mark.parametrize("tool", ["read_file", "list_files"])
def test_file_tools_reject_spoofed_seed_without_exposing_bytes(tmp_path, tool):
    seeds = tmp_path / "seeds"
    seeds.mkdir()
    (seeds / "seed.json").write_text('{"benchmark-derived": true}')
    (seeds / "seed.meta.json").write_text(
        json.dumps(
            {
                "source": "proxima-fusion/constellaration",
                "problem": "p1",
                "rank": 0,
                "origin": {"kind": "hf_train", "split": "train"},
            }
        )
    )
    args = {"path": "seeds/seed.json"} if tool == "read_file" else {"glob": "seeds/*"}
    result = dispatch(ToolCall("seed", tool, args), _context(tmp_path))
    assert not result.ok
    assert "Unverified seed" in result.payload["error"]
    assert "text" not in result.payload and "paths" not in result.payload


def test_file_tools_expose_only_verified_boundaries(tmp_path, pinned_seed_source):
    run = tmp_path / "run"
    (seed,) = stage_cold_start_seeds(run, "p1", n=1)
    seeds = run / "seeds"
    (seeds / "orphan.meta.json").write_text('{"unverified": "lesson"}')
    (seeds / "notes.txt").write_text("unverified design advice")
    (seeds / "nested").mkdir()
    (seeds / "nested" / "arbitrary.json").write_text("{}")
    ctx = _context(run)
    listed = dispatch(ToolCall("seed", "list_files", {"glob": "seeds/**/*"}), ctx)
    assert listed.ok
    assert listed.payload["paths"] == [str(seed.boundary_path.relative_to(run))]
    boundary = dispatch(
        ToolCall(
            "seed", "read_file", {"path": str(seed.boundary_path.relative_to(run))}
        ),
        ctx,
    )
    assert boundary.ok
    assert json.loads(boundary.payload["text"]) == json.loads(
        seed.boundary_path.read_text()
    )
    for path in (
        seed.meta_path,
        seeds / "notes.txt",
        seeds / "orphan.meta.json",
        seeds / "nested" / "arbitrary.json",
    ):
        denied = dispatch(
            ToolCall("seed", "read_file", {"path": str(path.relative_to(run))}), ctx
        )
        assert not denied.ok
        assert "Only verified seed boundary" in denied.payload["error"]


@pytest.mark.parametrize("has_evaluation", [False, True])
def test_normal_governor_rejects_prestaged_seed_on_cold_start_and_restart(
    tmp_path, harness_db, has_evaluation
):
    if has_evaluation:
        _seed_done_candidate(harness_db)
    client = _FakeClient(response='```tool_call\n{"name":"done","args":{}}\n```')
    config = _config(tmp_path, db_path=_db_path(harness_db), decision_client=client)
    seeds = config.run_dir / "seeds"
    seeds.mkdir()
    seed = seeds / "arbitrary.json"
    seed.write_text("{}")
    with (
        patch("harness.governor.stage_cold_start_seeds") as stage,
        pytest.raises(ValueError, match="Unverified seed"),
    ):
        run_one_cycle(config, harness_db, get_problem_profile("p1"), 1, "const_sha")
    stage.assert_not_called()
    assert not client.calls
    assert seed.read_text() == "{}"


def test_evaluated_governor_restart_uses_local_checked_seeds_without_network(
    tmp_path, harness_db, pinned_seed_source
):
    _seed_done_candidate(harness_db)
    client = _FakeClient(
        response='```tool_call\n{"name":"done","args":{"reason":"ok"}}\n```'
    )
    config = _config(tmp_path, db_path=_db_path(harness_db), decision_client=client)
    stage_cold_start_seeds(config.run_dir, "p1", n=1)
    with patch("harness.seeds.hf_source._download", side_effect=AssertionError):
        result = run_one_cycle(
            config, harness_db, get_problem_profile("p1"), 1, "const_sha"
        )
    assert result.error_type is None
    assert client.calls


def test_qualified_session_ignores_loose_filesystem_seeds(tmp_path, harness_db):
    config = _config(
        tmp_path, db_path=_db_path(harness_db), qualified_design_inputs=True
    )
    (config.run_dir / "seeds").mkdir()
    (config.run_dir / "seeds" / "unchecked.json").write_text("{}")
    staging = config.run_dir / "staging"
    staging.mkdir()
    with patch("harness.governor._seeds_present", side_effect=AssertionError):
        prepared = _prepare_cycle_session(
            config,
            harness_db,
            get_problem_profile("p1"),
            cycle_id=1,
            staging_dir=staging,
            constellaration_sha="const_sha",
            prior_meta_lessons_path=None,
        )
        prepared.render_state_message()
