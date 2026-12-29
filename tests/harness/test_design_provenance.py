"""Proposal admission tests through the same dispatch used by optimizer leaves."""

import json
import sqlite3
from pathlib import Path

import pytest

from ai_scientist.memory.repository import hash_payload
from ai_scientist.p3_enqueue import sanitize_qualified_boundary
from ai_scientist.problem_profiles import get_problem_profile
from harness.observation import build_state_message, build_system_prompt
from harness.proposal_helpers import read_candidate_parent_hashes, stage_candidate
from harness.sandbox import execute_sandboxed, validate_static
from harness.tools import ToolCall, ToolContext, dispatch, leaf_tool_schemas
from harness.types import CycleSnapshot

BOUNDARY = sanitize_qualified_boundary(
    {
        "r_cos": [[0.0, 1.0, 0.1]],
        "z_sin": [[0.0, 0.0, 0.0]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
)
PARENT = hash_payload(BOUNDARY)


def _call(name: str, ctx: ToolContext, **args):
    return dispatch(ToolCall(id="test", name=name, args=args), ctx)


@pytest.fixture
def qualified_context(tmp_path: Path) -> ToolContext:
    staging = tmp_path / "staging"
    staging.mkdir()
    db = tmp_path / "wm.sqlite"
    config = {
        "design_input_policy": {
            "allowed_field_periods": [3],
            "qualified_design_inputs": True,
        },
        "parent_trial": {"seed_provenance": {"seeds": [{"design_hash": PARENT}]}},
    }
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE experiments (id INTEGER, config_json TEXT)")
        conn.execute("INSERT INTO experiments VALUES (1, ?)", (json.dumps(config),))
        conn.execute(
            "CREATE TABLE candidates (id INTEGER PRIMARY KEY, experiment_id INTEGER, "
            "problem TEXT, design_hash TEXT, params_json TEXT, "
            "lineage_parent_hashes_json TEXT)"
        )
        conn.execute(
            "INSERT INTO candidates VALUES (NULL, 1, 'p1', ?, ?, '[]')",
            (PARENT, json.dumps(BOUNDARY)),
        )
    return ToolContext(
        run_dir=tmp_path,
        staging_dir=staging,
        db_path=db,
        experiment_id=1,
        qualified_design_inputs=True,
        allowed_field_periods=(3,),
    )


def test_direct_declaration_distinguishes_unknown_and_parentless(qualified_context):
    ctx = qualified_context
    ctx.qualified_design_inputs = False
    name = "candidate_0.json"
    target = ctx.staging_dir / name
    for expectation, args in (
        ((PARENT,), {"parent_design_hashes": [PARENT]}),
        (None, {}),
        ((), {"parent_design_hashes": []}),
    ):
        result = _call("write_candidate", ctx, filename=name, boundary=BOUNDARY, **args)
        assert result.ok, result.payload
        assert read_candidate_parent_hashes(target) == expectation

    malformed = _call(
        "write_candidate",
        ctx,
        filename=name,
        boundary=BOUNDARY,
        parent_design_hashes=[PARENT, PARENT],
    )
    assert not malformed.ok
    assert read_candidate_parent_hashes(target) == ()
    target.with_suffix(".design_parents.json").write_text("null")
    with pytest.raises(ValueError, match="full design hashes"):
        read_candidate_parent_hashes(target)


def test_failed_staging_restores_both_provenance_tags(tmp_path, monkeypatch):
    target = stage_candidate(
        tmp_path, BOUNDARY, operator_family="first", parent_design_hashes=[PARENT]
    )
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    original_replace = Path.replace

    def replace(path, destination):
        if path.name == "design_parents.json":
            raise OSError("provenance rename failed")
        return original_replace(path, destination)

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(OSError, match="provenance rename failed"):
        stage_candidate(
            tmp_path,
            BOUNDARY,
            filename=target.name,
            operator_family="second",
            parent_design_hashes=[],
        )
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def _source(*, load=True, emission="[sha]", field_period="3") -> str:
    parent = "load_design_parent(sha)" if load else repr(BOUNDARY)
    return f"""\
import numpy as np
from harness.proposal_helpers import load_design_parent, write_candidate
sha = {PARENT!r}
boundary = {parent}
boundary["r_cos"][0][2] /= float(np.sqrt(2.0))
boundary["n_field_periods"] = {field_period}
write_candidate("candidate_0.json", boundary, parent_design_hashes={emission})
"""


def test_qualified_python_records_source_and_actual_selected_inputs(qualified_context):
    ctx = qualified_context
    hashes = _call("query_db", ctx, sql="SELECT design_hash FROM candidates")
    assert hashes.payload["rows"] == [[PARENT]]
    source = _source()
    result = _call("run_python", ctx, code=source, parent_design_hashes=[PARENT])
    assert result.ok, result.payload
    (target,) = ctx.candidates_written
    assert read_candidate_parent_hashes(target) == (PARENT,)
    output = json.loads(target.read_text())
    assert output["r_cos"][0][2] < BOUNDARY["r_cos"][0][2]
    record = json.loads((ctx.run_dir / result.payload["source_record"]).read_text())
    assert record["source"] == source
    assert record["parent_inputs"] == [PARENT]
    assert record["outputs"][0]["parent_design_hashes"] == [PARENT]
    assert record["outputs"][0]["design_hash"] == hash_payload(output)


@pytest.mark.parametrize(
    ("source", "error"),
    [
        (_source(load=False), "must declare design parents read"),
        (_source(emission="[]"), "must declare design parents read"),
        (_source(field_period="3.0"), "n_field_periods 3.0 outside allowed"),
    ],
)
def test_qualified_candidate_rejects_missing_reads_and_raw_nfp(
    qualified_context,
    source,
    error,
):
    ctx = qualified_context
    result = _call("run_python", ctx, code=source, parent_design_hashes=[PARENT])
    assert not result.ok and error in result.payload["error"]
    assert not ctx.candidates_written
    assert not (ctx.run_dir / "qualified_proposals").exists()


def test_qualified_python_preserves_accepted_siblings_with_rejection_evidence(
    qualified_context,
):
    ctx = qualified_context
    source = (
        _source(field_period="4")
        + """\
boundary["n_field_periods"] = 3
boundary["r_cos"][0][2] = 0.3
write_candidate("candidate_10.json", boundary, parent_design_hashes=[sha])
boundary["r_cos"][0][2] = 0.2
write_candidate("candidate_2.json", boundary, parent_design_hashes=[sha])
boundary["r_cos"][0][2] = 10 ** 400
write_candidate("candidate_11.json", boundary, parent_design_hashes=[sha])
"""
    )
    result = _call("run_python", ctx, code=source, parent_design_hashes=[PARENT])
    assert result.ok, result.payload
    assert result.payload["candidates_rejected"] == {
        "candidate_0.json": "n_field_periods 4 outside allowed (3,)",
        "candidate_11.json": "Invalid numeric value in r_cos value: outside float range.",
    }
    outputs = [json.loads(target.read_text()) for target in ctx.candidates_written]
    assert [output["n_field_periods"] for output in outputs] == [3, 3]
    assert [output["r_cos"][0][2] for output in outputs] == [0.2, 0.3]
    record = json.loads((ctx.run_dir / result.payload["source_record"]).read_text())
    assert [output["source_file"] for output in record["outputs"]] == [
        "candidate_2.json",
        "candidate_10.json",
    ]


@pytest.mark.parametrize("other_experiment", [False, True])
def test_qualified_parent_does_not_resolve_unadmitted_inputs(
    qualified_context,
    other_experiment,
):
    ctx = qualified_context
    foreign = "a" * 64
    with sqlite3.connect(ctx.db_path) as conn:
        conn.execute(
            "INSERT INTO candidates VALUES (NULL, ?, 'p1', ?, ?, '[]')",
            (2 if other_experiment else 1, foreign, json.dumps(BOUNDARY)),
        )
    result = _call(
        "run_python", ctx, code="raise RuntimeError", parent_design_hashes=[foreign]
    )
    expected = (
        "database for this experiment alone"
        if other_experiment
        else "does not match its canonical design hash"
    )
    assert not result.ok and expected in result.payload["error"]
    if other_experiment:
        result = _call("query_db", ctx, sql="SELECT design_hash FROM candidates")
        assert not result.ok and expected in result.payload["error"]


def test_qualified_parent_rejects_unregistered_ancestor_before_launch(
    qualified_context,
    monkeypatch,
):
    ctx = qualified_context
    root = {**BOUNDARY, "r_cos": [[0.0, 1.1, 0.1]]}
    child = {**BOUNDARY, "r_cos": [[0.0, 1.2, 0.1]]}
    root_hash, child_hash = hash_payload(root), hash_payload(child)
    with sqlite3.connect(ctx.db_path) as conn:
        conn.executemany(
            "INSERT INTO candidates VALUES (NULL, 1, 'p1', ?, ?, ?)",
            [
                (root_hash, json.dumps(root), "[]"),
                (child_hash, json.dumps(child), json.dumps([root_hash])),
            ],
        )

    def unexpected_sandbox(*_args, **_kwargs):
        pytest.fail("unregistered ancestry reached the sandbox")

    monkeypatch.setattr("harness.tools.execute_sandboxed", unexpected_sandbox)
    result = _call("run_python", ctx, code="pass", parent_design_hashes=[child_hash])
    assert not result.ok
    assert f"Unregistered parentless design {root_hash}" in result.payload["error"]


@pytest.mark.parametrize("name", ["write_candidate", "evaluate_boundary", "write_file"])
def test_qualified_trial_blocks_alternate_unaudited_routes(qualified_context, name):
    result = _call(name, qualified_context, boundary=BOUNDARY)
    assert (
        not result.ok
        and "unavailable in a qualified design trial" in result.payload["error"]
    )


@pytest.mark.parametrize(
    "source",
    [
        "from constellaration.initial_guess import generate_rotating_ellipse",
        "from constellaration import initial_guess",
        "import constellaration as c\nc.initial_guess.generate_rotating_ellipse()",
        "from simsopt import geo",
        "from numpy import load",
        "import numpy as np\nreader = np.load",
        "f = open",
        "from harness.proposal_helpers import load_parent",
    ],
)
def test_qualified_policy_rejects_unverified_geometry_before_launch(source):
    assert validate_static(source, qualified_design_inputs=True)
    assert validate_static(source) == []


def test_qualified_prompt_and_native_schema_match_dispatch():
    schema = leaf_tool_schemas(
        alm_refine_enabled=True,
        eval_probe_enabled=True,
        qualified_design_inputs=True,
    )
    functions = {entry["function"]["name"]: entry["function"] for entry in schema}
    assert "write_candidate" not in functions
    assert "evaluate_boundary" not in functions
    assert "parent_design_hashes" in functions["run_python"]["parameters"]["required"]
    prompt = build_system_prompt(
        get_problem_profile("p1"), qualified_design_inputs=True
    )
    assert "load_design_parent(hash)" in prompt
    assert 'write_candidate("candidate_0.json", boundary,' in prompt
    assert "parent_design_hashes=[hash])" in prompt
    assert "Wait for the write result before calling ``done``" in prompt
    assert "payload.candidates_written" in prompt
    assert "current experiment's admitted inputs" in prompt
    assert "strategies/library/INDEX.md" not in prompt
    assert "generate_rotating_ellipse" not in prompt


def test_qualified_state_displays_database_seed_pointer(tmp_path):
    snapshot = CycleSnapshot(
        frontier_value=None,
        pending_count=1,
        running_count=0,
        done_count=0,
        prior_experiment_count=1,
    )
    (tmp_path / "notes.md").write_text("notes pointer should be hidden")
    message = build_state_message(
        cycle_id=1,
        snapshot=snapshot,
        run_dir=tmp_path,
        staging_dir=tmp_path / "staging",
        candidates_emitted=0,
        seeds_available=True,
        profile=get_problem_profile("p1"),
        experiment_id=1,
        qualified_design_inputs=True,
    )
    assert "Select admitted seed designs by querying candidates.design_hash" in message
    assert not any(
        pointer in message for pointer in ("seeds/", "Prior experiments", "notes.md")
    )


def test_general_python_preserves_per_candidate_parents(tmp_path):
    result = execute_sandboxed(_source(load=False), tmp_path)
    (candidate,) = result.candidates
    assert candidate.metadata["parent_design_hashes"] == (PARENT,)


def test_prioritized_general_python_preserves_numeric_candidate_order(
    qualified_context,
):
    ctx = qualified_context
    ctx.qualified_design_inputs = False
    ctx.allowed_field_periods = None
    ctx.prioritize_candidate_index = True
    source = f"""\
from harness.proposal_helpers import write_candidate
boundary = {BOUNDARY!r}
boundary["r_cos"][0][2] = 0.3
write_candidate("candidate_10.json", boundary)
boundary["r_cos"][0][2] = 0.2
write_candidate("candidate_2.json", boundary)
"""
    result = _call("run_python", ctx, code=source)
    assert result.ok, result.payload
    outputs = [json.loads(path.read_text()) for path in ctx.candidates_written]
    assert [output["r_cos"][0][2] for output in outputs] == [0.2, 0.3]
