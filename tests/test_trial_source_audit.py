from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

from ai_scientist.memory.repository import hash_payload
from ai_scientist.memory.schema import init_db
from ai_scientist.p3_enqueue import enqueue_candidate, sanitize_qualified_boundary
from harness import tools
from harness.sandbox import SandboxStaticViolation, validate_static
from harness.tools import (
    PAYLOAD_KEY_PROPOSAL_TAG_REJECTED,
    ToolCall,
    ToolContext,
    dispatch,
)
from harness.turn_loop import (
    _PROTOCOL_ERROR_DONE_AFTER_TAG_REJECTION_MESSAGE,
    _PROTOCOL_ERROR_TERMINAL_WITH_READ_MESSAGE,
    PAYLOAD_KEY_PROTOCOL_ERROR,
    render_tool_result,
)
from scripts import p1_trial_audit as trial


def _tool_call(name, args=None):
    return "```tool_call\n" + json.dumps({"name": name, "args": args or {}}) + "\n```"


def _assistant(content):
    return {"role": "assistant", "content": content}


def _result(call_id, *, ok=True, payload=None):
    body = json.dumps({"ok": ok, "payload": payload or {}})
    return {"role": "user", "content": f"```tool_result[{call_id}]\n{body}\n```"}


def _session(path, messages, *, count=1, lineage_id=None):
    suffix = "" if lineage_id is None else f"_l{lineage_id}"
    path = path / "sessions" / f"cycle_0000{suffix}_session.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "cycle_id": 0,
                "lineage_id": lineage_id,
                "turn_count": count,
                "error_type": None,
                "messages": messages,
            }
        )
    )
    return path


def _raw(path, index, response, *, history=(), lineage_id=None, model="fixture"):
    label = "invoke" if lineage_id is None else f"leaf_{lineage_id}"
    prefix = f"invoke_{index:04d}_{label}_cycle_0000"
    llm = path / "transcripts" / "cycle_0000" / "llm"
    llm.mkdir(parents=True, exist_ok=True)
    request_path = llm / f"{prefix}_request.json"
    response_path = llm / f"{prefix}_response.txt"
    request_path.write_text(
        json.dumps(
            {"label": f"{label}_cycle_0000", "model": model, "input": list(history)}
        )
    )
    response_path.write_text(response)
    return request_path, response_path


def test_audit_recognizes_numerical_geometry_and_module_source_reading():
    source = """import constellaration
import numpy as np
from scipy.optimize import brentq
from constellaration.geometry import surface_utils
from pathlib import Path
from harness.proposal_helpers import stage_candidate

root = Path(constellaration.__file__).parent
for p in root.rglob("*.py"):
    print(p.relative_to(root), p.read_text().splitlines())
grid = surface_utils.make_theta_phi_grid(11, 2, np.pi / 3)
series = lambda a: np.sin(a) + grid.mean()
amplitude = brentq(lambda x: series(x) - 2, 0, 5)
print(grid.argmax(), grid.var(), np.fft.ifft2(grid).real, amplitude.conjugate())
staging = Path("strategies")
staging.mkdir(exist_ok=True)
family = "shape"
(staging / (family + ".md")).write_text("Geometric screen.")
stage_candidate(Path.cwd(), boundary := {"a": amplitude}, filename="candidate_0.json")
"""
    assert trial.audit_python_source(source) == []


@pytest.mark.parametrize(
    "source",
    [
        "from constellaration import initial_guess as ig\nig.generate_nae()",
        "from constellaration.geometry import surface_utils as su\nsu.evaluate()",
        "import numpy as np\nnp.load('serialized.npy', allow_pickle=True)",
        "from scipy.optimize import basinhopping\nbasinhopping()",
        "import numpy as np\nnp.__getattr__('run')()",
        "import numpy as np\nnp = []\nnp.asarray([1])",
        "import harness.proposal_helpers as ph\nph.tempfile.NamedTemporaryFile()",
        "eval = 1\ndel eval\nlist(map(eval, ['1']))",
        "f = lambda x: x + 1\nf = print\nf(2)",
        (
            "from pathlib import Path\nPath('data.json').write_text('[]')\n"
            "Path('data.json').replace('numpy.py')"
        ),
        "from pathlib import Path\nPath('numpy.py').write_text('')",
        "with open('array.json', mode='w') as handle:\n    print(1)",
    ],
)
def test_audit_rejects_unqualified_and_dynamic_effects(source):
    assert trial.audit_python_source(source)


def test_read_only_open_and_json_loading_are_data_operations():
    source = (
        "import json\n"
        "with open('coefficients.json', mode='r', encoding='utf-8') as handle:\n"
        "    coeffs = json.load(handle)\n"
        "print(coeffs[0])"
    )
    assert trial.audit_python_source(source) == []


def test_source_audit_serializes_failed_solver_values_from_retained_query(tmp_path):
    response = _tool_call("query_db", {"sql": "SELECT feasibility FROM metrics"})
    _raw(tmp_path, 1, response)
    session = _session(
        tmp_path,
        [
            _assistant(response),
            _result(
                "c-0-0",
                payload={"rows": [[float("inf")], [float("-inf")], [1.5], [None]]},
            ),
        ],
    )
    original = session.read_bytes()

    audit = trial._audit_cycle(tmp_path, 0)

    assert audit["status"] == "verified"
    assert audit["calls"][0]["outcome"]["payload"]["rows"] == [
        ["Infinity"],
        ["-Infinity"],
        [1.5],
        [None],
    ]
    assert json.loads((tmp_path / "source_audit/cycle_0000.json").read_text()) == audit
    assert session.read_bytes() == original


def test_pre_execution_sandbox_rejection_requires_exact_dispatch_evidence(tmp_path):
    source = "import inspect\nprint(inspect.getsource(print))"
    response = _tool_call("run_python", {"code": source})
    violations = validate_static(source)
    error = (
        f"sandbox error: SandboxStaticViolation: {SandboxStaticViolation(violations)}"
    )
    assert violations
    request, _ = _raw(tmp_path, 1, response)
    session = _session(
        tmp_path,
        [_assistant(response), _result("c-0-0", ok=False, payload={"error": error})],
    )
    original = session.read_bytes(), request.read_bytes()
    audit = trial._audit_cycle(tmp_path, 0, historical=True)
    assert audit["status"] == "verified"
    assert audit["calls"][0]["rejected_before_execution"]
    assert audit["calls"][0]["source_sha256"]
    assert not (tmp_path / "source_audit").exists()
    assert (session.read_bytes(), request.read_bytes()) == original

    _session(
        tmp_path,
        [
            _assistant(response),
            _result(
                "c-0-0",
                ok=False,
                payload={"error": f"sandbox error: SandboxExecutionError: {error}"},
            ),
        ],
    )
    audit = trial._audit_cycle(tmp_path, 0)
    assert audit["status"] == "unverified"
    assert not audit["calls"][0]["rejected_before_execution"]
    assert Path(audit["calls"][0]["source_path"]).read_text() == source


def test_terminal_read_rejection_accounts_for_other_calls_in_same_turn(tmp_path):
    response = "\n".join(
        [
            _tool_call("run_python", {"code": "import solver\nsolver.run()"}),
            _tool_call("evaluate_boundary"),
            _tool_call("done"),
        ]
    )
    _raw(tmp_path, 1, response)
    rejection = {PAYLOAD_KEY_PROTOCOL_ERROR: _PROTOCOL_ERROR_TERMINAL_WITH_READ_MESSAGE}
    _session(
        tmp_path,
        [
            _assistant(response),
            _result(
                "c-0-1",
                ok=False,
                payload=rejection,
            ),
        ],
    )
    audit = trial._audit_cycle(tmp_path, 0)
    assert audit["status"] == "verified"
    assert audit["call_counts"] == {"pre_execution_rejection": 3}
    assert all(
        entry["rejection_reason"] == "terminal bundled with read"
        for entry in audit["calls"]
    )


@pytest.mark.parametrize("matching_tag_rejection", [False, True])
def test_audit_recognizes_suppressed_done_only_with_matching_tag_rejection(
    tmp_path, matching_tag_rejection
):
    response = _tool_call("run_python", {"code": "print('geometry')"})
    response += "\n" + _tool_call("done")
    failure: dict[str, str | bool] = {
        "error": "proposal rejected after sandbox execution"
    }
    if matching_tag_rejection:
        failure[PAYLOAD_KEY_PROPOSAL_TAG_REJECTED] = True
    messages = [
        _assistant(response),
        _result("c-0-0", ok=False, payload=failure),
        _result(
            "c-0-1",
            ok=False,
            payload={
                PAYLOAD_KEY_PROTOCOL_ERROR: _PROTOCOL_ERROR_DONE_AFTER_TAG_REJECTION_MESSAGE
            },
        ),
    ]
    retry = _tool_call("done", {"reason": "corrected"})
    _raw(tmp_path, 1, response)
    _raw(tmp_path, 2, retry, history=messages)
    _session(tmp_path, messages + [_assistant(retry), _result("c-1-0")], count=2)
    audit = trial._audit_cycle(tmp_path, 0)
    proposal, suppressed, _ = audit["calls"]
    assert not proposal["rejected_before_execution"]
    assert proposal["classification"] == "geometry_or_data_source"
    assert suppressed["rejected_before_execution"] == matching_tag_rejection
    if matching_tag_rejection:
        assert audit["status"] == "verified"
        assert (
            suppressed["rejection_reason"] == "done bundled with rejected strategy tags"
        )
    else:
        assert audit["status"] == "unverified"


def test_compacted_turns_are_recovered_from_successive_raw_requests(tmp_path):
    first = _tool_call("run_python", {"code": "print('geometry')"})
    second = _tool_call("query_db", {"sql": "SELECT 1"})
    third = _tool_call("done")
    first_block = [_assistant(first), _result("c-0-0")]
    second_block = [_assistant(second), _result("c-1-0")]
    _raw(tmp_path, 1, first)
    _raw(tmp_path, 2, second, history=first_block)
    _raw(tmp_path, 3, third, history=second_block)
    _session(
        tmp_path,
        [
            {
                "role": "system",
                "content": (
                    "## Compacted history\n\n"
                    "The following is a summary of earlier turns "
                    "in this same cycle (4 messages compressed).\n\nGeometry and query."
                ),
            },
            _assistant(third),
            _result("c-2-0"),
        ],
        count=3,
    )

    audit = trial._audit_cycle(tmp_path, 0)
    assert audit["status"] == "verified", audit["issues"]
    assert audit["lineages"][0]["compacted"]
    assert [entry["id"] for entry in audit["calls"]] == ["c-0-0", "c-1-0", "c-2-0"]

    _raw(tmp_path, 2, second, history=first_block[:1])
    audit = trial._audit_cycle(tmp_path, 0)
    assert audit["status"] == "unverified"
    assert any("c-0-0: missing dispatch result" in issue for issue in audit["issues"])


def test_lineage_log_pairing_binds_session_labels_responses_and_model(tmp_path: Path):
    def audit_lineages() -> dict:
        return trial._audit_cycle(
            tmp_path,
            0,
            lineage_count=2,
            expected_model="fixture",
            expected_client="openai-codex",
        )

    first = _tool_call("run_python", {"code": "print(1)"})
    second = _tool_call("run_python", {"code": "print(2)"})
    for lineage, response in enumerate((first, second)):
        _session(tmp_path, [_assistant(response), _result("c-0-0")], lineage_id=lineage)
        _raw(tmp_path, 1, response, lineage_id=lineage)
    audit = audit_lineages()
    assert audit["status"] == "verified", audit["issues"]
    assert [(call["lineage_id"], call["id"]) for call in audit["calls"]] == [
        (0, "c-0-0"),
        (1, "c-0-0"),
    ]

    _raw(tmp_path, 1, first, lineage_id=1, model="wrong-model")
    audit = audit_lineages()
    assert audit["status"] == "unverified"
    assert audit["lineages"][0]["status"] == "verified"
    assert any(
        "model does not match" in issue for issue in audit["lineages"][1]["issues"]
    )

    _raw(tmp_path, 1, first, lineage_id=1)
    audit = audit_lineages()
    assert audit["status"] == "unverified"
    assert (
        "session assistant turns do not match raw LLM responses"
        in (audit["lineages"][1]["issues"])
    )


def test_native_tool_logs_are_rendered_like_live_proposals(tmp_path):
    tool_call = {
        "id": "provider-call-0",
        "function": {"name": "run_python", "arguments": '{"code":"print(3)"}'},
    }
    response = _tool_call("run_python", {"code": "print(3)"})
    request_path, response_path = _raw(tmp_path, 1, response)
    response_path.unlink()
    _session(tmp_path, [_assistant(response), _result("c-0-0")])
    request_path.write_text(
        json.dumps(
            {
                "label": "invoke_cycle_0000",
                "model": "fixture",
                "request": {"model": "fixture", "messages": []},
            }
        )
    )
    response_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "label": "invoke_cycle_0000",
                "model": "fixture",
                "tool_calls": [tool_call],
                "response": {"choices": [{"message": {"tool_calls": [tool_call]}}]},
            }
        )
    )
    audit = trial._audit_cycle(tmp_path, 0, expected_client="sakana-fugu")
    assert audit["status"] == "verified", audit["issues"]
    assert audit["calls"][0]["classification"] == "geometry_or_data_source"


def test_qualified_tool_rejection_requires_the_qualified_dispatch_outcome(tmp_path):
    rejection = "evaluate_boundary is unavailable in a qualified design trial"
    response = _tool_call("evaluate_boundary")
    _raw(tmp_path, 1, response)
    _session(
        tmp_path,
        [
            _assistant(response),
            _result(
                "c-0-0",
                ok=False,
                payload={"error": rejection},
            ),
        ],
    )
    audit = trial._audit_cycle(tmp_path, 0, qualified_design_inputs=True)
    assert audit["status"] == "verified", audit["issues"]
    assert audit["calls"][0]["rejection_reason"] == "tool disabled in qualified trial"

    _session(
        tmp_path,
        [
            _assistant(response),
            _result(
                "c-0-0",
                ok=False,
                payload={"error": "evaluate_boundary is disabled for this run"},
            ),
        ],
    )
    audit = trial._audit_cycle(tmp_path, 0, qualified_design_inputs=True)
    assert audit["status"] == "unverified"
    assert audit["calls"][0]["classification"] == "unqualified_tool"


def _qualified_context(tmp_path: Path) -> tuple[ToolContext, str]:
    db = tmp_path / "fixture.db"
    init_db(db)
    boundary = sanitize_qualified_boundary(
        {
            "r_cos": [[0.0, 1.0, 0.01], [0.0, 0.15, 0.0]],
            "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.16, 0.0]],
            "n_field_periods": 3,
            "is_stellarator_symmetric": True,
        }
    )
    seed_hash = hash_payload(boundary)
    config = {
        "design_input_policy": {
            "qualified_design_inputs": True,
            "allowed_field_periods": [3],
        },
        "parent_trial": {"seed_provenance": {"seeds": [{"design_hash": seed_hash}]}},
    }
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute(
            "INSERT INTO experiments (started_at, config_json, git_sha, constellaration_sha)"
            " VALUES ('fixture', ?, 'fixture', 'fixture')",
            (json.dumps(config),),
        )
        seed = enqueue_candidate(
            conn,
            experiment_id=1,
            problem="p1",
            run_dir=tmp_path,
            batch_id=-1,
            boundary=boundary,
            seed=0,
            move_family="fixture_seed",
            parents=[],
            knobs={},
            novelty_score=None,
            operator_family="fixture_seed",
            model_route="offline_fixture",
        )
        assert seed is not None and seed.design_hash == seed_hash
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    return ToolContext(
        run_dir=tmp_path,
        staging_dir=staging_dir,
        db_path=db,
        experiment_id=1,
        qualified_design_inputs=True,
        allowed_field_periods=(3,),
    ), seed_hash


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("bwrap") is None,
    reason="requires the Linux bubblewrap sandbox",
)
def test_qualified_audit_replays_sandbox_policy_for_numerical_aliases(tmp_path: Path):
    ctx, seed_hash = _qualified_context(tmp_path)
    source = f"""\
import numpy as np
from harness.proposal_helpers import load_design_parent, write_candidate
seed_hash = {seed_hash!r}
boundary = load_design_parent(seed_hash)
scale = np.cos
boundary["r_cos"][1][1] *= float(scale(0.3))
write_candidate("candidate_0.json", boundary, parent_design_hashes=[seed_hash])
boundary["n_field_periods"] = 5
write_candidate("candidate_1.json", boundary, parent_design_hashes=[seed_hash])
"""
    args = {"code": source, "parent_design_hashes": [seed_hash]}
    result = dispatch(ToolCall(id="c-0-0", name="run_python", args=args), ctx)
    assert result.ok, result.payload
    record = json.loads((ctx.run_dir / result.payload["source_record"]).read_text())
    assert record["parent_inputs"] == [seed_hash]
    assert record["source"] == source
    assert record["outputs"][0]["design_hash"] != seed_hash
    assert result.payload["candidates_written"] == ["candidate_0.json"]
    assert set(result.payload["candidates_rejected"]) == {"candidate_1.json"}

    response = _tool_call("run_python", args)
    _raw(tmp_path, 1, response)
    _session(
        tmp_path,
        [
            _assistant(response),
            {"role": "user", "content": render_tool_result(result)},
        ],
    )
    audit = trial._audit_cycle(tmp_path, 0, qualified_design_inputs=True)
    assert audit["status"] == "verified", audit["issues"]
    assert audit["staged_candidate_file_count"] == 1
    assert audit["calls"][0]["outcome"]["payload"]["candidates_rejected"]


def test_qualified_ambiguous_parent_rejection_never_launches_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ctx, seed_hash = _qualified_context(tmp_path)
    with sqlite3.connect(ctx.db_path) as conn:
        conn.execute(
            "INSERT INTO candidates (experiment_id, problem, params_json, seed, "
            "status, design_hash, lineage_parent_hashes_json) "
            "SELECT experiment_id, problem, params_json, seed, "
            "status, design_hash, lineage_parent_hashes_json "
            "FROM candidates WHERE design_hash = ?",
            (seed_hash,),
        )

    def reject_launch(*args, **kwargs):
        pytest.fail("ambiguous parent reached the sandbox")

    monkeypatch.setattr(tools, "execute_sandboxed", reject_launch)
    args = {"code": "import inspect", "parent_design_hashes": [seed_hash]}
    result = dispatch(ToolCall(id="c-0-0", name="run_python", args=args), ctx)
    assert not result.ok
    assert "missing or ambiguous" in result.payload["error"]

    response = _tool_call("run_python", args)
    _raw(tmp_path, 1, response)
    messages = [
        _assistant(response),
        {"role": "user", "content": render_tool_result(result)},
    ]
    _session(tmp_path, messages)
    audit = trial._audit_cycle(tmp_path, 0, qualified_design_inputs=True)
    assert audit["status"] == "verified", audit["issues"]
    assert (
        audit["calls"][0]["rejection_reason"]
        == "qualified parent rejected before sandbox launch"
    )
    assert audit["staged_candidate_file_count"] == 0

    _session(
        tmp_path,
        [
            _assistant(response),
            _result(
                "c-0-0",
                ok=False,
                payload={"error": result.payload["error"]},
            ),
        ],
    )
    audit = trial._audit_cycle(tmp_path, 0, qualified_design_inputs=True)
    assert audit["status"] == "unverified"
    assert not audit["calls"][0]["rejected_before_execution"]


def test_missing_lineage_and_unpaired_raw_evidence_are_unverified(tmp_path):
    response = _tool_call("done")
    _session(tmp_path, [_assistant(response), _result("c-0-0")], lineage_id=0)
    _, response_path = _raw(tmp_path, 1, response, lineage_id=0)
    response_path.unlink()

    audit = trial._audit_cycle(tmp_path, 0, lineage_count=2)
    assert audit["status"] == "unverified"
    assert len(audit["lineages"]) == 2
    assert any("missing LLM request or response" in issue for issue in audit["issues"])
    assert "leaf_1: missing session transcript" in audit["issues"]
