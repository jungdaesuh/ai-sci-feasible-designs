"""Offline tests of prior-trial seed qualification."""

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pytest
from test_p1_parent_trial import _fake_initialize, _prepare_args
from test_p1_trial_inputs import seed_receipt as seed_receipt

from ai_scientist.memory import hash_payload
from ai_scientist.memory.schema import init_db
from ai_scientist.p3_enqueue import (
    design_input_policy_payload,
    sanitize_qualified_boundary,
)
from harness.recorder import ensure_harness_table, record_cycle
from harness.turn_loop import parse_tool_calls
from harness.types import EnqueueResult
from scripts import p1_parent_trial, p3_worker
from scripts.p1_past_trial import validate_past_trial_seed
from scripts.p1_trial_inputs import ISOLATED_SEED_VERIFICATION, validate_trial_seeds
from scripts.p1_trial_records import ALLOWED_FIELD_PERIODS, TRIAL_SCHEMA_VERSION


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _boundary(radius: float) -> dict:
    return sanitize_qualified_boundary(
        {
            "r_cos": [[0.0, radius, 0.0]],
            "z_sin": [[0.0, 0.0, 0.0]],
            "n_field_periods": 3,
        }
    )


def _proposal(run_dir: Path, parent: dict, child: dict) -> tuple[dict, dict, Path]:
    parent_hash = hash_payload(parent)
    center = len(parent["r_cos"][0]) // 2
    source = (
        "from harness.proposal_helpers import load_design_parent, write_candidate\n"
        f"sha = {parent_hash!r}\n"
        "boundary = load_design_parent(sha)\n"
        f'boundary["r_cos"][0][{center}] = {child["r_cos"][0][center]!r}\n'
        'write_candidate("candidate_0.json", boundary, parent_design_hashes=[sha])\n'
    )
    record = {
        "experiment_id": 1,
        "problem": "p1",
        "source": source,
        "parent_inputs": [parent_hash],
        "outputs": [
            {
                "design_hash": hash_payload(child),
                "source_file": "candidate_0.json",
                "parent_design_hashes": [parent_hash],
                "operator_family": None,
            }
        ],
    }
    record_path = run_dir / "qualified_proposals" / f"{hash_payload(record)}.json"
    _write_json(record_path, record)
    return (
        {
            "name": "run_python",
            "args": {"code": source, "parent_design_hashes": [parent_hash]},
        },
        {
            "source_record": str(record_path.relative_to(run_dir)),
            "candidates_written": ["candidate_0.json"],
        },
        record_path,
    )


def _cycle_evidence(
    run_dir: Path,
    cycle_id: int,
    proposals: list[tuple[dict, dict, Path]],
    *,
    lineage_id: int | None = None,
) -> None:
    assistant = "\n".join(
        f"```tool_call\n{json.dumps(call)}\n```" for call, _, _ in proposals
    )
    calls = parse_tool_calls(assistant, turn=0)
    messages = [
        {"role": "system", "content": "Qualified fixture"},
        {"role": "user", "content": "Make proposals"},
    ]
    actor = "invoke" if lineage_id is None else f"leaf_{lineage_id}"
    suffix = "" if lineage_id is None else f"_l{lineage_id}"
    label = f"{actor}_cycle_{cycle_id:04d}"
    llm = run_dir / "llm"
    _write_json(
        llm / f"invoke_0001_{label}_request.json",
        {"label": label, "model": "offline-test", "input": messages},
    )
    (llm / f"invoke_0001_{label}_response.txt").write_text(assistant, encoding="utf-8")
    outputs = []
    for call, (_, payload, _) in zip(calls, proposals, strict=True):
        result = json.dumps({"ok": True, "payload": payload})
        outputs.append(
            {"role": "user", "content": f"```tool_result[{call.id}]\n{result}\n```"}
        )
    _write_json(
        run_dir / "sessions" / f"cycle_{cycle_id:04d}{suffix}_session.json",
        {
            "cycle_id": cycle_id,
            "lineage_id": lineage_id,
            "messages": [
                *messages,
                {"role": "assistant", "content": assistant},
                *outputs,
            ],
            "turn_count": 1,
            "error_type": None,
        },
    )


@dataclass(frozen=True)
class _Trial:
    manifest: Path
    source_receipt: Path
    receipt: Path
    db: Path
    run_dir: Path
    sources: tuple[Path, Path]
    record: Path
    child: dict

    def verify(self, **overrides):
        def verify_roots(paths, receipt, *, _seen):
            assert tuple(paths) == self.sources and receipt == self.source_receipt
            assert _seen == frozenset({self.receipt})
            return {
                "receipt_path": str(receipt),
                "receipt_sha256": _sha(receipt),
                "seeds": [
                    {
                        "source_sha256": _sha(path),
                        "design_hash": hash_payload(json.loads(path.read_bytes())),
                        "origin": {"kind": "hf_train"},
                    }
                    for path in paths
                ],
            }

        return validate_past_trial_seed(
            self.child,
            {
                "past_trial_manifest": self.manifest.name,
                "arm": "archive",
                "candidate_id": 4,
                **overrides,
            },
            self.receipt,
            seen=frozenset({self.receipt}),
            validate_seeds=verify_roots,
        )


@pytest.fixture
def past_trial(tmp_path, request):
    manifest = tmp_path / "trial.json"
    source_receipt = tmp_path / "hf.json"
    _write_json(source_receipt, {})
    receipt = tmp_path / "new-receipt.json"
    _write_json(receipt, {})
    sources = (tmp_path / "root-a.json", tmp_path / "root-b.json")
    roots = (_boundary(1.0), _boundary(1.1))
    root_records = []
    root_provenance = []
    for index, (path, boundary) in enumerate(zip(sources, roots, strict=True)):
        _write_json(path, boundary)
        design_hash = hash_payload(boundary)
        root_records.append(
            {
                "index": index,
                "source": str(path),
                "source_sha256": _sha(path),
                "canonical_sha256": design_hash,
                "design_hash": design_hash,
                "boundary": boundary,
            }
        )
        root_provenance.append(
            {
                "source_sha256": _sha(path),
                "design_hash": design_hash,
                "origin": {"kind": "hf_train"},
            }
        )
    registration = {
        "receipt_path": str(source_receipt),
        "receipt_sha256": _sha(source_receipt),
        "seeds": root_provenance,
    }
    common = {
        "qualified_design_inputs": True,
        "allowed_field_periods": list(ALLOWED_FIELD_PERIODS),
        "tool_policy": {"eval_probe": "off", "alm_refine": "off"},
        "parallel_lineages_k": 1,
        "trial_seed": 71,
        "decision_client": "openai-codex",
        "decision_model": "offline-test",
    }
    attempt_dir = tmp_path / "archive"
    if getattr(request, "param", None) == "retry":
        attempt_dir /= "prepare-" + "a" * 32
    db = attempt_dir / "wm.sqlite"
    run_dir = db.parent / "runs" / "offline"
    for directory in ("qualified_proposals", "sessions", "llm"):
        (run_dir / directory).mkdir(parents=True)
    _write_json(
        run_dir / "meta.json",
        {
            "run_id": "offline",
            "experiment_id": 1,
            "db_path": str(db),
            "run_dir": str(run_dir),
            "constellaration_sha": "offline-solver",
        },
    )
    config = {
        "problem": "p1",
        "run_dir": str(run_dir),
        "run_id": "offline",
        "design_input_policy": design_input_policy_payload(ALLOWED_FIELD_PERIODS, True),
        "parent_trial": {
            "policy": "archive",
            "common": common,
            "seed_provenance": registration,
        },
    }
    _write_json(
        manifest,
        {
            "schema_version": TRIAL_SCHEMA_VERSION,
            "common": common,
            "seed_provenance": registration,
            "seeds": root_records,
            "arms": {
                "archive": {
                    "db_path": str(db),
                    "run_dir": str(run_dir),
                    "experiment_id": 1,
                    "seed_candidate_ids": [1, 2],
                }
            },
        },
    )
    intermediate, child = _boundary(1.2), _boundary(1.3)
    proposals = [
        _proposal(run_dir, roots[0], intermediate),
        _proposal(run_dir, intermediate, child),
    ]
    init_db(db)
    with sqlite3.connect(db) as conn:
        ensure_harness_table(conn)
        conn.execute(
            "INSERT INTO experiments VALUES (1, 'now', ?, 'git', 'offline-solver', NULL)",
            (json.dumps(config),),
        )
        for index, boundary in enumerate((*roots, intermediate, child)):
            cycle = index - 2
            parents = []
            route = "p1_parent_trial/common_seed"
            if cycle >= 0:
                route = f"harness/offline-test/{cycle}"
                parents = proposals[cycle][0]["args"]["parent_design_hashes"]
                _cycle_evidence(run_dir, cycle, [proposals[cycle]])
                record_cycle(
                    conn,
                    cycle_id=cycle,
                    experiment_id=1,
                    snapshot_hash="fixture",
                    model="offline-test",
                    enqueue_result=EnqueueResult(1, 0, (index + 1,)),
                )
            conn.execute(
                "INSERT INTO candidates (id, experiment_id, problem, params_json, seed, "
                "status, design_hash, lineage_parent_hashes_json, model_route, cycle_id) "
                "VALUES (?, 1, 'p1', ?, ?, 'pending', ?, ?, ?, ?)",
                (
                    index + 1,
                    json.dumps(boundary),
                    71 + index,
                    hash_payload(boundary),
                    json.dumps(parents),
                    route,
                    cycle,
                ),
            )
    return _Trial(
        manifest, source_receipt, receipt, db, run_dir, sources, proposals[1][2], child
    )


def _past_entry(output: Path, manifest: Path, policy: str, candidate_id: int) -> dict:
    boundary = sanitize_qualified_boundary(json.loads(output.read_bytes()))
    return {
        "file": output.name,
        "boundary_sha256": _sha(output),
        "trial_canonical_boundary_sha256": hash_payload(boundary),
        "past_trial_manifest": str(manifest),
        "arm": policy,
        "candidate_id": candidate_id,
    }


@pytest.fixture
def ancestry_trial(tmp_path, monkeypatch, request):
    policy = getattr(request, "param", "candidate-ancestry")
    seeds, receipt, _, _ = request.getfixturevalue("seed_receipt")
    args = _prepare_args(tmp_path, lineages=4, generated_attempts=1)
    args.seed_boundary = seeds[:2]
    args.seed_provenance = receipt
    args.candidate_ancestry_arm = policy
    args.decision_model = "offline-test"
    monkeypatch.setattr(p1_parent_trial, "_run_command", _fake_initialize)
    manifest = p1_parent_trial.prepare_trial(args)
    arm = manifest["arms"][policy]
    run_dir = Path(arm["run_dir"])
    for directory in ("qualified_proposals", "sessions", "llm"):
        (run_dir / directory).mkdir()
    _write_json(
        run_dir / "meta.json",
        {
            **arm,
            "run_id": run_dir.name,
            "constellaration_sha": "runtime:common",
        },
    )
    parent = manifest["seeds"][0]["boundary"]
    child = json.loads(seeds[0].read_bytes())
    child["r_cos"][0][4] = 1.01
    proposal = _proposal(run_dir, parent, child)
    _cycle_evidence(run_dir, 0, [proposal], lineage_id=0)
    with sqlite3.connect(arm["db_path"]) as conn:
        ensure_harness_table(conn)
        conn.execute(
            "UPDATE experiments SET config_json=json_set(config_json, '$.run_id', ?)",
            (run_dir.name,),
        )
        candidate_id = conn.execute(
            "INSERT INTO candidates (experiment_id, problem, params_json, seed, "
            "status, design_hash, lineage_parent_hashes_json, model_route, cycle_id) "
            "VALUES (1, 'p1', ?, 7, 'pending', ?, ?, 'harness/offline-test/0', 0)",
            (
                json.dumps(child),
                hash_payload(child),
                json.dumps([hash_payload(parent)]),
            ),
        ).lastrowid
        assert candidate_id is not None
        record_cycle(
            conn,
            cycle_id=0,
            experiment_id=1,
            snapshot_hash="fixture",
            model="offline-test",
            enqueue_result=EnqueueResult(1, 0, (candidate_id,)),
        )
    output = tmp_path / "child.json"
    _write_json(output, child)
    continuation = tmp_path / "continuation.json"
    entry = _past_entry(output, args.output / "trial.json", policy, candidate_id)
    _write_json(continuation, {"seeds": [entry]})
    return output, continuation, entry, proposal[2]


@pytest.mark.parametrize(
    "ancestry_trial",
    ["candidate", "candidate-ancestry", "candidate-ancestry-physics"],
    indirect=True,
)
def test_continuation_from_direct_training_ancestry_arm(ancestry_trial):
    output, receipt, entry, record = ancestry_trial
    verified = validate_trial_seeds([output], receipt)
    seeds = verified["seeds"]
    assert isinstance(seeds, list) and len(seeds) == 1
    origin = seeds[0]["origin"]
    assert origin["arm"] == entry["arm"]
    assert origin["source_record_sha256"] == record.stem


@pytest.mark.parametrize(
    ("registration", "message"),
    [
        ("unknown", "Unknown candidate ancestry trial arm"),
        ("candidate-ancestry-physics", "registered arm"),
        ("extra_arm", "registered arm"),
        (None, "Unknown candidate ancestry trial arm"),
        ("host_only", "Seed receipt must name distinct files"),
    ],
)
def test_continuation_rejects_invalid_ancestry_registration(
    ancestry_trial, registration, message
):
    output, receipt, entry, _ = ancestry_trial
    path = Path(entry["past_trial_manifest"])
    manifest = json.loads(path.read_bytes())
    if registration == "host_only":
        provenance = manifest["seed_provenance"]
        admission = path.parent / "admission.json"
        entries = [
            {"filename": f"seed-{i}.json", **seed}
            for i, seed in enumerate(provenance["seeds"], 1)
        ]
        _write_json(admission, {"seeds": entries})
        provenance.update(
            verification_mode=ISOLATED_SEED_VERIFICATION,
            receipt_path=str(admission),
            receipt_sha256=_sha(admission),
        )
    elif registration == "extra_arm":
        manifest["arms"]["archive"] = manifest["arms"][entry["arm"]]
    else:
        manifest["common"]["candidate_ancestry_arm"] = registration
    _write_json(path, manifest)
    with pytest.raises(ValueError, match=message):
        validate_trial_seeds([output], receipt)


def test_ancestry_registration_requires_direct_training_roots(ancestry_trial):
    output, receipt, entry, _ = ancestry_trial
    path = Path(entry["past_trial_manifest"])
    manifest = json.loads(path.read_bytes())
    original = path.with_name("original.json")
    _write_json(original, manifest)
    roots = [Path(root["source"]) for root in manifest["seeds"]]
    indirect = path.with_name("indirect.json")
    entries = [
        _past_entry(root, original, entry["arm"], index)
        for index, root in enumerate(roots, 1)
    ]
    _write_json(indirect, {"seeds": entries})
    manifest["seed_provenance"] = validate_trial_seeds(roots, indirect)
    _write_json(path, manifest)
    with pytest.raises(ValueError, match="require direct HF TRAIN"):
        validate_trial_seeds([output], receipt)


@pytest.mark.parametrize("past_trial", ["first", "retry"], indirect=True)
def test_prior_candidate_uses_registered_roots_and_read_only_source_audit(past_trial):
    before = _sha(past_trial.db)
    origin = past_trial.verify(past_trial_manifest_sha256=_sha(past_trial.manifest))
    assert origin["source_record_sha256"] == past_trial.record.stem
    assert origin["manifest_sha256"] == _sha(past_trial.manifest)
    assert origin["seed_receipt_sha256"] == _sha(past_trial.source_receipt)
    assert _sha(past_trial.db) == before
    assert not (past_trial.run_dir / "source_audit").exists()


@pytest.mark.parametrize("past_trial", ["retry"], indirect=True)
def test_rejects_paths_mixing_two_preparation_attempts(past_trial):
    other = past_trial.db.parent.with_name("prepare-" + "b" * 32) / "wm.sqlite"
    other.parent.mkdir()
    other.write_bytes(past_trial.db.read_bytes())
    manifest = json.loads(past_trial.manifest.read_bytes())
    manifest["arms"]["archive"]["db_path"] = str(other)
    _write_json(past_trial.manifest, manifest)
    with pytest.raises(ValueError, match="arm paths"):
        past_trial.verify()


def test_rejects_tampered_proposal_source_record(past_trial):
    record = json.loads(past_trial.record.read_bytes())
    record["source"] += "\n"
    _write_json(past_trial.record, record)
    with pytest.raises(ValueError, match="source or its earlier"):
        past_trial.verify()


def test_rejects_unverified_raw_llm_response(past_trial):
    response = past_trial.run_dir / "llm" / "invoke_0001_invoke_cycle_0001_response.txt"
    response.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="lacks verified source evidence"):
        past_trial.verify()


def test_rejects_changed_common_seed_bytes(past_trial):
    past_trial.sources[0].write_text(json.dumps(_boundary(1.5)), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from its registration"):
        past_trial.verify()


def test_rejects_recursive_seed_receipt(past_trial):
    manifest = json.loads(past_trial.manifest.read_bytes())
    manifest["seed_provenance"]["receipt_path"] = str(past_trial.receipt)
    _write_json(past_trial.manifest, manifest)
    with pytest.raises(ValueError, match="Cycle in past trial seed receipt lineage"):
        past_trial.verify()


def test_rejects_solver_observation_from_unregistered_runtime(past_trial):
    foreign_observation = {
        "experiment_id": 1,
        "candidate_id": 3,
        "design_hash": hash_payload(_boundary(1.2)),
        "problem": "p1",
        "runtime_provenance": {"solver_compatibility_key": "foreign-solver"},
    }
    with sqlite3.connect(past_trial.db) as conn:
        conn.execute(
            "INSERT INTO metrics (candidate_id, raw_json, feasibility, is_feasible) "
            "VALUES (3, ?, 0.1, 0)",
            (json.dumps(foreign_observation),),
        )
    with pytest.raises(ValueError, match="unverified solver observations"):
        past_trial.verify()


def test_rejects_unverified_same_cycle_parent(past_trial):
    run_dir = past_trial.run_dir
    first = _proposal(run_dir, _boundary(1.0), _boundary(1.2))
    second = _proposal(run_dir, _boundary(1.2), past_trial.child)
    _cycle_evidence(run_dir, 0, [first, second])
    with sqlite3.connect(past_trial.db) as conn:
        conn.execute(
            "UPDATE candidates SET cycle_id=0, model_route='harness/offline-test/0' WHERE id=4"
        )
        conn.execute("UPDATE harness_cycles SET inserted=2 WHERE cycle_id=0")
        conn.execute("DELETE FROM harness_cycles WHERE cycle_id=1")
    with pytest.raises(ValueError, match="earlier qualified inputs"):
        past_trial.verify()


@pytest.mark.parametrize(
    "edit",
    [
        "objective=1.8, objective_value=-1.8",
        "objective=-1.0, objective_value=1.0, "
        "raw_json=json_set(raw_json,'$.metrics.max_elongation',-1.0)",
        "feasibility=-0.1, raw_json=json_set(raw_json,'$.feasibility',-0.1)",
        "status='done:failed'",
        "is_feasible=1",
        "feasibility=0.0",
        "raw_json=json_set(raw_json,'$.candidate_id',9999)",
        "raw_json=json_set(raw_json,'$.runtime_provenance.solver_compatibility_key',"
        "'runtime:other')",
    ],
)
def test_past_measurement_must_match_worker_record(past_trial, edit):
    raw = {
        "experiment_id": 1,
        "candidate_id": 3,
        "design_hash": hash_payload(_boundary(1.2)),
        "problem": "p1",
        "runtime_provenance": {"archive_compatibility_key": "offline-solver"},
        "error": None,
        "is_feasible": False,
        "feasibility": 0.1,
        "violations": {"aspect_ratio": -0.125},
        "metrics": {
            "max_elongation": 2.5,
            "aspect_ratio": 3.5,
            "average_triangularity": -0.6,
            "iota_edge": 0.4,
        },
    }
    with sqlite3.connect(past_trial.db) as conn:
        conn.execute("UPDATE candidates SET status='done:fixture' WHERE id=3")
        conn.execute(
            "INSERT INTO metrics (candidate_id, raw_json, feasibility, is_feasible, "
            "objective, objective_value) VALUES (3, ?, 0.1, 0, 2.5, -2.5)",
            (json.dumps(raw),),
        )
    assert past_trial.verify()["source_record_sha256"] == past_trial.record.stem
    with sqlite3.connect(past_trial.db) as conn:
        if edit.startswith("status"):
            conn.execute(f"UPDATE candidates SET {edit} WHERE id=3")
        else:
            conn.execute(f"UPDATE metrics SET {edit} WHERE candidate_id=3")
    with pytest.raises(ValueError, match="unverified solver observations"):
        past_trial.verify()


def test_past_trial_accepts_worker_failure_under_verified_legacy_pin(past_trial):
    with sqlite3.connect(past_trial.db) as conn:
        conn.row_factory = sqlite3.Row
        experiment = conn.execute("SELECT * FROM experiments WHERE id=1").fetchone()
        provenance = p3_worker._verify_runtime_provenance(
            experiment,
            {
                "git_sha": "git",
                "solver_compatibility_key": "runtime:fingerprint",
                "constellaration_sha": "offline-solver",
                "constellaration": {
                    "git_sha": "offline-solver",
                    "tracked_dirty": False,
                },
            },
        )
        conn.execute("UPDATE candidates SET status='running:fixture' WHERE id=3")
        conn.commit()
        row = conn.execute("SELECT * FROM candidates WHERE id=3").fetchone()
        published = p3_worker._publish_evaluation(
            conn,
            row=row,
            record={
                "experiment_id": 1,
                "candidate_id": 3,
                "design_hash": row["design_hash"],
                "problem": "p1",
                "runtime_provenance": provenance,
                "error": "",
            },
            summary=None,
            eval_dir=past_trial.run_dir,
            provenance=provenance,
            settings_json="{}",
        )
        assert published
    assert past_trial.verify()["source_record_sha256"] == past_trial.record.stem
    with sqlite3.connect(past_trial.db) as conn:
        conn.execute("UPDATE metrics SET feasibility=0.0 WHERE candidate_id=3")
    with pytest.raises(ValueError, match="unverified solver observations"):
        past_trial.verify()
