"""Verify seed ancestry against a registered, qualified P1 trial."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from ai_scientist.memory import hash_payload
from ai_scientist.p3_enqueue import (
    design_input_policy_payload,
    sanitize_qualified_boundary,
    validate_field_periods,
)
from harness.proposal_helpers import validate_parent_design_hashes
from harness.sandbox import validate_static
from harness.types import is_candidate_json_name
from scripts.p1_trial_audit import audit_trial_cycles
from scripts.p1_trial_records import (
    ALLOWED_FIELD_PERIODS,
    TRIAL_SCHEMA_VERSION,
    arm_common,
    registered_arm_paths,
    trial_arms,
    trial_measurements,
)

_SOURCE_RECORD = re.compile(r"qualified_proposals/([0-9a-f]{64})\.json")


def _object(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object for {label}")  # noqa: TRY004
    return value


def _file_path(value: object, base: Path, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing path for {label}")
    return (base / value).resolve(strict=True)


def _boundary(value: object) -> dict:
    validate_field_periods(value, ALLOWED_FIELD_PERIODS)
    return sanitize_qualified_boundary(_object(value, "qualified P1 boundary"))


def _trial_roots(
    manifest: dict, directory: Path, validate_seeds: Callable, seen: frozenset[Path]
) -> list[dict]:
    seeds = manifest.get("seeds")
    registration = _object(manifest.get("seed_provenance"), "trial seed registration")
    if not isinstance(seeds, list) or len(seeds) != 2:
        raise ValueError("Past trial must have two registered common seeds")
    roots = [_object(seed, "trial seed") for seed in seeds]
    sources = [
        _file_path(root.get("source"), directory, "common seed") for root in roots
    ]
    receipt = _file_path(
        registration.get("receipt_path"), directory, "past seed receipt"
    )
    if receipt in seen:
        raise ValueError(f"Cycle in past trial seed receipt lineage: {receipt}")
    verified = validate_seeds(sources, receipt, _seen=seen)
    if verified != registration or len(verified["seeds"]) != len(roots):
        raise ValueError("Past trial seed verification differs from its registration")
    for index, (root, verified_seed) in enumerate(
        zip(roots, verified["seeds"], strict=True)
    ):
        design_hash = hash_payload(_boundary(root.get("boundary")))
        if (
            root.get("index") != index
            or root.get("design_hash") != design_hash
            or root.get("canonical_sha256") != design_hash
            or verified_seed.get("design_hash") != design_hash
            or verified_seed.get("source_sha256") != root.get("source_sha256")
            or not verified_seed.get("origin")
        ):
            raise ValueError("Past trial common seed geometry differs from its receipt")
    return roots


def _source_outputs(
    call: dict, run_dir: Path, experiment_id: int, eligible: dict[str, int]
) -> dict[tuple[str, tuple[str, ...]], str]:
    outcome = call.get("outcome") or {}
    if call["name"] != "run_python" or outcome.get("ok") is not True:
        return {}
    args = _object(call.get("args"), "audited run_python arguments")
    source = args.get("code")
    parent_inputs = validate_parent_design_hashes(args.get("parent_design_hashes"))
    if (
        call["classification"] != "geometry_or_data_source"
        or not isinstance(source, str)
        or hashlib.sha256(source.encode()).hexdigest() != call.get("source_sha256")
        or validate_static(source, qualified_design_inputs=True)
        or not parent_inputs
        or any(parent not in eligible for parent in parent_inputs)
    ):
        raise ValueError("Past proposal source or its earlier qualified inputs differ")
    payload = _object(outcome.get("payload"), "proposal dispatch")
    written = payload.get("candidates_written")
    if not isinstance(written, list):
        raise ValueError("Proposal dispatch lacks an output inventory")  # noqa: TRY004
    record_path = payload.get("source_record")
    if not written and record_path is None:
        return {}
    match = (
        _SOURCE_RECORD.fullmatch(record_path) if isinstance(record_path, str) else None
    )
    if match is None:
        raise ValueError("Past proposal has no qualified, audited source record")
    digest = match.group(1)
    record_file = run_dir / match.group(0)
    if record_file.resolve(strict=True) != record_file:
        raise ValueError("Past proposal source record escaped its registered directory")
    record = _object(json.loads(record_file.read_bytes()), "proposal source record")
    if (
        hash_payload(record) != digest
        or record.get("experiment_id") != experiment_id
        or record.get("problem") != "p1"
        or record.get("source") != source
        or validate_parent_design_hashes(record.get("parent_inputs")) != parent_inputs
    ):
        raise ValueError("Past proposal source or its earlier qualified inputs differ")
    outputs = record.get("outputs")
    if (
        not isinstance(outputs, list)
        or len(outputs) != len(written)
        or not all(
            isinstance(name, str) and is_candidate_json_name(name) for name in written
        )
        or len(written) != len(set(written))
    ):
        raise ValueError("Past proposal output count differs from its audited dispatch")
    proofs = {}
    source_files = set()
    for value in outputs:
        output = _object(value, "source record output")
        (design_hash,) = validate_parent_design_hashes([output.get("design_hash")])
        parents = validate_parent_design_hashes(output.get("parent_design_hashes"))
        name = output.get("source_file")
        if (
            not parents
            or any(parent not in parent_inputs for parent in parents)
            or not isinstance(name, str)
            or not is_candidate_json_name(name)
            or name in source_files
        ):
            raise ValueError(
                "Past proposal output has invalid design parents or filename"
            )
        source_files.add(name)
        proofs[design_hash, parents] = digest
    return proofs


def verify_trial_design_inputs(
    run_dir: Path,
    *,
    experiment_id: int,
    common: dict,
    seed_ids: list[int],
    registered_seeds: list[dict],
    candidates: list[dict],
    cycles: list[dict],
    audits: list[dict],
) -> dict[int, str]:
    """Return source digests by generated candidate ID from an audited snapshot."""
    run_dir = run_dir.resolve(strict=True)
    by_id = {row["id"]: row for row in candidates}
    for row in candidates:
        contents = _object(json.loads(row["params_json"]), "candidate geometry")
        if (
            row["experiment_id"] != experiment_id
            or row["problem"] != "p1"
            or hash_payload(contents) != row["design_hash"]
            or hash_payload(_boundary(contents)) != row["design_hash"]
            or type(row["cycle_id"]) is not int
        ):
            raise ValueError(
                f"Candidate {row['id']} geometry, experiment, problem or cycle is invalid"
            )
    root_ids = set(seed_ids)
    if (
        len(seed_ids) != len(registered_seeds)
        or any(
            type(candidate_id) is not int or candidate_id not in by_id
            for candidate_id in seed_ids
        )
        or len(seed_ids) != len(root_ids)
    ):
        raise ValueError("Trial common seed IDs do not match its registered rows")
    eligible = {}
    for index, seed_id in enumerate(seed_ids):
        root = by_id[seed_id]
        if (
            root["design_hash"] != registered_seeds[index]["design_hash"]
            or root["design_hash"] in eligible
            or root["seed"] != common["trial_seed"] + index
            or root["cycle_id"] != index - len(registered_seeds)
            or root["model_route"] != "p1_parent_trial/common_seed"
            or root["lineage_id"] != 0
            or validate_parent_design_hashes(
                json.loads(root["lineage_parent_hashes_json"])
            )
        ):
            raise ValueError("Common seed identity differs from its registered row")
        eligible[root["design_hash"]] = seed_id

    cycle_ids = [cycle["cycle_id"] for cycle in cycles]
    if cycle_ids != list(range(len(cycles))):
        raise ValueError("Trial proposal cycles are discontinuous")
    if [audit["cycle_id"] for audit in audits] != cycle_ids:
        raise ValueError(
            "Trial proposal source audits do not cover the recorded cycles"
        )
    generated: dict[int, list[dict]] = {}
    for row in candidates:
        if row["id"] not in root_ids:
            generated.setdefault(row["cycle_id"], []).append(row)
    if generated.keys() - set(cycle_ids):
        raise ValueError("Trial generated a design outside its audited cycles")

    provenance = {}
    lineage_count = common["parallel_lineages_k"]
    model = common["decision_model"]
    for cycle, audit in zip(cycles, audits, strict=True):
        cycle_id = cycle["cycle_id"]
        rows = generated.get(cycle_id, [])
        if (
            cycle["model"] != model
            or cycle["eval_probe_count"]
            or cycle["inserted"] != len(rows)
        ):
            raise ValueError(
                f"Trial cycle {cycle_id} differs from its qualified controls"
            )
        if audit["status"] != "verified":
            raise ValueError(f"Trial cycle {cycle_id} lacks verified source evidence")
        by_lineage = {}
        for call in audit["calls"]:
            lineage = 0 if lineage_count == 1 else call["lineage_id"]
            by_lineage.setdefault(lineage, {}).update(
                _source_outputs(call, run_dir, experiment_id, eligible)
            )
        additions = {}
        for row in rows:
            design_hash = row["design_hash"]
            parents = validate_parent_design_hashes(
                json.loads(row["lineage_parent_hashes_json"])
            )
            proof = by_lineage.get(row["lineage_id"], {}).get((design_hash, parents))
            if (
                row["model_route"] != f"harness/{model}/{cycle_id}"
                or not 0 <= row["lineage_id"] < lineage_count
                or not proof
                or not parents
                or any(
                    parent not in eligible or eligible[parent] >= row["id"]
                    for parent in parents
                )
                or design_hash in eligible
                or design_hash in additions
            ):
                raise ValueError(
                    f"Candidate {row['id']} lacks verified earlier ancestry"
                )
            additions[design_hash] = row["id"]
            provenance[row["id"]] = proof
        eligible.update(additions)
    return provenance


def _verify_observations(
    conn: sqlite3.Connection, experiment_id: int, compatibility_key: str
) -> None:
    observed = set()
    for row in trial_measurements(conn, experiment_id, compatibility_key):
        candidate_id = row["candidate_id"]
        if (
            row["measurement_issues"]
            or row["invalid_numeric_fields"]
            or candidate_id in observed
        ):
            raise ValueError(
                f"Candidate {candidate_id} has unverified solver observations"
            )
        observed.add(candidate_id)


def validate_past_trial_seed(
    boundary: dict,
    entry: dict,
    receipt_path: Path,
    *,
    seen: frozenset[Path],
    validate_seeds: Callable,
) -> dict:
    """Verify a past shape, every input of its selected arm, and its root receipts.

    Audited authoring evidence establishes eligibility for queued and measured designs.
    """
    path = _file_path(
        entry.get("past_trial_manifest"), receipt_path.parent, "past trial"
    )
    manifest_bytes = path.read_bytes()
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    if (
        "past_trial_manifest_sha256" in entry
        and entry["past_trial_manifest_sha256"] != manifest_digest
    ):
        raise ValueError("Past trial manifest bytes differ from the seed receipt")
    manifest = _object(json.loads(manifest_bytes), "past trial manifest")
    if manifest.get("schema_version") != TRIAL_SCHEMA_VERSION:
        raise ValueError("Past trial has no compatible qualified-input registration")
    policy = entry.get("arm")
    candidate_id = entry.get("candidate_id")
    controls = _object(manifest.get("common"), "trial controls")
    arms = _object(manifest.get("arms"), "trial arms")
    if (
        not isinstance(policy, str)
        or policy not in trial_arms(manifest)
        or ("candidate_ancestry_arm" in controls and set(arms) != {policy})
        or type(candidate_id) is not int
        or candidate_id < 1
    ):
        raise ValueError("Past trial seed requires a registered arm and candidate ID")
    common = arm_common(manifest, policy)
    if (
        common.get("qualified_design_inputs") is not True
        or common.get("allowed_field_periods") != list(ALLOWED_FIELD_PERIODS)
        or common.get("tool_policy") != {"eval_probe": "off", "alm_refine": "off"}
        or type(common.get("parallel_lineages_k")) is not int
        or common["parallel_lineages_k"] < 1
        or type(common.get("trial_seed")) is not int
        or not isinstance(common.get("decision_model"), str)
        or not common["decision_model"]
        or common.get("decision_client") not in ("openai-codex", "sakana-fugu")
    ):
        raise ValueError("Past trial has no qualified P1 search controls")
    arm = _object(arms.get(policy), "selected trial arm")
    arm_dir = path.parent / policy
    db_path = _file_path(arm.get("db_path"), path.parent, "arm database")
    run_dir = _file_path(arm.get("run_dir"), path.parent, "arm run directory")
    experiment_id = arm.get("experiment_id")
    seed_ids = arm.get("seed_candidate_ids")
    if (
        not registered_arm_paths(arm_dir, db_path, run_dir)
        or type(experiment_id) is not int
        or experiment_id < 1
        or not isinstance(seed_ids, list)
    ):
        raise ValueError(
            "Past trial arm paths or registered experiment are inconsistent"
        )
    roots = _trial_roots(manifest, path.parent, validate_seeds, seen)
    if "candidate_ancestry_arm" in controls and any(
        seed["origin"].get("kind") != "hf_train"
        for seed in manifest["seed_provenance"]["seeds"]
    ):
        raise ValueError("Candidate ancestry arms require direct HF TRAIN seeds")
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        experiment = conn.execute(
            "SELECT config_json, constellaration_sha FROM experiments WHERE id=?",
            (experiment_id,),
        ).fetchone()
        if experiment is None:
            raise ValueError(
                "Past trial experiment is missing from its registered database"
            )
        config = _object(
            json.loads(experiment["config_json"]), "experiment registration"
        )
        registered = _object(config.get("parent_trial"), "parent trial registration")
        meta = _object(json.loads((run_dir / "meta.json").read_bytes()), "run metadata")
        if (
            config.get("problem") != "p1"
            or config.get("run_id") != run_dir.name
            or _file_path(config.get("run_dir"), path.parent, "registered run")
            != run_dir
            or config.get("design_input_policy")
            != design_input_policy_payload(ALLOWED_FIELD_PERIODS, True)
            or registered.get("policy") != policy
            or registered.get("common") != common
            or registered.get("seed_provenance") != manifest["seed_provenance"]
            or meta.get("run_id") != run_dir.name
            or meta.get("experiment_id") != experiment_id
            or meta.get("constellaration_sha") != experiment["constellaration_sha"]
            or _file_path(meta.get("db_path"), path.parent, "meta database") != db_path
            or _file_path(meta.get("run_dir"), path.parent, "meta run") != run_dir
        ):
            raise ValueError(
                "Past trial manifest does not match the experiment and run"
            )
        _verify_observations(conn, experiment_id, experiment["constellaration_sha"])
        candidates = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM candidates WHERE experiment_id=? ORDER BY id",
                (experiment_id,),
            )
        ]
        cycles = [
            dict(row)
            for row in conn.execute(
                "SELECT cycle_id, model, inserted, eval_probe_count, "
                "evaluated_count, failed_count_cycle "
                "FROM harness_cycles WHERE experiment_id=? ORDER BY cycle_id",
                (experiment_id,),
            )
        ]
        audits = audit_trial_cycles(run_dir, common, cycles, write_sources=False)
        provenance = verify_trial_design_inputs(
            run_dir,
            experiment_id=experiment_id,
            common=common,
            seed_ids=seed_ids,
            registered_seeds=roots,
            candidates=candidates,
            cycles=cycles,
            audits=audits,
        )
    row = next((row for row in candidates if row["id"] == candidate_id), None)
    if row is None or row["design_hash"] != hash_payload(_boundary(boundary)):
        raise ValueError(
            "Past trial candidate geometry differs from the requested seed"
        )
    return {
        "kind": "past_trial",
        "manifest_path": str(path),
        "manifest_sha256": manifest_digest,
        "arm": policy,
        "experiment_id": experiment_id,
        "candidate_id": candidate_id,
        "source_record_sha256": provenance.get(candidate_id),
        "seed_receipt_sha256": manifest["seed_provenance"]["receipt_sha256"],
    }
