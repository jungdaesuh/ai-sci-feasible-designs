"""Offline governor replays using only synthetic test data."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from ai_scientist.memory.repository import hash_payload
from ai_scientist.memory.schema import init_db
from ai_scientist.p3_enqueue import enqueue_candidate, sanitize_qualified_boundary
from ai_scientist.problem_profiles import get_problem_profile
from harness import governor, tools
from harness.decision_client import FileClient
from harness.governor import GovernorConfig, run_one_cycle
from harness.promote import compute_strategy_sha
from harness.sandbox import SandboxResult
from harness.strategy_config import P1SearchPolicy, StrategyArchiveConfig
from harness.types import CandidateBundle

_REPO = Path(__file__).resolve().parents[2]
_POLICY = {"allowed_field_periods": [3], "qualified_design_inputs": True}
_FAMILIES = (
    "modify_positive_n",
    "modify_negative_n",
    "modify_axisymmetric",
    "modify_z",
)


def _strategy_markdown(family: str) -> str:
    return (
        f"---\nsummary: {family}\nparents: []\n---\n"
        f"Test whether a small {family} perturbation improves P1 elongation.\n"
    )


_STRATEGY_SHAS = tuple(compute_strategy_sha(_strategy_markdown(f)) for f in _FAMILIES)


def _prepare_synthetic_seed(db: Path, run_dir: Path, *, qualified: bool = True) -> str:
    """Install an experiment and a measured synthetic seed."""
    run_dir.mkdir()
    init_db(db)
    boundary = sanitize_qualified_boundary(
        {
            "r_cos": [[0.0, 1.0, 0.0], [0.0, 0.15, 0.0]],
            "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.16, 0.0]],
            "n_field_periods": 3,
            "is_stellarator_symmetric": True,
        }
    )
    seed_hash = hash_payload(boundary)
    registered: dict[str, object] = {"problem": "p1", "run_dir": str(run_dir)}
    if qualified:
        registered.update(
            design_input_policy=_POLICY,
            parent_trial={
                "seed_provenance": {
                    "source": "synthetic test fixture",
                    "seeds": [{"design_hash": seed_hash}],
                }
            },
        )
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute(
            "INSERT INTO experiments (started_at, config_json, git_sha, constellaration_sha) "
            "VALUES ('fixture', ?, 'fixture', 'fixture')",
            (json.dumps(registered),),
        )
        seed = enqueue_candidate(
            conn,
            experiment_id=1,
            problem="p1",
            run_dir=run_dir,
            batch_id=-1,
            cycle_id=-1,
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
        conn.execute(
            "UPDATE candidates SET status = 'done:fixture' WHERE id = ?",
            (seed.candidate_id,),
        )
        conn.execute(
            "INSERT INTO metrics "
            "(candidate_id, raw_json, feasibility, objective, is_feasible, objective_value) "
            "VALUES (?, ?, 0.01, 4.0, 0, -4.0)",
            (seed.candidate_id, json.dumps({"source": "synthetic test fixture"})),
        )
    return seed_hash


def _tool_call(name: str, **args: object) -> str:
    return f"```tool_call\n{json.dumps({'name': name, 'args': args})}\n```\n"


def _script(path: Path, seed_hash: str, *, offset: float, probe_policy: bool) -> None:
    source = f"""\
from harness.proposal_helpers import load_design_parent, write_candidate, write_strategy
families = {_FAMILIES!r}
markdowns = {tuple(_strategy_markdown(f) for f in _FAMILIES)!r}
coordinates = (("r_cos", 2), ("r_cos", 0), ("r_cos", 1), ("z_sin", 1))
for index, (field, col) in enumerate(coordinates):
    write_strategy(families[index], markdowns[index])
    boundary = load_design_parent({seed_hash!r})
    boundary[field][1][col] += {offset!r}
    write_candidate(
        f"candidate_{{index}}.json", boundary,
        operator_family=families[index], parent_design_hashes=[{seed_hash!r}],
    )
"""
    calls = []
    if probe_policy:
        # The resumed CLI omits qualification flags. A successful parent load
        # must still obey the registered field-period domain.
        wrong_periods = f"""\
from harness.proposal_helpers import load_design_parent, write_candidate
boundary = load_design_parent({seed_hash!r})
boundary["n_field_periods"] = 5
write_candidate("candidate_0.json", boundary, parent_design_hashes=[{seed_hash!r}])
"""
        calls.append(
            _tool_call(
                "run_python",
                code=wrong_periods,
                parent_design_hashes=[seed_hash],
                timeout=15,
            )
        )
    calls.append(
        _tool_call(
            "run_python", code=source, parent_design_hashes=[seed_hash], timeout=15
        )
    )
    calls.append(_tool_call("done", reason="synthetic replay complete"))
    path.write_text("".join(calls), encoding="utf-8")


def _governor_command(db: Path, run_dir: Path, script: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "harness.governor",
        "--problem",
        "p1",
        "--db",
        str(db),
        "--experiment-id",
        "1",
        "--run-dir",
        str(run_dir),
        "--decision-client",
        "file",
        "--decision-file",
        str(script),
        "--parallel-lineages-k",
        "4",
        "--max-candidates-per-lineage",
        "1",
        "--workers",
        "0",
        "--sleep-sec",
        "0",
        "--leaf-timeout-sec",
        "30",
        "--max-turns",
        "1",
        "--skip-preflight",
    ]


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("bwrap") is None,
    reason="requires the Linux bubblewrap sandbox",
)
def test_qualified_four_track_replay_fills_partial_cap_after_restart(
    tmp_path: Path,
) -> None:
    db = tmp_path / "fixture.sqlite"
    run_dir = tmp_path / "synthetic_run"
    script = tmp_path / "file_decision.txt"
    seed_hash = _prepare_synthetic_seed(db, run_dir)
    command = _governor_command(db, run_dir, script)

    _script(script, seed_hash, offset=0.002, probe_policy=False)
    first = subprocess.run(
        [
            *command,
            "--qualified-design-inputs",
            "--allowed-field-periods",
            "3",
            "--max-cycles",
            "1",
            "--max-promoted-per-cycle",
            "4",
        ],
        cwd=_REPO,
        text=True,
        capture_output=True,
        timeout=45,
        check=False,
    )
    assert first.returncode == 0, first.stderr

    _script(script, seed_hash, offset=0.004, probe_policy=True)
    resumed = subprocess.run(
        [*command, "--max-cycles", "2", "--max-promoted-per-cycle", "3"],
        cwd=_REPO,
        text=True,
        capture_output=True,
        timeout=45,
        check=False,
    )
    assert resumed.returncode == 0, resumed.stderr

    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        candidates = conn.execute(
            "SELECT * FROM candidates WHERE cycle_id IN (0, 1) ORDER BY id"
        ).fetchall()
        cycles = conn.execute(
            "SELECT * FROM harness_cycles ORDER BY cycle_id"
        ).fetchall()
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 1
        registered = json.loads(
            conn.execute("SELECT config_json FROM experiments").fetchone()[0]
        )
    assert registered["design_input_policy"] == _POLICY
    assert registered["p1_search_policy"] == "candidate-ancestry"
    assert [(row["cycle_id"], row["lineage_id"]) for row in candidates] == [
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 1),
        (1, 2),
        (1, 3),
    ], first.stderr + resumed.stderr
    assert [(row["candidate_count"], row["inserted"]) for row in cycles] == [
        (16, 4),
        (16, 3),
    ]
    assert [
        (
            row["skipped_invalid_count"],
            row["skipped_duplicate_count"],
            row["skipped_trim_count"],
        )
        for row in cycles
    ] == [(0, 6, 6), (0, 3, 10)]
    assert [row["operator_family"] for row in candidates] == [
        *_STRATEGY_SHAS,
        *_STRATEGY_SHAS[:3],
    ]
    assert not (run_dir / "STOP").exists()
    assert all(
        row["stop_decision"] == 0 and row["error_type"] is None for row in cycles
    )

    source_records = [
        json.loads(path.read_text())
        for path in (run_dir / "qualified_proposals").glob("*.json")
    ]
    assert sorted(len(record["outputs"]) for record in source_records) == [4, 4]
    source_by_hash = {
        output["design_hash"]: (record, output)
        for record in source_records
        for output in record["outputs"]
    }
    for row in candidates:
        design_hash = row["design_hash"]
        boundary = json.loads(row["params_json"])
        assert row["status"] == "pending"
        assert (
            boundary["n_field_periods"] == 3 and hash_payload(boundary) == design_hash
        )
        assert json.loads(row["lineage_parent_hashes_json"]) == [seed_hash]
        metadata = json.loads(
            (run_dir / "candidates" / f"{design_hash}_meta.json").read_text()
        )
        assert metadata["parents"] == [seed_hash]
        record, output = source_by_hash[design_hash]
        assert record["parent_inputs"] == output["parent_design_hashes"] == [seed_hash]
        assert output["operator_family"] == row["operator_family"]

    for cycle in range(2):
        for lineage in range(4):
            session = json.loads(
                (
                    run_dir / "sessions" / f"cycle_{cycle:04d}_l{lineage}_session.json"
                ).read_text()
            )
            assert session["done_reason"] == "synthetic replay complete"
            assert session["stop_run"] is False
            assert len(session["candidates_written"]) == 4
            if cycle == 1:
                tool_results = [
                    message["content"]
                    for message in session["messages"]
                    if message["content"].startswith("```tool_result")
                ]
                assert any(
                    "n_field_periods 5 outside allowed" in result
                    for result in tool_results
                )


class _TrialReplayClient:
    """Replay proposal files and categorical model answers without network I/O."""

    model = "synthetic-parent-trial"
    context_window_tokens = None

    def __init__(self, rejected: Path, corrected: Path, db: Path, run_dir: Path):
        self.rejected = FileClient(rejected)
        self.corrected = FileClient(corrected)
        self.db = db
        self.run_dir = run_dir
        self.proposal_turns = 0
        self.guide_prompts: list[str] = []

    def invoke(self, messages, *, instructions=None, log_label=None):
        if log_label == "guide_feasibility":
            prompt = messages[0]["content"]
            self.guide_prompts.append(prompt)
            return ">50%" if "Evidence:" in prompt else "<10%"
        if log_label and log_label.startswith("invoke_cycle_"):
            self.proposal_turns += 1
            if self.proposal_turns == 1:
                return self.rejected.invoke(messages)
            assert self.proposal_turns == 2, (
                "the corrected proposal must finish the cycle"
            )
            tool_results = [
                m["content"]
                for m in messages
                if m["content"].startswith("```tool_result")
            ]
            assert any(
                '"proposal_tag_rejected": true' in result
                and "operator_family" in result
                and "retry" in result.lower()
                for result in tool_results
            ), tool_results
            assert any("done was not dispatched" in result for result in tool_results)
            assert not any((self.run_dir / "cycle_0000_staging").iterdir())
            with sqlite3.connect(self.db) as observer:
                assert (
                    observer.execute(
                        "SELECT COUNT(*) FROM candidates WHERE cycle_id = 0"
                    ).fetchone()[0]
                    == 0
                )
                assert (
                    observer.execute("SELECT COUNT(*) FROM strategies").fetchone()[0]
                    == 0
                )
            assert not (self.run_dir / "qualified_proposals").exists()
            return self.corrected.invoke(messages)
        return "The synthetic measured candidate supports this strategy."


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("bwrap") is None,
    reason="requires the Linux bubblewrap sandbox",
)
@pytest.mark.parametrize(
    "policy", ["archive", "candidate", "candidate-ancestry", "candidate-no-surprise"]
)
def test_registered_trial_retries_untagged_done_and_persists_strategy_score(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy: P1SearchPolicy,
) -> None:
    _replay_strategy_tag_recovery(tmp_path, monkeypatch, policy=policy)


def test_ordinary_p1_default_retries_untagged_write_and_persists_strategy_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _replay_strategy_tag_recovery(tmp_path, monkeypatch, policy=None)


def _replay_strategy_tag_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, policy: P1SearchPolicy | None
) -> None:
    db = tmp_path / "trial.sqlite"
    run_dir = tmp_path / "synthetic_trial"
    qualified = policy is not None
    seed_hash = _prepare_synthetic_seed(db, run_dir, qualified=qualified)
    family = "narrow_cross_section"
    markdown = _strategy_markdown(family)
    sha = compute_strategy_sha(markdown)
    if qualified:
        with sqlite3.connect(db) as conn:
            registered = json.loads(
                conn.execute("SELECT config_json FROM experiments").fetchone()[0]
            )
            registered["parent_trial"]["policy"] = policy
            registered["parent_trial"]["common"] = {"trial_seed": 17}
            conn.execute(
                "UPDATE experiments SET config_json = ?", (json.dumps(registered),)
            )
        source = f"""\
from harness.proposal_helpers import load_design_parent, write_candidate, write_strategy
boundary = load_design_parent({seed_hash!r})
boundary["z_sin"][1][1] -= 0.002
"""
        rejected_proposal = _tool_call(
            "run_python",
            code=source
            + f'write_candidate("candidate_0.json", boundary, parent_design_hashes=[{seed_hash!r}])\n',
            parent_design_hashes=[seed_hash],
            timeout=15,
        )
        parents_argument = f", parent_design_hashes=[{seed_hash!r}]"
        parent_inputs = {"parent_design_hashes": [seed_hash]}
    else:
        with sqlite3.connect(db) as conn:
            boundary = json.loads(
                conn.execute("SELECT params_json FROM candidates").fetchone()[0]
            )
        boundary["z_sin"][1][1] -= 0.002
        rejected_proposal = _tool_call(
            "write_candidate", filename="candidate_0.json", boundary=boundary
        )
        source = (
            "from harness.proposal_helpers import write_candidate, write_strategy\n"
            f"boundary = {boundary!r}\n"
        )
        parents_argument = ""
        parent_inputs = {}

    corrected_source = (
        source
        + f"write_strategy({family!r}, {markdown!r})\n"
        + f'write_candidate("candidate_0.json", boundary, operator_family={family!r}{parents_argument})\n'
    )
    if not qualified:
        # Match the sandbox's real output contract without needing bubblewrap.
        def synthetic_sandbox(code, _parents_dir, **options):
            assert code == corrected_source
            assert options["qualified_design_inputs"] is False
            return SandboxResult(
                candidates=[
                    CandidateBundle.of(boundary, {"source_file": "candidate_0.json"})
                ],
                strategy_files=[(f"{sha}.md", markdown)],
                operator_family_assignments={"candidate_0.json": sha},
                stdout_tail="",
            )

        monkeypatch.setattr(tools, "execute_sandboxed", synthetic_sandbox)

    rejected = tmp_path / "rejected.txt"
    corrected = tmp_path / "corrected.txt"
    rejected.write_text(
        rejected_proposal + _tool_call("done", reason="premature untagged completion"),
        encoding="utf-8",
    )
    corrected.write_text(
        _tool_call(
            "run_python",
            code=corrected_source,
            timeout=15,
            **parent_inputs,
        )
        + _tool_call("done", reason="corrected strategy admitted"),
        encoding="utf-8",
    )
    client = _TrialReplayClient(rejected, corrected, db, run_dir)
    config = GovernorConfig(
        problem="p1",
        db_path=db,
        experiment_id=1,
        run_dir=run_dir,
        decision_client=client,
        sleep_sec=0.0,
        workers=1,
        max_turns=2,
        qualified_design_inputs=qualified,
        allowed_field_periods=(3,) if qualified else None,
        strategy_archive=StrategyArchiveConfig(p1_search_policy=policy),
    )
    evaluated: list[int] = []

    def synthetic_physics(_config, conn, cycle_id, candidate_ids):
        assert cycle_id == 0 and len(candidate_ids) == 1
        raw = {
            "metrics": {
                "average_triangularity": -0.1,
                "iota_edge": 0.9,
                "max_elongation": 2.0,
                "aspect_ratio": 4.0,
            },
            "violations": {},
        }
        for candidate_id in candidate_ids:
            conn.execute(
                "UPDATE candidates SET status = 'done:synthetic' WHERE id = ?",
                (candidate_id,),
            )
            conn.execute(
                "INSERT INTO metrics (candidate_id, raw_json, feasibility, objective, is_feasible, objective_value) "
                "VALUES (?, ?, 0.0, 2.0, 1, -2.0)",
                (candidate_id, json.dumps(raw)),
            )
            evaluated.append(candidate_id)
        conn.commit()
        return "completed"

    monkeypatch.setattr(governor, "_await_cycle_evaluations", synthetic_physics)
    with closing(sqlite3.connect(db)) as conn:
        conn.row_factory = sqlite3.Row
        outcome = run_one_cycle(config, conn, get_problem_profile("p1"), 0, "fixture")
        assert outcome.eval_awaited and not outcome.stop.should_stop
    assert client.proposal_turns == 2, "the untagged proposal must leave a retry turn"
    with closing(sqlite3.connect(db)) as observer:
        observer.row_factory = sqlite3.Row
        strategy = observer.execute(
            "SELECT * FROM strategies WHERE sha = ?", (sha,)
        ).fetchone()
        candidate = observer.execute(
            "SELECT * FROM candidates WHERE cycle_id = 0"
        ).fetchone()
        cycle = observer.execute(
            "SELECT * FROM harness_cycles WHERE cycle_id = 0"
        ).fetchone()
        assert observer.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 2
        assert observer.execute("SELECT COUNT(*) FROM strategies").fetchone()[0] == 1
        registered = json.loads(
            observer.execute("SELECT config_json FROM experiments").fetchone()[0]
        )
    assert candidate["id"] in evaluated
    assert candidate["operator_family"] == sha
    assert candidate["status"] == "done:synthetic"
    if qualified:
        assert json.loads(candidate["lineage_parent_hashes_json"]) == [seed_hash]
    else:
        assert "parent_trial" not in registered
        assert "design_input_policy" not in registered
        assert registered["p1_search_policy"] == "candidate-ancestry"
    assert strategy["visits"] == strategy["feasible_count"] == 1
    assert strategy["reward_ema"] != 0.0
    assert cycle["eval_state"] == "completed" and cycle["attribution_completed"] == 1
    assert (
        cycle["candidate_count"] == cycle["inserted"] == cycle["evaluated_count"] == 1
    )
    assert cycle["error_type"] is None
    if policy == "candidate-no-surprise":
        assert client.guide_prompts == []
        assert strategy["surprise_ema"] in (None, 0.0)
    else:
        assert len(client.guide_prompts) == 10
        assert sum("Evidence:" in prompt for prompt in client.guide_prompts) == 5
        assert strategy["surprise_ema"] > 0.0
    receipts = list((run_dir / "qualified_proposals").glob("*.json"))
    if qualified:
        assert len(receipts) == 1
        receipt = json.loads(receipts[0].read_text())
        assert receipt["parent_inputs"] == [seed_hash]
        assert len(receipt["outputs"]) == 1
        assert receipt["outputs"][0]["operator_family"] == sha
    else:
        assert receipts == []
    session = json.loads((run_dir / "sessions" / "cycle_0000_session.json").read_text())
    assert session["done_reason"] == "corrected strategy admitted"
    assert len(session["candidates_written"]) == 1
