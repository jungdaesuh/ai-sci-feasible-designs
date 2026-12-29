# Research harness

The governor coordinates a design search. It reads the experiment from
SQLite, selects parents, and gives each proposal agent a separate staging
directory. It validates the returned boundaries and strategy tags, queues
candidates, and records worker measurements or failures. Each new cycle
uses the resulting evidence.

## Install and check

Use a checkout with Python 3.10 or later and SQLite with FTS5. From the
repository root, run the following offline tests after installation.

```sh
python -m pip install -e '.[test,optimization,datasets]'
AI_SCIENTIST_ALLOW_PHYSICS_MOCKS=1 python -m pytest -q tests/harness/test_conductor.py tests/test_p1_model_broker.py tests/test_p1_trial_inputs.py
```

For evaluation, geometry and full worker tests, also install compatible
ConStellaration and VMEC++ packages in the executing environment. Run
`AI_SCIENTIST_PHYSICS_BACKEND=real python -m pytest -q tests/harness tests/test_p3_worker.py`
with live smoke flags unset to exercise the package interfaces offline.
Proposal execution requires Bubblewrap with user namespaces on Linux or
Seatbelt on macOS. Use a source checkout for running trials that record
a Git revision.

## Search and comparison

For new P1 experiments the default policy is `candidate-ancestry`. Parents
are measured designs. Bayesian surprise measures a change in the guide's
dominant feasibility estimate after it sees the evidence. The exploration
step discounts strategies with more direct children. A strategy's score
does not establish that it improves future designs. The saved policy
controls restarts.

Use `python -m scripts.p1_parent_trial prepare --help` to inspect preparation
options. Set `--parallel-lineages-k 4` for four proposal tracks. The
`candidate-ancestry-physics` comparison ranks exploration by physical
evidence. Recorded alternative plans describe choices the agent could
have made. Check the parent actually used and the evaluation record
before interpreting a comparison. Missing required evidence censors it.

## Isolation and recovery

Follow the [design input protocol](../HF_ONLY_PROTOCOL.md). The Linux
proposal sandbox exposes the host root read-only. For an isolated trial,
run the entire case inside a separate environment containing only approved
files. Keep authentication and transcript storage on the host. Mount only
the model broker's socket directory into that environment. The broker
requires matching model and reasoning settings and limits concurrent calls,
request count and transcript bytes. An accepted request without a response
counts against the budget after restart.

Before opening an older database, stop writers and make a consistent SQLite
backup. Initialization adds tables and columns and backfills signed objectives.
Check the experiment identity, policy and pending claims after reopening.
If recovery is needed, stop the workers and restore the backup with the matching
code revision. Use `python -m scripts.harness_status RUN_DIR` to inspect a run.
