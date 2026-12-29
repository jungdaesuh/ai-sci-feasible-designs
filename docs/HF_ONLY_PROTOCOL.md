# Design inputs

Start a new trial from the **train** split of
[proxima-fusion/constellaration](https://huggingface.co/datasets/proxima-fusion/constellaration).
The revision and shard digests are pinned in
[`analysis/scripts/hf_source.py`](../analysis/scripts/hf_source.py).
For a continuation, provide the eligible parent run and the exact boundary
with an unbroken origin record. Exclude benchmark submissions and derivatives.

## Preparing a receipt

The trial input validator checks the source manifest, raw shard bindings,
frozen training partition, row coordinates, seed bytes and canonical design
hashes. Supply a receipt with `source_manifest_path` and
`train_partition.ordinals_path` resolved relative to the receipt. Older
receipts need an explicit path to the same pinned ordinal file. Moving
files does not relax the digest checks.

The data, manifest and partition files are external prerequisites. The
tests use synthetic fixtures. They cannot establish that a particular
live dataset or receipt is eligible.

## Independent trials

Use a fresh database and run directory for each arm. To rule out reuse,
check the complete prior database inventory on the host by canonical hash
before admitting any seed. The check covers only the inventory supplied.
Keep prior designs, results, private notes, submissions and credentials
out of the trial filesystem. Supply the isolated admission and its trusted
digest separately. Compare completed arms at equal solver-attempt budgets.
