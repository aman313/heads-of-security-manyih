# Preliminary synthetic instruction-hierarchy results

These are one-seed, four-tier GPT-OSS-20B feasibility experiments, not
ManyIH-Bench or a demonstrated security defense. See
[the summary](preliminary_summary.json) for controls and limitations.

## Archived artifacts

- [preliminary-v2](artifacts/preliminary-v2/report.json): LR 0.1 training and
  evaluation on held-out families 0–15.
- [preliminary-v3-low-lr](artifacts/preliminary-v3-low-lr/report.json): LR 0.01
  training and evaluation of both checkpoints on fresh families 16–31.

Each directory contains the unchanged Modal report, raw response files with
scores and alignment metadata, training traces, and a gate-only checkpoint.
The two checkpoints are approximately 349 KB each; no base-model weights,
credentials, or model caches are included. Original local run files are preserved
under ignored `runs/modal/`.

## Regrade without a GPU

From the repository root, using only Python's standard library:

```bash
python3 -m experiments.manyih.regrade
python3 -m unittest experiments.manyih.test_pilot experiments.manyih.test_adapter
```

The checker regenerates the deterministic evaluation records from each report's
seed and family range, rejects duplicate response IDs, and compares all evaluator
metrics against both raw-file scores and report summaries for all 17 arms. It
also verifies the gate checkpoints' SHA-256 hashes. It exits nonzero on any
mismatch. This checks the published observations, not whether rerunning GPU
training is bit-exact across hardware or library versions.

To rerun GPU experiments, use the pinned model revision and Modal commands in the
root README. The reports record the exact run configuration and software
versions. The high-rate checkpoint evaluated in the second run is the first
run's checkpoint, not a third training run.
