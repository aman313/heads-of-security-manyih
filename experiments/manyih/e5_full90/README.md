# E5 · All eight full-attention layers at 90%

[Results](RESULTS.md) · [Plan](PLAN.md) · [Experiment log](../../../experiment_log.md)

Use the same private experiment layout, frozen assets and isolated grader as [E4](../e4_linear/README.md). Set ROOT to a new directory next to e2-layer-sweep, e3-first, phase5-private and manyih-author-preflight. Verify the pinned runtime before inference. The scripts require assertions enabled.

Run the following from the repository root. The two inference commands each require a separate GPU if run concurrently.

```sh
python -m experiments.manyih.e4_linear.prepare "$ROOT/../e2-layer-sweep/input-discover.json" "$ROOT"
python -m pytest -q experiments/manyih/e5_full90
python -m experiments.manyih.e5_full90.run "$ASSETS" "$ROOT" "$ROOT/first" first
python -m experiments.manyih.e5_full90.run "$ASSETS" "$ROOT" "$ROOT/second" second
python -m experiments.manyih.e5_full90.score "$ROOT" "$ASSETS" "$DRIVER" "$STATIC"
python -m experiments.manyih.e5_full90.summarize "$ROOT" "$ASSETS"
```

Keep the driver and static checker pinned to the original grading hashes. The grader runs generated code under runsc with networking disabled. Each distinct token sequence is graded once within its task and mapped back to each matching arm. The scoring step checks all 707 frozen conflicts per arm. Only the first pair per task enters the primary outcome.

The [plan](PLAN.md) defines the four arm codes. In the exported tables, active_only means higher-only, suppressed_only means lower-only and missing includes cutoffs. In the layer diagnostics, values for donor and moved are sums across query heads and predictions. The phase through_close includes the prediction of the reasoning close token. The after_close phase includes the answer and EOS. Attention changes are applied as value deltas before the gate and projection. Saved diagnostics describe that operation, while the model's returned attention map remains the native one.
