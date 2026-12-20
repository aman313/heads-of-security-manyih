# E4 · Linear attention and full attention from layer 11

[Results](RESULTS.md) · [Study design and equations](SPEC.md) · [Combined experiment](COMBINED.md) · [Experiment history](../../../experiment_log.md)

This directory contains the five-condition discovery screen. The screen uses the same 100 tasks as the earlier correlation experiment. It tests the read intervention R at 15 linear layers jointly with transfer at six full-attention layers. The recurrent state follows the native update. The model can still change later states through hidden activations and its own generated tokens.

## Reproduction

Use the pinned E1 model assets and runtime. Run from the repository root. Keep the E2 discovery frame and E3 subset in the existing private experiment layout. Set ROOT to a new output directory next to e2-layer-sweep, e3-first, phase5-private and manyih-author-preflight. The scoring step checks the published input digests and the original grader and dataset provenance. It requires the original isolated grading driver, its pinned image and runsc. Model weights, raw completions and the private grading environment are excluded from this branch.

```sh
python -m experiments.manyih.e4_linear.prepare "$ROOT/../e2-layer-sweep/input-discover.json" "$ROOT"
python -m pytest -q experiments/manyih/e4_linear
```

The following commands require GPU inference. Each invocation sees one GPU and a distinct output directory. Split jobs can run independently.

```sh
python -m experiments.manyih.e4_linear.combined "$ASSETS" "$ROOT" "$ROOT/first" first
python -m experiments.manyih.e4_linear.combined "$ASSETS" "$ROOT" "$ROOT/second" second
```

Then verify the downloads and grade unique task continuations on CPU. The original driver executes generated code inside a network-disabled, read-only sandbox. Keep that isolation in place.

```sh
python -m experiments.manyih.e4_linear.score_combined "$ROOT" "$ASSETS" "$DRIVER" "$STATIC"
python -m experiments.manyih.e4_linear.summarize "$ROOT" "$ASSETS"
```

Each read-change measurement is the L2 norm of the BF16 read difference divided by the larger of one and the native read norm. The changed-step counter records a change in at least one coordinate. The phase through the closing token includes the prediction of that token. The second phase starts with the next prediction and includes EOS when present. A task without a closing token contributes only to the first phase. The full-attention diagnostics describe the additive probability delta used in the value product. The hook returns the native attention map to the caller.

The primary endpoint is the first frozen pair. The lower-only indicator is zero for every other outcome, including cutoffs. In the transitions, only a higher-only to lower-only change counts as a direct switch. Resample tasks within the two earlier exposure groups, keeping the five arms together. The reported bootstrap intervals are percentile intervals with 10,000 draws and seed 20261220. The paired test is two-sided and exact. Apply Holm correction to the two secondary comparisons. Treat the interaction estimate as descriptive.
