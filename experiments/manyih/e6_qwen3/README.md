# E6 · Full-attention replication

[Results](RESULTS.md) · [Protocol](PLAN.md) · [Tables](results/) · [Experiment log](../../../experiment_log.md)

Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218`, has 36 full-attention layers. The study uses the unadapted checkpoint without a LoRA. It covers the two previously frozen ManyIH samples and a separate E1 color pilot. The recurrent-state intervention in E4 is inapplicable.

## Table guide

- `correlations.csv` includes all 36 layers for three windows, two samples and three scopes. The primary scope uses all exclusive conflicts. The target scope restricts the analysis to the first conflict. The target_full scope additionally includes the tags. The early window excludes the two emitted opener tokens. The raw-window file retains them for comparison. Head-level estimates are exploratory.
- `summary.csv` counts tasks within each arm. A functional pass requires a structurally usable program ending in EOS and passing its tests. The direct column counts higher-only to lower-only switches against that stage's own B. Missing includes invalid outputs and cutoffs. Mean mass is the fraction of all attention moved per edited head and prediction.
- `effects.csv` uses the arm minus its named control. Each row has 10,000 stratified paired task bootstrap draws and a two-sided exact binomial test on discordant tasks. Holm adjustment is within each sample, stage and family column. The preselected validation comparison uses the nominal exact test. The intervals are pointwise. See `transitions.csv` for complete first-pair changes. In the grader labels, active_only means higher-only and suppressed_only means lower-only.
- B is native, Z is the zero-dose implementation check. A numeric layer suffix is zero-based. The fixed arms use one layer against a shared reasoning prefix, with pair and neutral denoting destination. Late and early edits last up to 32 predictions. L arms run continuously at a single layer, J arms at all layers. From11 covers 11–35. Matched uses the original layer 11 per-step transfer trace, and neutral in the joint stage targets the list separators. The pilot uses its own strict JSON score.

## Reproduction

Use Python 3.12, Transformers 5.9.0, PyTorch 2.9.1+cu128 for GPU execution, a BF16-capable 80 GB H100 for each shard, and the pinned tokenizer and model hashes in [assets.json](assets.json). The raw prompts, generated answers, private output directories and isolated grading environment are excluded from Git. Use a new ROOT next to the private E2 directory, ManyIH dataset and phase 5 provenance bundle. Keep the original network-disabled runsc grading environment and hash-verified driver from E4.

From the repository root, run `python -m pytest -q experiments/manyih/e6_qwen3` and `python -m experiments.manyih.e6_qwen3.prepare "$ROOT" "$Q35_ASSETS" "$Q3_ASSETS"` with both local tokenizer directories. Verify the regenerated input hashes against [inputs.json](inputs.json).

For each GPU stage use its own new output folder and the two suffixes 0 and 1. The baseline and replication stages use `engine`. The remaining stages use `intervene`. Pass the verified asset directory followed by a private input directory containing input-SHARD.json, a new output path ROOT/STAGE/SHARD and the shard name. Before each intervention stage use `python -m experiments.manyih.e6_qwen3.design "$ROOT" "$STAGE" "$SPLIT"` and supply its STAGE-SHARD.json as plan.json in the corresponding input directory. The single stage must finish before the joint plan is built.

| Stage | Split | Example shard | Module |
|---|---|---|---|
| baseline | discover | discover0 | engine |
| replication | valid | valid0 | engine |
| fixedD | discover | discover0 | intervene |
| fixedV | valid | valid0 | intervene |
| single | discover | discover0 | intervene |
| joint | discover | discover0 | intervene |

Run the following on CPU for each stage. Use only the verified grading driver. Freeze the discovery nomination before scoring replication. After each fixed stage, rerun the corresponding association analysis with the optional final argument `aligned` to remove the generated opener and newline from the early window. The late window and nomination remain unchanged.

```sh
python -m experiments.manyih.e6_qwen3.grade "$ROOT" "$Q3_ASSETS" "$DRIVER" "$STATIC" "$STAGE" "$SPLIT"
python -m experiments.manyih.e6_qwen3.report "$ROOT" "$STAGE" "$SPLIT"
# Only for baseline and replication
python -m experiments.manyih.e6_qwen3.associate "$ROOT" "$STAGE" "$SPLIT"
```

The separate pilot uses one GPU with `python -m experiments.manyih.e6_qwen3.pilot "$Q3_ASSETS" "$ROOT" "$ROOT/pilot/discover0"` after creating ROOT/pilot. Verify the results with `python -m experiments.manyih.e6_qwen3.pilot_report "$ROOT" "$Q3_ASSETS"`. Do not execute generated programs on the host.
