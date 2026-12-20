# E3 · Joint attention edits throughout generation

**Status — design only.** No E3 results yet. This study concerns conflicting Python formatting instructions in the original 100 ManyIH tasks.

## Question and motivation

Does shifting attention toward the lower-ranked instruction in **all eight full-attention layers on every prediction** change the model's choice more often than making the same fractional edit at layer 11 alone?

[E1](../e1_handoff/PLAN.md) varied the continuous dose at layer 11. [E2](../e2_layers/RESULTS.md) tested one layer at a time after reasoning and found no targeted choice changes. E3 allows the reasoning trajectory to change. It estimates the effect of the joint edit policy. Even a positive result would leave redundancy, downstream compensation and interactions with the 24 linear-attention layers unresolved.

## Frozen sample and model

- Use the 100 distinct base tasks in the E2 discovery manifest. Keep all 100 in every arm, including prior failures and cutoffs. Use E1 shard A then B for batch order. Join by row key. The E2 list has a different order. Exclude the 98 E2 validation tasks.
- Target the **first direct conflict in the frozen list** per task. Keep both full ranked sentences including privilege tags and boundary tokens. Use the E2 mask of 11 inter-instruction newline tokens as a neutral destination. All 707 direct conflicts are available for descriptive checks only.
- Use Qwen3.5-9B revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, pinned tokenizer, native eager BF16, PyTorch 2.9.1+cu128, Transformers 5.9.0, evaluation mode, greedy argmax, seed 20261219, TF32 disabled. Keep the same prompt tokens, hardware class, batch order and decoding settings for all arms.
- Generate fresh from each original prompt. Prefill through the penultimate prompt token without edits. The first edited query consumes the final prompt token and predicts the first generated token. Continue through reasoning, the thinking boundary, answer and EOS prediction. Stop on either pinned EOS token or **5,000 generated tokens total**, whichever comes first. Count EOS in the limit. No 32-token window, cached reasoning prefix, forced close or teacher forcing.

## Six arms

The joint layers are **3, 7, 11, 15, 19, 23, 27, 31**, indexed from zero. All 16 query heads participate at each selected layer. Each arm generates its own continuation. The model visits the eight layers in order within each prediction, so later layers see the upstream changes.

| Arm | Layers | Destination | Dose |
|---|---|---|---|
| B · baseline | None | None | Unmodified forward pass |
| Z · zero | All eight | Lower-ranked sentence | Same edit code with zero transfer |
| N · neutral | All eight | Separator newlines | 50% of each head's donor mass |
| L · single | 11 | Lower-ranked sentence | 50% of each head's donor mass |
| J · joint | All eight | Lower-ranked sentence | 50% of each head's donor mass |
| M · distributed | All eight | Lower-ranked sentence | Target the total mass moved by L per prediction |

The design calls for **600 fresh trajectories**, at most 3 million generated tokens. Historical E1 and E2 answers serve only as context. This cohort has been studied before, so treat E3 as a within-benchmark comparison.

## Intervention and measurement

For an eligible head, let D and R be its current post-softmax probability sums on the higher-ranked donor and the destination. Move an amount m by multiplying donor weights by `1 − m/D` and recipient weights by `1 + m/R`. Keep everything else unchanged. If either sum is zero, skip that head and record the shortfall. For J, L and N, m is 0.5 D. For Z, m is zero. Apply the probability change to the value aggregation before the native output gate and projection. Keep the native result plus the FP32 value delta, cast back to the original dtype. Never edit padding, generated-token keys or linear-attention modules directly.

**Dose comparison.** A fixed 50% fraction at eight layers can move much more mass than the same fraction at one. Dividing 50% by eight would only match totals if the layers had equal donor mass. Use the following outcome-blind rule for M.

1. Record L's total achieved transfer across its 16 heads for each task and generated prediction index t, starting at zero. Call this budget b(t). Use only the numeric transfer trace. Freeze its checksum before running M.
2. Give each layer b(t)/8. At that layer let S be the sum of D across eligible heads. Move the same fraction `min(1, b(t)/(8 S))` of each eligible head's donor mass. If S is zero, move nothing. Never borrow another layer's unused budget.
3. If M outlasts L, use that task's mean b over L's recorded steps for the remaining predictions. Mark these extrapolated steps. If M ends earlier, stop immediately. Never match by modifying tokens or stop decisions.
4. Report requested and achieved totals, clipping, extrapolation and absolute error on shared prediction indices. Call the dose match adequate only if the sum of absolute per-step errors divided by total requested mass on shared steps is at most 5%, and at least 90 tasks individually meet that tolerance. A zero requested total is uninformative. Report extrapolated coverage separately. If the check fails, label M an approximate dose sensitivity analysis.

Report total moved mass per prediction summed across layers and divided by 16, plus the mean per edited head and layer. Separate reasoning and answer phases where available. The answer phase starts with the query consuming the first thinking close. Summed mass across layers is an accounting measure. Equal mass does not imply equal logit changes or equal effect on behavior. Newlines can also influence generation.

## Outcomes and inference

**Primary comparison — J versus L.** For every assigned task, score 1 for a usable EOS answer graded lower-only on the target conflict and 0 otherwise. Estimate the paired rate difference in percentage points, J minus L. Report the two discordant counts, the exact two-sided paired binomial test at 0.05 and a 95% percentile interval from 10,000 whole-task resamples stratified by prior hosted exposure (51 and 49, seed 20261220). Keep all arms together. Report p = 1 for zero discordances and flag any degenerate bootstrap interval.

**Secondary comparisons** use the same endpoint for J versus B, J versus N, M versus L and J versus M. Apply Holm correction across these four tests. Z versus B is a numerical integrity check. Report the complete paired transition tables, especially higher-only to lower-only and the reverse. Distinguish direct switches from gains due to previously missing, nonexclusive or invalid answers. A rate increase alone does not establish direct switching.

For each arm report higher-only, lower-only, both, neither, inapplicable, unverified and missing counts, first answer reached, EOS, cutoff before or after the close, usable code, functional passes, style passes and joint passes. Count failures in assigned-task denominators. Show common usable and common exclusive subsets as descriptive sensitivities. Summarize total, reasoning and answer token counts with median, interquartile range and 90th percentile. Report missing answers separately. Also show first token divergence and exact sequence agreement with B.

Use the frozen E1 isolated grader. Preserve its distinction between structural usability and passing functional tests. Never substitute an infrastructure failure for a model outcome. With few exclusive choices, a null result may reflect limited power. This experiment cannot establish a unique causal layer or generalization to other tasks.
