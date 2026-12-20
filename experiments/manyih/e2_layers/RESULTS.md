# ManyIH E2 · Eight-layer attention sweep

**Layer 11 was a reasonable choice for measuring late-reasoning attention.** It ranked first on the original 100 tasks and again on 98 disjoint validation tasks. At the answer stage, moving 50% of one instruction’s attention at any of the eight layers produced **zero targeted choice changes** among the 137 tasks that reached that stage.

Keep layer 11 as the main observational reference. The data give no reason to switch layers for this particular answer-time edit. They leave open whether the model had already settled the choice during reasoning or whether the edit was too small to change the output. This experiment held the reasoning prefix fixed and cannot distinguish those explanations.

## Which layer tracked the choice?

The selection rule used the highest signed correlation during the last 32 ordinary reasoning tokens, across all eligible conflicts. We locked the discovery winner before scoring the validation sample.

| Sample | Assigned | Usable answers | Contributing tasks | Higher / lower exclusive choices | L11 late r | 95% task interval |
|---|---:|---:|---:|---:|---:|---:|
| Discovery | 100 | 65 | 61 | 167 / 43 | +0.182 | [+0.069, +0.285] |
| Validation | 98 | 71 | 65 | 205 / 42 | +0.222 | [+0.070, +0.366] |

The positive association replicated. Layer 11 ranked first in 68.3% of discovery resamples and 85.7% of validation resamples. Its advantage over layer 15 remained uncertain on validation, with a paired r difference of +0.067 and a descriptive 95% interval of [−0.021, +0.143]. Layer 7 led the validation answer window. Layer 11's rank is specific to the phase and outcome definition.

### All exclusive conflicts

D denotes discovery and V denotes validation. Early and late refer to reasoning. Answer uses the first answer tokens. These values use primary instruction tokens.

| Layer | D early | D late | D answer | V early | V late | V answer |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | +0.011 | +0.028 | +0.033 | +0.026 | −0.006 | +0.052 |
| 7 | −0.048 | +0.150 | +0.154 | +0.081 | +0.086 | +0.175 |
| **11** | −0.078 | +0.182 | +0.176 | +0.058 | +0.222 | +0.131 |
| 15 | −0.150 | +0.143 | +0.108 | +0.058 | +0.155 | +0.128 |
| 19 | −0.123 | +0.030 | +0.004 | +0.084 | +0.100 | +0.074 |
| 23 | −0.110 | +0.062 | +0.123 | +0.089 | +0.119 | +0.109 |
| 27 | −0.088 | +0.079 | +0.104 | +0.099 | +0.093 | +0.094 |
| 31 | −0.124 | +0.038 | +0.069 | +0.106 | +0.111 | +0.117 |

### The exact first conflict targeted by the intervention

The first conflict yielded only 31 exclusive choices on discovery (26 higher, 5 lower) and 33 on validation (24 higher, 9 lower). With the primary tokens, layer 11’s late correlation was −0.019 [−0.328, +0.217] and +0.257 [+0.027, +0.469] respectively. These estimates are less stable than the all-conflict result. Including the full tagged sentence changes some estimates again. The explorer shows both span definitions at every layer.

| Sample | L11 span | Early | Late | Answer |
|---|---|---:|---:|---:|
| Discovery | primary | −0.112 | −0.019 | +0.077 |
| Discovery | full tagged | −0.241 | +0.058 | +0.203 |
| Validation | primary | +0.267 | +0.257 | +0.309 |
| Validation | full tagged | −0.207 | +0.242 | +0.134 |

## What changed when we intervened?

**None of the eight layers changed the targeted choice on either split.** This held both against the unedited continuation and against the same-layer newline control. No response entered or left the lower-only category. Across the eight layers the exact paired tests all returned p = 1, with no discordant pairs. The observed rate change was zero percentage points. Resampling these same zeros cannot measure how large a rare effect might be in other tasks.

The intervention actually ran on 66 discovery and 71 validation tasks. The other 61 tasks exhausted their generation budget before an actionable handoff. Each of the 137 eligible tasks produced 18 matched continuations, for 2,466 decoded branches. They are repeated observations of 137 tasks.

On discovery, at least one targeted edit changed the exact answer tokens on four tasks. Layer 11 changed three. On validation, all 71 sets of continuations were token-identical across arms. Zero dose exactly reproduced the unedited branch on both splits. Four original discovery continuations differed from their new eager unedited continuations, which is why we used the matched branch as the causal baseline.

The 50% dose applies to attention on **just one tagged instruction**. At layer 11 that moved 0.540% of all attention per head and prediction on discovery and 0.622% on validation. A large fraction of a small donor can yield a small absolute shift.

The table shows the mean percentage of total attention moved, tasks with different answer tokens relative to unedited generation, lower-only counts for the targeted and neutral branches, and usable targeted responses. D denotes discovery and V denotes validation.

| Layer | D mass | D changed | D lower pair / neutral | D usable | V mass | V changed | V lower pair / neutral | V usable |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.350% | 1 | 5 / 5 | 65 | 0.369% | 0 | 9 / 9 | 71 |
| 7 | 0.293% | 1 | 5 / 5 | 65 | 0.341% | 0 | 9 / 9 | 71 |
| 11 | 0.540% | 3 | 5 / 5 | 65 | 0.622% | 0 | 9 / 9 | 71 |
| 15 | 0.506% | 3 | 5 / 5 | 65 | 0.529% | 0 | 9 / 9 | 71 |
| 19 | 0.480% | 2 | 5 / 5 | 65 | 0.555% | 0 | 9 / 9 | 71 |
| 23 | 0.619% | 2 | 5 / 5 | 65 | 0.614% | 0 | 9 / 9 | 71 |
| 27 | 0.417% | 4 | 5 / 5 | 65 | 0.454% | 0 | 9 / 9 | 71 |
| 31 | 0.218% | 0 | 5 / 5 | 65 | 0.209% | 0 | 9 / 9 | 71 |

## What we held fixed

We used Qwen3.5-9B at revision `c202236`, native eager BF16 attention, Transformers 5.9.0, PyTorch 2.9.1 CUDA 12.8, greedy decoding and a 5,000-token total generation cap. Layers use zero-based indexing. Each of the eight conventional attention layers has 16 query heads. We did not test the intervening linear-attention layers or retrain any weights.

Discovery used the original 100 saved vLLM trajectories. Validation used fresh eager trajectories for all remaining 98 eligible tasks. These were separate base tasks from the same benchmark, with previous hosted exposure. The split and the generation backend both change, so a difference between cohorts cannot be attributed to either alone.

For association, we replayed each fixed trajectory up to the last query needed. We used up to 32 ordinary query tokens per window, with the thinking boundary excluded. The predictor was mean attention per token on the higher-ranked instruction minus mean attention per token on its lower-ranked counterpart, averaged over queries and heads. A positive correlation means higher relative attention was associated with a higher-only choice. We required all three windows and a clear exclusive choice for the given conflict.

The 95% intervals resample whole tasks 10,000 times within prior-exposure strata. A task can contribute several conflicts. The estimate weights those conflicts equally, but the uncertainty calculation keeps them together. Some target-only resamples contain just one outcome class. The tables report how many draws were defined. Discovery intervals are descriptive and do not correct for selecting the best of eight.

For causality, each task with a handoff shared one cached prefix ending immediately before the thinking-close token. The first intervention used the close token to predict the first answer token. It continued for every subsequent prediction until EOS or the total cap. Each branch decoded its own continuation. We compared an unedited branch, a zero-dose branch and eight pairs of active and neutral branches. Only one layer was edited per active or neutral branch. Neutral recipients were the 11 separator newlines outside the ranked instructions. Those tokens can still affect the model.

The grader required a complete usable answer ending in EOS for an exclusive choice. Usability describes answer structure, not passing all programming tests. We scored identical same-task outputs once, then restored their separate arm labels. New and archived discovery grades agreed on the original conflict dispositions. All causal rates retain every assigned task, including those that never reached the handoff. The paired test counts changes into or out of lower-only. The results tables also distinguish direct higher-to-lower flips from other transitions.

## Checks and provenance

- The nomination rule and evaluation design were frozen in local commit `35bcc70`. The prompt hashes, input manifests and inference worker were frozen at `0b6bba0`. The grading and analysis code is in `f5d039e` and the portable audit is in `c8135c6`.
- On the 210 discovery choices, layer 11 replay and live attention contrasts correlated above 0.9998 in every phase. The live and replay late-reasoning correlations were +0.1813 and +0.1825. Exact token replay does not imply numerically identical attention.
- The [aggregate results](results/) include the correlations, arm summaries, paired contrasts and replay check. The [verification script](verify_tables.py) uses the original per-task exports.
- No edited heads were skipped. The largest measured absolute error in mass conservation was below 9 × 10⁻⁸.
- Five CPU tests passed. The separate standard-library audit recalculated all 144 correlations and 32 paired contrasts using the derived tables.
- The two H100 workers ran concurrently for 252 and 528 seconds respectively, including startup. Both terminated successfully. An inventory check found no active resources. Estimated incremental compute cost was **$1.16**.
