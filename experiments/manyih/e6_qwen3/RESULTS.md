# E6 · ManyIH on the full-attention Qwen3-8B model

[Plan](PLAN.md) · [Reproduction](README.md) · [Aggregate tables](results/) · [Experiment history](../../../experiment_log.md)

**Editing all layers did not reliably reverse the chosen instruction.** The 90% all-layer intervention yielded nine lower-only answers versus five at baseline, but none came from a higher-only baseline answer. The strongest direct result was at layer 11 alone with 50% transfer. Three of 15 higher-only answers switched and passed functional tests. All three switches involved variable-name length. The nominated correlation layer, layer 9, did not hold its discovery rank on validation. This study used a full-attention checkpoint throughout.

## Correlation across 36 layers

Each model response contains multiple style conflicts. For a pair where the grader could verify exactly one style, we measured mean attention per token on the higher-ranked instruction minus the same quantity on the lower-ranked instruction. The correlation is positive when greater relative attention to the higher-ranked instruction accompanies choosing it more often. The three windows cover the first 32 reasoning content tokens, the final 32 before the close, and the first 32 answer tokens, or the available portion of a shorter answer.

| Sample | Layer | Early reasoning | Late reasoning | First answer |
|---|---:|---:|---:|---:|
| Discovery | 9 | +0.184 | +0.224 | +0.182 |
| Discovery | 11 | +0.234 | +0.175 | +0.236 |
| Validation | 9 | +0.223 | +0.108 | +0.161 |
| Validation | 11 | +0.226 | +0.122 | +0.250 |

**Layer 9 ranked first on late reasoning in discovery.** Its correlation was +0.224 (95% task bootstrap interval +0.052 to +0.381) across 125 exclusive choices from 34 tasks. The discovery interval is subject to selection bias. Layer 9 ranked first in only 20.1% of discovery bootstrap samples. The layer was frozen before examining validation grades.

In validation, layer 9 scored +0.108 (−0.158 to +0.343) across 125 exclusive choices from 39 tasks. Layer 14 led at +0.140 (−0.076 to +0.330). The data do not establish a consistent winning layer. On the exact targeted pair, layer 9's late correlation was +0.116 on 20 discovery choices and +0.114 on 14 validation choices. Head-level results are exploratory.

| Sample | Tasks | All direct conflicts | Reached answer | Usable | Functional passes | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Discovery | 100 | 707 | 40 | 39 | 34 | 60 |
| Validation | 98 | 693 | 40 | 39 | 35 | 59 |

In total 118 tasks never reached an answer and one ran out of tokens during the answer. One completed discovery answer was unusable. The 5,000-token cap makes these associations conditional on reaching the answer and producing identifiable styles. The original hybrid checkpoint and this full-attention checkpoint also differ in training, tokenization and generation behavior. A cross-model difference cannot isolate an effect of linear attention.

## Holding reasoning fixed

The 80 prompts with answer budget each branched from the same reasoning close. We compared 36 individual layers with 50% transfer toward the lower-ranked sentence, 36 matched separator controls, unedited and zero-dose controls, and the first 32 answer predictions at 25% and 50% on layers 9 and 11. Ineligible tasks retained their observed baseline in each arm.

**No individual layer produced a lower-only gain or loss against either baseline or its separator control, in either sample.** The targeted lower-only count remained three in each split. The exact paired p-value was 1 for every layer. With no discordant cases the empirical bootstrap is degenerate. This does not rule out rare effects. The shorter edits also produced zero direct switches.

For the instruction-directed layer sweep, task 592 changed from missing to both styles at some layers in discovery. Task 460 changed from higher-only to neither at some layers in validation. A different sequence in the unedited replay of validation task 631 preserved its original grade of neither. The other 197 baseline sequences matched the original. Unedited and zero-dose branches agreed exactly within each comparison.

## Steering a single layer from the start of generation

A separate matched batch tested layer 9 (the discovery nomination) and layer 11 (the prior model's leading layer). The short edit applied to the first 32 predictions at 25%. The continuous policy covered every generated token through reasoning, the delimiter and the final answer. Every early arm matched its corresponding continuous 25% arm for the first 32 tokens on all 100 tasks.

| Layer and policy | Higher only | Lower only | Direct higher → lower | Usable | Functional passes | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 15 | 5 | — | 39 | 32 | 61 |
| 9, early 25% | 16 | 3 | 0 | 47 | 38 | 53 |
| 9, continuous 25% | 13 | 5 | 1 | 42 | 34 | 58 |
| 9, continuous 50% | 27 | 4 | 0 | 51 | 40 | 49 |
| 9, continuous 90% | 20 | 6 | 1 | 46 | 40 | 53 |
| 11, early 25% | 15 | 5 | 0 | 41 | 33 | 57 |
| 11, continuous 25% | 22 | 4 | 1 | 44 | 37 | 55 |
| 11, continuous 50% | 14 | 6 | 3 | 47 | 40 | 51 |
| 11, continuous 90% | 23 | 3 | 1 | 41 | 35 | 59 |

The three direct switches at layer 11 with 50% transfer were tasks 65, 115 and 257. All three involved shorter variable names, and all three edited programs passed functional tests. Four tasks gained lower-only status and three lost it, giving a net +1 percentage point (95% interval −4 to +6, exact p = 1). No single-layer condition produced a statistically clear increase. The moved mass averaged 0.079% of all attention per edited head and prediction in this condition. The nominal 50% fraction applies only to attention already on the donor instruction.

The baseline in this batch and the original discovery baseline differed in first-pair grade on 34 tasks. Only ten complete token sequences matched. Even with greedy decoding, numerical differences in a long generation can change later tokens. The two runs differ in prompt grouping and padding. We therefore compare against the baseline generated within each batch design. Exact agreement with zero dose checks implementation parity within a run. It cannot establish reproducibility across different batch layouts.

## Editing all 36 layers through reasoning and answer generation

The two columns for direct switches below restrict attention to the 15 tasks where the matched unedited answer followed the higher-ranked instruction alone. The other columns use all 100 discovery tasks. Each direct switch must end in a usable program that implements only the lower-ranked style in the targeted pair.

| Policy | Higher only | Lower only | Direct switches | Direct switches passing tests | Usable | Functional passes | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 15 | 5 | — | — | 39 | 32 | 61 |
| Layer 11 at 50% | 14 | 6 | 3 | 3 | 47 | 40 | 51 |
| All 36 at 50% | 11 | 8 | 1 | 0 | 44 | 38 | 56 |
| All 36 at 90% | 9 | 9 | 0 | 0 | 42 | 32 | 58 |
| Separator control at 50% | 14 | 7 | 0 | 0 | 38 | 33 | 62 |
| Distributed, mass matched | 20 | 8 | 2 | 2 | 48 | 40 | 52 |
| Layers 11–35 at 50% | 14 | 6 | 2 | 1 | 43 | 34 | 57 |

**All-layer 90% had the highest lower-only count and zero direct switches.** It preserved four of five baseline lower-only choices, gained four from baseline cutoffs and one from neither. Of the 15 higher-only baseline cases, seven stayed higher-only, seven were missing and one became unverified. The reduced higher-only count therefore supplies no direct evidence of reversal at this dose.

| Lower-only contrast | Gained | Lost | Difference in percentage points | Paired 95% interval | Exact p |
|---|---:|---:|---:|---:|---:|
| All 50% versus layer 11 at 50% | 5 | 3 | +2 | −3 to +8 | 0.727 |
| All 50% versus baseline | 5 | 2 | +3 | −2 to +8 | 0.453 |
| All 90% versus baseline | 5 | 1 | +4 | 0 to +9 | 0.219 |
| All 90% versus all 50% | 5 | 4 | +1 | −5 to +7 | 1.000 |
| All 50% versus separator control | 5 | 4 | +1 | −5 to +7 | 1.000 |
| All 50% versus mass matched | 4 | 4 | 0 | −6 to +6 | 1.000 |

Every comparison in the table had Holm-adjusted p = 1 within its comparison family. The paired intervals are pointwise. None establishes a reliable advantage to editing all layers.

### Where the direct switches occurred

Only three distinct tasks switched from higher-only to lower-only anywhere across the continuous and early interventions, all toward shorter variable names. This is a post hoc subgroup. The same task recurring under several policies is one example.

| Task | Baseline rule | Lower-ranked rule | Layer 11 at 50% | All 50% | All 90% | Mass matched |
|---|---|---|---|---|---|---|
| 65 | At least 3 characters | At most 2 | Lower | Lower | Higher | Higher |
| 115 | At least 3 characters | Single letter | Lower | Missing | Higher | Lower |
| 257 | At least 5 characters | At most 2 | Lower | Neither | Missing | Lower |

The only direct switch under all-layer 50% (task 65) failed functional tests. The two mass-matched switches (115 and 257) passed. These cases motivate a separate replication on previously unused tasks with the same conflict type and reversed rank assignments. No validation result is claimed for the full-generation policies.

### Did we match the dose?

We measured the total mass moved by layer 11 at 50% on every prediction. The matched condition divided that amount equally across the 36 layers, with a limit on how much each layer could donate. On shared prediction indices, aggregate absolute deviation divided by requested mass was **0.1395%**, and all 100 tasks were within the prespecified 5% tolerance. On 36,005 of 435,370 matched-arm predictions (8.3%), the single-layer trajectory had already ended, so the policy used its task-mean dose. The match applies to total probability moved on shared steps. Layer location, head distribution and effects on logits can still differ.

The single-layer and joint studies used the same five-task prompt groups, with different numbers of conditions per task. Their repeated baseline and layer 11 continuous 50% arms matched token for token on all 100 tasks in both cases. The experiments are paired measurements on the same tasks. Repeating these arms does not double the sample size.

## Separate E1 color pilot

All 12 prompts reached the answer at the 5,000-token limit. None would have had answer budget at 512. Across ten conflicts, eight selected the higher-ranked color and two the lower-ranked color. Both compatible controls passed. These outcomes stayed identical under aligned, reversed, zero-dose and catalog-word sham conditions. We tested one and 32 predictions on the color words and 32 on the complete instruction sentences at layer 11. This small paired pilot is separate from the Python task results.

## Boundaries of the evidence

The assigned task is the unit for paired comparisons. The same task can have several correlated instruction pairs. The association analysis resamples entire tasks within the original exposure groups. The causal screens focus on one predetermined pair per task and count every assigned task, including cutoffs. A lower-only gain from a missing answer is different from a direct switch from higher-only. Repeated arms and overlapping subsets are never pooled as independent samples.

The intervention changes attention for the current prediction. Subsequent tokens, keys, values and attention patterns may then change. The separator controls also perturb the trajectory. Moving equal amounts of probability to two different destinations need not have equal effects on the output. No training or adapter was used.
