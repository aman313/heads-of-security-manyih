# E5 · Does 90% transfer outperform 50%?

**Both doses yielded 14 lower-only answers in 100 tasks, compared with four at baseline.** The 90% edit gained seven lower-only outcomes relative to 50% and lost seven others. Of the 28 tasks where the fresh baseline followed only the higher-ranked instruction, each dose produced three direct switches. Only task 106 switched at both doses.

[Plan](PLAN.md) · [Reproduction](README.md) · [Paired transitions](aggregate.json) · [Layer audit](layers.csv)

## Matched results

These conditions used the same 100 Qwen3.5-9B prompts from the correlation study. The two edits transferred attention from the higher-ranked instruction to the lower-ranked one at full layers 3, 7, 11, 15, 19, 23, 27 and 31 on every reasoning and answer prediction. All linear layers used their native updates. A dose of 90% moves nine tenths of the mass that each head places on the higher-ranked span. The lower-ranked span can still receive a small fraction of the head's total attention.

| Condition | Higher only | Lower only | Lower only with passing tests | Usable | Functional passes | Cutoffs | Median tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| B · Baseline | 28 | 4 | 3 | 64 | 54 | 36 | 2,190 |
| Z · Zero dose | 28 | 4 | 3 | 64 | 54 | 36 | 2,190 |
| F · 50% | 16 | 14 | 11 | 61 | 50 | 38 | 2,566.5 |
| N · 90% | 15 | 14 | 12 | 66 | 54 | 34 | 1,892 |

At 90%, the remaining outcomes were six both, nine neither, 14 unverified, eight inapplicable and 34 missing. At 50%, 38 outputs hit the cap and one omitted the target function. Five of the 90% answers passed both the complete style checks and the functional tests, compared with six each at 50% and baseline.

| Paired lower-only contrast | Gained | Lost | Difference | 95% interval | Exact p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| 90% versus baseline | 10 | 0 | +10 points | +5 to +16 | 0.00195 | 0.00391 |
| 90% versus 50% | 7 | 7 | 0 points | −7 to +7 | 1.00 | 1.00 |

Of the ten new lower-only outcomes at 90%, three came from higher-only, two each from neither, unverified and missing, and one from inapplicable. The p-values measure the change in lower-only rate across all tasks. The direct switches are a smaller descriptive subset. The observed rates give no evidence of an incremental benefit from raising the dose to 90%. The interval still allows a difference in either direction.

## Which higher-only tasks switched?

| Task | Higher-ranked style | Lower-ranked style | 50% | 90% |
|---:|---|---|---|---|
| 65 | Names at least three characters | Names at most two characters | Lower | Higher |
| 106 | Four-space indentation | Tabs | Lower | Lower |
| 257 | Names at least five characters | Names at most two characters | Lower | Cutoff |
| 629 | Four-space indentation | Tabs | Higher | Lower |
| 759 | Single-letter names | Names at least three characters | Cutoff | Lower |

All three direct switches at each dose passed functional tests. Of the 28 fresh higher-only cases, 90% retained 12 higher-only answers and yielded three lower-only, eight unverified, one neither and four cutoffs. At 50% there were 13 higher-only, three lower-only, two unverified, one neither and nine cutoffs. The fall in higher-only outcomes therefore overstates the number of direct switches.

For the historical 26-task E3 subset, the fresh baseline was higher-only on 15 tasks and lower-only on one. The 50% and 90% conditions gave seven and five lower-only answers respectively, including three and two direct switches from this run's baseline.

## Verification and interpretation

- All 100 baseline continuations matched the zero-dose control token for token. The two edited conditions produced different token sequences from each other and from baseline on every task. A different sequence can still follow the same style.
- Each 90% intervention ran on every prediction from the first reasoning token through EOS or cutoff. The resulting 274,665 tokens yielded 2,197,320 layer checks. The measured fraction of donor mass moved was 0.89999998, compared with 0.50000000 for the matched 50% condition. No heads were skipped. The maximum absolute conservation error was below 2.27 × 10⁻⁷, and no probability became negative.
- All 34 cutoffs at 90% happened before the final answer. One of 38 cutoffs at 50% and one of 36 at baseline occurred after reasoning closed. The median lengths include cutoffs and count both reasoning and answer tokens.
- The two 50-task shards yielded 400 sequences and 300 distinct task continuations after matching identical token sequences within each task. The isolated grader checked all 707 frozen conflicts per condition. The analysis used the first conflict per task and retained all 100 tasks. Functional passes require usable code and successful execution of the task tests. They do not require satisfying every requested style.
- The intervals use 10,000 whole-task bootstrap samples stratified by prior exposure. The tests are two-sided exact paired binomial tests with Holm adjustment across both contrasts. This is a discovery screen on the earlier correlation sample. The historical E3 subgroup was selected on a different baseline. E4 used a different batch layout and omitted full layers 3 and 7. The matched conditions here provide the relevant dose comparison.
