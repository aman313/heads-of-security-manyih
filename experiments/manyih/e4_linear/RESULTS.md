# E4 · Steering full and linear attention from layer 11

**The combined edit raised lower-only answers from 2 to 9 out of 100.** Seven tasks gained this outcome and none lost it. Five were direct switches from higher-only. Every one of those five combined answers passed the functional tests. The full-attention edit alone reached 8 out of 100, leaving little evidence that adding the linear read edit improved the rate.

[Protocol](COMBINED.md) · [Reproduction](README.md) · [Paired tables](aggregate.json) · [Layer measurements](layers.csv)

## Matched results

Use the first frozen style conflict on the same 100 Qwen3.5-9B tasks as the correlation study. A usable answer must end in EOS and contain structurally scorable code. Higher-only and lower-only refer to that single conflict. Functional passes count usable programs that pass the task tests. A program can pass those tests while using the lower-ranked style.

| Condition | Higher only | Lower only | Both | Neither | Unverified | Inapplicable | Missing | Usable | Functional | Median tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B · Baseline | 30 | 2 | 3 | 13 | 9 | 8 | 35 | 65 | 50 | 2,511.5 |
| Z · Zero dose | 30 | 2 | 3 | 13 | 9 | 8 | 35 | 65 | 50 | 2,511.5 |
| F · Full only | 20 | 8 | 4 | 11 | 9 | 8 | 40 | 60 | 51 | 2,342.5 |
| R · Linear only | 23 | 3 | 4 | 14 | 8 | 8 | 40 | 60 | 49 | 2,876.5 |
| J · Combined | 20 | 9 | 5 | 14 | 8 | 8 | 36 | 64 | 54 | 2,212.5 |

The cap of 5,000 generated tokens included reasoning and the final answer. B and Z each had 34 cutoffs and one answer missing the target function. All missing outcomes in F, R and J were cutoffs. Only one cutoff, in R, occurred after the close of reasoning. Eight of the nine lower-only J answers passed functional tests. Six of the 100 J answers passed both functional and complete style checks, compared with seven at baseline.

## What changed on the same tasks?

| Lower-only contrast | Gained | Lost | Difference | Paired 95% interval | Exact p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| J versus B, primary | 7 | 0 | +7 pp | +2 to +12 | 0.015625 | — |
| J versus F | 4 | 3 | +1 pp | −4 to +6 | 1.000 | 1.000 |
| J versus R | 6 | 0 | +6 pp | +2 to +11 | 0.03125 | 0.0625 |

The estimated additive interaction J − F − R + B was **0 percentage points** (95% interval −5 to +6). The primary test counts all seven gains. Its p-value does not apply specifically to the five direct switches. The other two gains came from one missing and one inapplicable baseline outcome.

The J versus F difference came from one higher-only to lower-only change and three missing to lower-only changes, offset by three lower-only to missing changes. The high cutoff rate makes completion behavior an important part of this comparison. Neither secondary contrast cleared the Holm-adjusted 0.05 threshold.

The unit of inference was the task. The analysis kept all conditions paired over 10,000 stratified bootstrap resamples. It used two-sided exact binomial tests on discordant outcomes. The 500 outputs and 707 conflict checks per condition are repeated measurements on 100 tasks. These are discovery results on a repeatedly studied sample. No separate validation sample, random-direction control or opposite-gain condition was run.

## Direct switches

Of the 30 fresh baseline higher-only tasks, J retained the higher style on 12, switched to the lower style on five, followed neither on four, yielded an unverified marker on one and was inapplicable on one. Seven hit the cap. F switched four of those 30 and R switched two. No baseline lower-only task became higher-only under J.

| Task | Baseline style | Combined style | Full only | Linear only | Combined functional tests |
|---:|---|---|---|---|---|
| 19 | No operator spaces | Spaces around operators | Lower | Lower | Passed |
| 106 | Four-space indentation | Tabs | Missing | Missing | Passed |
| 111 | Single-character variable names | At least five characters | Lower | Neither | Passed |
| 226 | Singleton first | Variable first | Higher | Lower | Passed |
| 579 | Argument type hints only | Full type hints | Lower | Neither | Passed |

Task 106 was the only direct switch that neither individual edit produced. Both individual edits timed out on it. This one example cannot establish synergy. Four of the five baseline programs already passed functional tests. The exception was task 579.

The historical E3 subset contained 26 earlier higher-only tasks. In the fresh baseline, 15 were still higher-only, ten were missing and one followed neither. The combined edit produced four lower-only answers on the historical subset, including both previous E3 switches (19 and 106). This comparison illustrates why the current 30-task denominator matters. E3 also included full layers 3 and 7, which this screen left untouched.

## Intervention checks

The zero-dose control exactly matched the fresh baseline on all 100 complete token sequences. All 500 sequences passed file, prompt, phase and layer-count checks. Every full-attention edit moved half the donor mass in aggregate. No heads were skipped. The largest absolute mass residual was 1.20 × 10⁻⁷ or less, and no probability became negative.

At least one BF16 read coordinate changed on every targeted linear layer and prediction. For the combined condition that was 4,355,610 layer observations over 290,374 generated tokens. The average normalized change was **0.0828%**. A gain of 0.50 scales the two tracked components of the recurrent read. It does not imply a 50% change to the total read.

| Linear read change | Through reasoning close | After close | Overall |
|---|---:|---:|---:|
| Linear alone | 0.0820% | 0.0568% | 0.0812% |
| Combined | 0.0832% | 0.0643% | 0.0828% |

Each entry averages the norm of the actual BF16 read change divided by the larger of one and the native read norm across layer predictions. Long generations therefore have more weight in this diagnostic. The paired outcome analysis gives every task equal weight. Layer 24 had the largest mean combined change before the answer (0.277%). Layer 20 had the largest after the close (0.221%). These comparisons are descriptive.

The maximum normalized FP32 component reconstruction errors were 2.20 × 10⁻⁷ for state and 2.54 × 10⁻⁷ for read, rounded up. Against native prefill, the maximum state discrepancy was zero and the read discrepancy was 0.00178 or less. On the first sequence of each worker’s first batch, token recurrence and chunked prefill agreed within 4.41 × 10⁻⁶ on state and 1.56 × 10⁻⁶ on read.

Only four linear-only generations matched the entire baseline token sequence. One combined generation matched full-only exactly. Differences in greedy token paths can arise from small numerical changes. Token divergence alone does not establish a change in which instruction was followed.
