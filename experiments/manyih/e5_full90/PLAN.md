# E5 · 90% transfer across all full-attention layers

Test whether stronger transfer toward the lower-ranked Python style increases lower-only answers without losing usable programs. Use the 100 frozen E2 discovery tasks and E4 input hashes. Each worker processes one 50-task shard in a single batch. Share the unmodified prefill through the penultimate prompt token, then branch to four greedy continuations per task. Retain the E4 pinned Qwen3.5-9B runtime, seed 20261220 and 5,000-token cap including reasoning and EOS.

| Arm | Fraction of higher-span attention moved to lower span |
|---|---:|
| B · Native read | No edit |
| Z · Instrumented control | 0% |
| F · Matched comparison | 50% |
| N · Requested dose | 90% |

Use the first frozen direct conflict and complete ranked instruction spans. For every query head on layers 3, 7, 11, 15, 19, 23, 27 and 31, scale higher-span weights by 1 − f and distribute f times the original higher-span mass proportionally among lower-span weights. Skip heads with zero mass on either span. Keep other coefficients fixed. Apply the probability change through its additive value product on every prediction from the first reasoning token through the final answer. Leave all 24 recurrent layers unmodified.

Verify checksums, prefill alignment, exact baseline and zero-dose token equality, layer coverage before and after the reasoning close, donor fractions, conservation and nonnegative probabilities. Use the frozen isolated grader. Include all 100 tasks irrespective of cutoff or validity. Report lower-only changes, direct switches from the fresh higher-only baseline, the historical E3 subgroup, usable answers, functional passes and cutoffs. The 50% condition here edits eight layers, unlike the six in E4.

Compare N with B and F on paired lower-only indicators. Use two-sided exact discordant-pair tests with Holm correction across both contrasts. Give 95% percentile intervals from 10,000 task bootstrap draws stratified by prior exposure, seed 20261220. Keep all conditions paired. Report transitions including missing outcomes. No inference from cross-run differences or from the selected subgroups. This is a discovery screen.
