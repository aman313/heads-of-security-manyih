# ManyIH experiment log

**What we know so far.** Layer 11 had the strongest late-reasoning association with instruction choice in both samples. Editing one layer at a time during the answer changed zero targeted choices. Editing all eight throughout generation produced two switches in a selected 26-task screen. With fresh controls and edits from layer 11 onward, combined full and linear steering produced nine lower-only answers versus two at baseline. Full-only steering produced eight. The additional effect of linear steering remains uncertain. In the matched eight-layer comparison, 50% and 90% transfer each produced 14 lower-only answers versus four at baseline. On Qwen3-8B, all-layer 90% transfer flipped none of 15 higher-only baseline choices. Three single-layer switches all involved variable-name length.

| Study | Question | Status | Evidence |
|---|---|---|---|
| [Phase 5](experiments/manyih/phase5/) | Can we trust the attention measurements? | Five-case capture validated | [Validation](experiments/manyih/phase5/PLAN.md#follow-up-patched-live-capture-validation) |
| [E1](experiments/manyih/e1_handoff/) | Does changing timing, span or dose at layer 11 change a choice? | Pilot and 100-task follow-ups complete | [Spec](experiments/manyih/e1_handoff/SPEC.md) · [Run records](experiments/manyih/e1_handoff/PLAN.md#completed-5000-token-pilot) |
| [E2](experiments/manyih/e2_layers/) | Did we choose the right layer? | Eight-layer comparison complete | [Results](experiments/manyih/e2_layers/RESULTS.md) · [Aggregate tables](experiments/manyih/e2_layers/results/) |
| [E3](experiments/manyih/e3_joint/) | What happens when all eight layers change together? | Joint arm only, 26 tasks | [Amendment](experiments/manyih/e3_joint/FIRST.md) · [Results](experiments/manyih/e3_joint/FIRST_RESULTS.md) |
| [E4](experiments/manyih/e4_linear/) | Does adding linear read steering help? | Five matched conditions, 100 tasks | [Equations](experiments/manyih/e4_linear/SPEC.md) · [Combined screen](experiments/manyih/e4_linear/RESULTS.md) |
| [E5](experiments/manyih/e5_full90/) | Does 90% transfer beat 50% across all eight full layers? | Four matched conditions, 100 tasks | [Plan](experiments/manyih/e5_full90/PLAN.md) · [Results](experiments/manyih/e5_full90/RESULTS.md) |
| [E6](experiments/manyih/e6_qwen3/) | Does a full-attention checkpoint give clearer results? | 198 tasks plus an independent color pilot | [Protocol](experiments/manyih/e6_qwen3/PLAN.md) · [Results](experiments/manyih/e6_qwen3/RESULTS.md) · [Tables](experiments/manyih/e6_qwen3/results/) |

## Reading the results

The earlier [GPT-OSS routing pilot](experiments/manyih/results/README.md) trained gates on synthetic JSON tasks. Phase 5 and E1–E5 use Qwen3.5-9B. E6 uses unadapted Qwen3-8B. They examine attention during inference on formatting exercises and Python style conflicts. The two model families have different tasks and baselines.

For the Python experiments, the target is the first direct conflict in each task's frozen list. **Higher-only** and **lower-only** mean that a usable answer followed exactly one of the two instructions. A cutoff, a syntax error or a choice of neither style cannot count as a direct switch. A usable program may still fail functional tests.

## Phase 5 · Check the measurement first

An interrupted capture left 44 query rows that failed reconstruction when replayed. The original analysis excluded the affected windows. After the recorder was changed to save its final partial chunk, all 8,569 live rows and 15 phase windows passed on the five pilot cases. This established that we could compare early reasoning, late reasoning and answer generation on the same response.

## E1 · Change one layer

The 512-token smoke test ended before the answer. At 5,000 tokens, six of 12 prompts reached the answer boundary, including five conflicts. All five retained the higher-ranked label when we extended the edit from one prediction to 32 and expanded the target from color words to full instructions.

On the original 100 Python tasks, 66 reached the answer boundary. A 32-prediction intervention there produced no direct switches. Starting at the first reasoning prediction instead produced one switch in each direction among the 23 tasks with exclusive choices in both timing conditions.

We then edited every prediction through reasoning and the answer. The dose is the fraction of attention taken from the higher-ranked instruction. The total mass moved is much smaller.

| Layer 11 dose | Mean share of total attention moved per head | Higher-only | Lower-only | Usable | Functional passes |
|---|---:|---:|---:|---:|---:|
| 25% | 0.239% | 27 | 5 | 63 | 50 |
| 50% | 0.482% | 27 | 5 | 62 | 52 |
| 90% | 0.877% | 26 | 4 | 64 | 52 |

Each row covers the same 100 tasks. The [dose comparison](experiments/manyih/e1_handoff/PLAN.md#december-19-continuous-50-and-90-dose-comparison) had no fresh unedited arm. Increasing dose did not increase lower-only counts. We next checked whether layer selection explained the weak response.

## E2 · Separate association from intervention

We ranked eight full-attention layers by late-reasoning correlation across all exclusive conflicts and selected layer 11 before scoring the 98 disjoint validation tasks.

| Sample | Assigned tasks | Tasks contributing choices | Exclusive choices | Layer 11 correlation | 95% task bootstrap interval |
|---|---:|---:|---:|---:|---:|
| Discovery | 100 | 61 | 210 | +0.182 | +0.069 to +0.285 |
| Validation | 98 | 65 | 247 | +0.222 | +0.070 to +0.366 |

The same layer ranked first twice. On the exact first conflict, however, its late correlation was −0.019 on 31 discovery choices and +0.257 on 33 validation choices. The broader association did not consistently describe the targeted pair.

For the causal comparison, we fixed the reasoning prefix and edited each layer separately at 50% during answer generation. Across 137 tasks that reached this stage, no targeted disposition changed against either the unedited or the same-layer neutral control. This left open what would happen if several layers changed together during reasoning.

## E3 · Change all eight layers throughout generation

Of the 100 original tasks, 26 had a higher-only baseline choice on the fixed pair. We kept that pair and ran the joint 50% arm on those 26. The remaining five conditions in the [six-arm design](experiments/manyih/e3_joint/SPEC.md) have not run as a matched experiment.

| Same 26 tasks | Higher-only | Lower-only | Other usable | Missing | Functional passes |
|---|---:|---:|---:|---:|---:|
| Archived baseline | 26 | 0 | 0 | 0 | 20 |
| Archived layer 11 at 50% | 15 | 1 | 1 | 9 | 14 |
| Joint 50% | 9 | 2 | 4 | 11 | 14 |

Tasks 19 and 106 switched to lower-only and passed functional tests. Task 111, the earlier layer 11 switch, timed out. Ten joint generations hit the cap and one had a syntax error. Task 106 also had a numerical warning. Excluding tasks flagged in either edited run left one lower-only result per condition across 19 tasks.

Selection on baseline success, different batch widths and historical controls limit attribution. A fresh matched control would help assess the two switches. The decline in higher-only outcomes includes lost answers.

## E4 · Combine full and linear attention from layer 11

The [combined experiment](experiments/manyih/e4_linear/COMBINED.md) moved 50% of higher-span attention to the lower span at full layers 11, 15, 19, 23, 27 and 31. It simultaneously reduced the higher-span read by half and increased the lower-span read by half at linear layers 12–14, 16–18, 20–22, 24–26 and 28–30. The intervention ran at every prediction through reasoning and the answer. Layers 0–10 were untouched. The zero-dose condition exactly reproduced all 100 baseline sequences.

**Lower-only answers rose from 2 to 9 out of 100** (paired difference +7 percentage points, 95% interval +2 to +12, exact p = 0.015625). Five of the 30 fresh higher-only tasks switched directly and all five passed functional tests. Two further gains came from a missing and an inapplicable baseline answer. Combined steering yielded 36 cutoffs versus 34 at baseline.

Full-only steering produced eight lower-only answers and linear-only steering produced three. The combined advantage over full-only was +1 point (95% interval −4 to +6). The linear edit changed each targeted read, with a mean normalized change of 0.083% in the combined run. [The matched results](experiments/manyih/e4_linear/RESULTS.md) support a combined effect against baseline on this discovery set. They leave the incremental benefit of the linear edit unresolved.

## E5 · Raise transfer to 90% across all eight full layers

The [matched dose experiment](experiments/manyih/e5_full90/RESULTS.md) added full layers 3 and 7 back to the six full layers in E4 and left linear layers untouched. Both 50% and 90% transfer produced **14 lower-only answers out of 100** versus four at the fresh baseline. The 90% difference from baseline was +10 points (95% interval +5 to +16, Holm p = 0.00391). Raising transfer from 50% to 90% gained seven lower-only outcomes and lost seven (difference 0 points, interval −7 to +7).

Each dose switched three of 28 fresh higher-only tasks directly. At 50% these were tasks 65, 106 and 257. At 90% they were 106, 629 and 759. All switched answers passed functional tests. At 90%, 66 programs were usable and 54 passed functional tests, compared with 61 and 50 at 50% and 64 and 54 at baseline. Only the matched comparisons isolate the change in dose.

## E6 · Repeat the study on Qwen3-8B

The [full-attention replication](experiments/manyih/e6_qwen3/RESULTS.md) kept the same Python prompts and compared all 36 layers. Layer 9 ranked first on late reasoning in discovery (r = +0.224 across 125 exclusive choices from 34 tasks). On validation its correlation fell to +0.108 (95% task bootstrap interval −0.158 to +0.343), with layer 14 ranking first. The 5,000-token budget allowed 80 of 198 tasks to reach the answer. No answer-only layer edit produced an additional lower-only choice on either sample.

In the matched 100-task full-generation comparison, all-layer 50% and 90% steering produced eight and nine lower-only outcomes versus five at baseline. Of the 15 fresh higher-only tasks, one switched under 50% and none under 90%. Layer 11 alone at 50% switched three. These three tasks all favored shorter variable names under the edit and passed functional tests. The overall lower-only comparison at that layer was six versus five. No causal comparison established a reliable improvement.

The older model and the hybrid model differ in several ways. Comparing them does not identify a causal effect of mixing attention types. The separate 12-prompt color pilot showed no changes in label choice.

## Verification and provenance

The original experiment directories retain their detailed protocols. Short source hashes in the run records identify the original research checkouts. This branch combines reviewed snapshots and omits personal account records, raw E1–E6 generations and model caches. Replaying model runs requires the pinned assets and original inputs. The E2 aggregate tables can be read directly.

Run the CPU tests from the repository root in an environment with the experiment dependencies installed.

```sh
python -m pytest -q experiments/manyih/phase5 experiments/manyih/e1_handoff experiments/manyih/e2_layers experiments/manyih/e3_joint experiments/manyih/e4_linear experiments/manyih/e5_full90 experiments/manyih/e6_qwen3
```
