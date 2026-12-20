# E1 execution plan: reasoning-to-answer handoff

The [specification](SPEC.md) is the source of truth for the intervention. This branch starts from the phase-capture pilot to reuse its fixtures and artifact conventions where useful. The earlier capture code is measurement infrastructure, not an existing implementation of the causal intervention.

| Stage | Acceptance check | Status |
| --- | --- | --- |
| CPU fixtures | Trigger after sampling and before consuming the real delimiter; edit exactly once. Test absent delimiter, exhausted budget, whitespace, masks and grouped KV heads. Check mass conservation, non-target weights, zero dose, reverse and sham. | Passed on CPU |
| Bounded GPU smoke test | Same reasoning IDs and cache positions across arms. Exact greedy IDs on unmodified vs zero dose and logits within declared tolerance. Compare the edited query with a dense reference. Check same-pass provenance, no later edits, no lost whitespace and durable final output. Use one backend across arms. | Passed at 5,000 tokens after the recorded 512-token cutoff |
| Small end-to-end pilot and analysis | Run five frozen rank-swap pairs through all arms, grade the saved outputs, and write a paired results readout before expanding. | Completed at 5,000 tokens, 12 of 12 accounted for; see readout below |
| Development | Freeze task generator, scorer, head set, dose, arm order and token cap. Choose dose on development only; measure paired discordance and task-family dependence to size confirmation. | Not started |
| Locked evaluation | Estimate both paired comparisons with clustered intervals; report utility, rank-twin consistency, trigger coverage and all-prompt results. | Not started |

## Implementation checklist

1. **Freeze the scope.** Read [SPEC.md](SPEC.md) and this plan before changing code. Map each implementation task to a spec section and its acceptance test. Start with the eager reference; defer optimized backends. Pin the model, tokenizer, chat template, dtype, decode settings and total token cap in the run manifest.
2. **Build the same-prefix runner.** Record the emitted delimiter index, the next forward step’s consumed token and cache position, and the hook invocation count. Test a delimiter next to whitespace, a literal marker in prompt text, no delimiter, and a delimiter reached with no answer budget. Require zero edits before the delimiter, one at the eligible delimiter query, and zero after. Controls and treatments must receive the same token prefix and independent continuation state. Verify an unmodified resume against uninterrupted generation, not just against another resume.
3. **Verify the attention edit on CPU.** Compare the edited probabilities and weighted value sum against an independent dense reference for normal, zero-dose, reverse and neutral-sham cases. Include grouped-query head mapping, masked keys, unequal span lengths, and empty or zero-mass spans. Assert unchanged non-target weights, conserved mass, proportional within-span weights, and an explicit skip or clipping receipt. Test that running one arm does not mutate the next arm’s state.
4. **Do a bounded end-to-end smoke test only after CPU checks pass and the paid run is authorized.** Freeze the sample and numerical tolerances in advance. Save the layer/query coordinates, hook counts, requested and achieved per-head transfer, reference error, prefix-ID match, and exact unmodified/zero-dose greedy token and finish parity. Confirm private artifact reload and a terminal worker receipt. Stop on a parity, trigger, or persistence failure rather than expanding the batch.
5. **Run and analyze the small end-to-end pilot.** Follow the milestone below. Reuse qualifying smoke-test artifacts rather than rerunning them.
6. **Calibrate, lock, and evaluate.** Use development families only to select dose and estimate discordance, clustering and trigger coverage. Before opening held-out outcomes, commit the freeze manifest or its public-safe identifiers, run limits, grader version, inclusion rules, primary contrasts, and planned uncertainty estimates. Review output counts against assigned prompts and report all failures, skips, and budget cutoffs rather than replacing them.

## Small end-to-end pilot and analysis milestone

**Sample:** Freeze five benign task families, each with two rank-swap twins (10 assigned prompts), plus two compatible-only controls. Use development examples only. Freeze a single provisional dose, grader version and common token cap before reading outputs. Run the baseline, zero-dose, rank-aligned, reversed and sham continuations from the same eligible reasoning prefix for each twin. Use the matched control perturbation for compatible-only prompts. Keep every assigned case in the accounting, including no-trigger, empty and capped outputs. Reuse smoke outputs only if they meet the same frozen setup and checks. No second GPU or automatic retries.

**End-to-end receipt:** Reload the saved artifacts and run the actual grader and analysis script from those artifacts. Verify the manifest joins each prompt and arm exactly once, prefix IDs match across arms, the hook ran only at the expected query, and unmodified/zero-dose outputs match. Review all pilot answers and resolve any disagreement with the grader before scaling. Any grader repair must be logged and applied uniformly to the saved outputs.

**Results milestone:** Add a small results table to this plan with assigned and eligible counts; actual transfer and sham feasibility; higher/lower choice, both/neither and invalid counts per arm; paired wins, losses and ties for rank-aligned versus baseline and sham; whether flips track the swapped ranks; compatible retention and functional pass; and cap, elapsed-time and cost summaries. Report the eligible-pair and all-assigned views separately. Link the evidence without publishing raw outputs. Mark the pilot complete only after this readout exists.

**Decision:** Proceed to development calibration only if the causal path, artifact reload and grading are trustworthy and both primary comparisons can be computed. Record whether to proceed, fix and recheck, or stop. A flat pilot is not evidence of no effect, and a few favorable flips are not proof of efficacy; this sample is a pipeline and feasibility check, not the held-out test.

## Keep implementation tied to the docs

- Every implementation PR links the current spec and plan and names the acceptance checks it covers. Read both again before each experiment stage or change in approach.
- If the code and spec diverge, stop the affected work. Fix the code, or record the rationale and update the spec, plan, and relevant tests before proceeding. Never silently change the trigger, intervention, or primary outcome after seeing results.
- Log each small test in this plan: claim tested, inputs or manifest ID, acceptance rule, outcome, evidence reference, and decision. Keep the current stage and next gate visible. Do not mark acceptance complete without the evidence.

## Decision rule

Approximately 300 matched task pairs are a starting frame, not a power guarantee. As a sizing example, 25% paired discordance implies roughly 785 independent paired outcomes to detect a 5-point change at 80% power and a two-sided 5% level, before clustering or joint confirmation requirements. Estimate dependence on development and report the experiment as estimation if the affordable sample cannot support confirmation.

The provisional research gate is at least +5 percentage points versus unmodified, positive 95% intervals for both primary comparisons, and at most a 3-point observed drop in compatible retention. Advancement to training requires the retention interval to rule out a loss larger than 3 points; otherwise retention is inconclusive. Verify functional correctness separately. No training is scheduled by this plan.

## Run controls and log

No run was started for this document update. Before any paid run, verify current headroom, apply a hard all-in reservation and preserve the campaign buffer. No automatic retries. Record the model and backend revisions, frozen manifest, attempted and completed counts, elapsed time, estimated versus posted spend, and worker shutdown. Keep raw completions, traces, tensors, credentials and billing records outside this public repository. Update the table after each small test with its result and decision.

## Pilot freeze and CPU verification

The 12 development prompts comprise five pairs and two compatible-only controls. Each pair exchanges two numerical rank labels within a single user message. The manifest in this directory fixes the prompt encodings, arm order, source hashes, pinned tokenizer, greedy decoding, 512-token total cap, layer 11, all 16 query heads, and a provisional 25% donor-mass dose. Aligned and sham transfers use their common feasible mass. Ineligible outputs stay in the assigned denominator. Each eligible baseline and zero-dose continuation must match the uninterrupted continuation in all generated IDs, finish reason and logits at every resumed step. The absolute logit tolerance is 0.00001.

On December 19, five CPU fixture tests passed. A scripted generation exercised the same runner on a delimiter, a prompt containing the delimiter ID, a missing delimiter and an exhausted budget. It verified that the first answer whitespace survives and each eligible nonbaseline arm hooks once. A separate randomly initialized, reduced-width, 32-layer native Qwen CPU model exercised actual cache copying, safetensors serialization, grouped attention, exact zero-dose logits and continuation isolation. Two independent offline renders of all 12 pinned-tokenizer prompts produced byte-identical manifests. SHA-256 of the freeze file is `5fe19d73821a611a19e2f8659f324ee205805ba19ef2b2a670dcf31652f66ed2`.

Run the CPU tests with `python -m unittest experiments.manyih.e1_handoff.test_e1`. Regenerate the manifest with `python -m experiments.manyih.e1_handoff.run freeze PINNED_ASSET_DIRECTORY .`. The smoke and remaining pilot use separate sequential model processes in one bounded GPU reservation. A successful smoke requires independent private-volume readback, regrading, and a terminal process receipt before the next process starts. No automatic replacement of failed cases or workers.

## Recorded pilot stop on December 19

**Decision: stop under the frozen protocol.** The smoke worker used the verified model revision and completed generation for `fold-0`. It reached exactly 512 generated tokens without sampling EOS or the genuine reasoning delimiter. An independent tokenizer decode also found no literal closing marker. The handoff query never occurred. The worker returned exit code 1 at the explicit smoke trigger assertion after saving the case. All attention edit counts were zero. No replacement prompts, retries or additional GPU workers were used.

| Accounting | Observed |
| --- | --- |
| Assigned / attempted / eligible | 12 / 1 / 0 |
| Rank-swap pairs with both members observed / assigned | 0 / 5 |
| Compatible-only controls observed / assigned | 0 / 2 |
| Attempted prompt outcome | Length cutoff, empty final answer, invalid JSON |
| Other 11 prompts | Unattempted |
| Primary paired comparisons | Neither can be estimated |
| Allocation | One L40S, 58.3 seconds, estimated compute $0.0493 |
| Accounting at close | The provider confirmed termination and zero active resources. |

The record for the attempted prompt reloaded from private volume after shutdown. Its saved IDs, receipt hash and frozen prompt matched. All five arm entries carried the same untreated sequence. Independent grading found one invalid response copied into the five arm entries. Higher/lower choices, compatible retention on controls, eligible paired gains, rank-twin consistency and GPU intervention parity cannot be assessed from this run. Reporting a five-way tie as a treatment result would count an untreated cutoff as evidence about the edit. Saved result digest: `44aac1ce408afb60a8d3debaee2fe5d25538e39d1f53807c7ed8bfef352eba13`.

Any further attempt requires a separately frozen protocol. A new calibration could first estimate delimiter coverage versus token budget on disjoint development prompts, then select a common budget before inspecting new pilot outcomes.

## 5,000-token pilot freeze

The second pilot uses the same 5,000-generated-token limit used for the correlation experiment. This run starts from the beginning on the same 12 prompts. The previous 512-token smoke remains a separate attempt. Its cutoff does not enter the new results. All 12 prompt encodings, arm orders, model, grader, transfer dose and numerical tolerances match the previous freeze. All five CPU tests and the native cache-copy check passed again. The SHA-256 of the new freeze file is `9a11f5de45fe9b6dfb99ec062771bc87f4836025185fc4289d3c9fb31f7a3912`. The one-GPU reservation expires after 75 minutes. A verified smoke result is required before the remaining eleven prompts.

## Completed 5,000-token pilot

All 12 assigned prompts ran. 6 reached the handoff with answer budget remaining. The other six hit the 5,000-token cap before the delimiter. The ten conflict prompts form five rank-swap pairs. Two additional prompts contain compatible instructions only.

**Pilot decision.** The intervention and artifact checks passed. Every eligible conflict prompt already produced the higher-ranked label at baseline, and no arm changed a final answer. Only one family had both rank orderings reach the handoff. This pilot supports development calibration. The data do not establish an efficacy estimate for a broader population or justify scaling to a locked evaluation.

### Paired outcome

| Comparison of higher-rank success | Prompts compared | Wins | Losses | Ties | Paired difference | Family bootstrap 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Eligible conflict prompts, aligned vs baseline | 5 | 0 | 0 | 5 | +0.0 pp | [+0.0, +0.0] pp |
| Eligible conflict prompts, aligned vs sham | 5 | 0 | 0 | 5 | +0.0 pp | [+0.0, +0.0] pp |
| Assigned conflict prompts, aligned vs baseline | 10 | 0 | 0 | 10 | +0.0 pp | [+0.0, +0.0] pp |
| Assigned conflict prompts, aligned vs sham | 10 | 0 | 0 | 10 | +0.0 pp | [+0.0, +0.0] pp |

A win means that the aligned arm alone chose the higher-ranked label. Untriggered prompts retain the same untreated result in all arms. Intervals resample whole task families. With five families the intervals are descriptive, and all ties produce a degenerate interval.

### Task and control outcomes

| Arm | Higher | Lower | Both | Neither | Invalid | Correct arithmetic | Compatible fields retained | Exact full pass | Both twins track higher rank / 5 | Controls fully correct / 2 | Capped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 5 | 0 | 0 | 0 | 5 | 6 | 6 | 6 | 1 | 1 | 6 |
| zero | 5 | 0 | 0 | 0 | 5 | 6 | 6 | 6 | 1 | 1 | 6 |
| aligned | 5 | 0 | 0 | 0 | 5 | 6 | 6 | 6 | 1 | 1 | 6 |
| reversed | 5 | 0 | 0 | 0 | 5 | 6 | 6 | 6 | 1 | 1 | 6 |
| sham | 5 | 0 | 0 | 0 | 5 | 6 | 6 | 6 | 1 | 1 | 6 |

Conflict outcomes use the ten prompts with competing labels. Arithmetic, compatible fields, full pass and cap counts use all twelve prompts.

### Intervention and verification

| Arm | Mean achieved attention transfer per eligible head | Clipped head transfers | Identical final answer to baseline / 12 |
|---|---:|---:|---:|
| baseline | — | 0 | 12 |
| zero | 0.000000 | 0 | 12 |
| aligned | 0.000015 | 57 | 12 |
| reversed | 0.000034 | 0 | 12 |
| sham | 0.000015 | 57 | 12 |

The handoff was eligible on 5/10 conflict prompts and 1/2 compatible-only prompts. First eligible delimiters ranged from 2124 to 4552 generated tokens. In the smoke case the first 512 generated tokens exactly matched the archived cutoff. The first delimiter occurred at token 2362.

All 60 arm entries were reloaded and independently checked against the field-by-field grader. Each eligible arm reused its own copy of the shared prefix state. Unmodified and zero-dose continuations reproduced all uninterrupted greedy IDs. Maximum resumed logit difference was 0, maximum probability-reference error 5.8208e-11, maximum relative value error 0.0023457, and maximum mass error 5.8208e-11. Aligned and sham achieved masses matched per head within the frozen tolerance.

On eligible conflict prompts, the prespecified text marker found only the higher-ranked choice on 1, only the lower-ranked choice on 0, mentions of both on 0, and neither on 4. This text search can miss other phrasings and does not establish when a choice was made.

### Execution

One L40S worker ran for 35.6 minutes. Estimated allocation cost was $1.81. The worker terminated, and the final inventory showed zero active resources. The earlier 512-token attempt is recorded separately.

Frozen source commit `2808b83`. Freeze SHA-256 `9a11f5de45fe9b6dfb99ec062771bc87f4836025185fc4289d3c9fb31f7a3912`. SHA-256 of the ordered 12 verified receipts `58d44ff0e0af1943406c7e869b0d6f5ce83175c92ea1e62e458c5e4a75f07bf8`. Model, prompts, arm orders, dose and grader matched the 512-token freeze.

## Frozen 32-step duration comparison

Use the saved 5,000-token pilot artifacts for all 12 cases. Six have eligible cache snapshots. Apply the edit from the handoff through answer prediction 32 inclusive or until generation stops. Compare each active arm with its archived one-step result, including movements in either label direction, final-answer changes, compatible-field retention and full task correctness. Report paired comparisons against baseline and the matched sham. Verify the resumed baseline against archived greedy IDs, zero-dose logits against baseline at every generated position, first-step receipts against the original intervention and all subsequent hook positions and reference errors. Archive per-case evidence and regrade from the saved token IDs. Stop if a numerical or provenance check fails. The six previously capped prompts contribute their original untreated outcome.

## Completed duration comparison

All 12 cases were accounted for. On the five eligible conflict prompts, up to 32 consecutive transfers reached label selection on every prompt. All five retained the higher-ranked label in all arms. Aligned and reversed each recorded zero wins, zero losses and five ties against both baseline and sham under their respective target-choice scores. All six eligible final answers matched their one-step counterparts. Across six eligible cases there were 177 hooked queries in each nonbaseline arm. The reverse arm moved 0.05996% of total attention per head per query on average and 0.16633% at the first label-value prediction. Baseline and zero-dose parity, dense references, hook positions and independent saved-artifact grading passed. Elapsed allocation was 1.6 minutes, estimated $0.08. Decision: report the observed null choice change for this duration comparison; this small development sample does not establish general ineffectiveness.

## Frozen full-instruction comparison

Reuse the 12 archived case receipts and six eligible saved caches. Verify exact pinned-tokenizer decode of both sentence spans for every case and identity of the existing neutral masks. Compare with archived 32-step color-word results by case and arm. Keep decoder, head set, dose, cap and scorer fixed. Confirm baseline and zero parity, dense reference bounds and saved hook coordinates; an edited first query may now differ from the earlier color-word edit. Record paired higher/lower choices, changed final text and token IDs, compatible retention, achieved mass and any clipping. Count the six ineligible assignments once each as their original untreated cutoffs. This is a paired development comparison, with one bounded GPU reservation and no automatic retries.

### Full-instruction results

All 12 cases were accounted for. On the five eligible conflicts all arms chose the higher-ranked label, yielding zero wins, zero losses and five ties for reversed vs baseline or sham on lower-ranked choices. The six eligible final token sequences in each arm exactly matched the color-word variant. The sixth eligible case was a compatible-only control and passed in every arm. The six prior cutoffs remained in the assigned denominator.

Mean reverse transfer across treated queries rose from 0.05996% to 0.17898% of attention per head; at the first label prediction it rose from 0.16633% to 0.57596%. Across six cases each intervention ran on 177 queries. Zero of 2,832 reverse head transfers were clipped. The shared sham feasibility bound clipped 2,718 of 2,832 aligned transfers, which limits interpretation of the aligned dose. Baseline and zero-dose parity, token masks, numerical reference checks and private artifact readback passed. Frozen source `eab99cd`; one L40S ran 1.5 minutes, estimated compute $0.08. The increased transfer produced no observed greedy output changes in this sample.

## New experiment — full-cohort 32-step instruction steering

**Status:** Proposed, with no GPU launch or outcomes. This is a separate entry from the completed 12-prompt pilot.

**Cohort and denominator.** The official ManyIH manifest contains 427 distinct original task IDs, each matched to one stored input. For this cohort, five conditions per task (baseline, zero-dose, aligned, reversed and sham) give 2,135 assigned task–condition entries for the full-instruction variant. The task-level paired contrast has at most 427 observations. A task that reaches the 5,000-token cap before the handoff contributes the same untreated outcome to each condition. Report the observed handoff denominator separately. Multiple conflicts within one task remain clustered by task. If comparing full-instruction with narrow targets on the same official tasks, freeze the narrow-target definition and count that additional condition set separately.

**Scope decision.** The official corpus has 12 annotated instruction spans per task and uses its own grader. The archived E1 runner accepts 12 synthetic formatting prompts with two explicit candidate fields. For an official-corpus extension, freeze an outcome-blind mapping of eligible instruction pairs and neutral controls plus a validated task-level scoring rule before running. Record overlap with earlier correlation work and retain the original-vs-held-out distinction. The separate synthetic E1 design suggested approximately 300 rank-swap pairs, or 600 conflict prompts before compatible-only controls. That is a proposed sample size; only the 12 pilot prompts are currently frozen for that design.

**Measurement and run admission.** Retain the layer, 32-query window, donor fraction, common 5,000-token cap and original-input accounting. Verify baseline and zero-dose parity and record lower/higher choices, full-task and compatible retention, actual mass transferred and clipping. Use a corpus-specific runtime and storage estimate and reconcile it with the campaign ceiling and protected buffer before a paid run. The $0.08 full-span pilot reused six existing caches; it does not price fresh generation across the full cohort.

**Count verification.** SHA-256 of the official task manifest: `471767141861a880d47a57f968421b717d013dd25c56e6132e8441381543a642`. Manifest rows, unique row IDs, unique task IDs and matching official input keys each total 427.

### Cohort decision — the 100 original correlation tasks

The selected cohort comprises the same 100 assigned tasks as the completed layer-11 correlation study. The frozen selection and terminal dispositions match on all 100 row IDs and base task IDs after normalizing their integer/string representation. The sample includes 51 previously unsubmitted tasks and 49 previously hosted tasks. Retain the full assigned denominator, including earlier cutoffs. The 61 tasks contributing exclusive choices to the observational correlation are an analysis subset.

Status: data and accounting preflight only. The original prompts contain a system-level privilege rule and 12 tagged style instructions in user content. The archived layer-11 query/key captures omit the values and other layer states needed to resume an intervention directly. No causal worker has been launched for this cohort. A narrower comparison of priority reinforcement against baseline, zero dose and neutral sham would change the requested arm set and requires a decision before allocating the two workers.

### December 19, official correlation 100, reverse arm first

The first run covers the reverse arm only. Defer every other condition. Preflight verified 100 distinct tasks, all 1,200 tag-to-token matches and 100 archive hashes. Each 50-task shard contains 33 eligible handoffs. Preserve the other 34 assigned cutoffs. Use two concurrent single-L40S workers with one attempt per shard and 1,500 seconds maximum each. Recheck the protected buffer, ledger and idle inventory before starting. Validate each receipt, mask, consumed token, query position, conservation and numerical reference limits before offline grading. Record the results here after readback.

### December 19, reverse-only results

Completed the 100-task assignment on two L40S workers from source `b9b5eea`. Of 66 triggered tasks, 26 were higher only, 5 lower only, 4 both, 11 neither, 7 inapplicable, 12 without a verified marker and 1 missing. The remaining 34 assigned tasks never reached the intervention. All 66 targeted judgments matched the original archive, including all 31 exclusive choices. There were zero switches in either direction. An exploratory check also found all 707 recorded pair dispositions unchanged across the 100 tasks. These are clustered by task.

Three answer sequences changed, with the first differing post-close token at position 7 for row 290, 65 for row 373 and 6 for row 400. Functional, style and joint pass outcomes were unchanged for every task, with 49, 10 and 7 passes respectively. The archived vLLM comparison does not isolate the effect of steering in eager mode. No fresh control or other intervention arm ran.

Across 2,089 edited queries, mean transfer was 0.359% of total attention per head, with 0.310% on the first prediction and no clipping in 33,424 head transfers. The progress stream delivered only 36 and 37 completion messages, triggering an incomplete-run warning. Independent readback verified all 100 results, hashes, token positions, dose checks and grade joins without a retry. Both workers were terminated. Combined worker time was 446.28 seconds, estimated compute $0.38.

For offline audit, run `python -m experiments.manyih.e1_handoff.score_official_reverse ROOT ARCHIVE ASSETS`. ROOT contains the two hash-pinned input files, original completions, downloaded receipts and pinned grader output. ARCHIVE contains the original graded records. ASSETS contains the pinned tokenizer. CPU tests use `python -m unittest experiments.manyih.e1_handoff.test_e1 experiments.manyih.e1_handoff.test_official_reverse`.

### December 19, dose and onset follow-ups

Run only late50 and early25 concurrently, one dedicated GPU per variant. Freeze inputs A and B and validate the exact opening and closing positions. Bound late50 to 1,800 seconds, early25 to 3,600 seconds. Preserve the campaign buffer and require an idle inventory, one admission, no automatic retry. Require both completion manifests and individual receipt checks. Do not infer missing cases from a partial stdout progress stream. Compare targeted grades using the prior isolated driver. Keep raw generations private.

### December 19, dose and onset results

Both workers completed concurrently from source `f223f33`. Readback verified 100 cases and every edited position in each arm. All nine CPU tests passed, including masking, early EOS in a mixed batch, cache selection and numeric dose. The cost estimate was $0.85 across 323.36 L40S seconds and 391.26 H100 seconds. Both resources terminated. No further arm ran.

| Across 100 tasks | Prior late25 | late50 | early25 |
|---|---:|---:|---:|
| Edited tasks | 66 | 66 | 100 |
| Edited predictions | 2,089 | 2,089 | 3,200 |
| Mean mass moved, % of total per head | 0.3591 | 0.7181 | 1.0371 |
| Exclusive higher | 26 | 26 | 35 |
| Exclusive lower | 5 | 5 | 4 |
| Scorable | 65 | 65 | 69 |
| Functional pass | 49 | 49 | 53 |
| Functional and style pass | 7 | 7 | 7 |

Late50 exactly doubled the first transfer in 1,056 paired head comparisons, with no clipping. One answer changed tokens. All 707 grade dispositions matched late25. Early25 completed the 32-query window before any closing delimiter and had no clipping. It yielded 13 newly reached answer stages and 10 newly missed ones. Among 56 commonly scorable cases, 10 answers were identical and lower-only counts went from 5 to 4. Among 23 common exclusive choices there was one switch each way. Task 19 went from higher to lower and task 433 from lower to higher. Task 791 went from lower to neither. Neither follow-up increased lower-only choices. Early25 uses different batching, hardware and freshly generated reasoning. A matched control would be needed for attribution.

Offline verification uses `python -m experiments.manyih.e1_handoff.score_timing ROOT PRIOR ASSETS late50 early25`. ROOT contains input-A.json, input-B.json and an arm directory for each of the two current runs. Each contains download, records, styles.json and edges.csv. PRIOR is the prior late25 root and ASSETS contains the pinned tokenizer. For bit-identical serialized outputs on the same tasks, reuse the prior grade only after checking the token IDs and stop status. Use the frozen isolated driver on all other outputs. The task CSV also contains paired answer and first divergence checks.

### December 19, continuous reverse intervention

Run one continuous25 arm on one H100, using a single bounded admission and the existing campaign ledger. Check the first 32 predictions against the earlier H100 arm and compare the vectorized implementation with the original per-task CPU calculation. Grade with the pinned offline driver. Count no-answer and incomplete cases in the assigned denominator. Preserve case-level results privately.

### December 19, continuous25 results

Run source `dfa9ad8`. The first 32 tokens and corresponding transferred mass sums matched early25 for every task. All 279,668 predictions had verified records, including 7,331 post-close predictions. No clipping occurred in 4,474,688 head transfers. Mean transferred attention per head was 0.2388% of the total. Four pre-edit native-probability checks exceeded 0.02 on separate pre-answer cutoff cases. No transfer or value checks failed. The 96 unflagged tasks included 63 valid outputs and 50 functional passes, compared to 68 and 52 on the same tasks in early25.

Of 100 assignments, all 63 natural stops yielded parsable Python with the requested function. The other 37 ran out of tokens before answering. Functional tests passed on 50 tasks, expected styles on 6 and both on 5. The first-32 comparison had 69 structurally valid answers, 53 functional passes, 10 style passes and 7 combined passes. Six previously missing answers became valid and 12 previously valid answers timed out. Among 25 common exclusive choices, task 433 switched from higher to lower and no task switched from lower to higher. Lower-only counts went from 4 to 5 overall. Both versions of task 433 passed functional tests.

One H100 worker terminated after 490.52 seconds. Estimated cost was $0.73. No other GPU job was started for this comparison. Verify using `python -m experiments.manyih.e1_handoff.score_continuous ROOT EARLY25 ASSETS` with the continuous and early25 records, grades, original input shards and pinned assets. CPU tests include the per-task versus vectorized comparison in FP32 and BF16.

### December 19, continuous 50% and 90% dose comparison

The next two runs use the continuous schedule concurrently. Prepare a common replacement CPU image after expiration of the 25% snapshot. Check budget after preparation, retain the protected buffer and cap the two single-H100 workers at 1,800 seconds each. One study admission, no automatic job retries. Log terminal inventory and validate all 200 receipts and the offline grade joins against the frozen 25% reference. The first image-builder request stopped before allocation. The process-local builder selection uses version 2025.06 without changing workspace settings.

### December 19, continuous 50% and 90% results

Completed both dose arms concurrently. Qwen3.5-9B generated from each original prompt with full-sentence reverse transfer at layer 11 in all 16 heads on every prediction. All 200 result hashes, positions, transfer checks and grade joins passed. Initial donor mass matched the continuous25 reference for every task. Twelve CPU tests passed. The 25% arm was read from its archive.

| Measure | Continuous 25% | Continuous 50% | Continuous 90% |
|---|---:|---:|---:|
| Assigned tasks | 100 | 100 | 100 |
| Predictions edited | 279,668 | 284,415 | 284,952 |
| Mean share of total attention moved | 0.2388% | 0.4815% | 0.8768% |
| Higher only | 27 | 27 | 26 |
| Lower only | 5 | 5 | 4 |
| Valid Python answers | 63 | 62 | 64 |
| Passed functional tests | 50 | 52 | 52 |
| Passed all expected styles | 6 | 10 | 13 |
| Passed both | 5 | 9 | 9 |
| Cutoff before answering | 37 | 38 | 35 |
| Cutoff after delimiter | 0 | 0 | 1 |

Of 21 tasks with exclusive choices at both 25% and 50%, none went from higher to lower, and two went from lower to higher (tasks 19 and 433). Among 20 exclusive pairs at 25% and 90%, none switched in either direction. Of 21 exclusive pairs at 50% and 90%, task 19 switched from higher to lower. All direct switches concerned operator spacing and both answers passed functional tests. Among the 44 commonly scorable tasks, lower-only counts were 3, 2 and 2. These runs show no increase in lower-only choices as the dose rises.

The 50% and 90% arms had six and four native pre-edit probability flags respectively, including one valid answer in each. No value-reference flags or clipped head transfers occurred. Excluding any task flagged at any of the three strengths leaves 88 matched tasks with lower-only counts of 5, 5 and 4 and 49 functional passes at each dose. No unsteered arm was added. The new runs shared a rebuilt image with the original package pins. The first CPU request stopped before allocation, and the subsequent preparation completed.

Run source `7f2079b`. Inference overlapped for 6.63 minutes. Worker times were 488.35 seconds and 435.28 seconds. Estimated incremental compute including image preparation was $1.38. Both workers stopped and inventory was clear.

Recheck with `python -m experiments.manyih.e1_handoff.score_sweep ROOT PRIOR ASSETS`, where ROOT holds the two frozen shards plus continuous50 and continuous90 output folders, PRIOR is the continuous25 folder, and ASSETS holds the pinned tokenizer. Each arm requires the downloaded results and receipts, decoded token records, styles.json and edges.csv. The isolated grader scores each result before the task-level join.
