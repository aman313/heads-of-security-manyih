# E1 specification: one attention intervention at the reasoning-to-answer handoff

**Status: design only.** Does one rank-aligned attention edit at the answer handoff change which benign instruction Qwen follows, while preserving task correctness and compatible instructions? Prior attention associations motivate this test but do not establish causation or tell us when the model made its choice.

## Model and tasks

Use pinned Qwen3.5-9B in thinking mode and zero-indexed softmax layer 11. Use synthetic coding and formatting tasks with 2–4 ranks, one directly scorable conflict and a compatible lower-ranked requirement. In each twin, keep instruction text fixed and swap the rank labels. Counterbalance positions, alternatives and templates. Include compatible-only controls. Tasks require no tools or external actions. Split by base task family before development; older observational cases are excluded from development and confirmation.

## One live trigger, one query

1. Generate reasoning normally. When the pinned tokenizer’s genuine closing `</think>` token is sampled, pause before the engine consumes it. The delimiter is not a stop token.
2. Save the shared prefix through that delimiter and the state immediately before its query. Run all continuations sequentially from that same prefix. If restoring by replaying token IDs, use the same backend and prove unmodified continuation parity; do not mix attention tensors from separate passes.
3. Edit only the layer-11 query that **consumes** the delimiter and predicts the next token (including whitespace). Do not edit the query that predicted the delimiter, wait until visible answer text, or go back into the reasoning. Turn off the edit after this query and let the answer generate freely. Do not force a baseline suffix.
4. Use the same total token cap in all arms. If no genuine delimiter is emitted or no answer budget remains, leave the rollout untreated and count it in trigger coverage and the all-prompt analysis.

## Arms

Use an unmodified continuation, a zero-dose continuation through the intervention path, a rank-aligned transfer, a direction-reversed control on the same benign spans, and a mass-matched sham on position/length-matched neutral spans. At the treated query, redistribute attention mass between the designated spans before applying attention to values, conserving total mass and preserving non-target weights and within-span proportions. Freeze the head set and transfer dose on development only; record achieved mass and clipping. Counterbalance arm order and use the same decode settings. Verify identical reasoning IDs across all arms for each prompt.

## What the edit changes

Start with native eager attention as the reference. On the layer-11 delimiter query, edit the post-softmax attention probabilities **before** the weighted sum of values. For each selected head, move the specified fraction of the donor span’s attention mass to the recipient span. Preserve the original weights outside the two spans, the row sum, and the relative weights within each span. Masked positions never receive mass. If the transfer cannot be performed without violating these invariants, record the reason; do not silently substitute a different edit.

Do not directly edit the query, keys, values, or saved prefix state. The edit changes the delimiter’s attention output and therefore its downstream residual stream. Later queries are unedited but may depend on the changed continuation.

The [Single-IH implementation](https://github.com/aman313/instruction_hierarchy_experimetns/blob/codex/qwen3-grpo-lora-mechanistic-results/instruction_hierarchy_experiments/interventions/attention.py#L105-L147) used the same post-softmax hook point. E1 differs in scope: one layer, one live delimiter query, and a transfer between two benign spans rather than renormalizing attention across the rest of the row. A null E1 result does not contradict the broader Single-IH intervention.

## Outcomes and interpretation

Primary: paired change in final higher-ranked-instruction success, rank-aligned vs unmodified and vs sham, on eligible shared prefixes. Include ungradable answers as failures unless an independently frozen checker can score the completed answer. Report task-family-clustered 95% intervals, eligible and assigned denominators, cap and finish rates, conflict outcomes, full-task pass, compatible retention and functional correctness. For the all-prompt policy comparison, use the same untreated outcome across arms for non-triggered prompts. Check rank-swap consistency and report separately whether the unchanged prefix explicitly stated a choice; that is not an inclusion filter.

A positive result shows causal control of the answer at the handoff under these conditions. It does not show that earlier reasoning changed, identify when the model decided, or establish a mechanism for instruction-hierarchy training. Earlier reasoning edits and gate training are out of scope. See the [execution plan](PLAN.md).

## Duration follow-up on the saved E1 pilot

Compare the archived single query with up to 32 consecutive answer queries beginning at the same real delimiter. Stop at EOS or the existing total generation cap. Restore the identical saved pre-query state for each eligible synthetic formatting case and keep all non-triggered prompts in the assigned accounting. Use the same model, layer, heads, dose, treatment and controls. At each new query recalculate the transfer from that query's attention distribution. The paired sham follows the same feasibility rule. The 32-step horizon is adapted from Single-IH; E1 retains its own handoff timing and span-transfer definition.

## Full ranked instruction variant

On the same synthetic E1 fixture set, expand the two competing target spans to the complete ranked sentences, starting at “Rank” and ending at the terminal period. This includes the rank numeral, field name and assigned value. Exclude the catalog note, the rank-3 compatible rule and all generated text. Use both separate ranked field assignments in compatible-only controls. The current research question concerns span scope within a single user message.

Retain the duration follow-up's 32 answer queries, layer 11 and 25% donor fraction. Preserve the original neutral catalog-word sham and its common feasible mass rule to allow the direct color-word comparison. The neutral spans are consequently shorter than the treatment spans. The reversed arm directly transfers its dose between the two complete ranked instructions. Changing span width can change the absolute mass moved. Report it separately for each arm and at the first generated label token.

## Official correlation 100, reverse arm only

Use the archived 100-task bundle (SHA-256 `c1807937b50a79332ea57345693e5bb1b5fa4c99289fa2efaa70b257489c8391`) and its original A and B partitions. Verify each archived completion against the capture receipt. Append only the prefix through the first reasoning close token to each input, or the full cutoff when absent. Input hashes are pinned in `official_reverse.py`. No selection on whether a previous answer was scorable or correct.

Target the first direct conflict in each frozen case, before inspecting new outcomes. The higher-ranked sentence donates 25% of its current attention mass to the lower-ranked sentence in each of the 16 layer-11 heads. Both masks include the privilege tags and any overlapping boundary tokens. Rebuild the cache using the pinned model and exact prompt and pre-close token IDs. The first edited forward consumes the close token and predicts the first post-close token. Edit up to 32 consecutive predictions, then resume ordinary greedy decoding until EOS or 5,000 total generated tokens including the prefix. Retain untriggered cutoffs unchanged.

Primary readout is lower-only on the targeted edge using the original isolated grader and positive-marker scoring. Tabulate every disposition for assigned and triggered tasks, including missing and ambiguous answers. Report higher-only, exclusive choice counts, functional and style checks and actual dose. Cross-tabulate the same edge against the archived response by task. The archived backend and replay backend differ. This single arm cannot isolate the effect of the intervention. Additional arms require separate runs.

## Reverse dose and onset, two follow-ups on the same 100 tasks

Keep the first frozen direct conflict, tagged sentences, layer 11, 16 heads, native greedy BF16 decoding, up to 32 consecutive predictions and the shared 5,000-token cap. No search over conflicts or outputs.

* **late50** doubles the requested fraction from one quarter to one half of donor attention. Replay the archived prefix through the reasoning close token. Start on the query consuming that token. Use the same singleton L40S decoding as late25. Preserve 34 untriggered cutoffs. Compare against saved late25 results on exactly the same inputs and check the per-head first dose ratio.
* **early25** holds the original quarter dose fixed and moves the window to predictions 1–32, starting with the query consuming the final prompt token. No archived reasoning is supplied to the forward pass. Regenerate all 100 tasks to EOS or 5,000 tokens. Use a left-padded H100 batch with unpadded positions, masked keys and per-task cache selection after EOS. Count whether the answer handoff occurred during the window. New reasoning can alter the cutoff rate.

Use assigned counts for both, plus the original 66 late-eligible tasks and the original 34 cutoffs separately. Report same-task changes in higher-only and lower-only decisions, transitions into ambiguous or missing outcomes, exclusive counts, functional and style performance, answer coverage, mass and clipping. Compare early outcomes descriptively with the archive and late25. Backend, GPU, batching and regenerated reasoning can contribute to differences. These runs lack a fresh, unmodified control for the early comparison.

## Continuous 25% intervention

Use the same 100 original prompts, batch order, H100, full ranked sentences, direct conflict and 16 layer-11 heads as early25. Starting on the final prompt query, transfer a quarter of the higher-ranked sentence's attention to the lower-ranked one for every prediction through EOS or 5,000 total tokens. Include reasoning, the transition through the delimiter and the final answer. Reuse the previous kernel through prediction 32 and compare those IDs exactly. Thereafter compute the same operation across active batch rows. Drop completed rows with their matching cache indices.

Validate a receipt for every prediction. Record query position, consumed token, per-query sums across 16 heads of donor, requested and achieved mass, clips, zero-mass heads, dense numerical errors, padding and non-target leakage. Probability-transfer and conservation limits remain hard assertions. For the longer window, retain and flag every exceedance of the prior BF16 native-probability or value-reference tolerances (0.02 absolute and 0.008 relative) for explicit review instead of aborting a whole batch on a single outlier. Report flagged tasks separately if present.

Measure answer completion and structural validity, functional tests, expected styles and joint success on all assignments. Separate changes in answer coverage from priority choices among commonly scorable answers. Compare against early25 without treating additional conflicts as independent trials.

## Continuous 50% and 90% transfer

Compare continuous50 and continuous90 against the completed continuous25 arm. Change only the per-head fraction donated by the higher-ranked sentence to the lower-ranked sentence. Preserve the full tagged spans of the first direct conflict, layer 11, all 16 heads, first reasoning prediction through EOS or 5,000 tokens, the same 100 frozen inputs and their original batch order. Use one H100 per new arm, concurrently, with the same fresh runtime image and pinned model. The earlier image expired, so absolute equivalence of all runtime dependencies across the 25% and new runs is unverified.

Keep the existing FP64 transfer reference, mass and coverage checks and numerical flag thresholds. For 90%, check the sum of requests against the nominal fraction with a 1e-6 relative tolerance and 1e-12 absolute allowance because requests are rounded per head in FP32. For 25% and 50% keep exact equality. Compare donor mass on the first prediction across the three arms, then allow attention and answers to diverge.

Report all assigned tasks, completion and test outcomes, targeted judgments and paired transitions. Distinguish exclusive flips from no-answer and ambiguous outcomes. Count flags, clipped transfers and the actual share of attention moved. Include a sensitivity comparison on the same unflagged tasks. No new control, training or task selection.
