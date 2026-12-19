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
