# E1 execution plan: reasoning-to-answer handoff

The [specification](SPEC.md) is the source of truth for the intervention. This branch starts from the phase-capture pilot to reuse its fixtures and artifact conventions where useful. The earlier capture code is measurement infrastructure, not an existing implementation of the causal intervention.

| Stage | Acceptance check | Status |
| --- | --- | --- |
| CPU fixtures | Trigger after sampling and before consuming the real delimiter; edit exactly once. Test absent delimiter, exhausted budget, whitespace, masks and grouped KV heads. Check mass conservation, non-target weights, zero dose, reverse and sham. | Planned |
| Bounded GPU smoke test | Same reasoning IDs and cache positions across arms. Exact greedy IDs on unmodified vs zero dose and logits within declared tolerance. Compare the edited query with a dense reference. Check same-pass provenance, no later edits, no lost whitespace and durable final output. Use one backend across arms. | Not started |
| Small end-to-end pilot and analysis | Run five frozen rank-swap pairs through all arms, grade the saved outputs, and write a paired results readout before expanding. | Not started |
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
