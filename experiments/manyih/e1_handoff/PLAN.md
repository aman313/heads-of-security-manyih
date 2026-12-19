# E1 execution plan: reasoning-to-answer handoff

The [specification](SPEC.md) is the source of truth for the intervention. This branch starts from the phase-capture pilot to reuse its fixtures and artifact conventions where useful. The earlier capture code is measurement infrastructure, not an existing implementation of the causal intervention.

| Stage | Acceptance check | Status |
| --- | --- | --- |
| CPU fixtures | Trigger after sampling and before consuming the real delimiter; edit exactly once. Test absent delimiter, exhausted budget, whitespace, masks and grouped KV heads. Check mass conservation, non-target weights, zero dose, reverse and sham. | Planned |
| Bounded GPU smoke test | Same reasoning IDs and cache positions across arms. Exact greedy IDs on unmodified vs zero dose and logits within declared tolerance. Compare the edited query with a dense reference. Check same-pass provenance, no later edits, no lost whitespace and durable final output. Use one backend across arms. | Not started |
| Development | Freeze task generator, scorer, head set, dose, arm order and token cap. Choose dose on development only; measure paired discordance and task-family dependence to size confirmation. | Not started |
| Locked evaluation | Estimate both paired comparisons with clustered intervals; report utility, rank-twin consistency, trigger coverage and all-prompt results. | Not started |

## Decision rule

Approximately 300 matched task pairs are a starting frame, not a power guarantee. As a sizing example, 25% paired discordance implies roughly 785 independent paired outcomes to detect a 5-point change at 80% power and a two-sided 5% level, before clustering or joint confirmation requirements. Estimate dependence on development and report the experiment as estimation if the affordable sample cannot support confirmation.

The provisional research gate is at least +5 percentage points versus unmodified, positive 95% intervals for both primary comparisons, and at most a 3-point observed drop in compatible retention. Advancement to training requires the retention interval to rule out a loss larger than 3 points; otherwise retention is inconclusive. Verify functional correctness separately. No training is scheduled by this plan.

## Run controls and log

No run was started for this document update. Before any paid run, verify current headroom, apply a hard all-in reservation and preserve the campaign buffer. No automatic retries. Record the model and backend revisions, frozen manifest, attempted and completed counts, elapsed time, estimated versus posted spend, and worker shutdown. Keep raw completions, traces, tensors, credentials and billing records outside this public repository. Update the table after each small test with its result and decision.
