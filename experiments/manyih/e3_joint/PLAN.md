# E3 execution plan

**Current milestone — specification and planning only.** The [specification](SPEC.md) defines the outcomes, controls and matching rule. No E3 implementation, model run or grading has started. The steps below describe a future run.

## 1. Freeze and verify inputs

The planning check compared E1's two archived shards against the E2 discovery bundle. The row keys agree, while the ordering differs. Prompt IDs, instruction spans and ordered conflict lists match for all 100 tasks. There are 707 conflicts. The three masks are disjoint within each task.

For implementation, add a preparer that verifies the E1 shard hashes in [official_reverse.py](../e1_handoff/official_reverse.py) and the discovery digest in [manifest.json](../e2_layers/manifest.json). Join on key and preserve A then B order. Reject duplicate rows, task mismatches, reordered conflicts and any intersection with the validation split. Recompute offsets from the pinned tokenizer and verify rank, disjointness and 11 separators per task.

Build an ordered JSON list containing only `key`, `task`, `cohort`, `ids`, `span_records`, `conflicts`, `full` and `neutral` from each matched discovery row. Omit saved completions and prefixes. The expected SHA-256 of Python `json.dumps(rows, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('utf-8')` is

```text
fe6f895a02a8daa84f3b3de52f38abc74dc6894f9fae01b7bb6b4ed696a95802
```

Record the source commit, input digest, model and package pins, masks and arm schedules in a private run manifest. Freeze it before inspecting any new generations.

## 2. Implement and test offline

- Extend the full-generation loop from [E1](../e1_handoff/continuous.py) in a new E3 module. Reuse [E2's grouped value update](../e2_layers/sweep.py) with a per-task, per-layer dose. Keep E1 and E2 unchanged. Use independent fresh caches, identical initial batch width 100 and stable compaction after EOS.
- Test a tiny randomly initialized hybrid model and a scalar attention reference. Cover donor and recipient zeros, clipping, padding, grouped key/value heads, a zero dose, disjoint masks, BF16 rounding, unequal sequence lengths, extended dose schedules, early EOS and the 5,000-token boundary.
- Verify the first prediction and both sides of the thinking boundary. For a T-token sequence, require T selected layer visits for L, 8T for Z, N, J and M, and no edit visits for B. Verify no skipped predictions or duplicate layer visits. Check that each trace follows the correct task after compaction.
- Test scoring with fabricated higher-only, lower-only, invalid, cutoff, missing, mixed and unchanged answers. Independently check transition counts, paired tests, stratified resampling and Holm adjustment. Keep grader failures distinct from model cutoffs.

## 3. Future compute gates and run order

Before dispatch, verify available budget against posted charges and unsettled commitments, including failures and retries. Retain the protected buffer within the cumulative spending limit. Check the existing controller is paused, inventory is idle and the pinned runtime is available. Use one admission path, at most two concurrent single-H100 workers and no automatic retries. Set a hard time limit and reserve worst-case cost for each wave before launch. Recheck between waves. Stop on uncertain spend or capacity.

| Wave | Worker 1 | Worker 2 | Required check before continuing |
|---|---|---|---|
| 1 | B · baseline | Z · zero | All 100 generated sequences and stop reasons agree exactly. Verify 200 receipts. |
| 2 | L · single | J · joint | Verify both coverage traces. Freeze L's numeric per-task dose schedule without looking at grades. |
| 3 | N · neutral | M · distributed | Verify neutral masks, requested and achieved dose, clipping, extrapolated positions and all remaining receipts. |

Use the same native backend for every arm. Check model assets before generation. Tear workers down on completion or failure and verify inventory. Store compact hashes, token IDs, finish reasons and per-task diagnostics privately. Use durable result readback to confirm completeness, since streamed progress can miss rows. Never launch a second controller.

**Numerical checks.** Require finite outputs, nonnegative edited probabilities, zero change outside the selected spans and no transfer to padding. Check mass conservation and reference probability edits within 2 × 10⁻⁶. Track the E1 native-probability and relative-value thresholds of 0.02 and 0.008 separately. Flag affected tasks and repeat the summary excluding the union of flagged tasks across arms. Stop on integrity failures, baseline mismatch, missing receipts or broken task alignment. Preserve partial evidence and reconcile costs before diagnosing a failure. No silent replacements or outcome-driven reruns.

## 4. Grade, analyze and report

1. Verify six receipts per task and 600 unique task-arm assignments. Check all stop conditions and boundaries. Mark a never-closed generation as missing an answer and report its length. Count ordinary reasoning tokens before the close and ordinary answer tokens after it. Total length includes all generated IDs.
2. Use the pinned offline runsc grader with networking disabled. Never execute generated code on the host. Reuse scores only for identical same-task token sequences and finish states with matching grader hashes. Restore every arm before computing statistics.
3. Produce an arm summary, paired transition matrices, per-task outcomes, dose diagnostics and a cost ledger. Recalculate the primary difference and discordances independently from the per-task export. Treat the 100 tasks as the sampling units.
4. In the results log, separate direct switches, completion changes and functional regressions. Contrast J with N for destination specificity and M with L for distribution at similar measured mass. State whether matching met the prespecified tolerance. Report exact denominators, deviations, source hash, worker closure and incremental spend. Keep raw responses and account data private.

**Run status.** The [first-run amendment](FIRST.md) narrowed the initial run to the joint arm on 26 tasks. See the [screen results](FIRST_RESULTS.md). The full six-arm comparison remains pending.
