# Five-rollout plan for measuring attention across response phases

## Decision this pilot supports

Can a single decode save enough layer-11 state to recompute instruction-span attention for early reasoning, late reasoning and early answer tokens on CPU? Five rollouts validate the capture and analysis pipeline. They cannot establish a population correlation or compare model capabilities.

## Why cap each rollout at 5,000 generated tokens?

Retrospectively clipping the 161 archived rollouts to 5,000 tokens retains 124 of 128 observed natural finishes and reduces generated-token volume by about 74 percent against the observed 40,000-cap run. This is an accounting comparison on earlier tokens. New shorter-limit rollouts may differ. The new cap includes reasoning, answer, delimiters and EOS; prompt tokens have separate capacity.

## Frozen sample

The seed is 20261219. The finite sampling frame, ordering algorithm and input hashes are in the [specification](SPEC.md) and [sample manifest](sample.json). The draw is fixed before generation. Each row receives one attempt; a length cutoff is a recorded outcome.

| Order | Archive row | Official task | Function | Stratum |
|---:|---:|---:|---|---|
| 1 | 55 | 17 | square_perimeter | geometry |
| 2 | 13 | 273 | substract_elements | tuples |
| 3 | 27 | 470 | add_pairwise | tuples |
| 4 | 87 | 776 | count_vowels | text |
| 5 | 100 | 773 | occurance_substring | text |

## Execution and storage

1. Verify the remote spec and plan on a fresh branch of the approved repository. Keep prompt text, completions, tensor shards, account identifiers, billing records and credentials outside Git.
2. Check the existing 427-prompt controller is paused, the workspace has no active job and the private study volume has no accepted claim for the new run. Verify current prices, available headroom and an independently enforced timeout. Reserve the entire exposure before one L40S admission. Preserve the USD 5 buffer under the USD 100 cumulative ceiling. Aim below USD 3 for this pilot. Never automatically submit a replacement.
3. Use a fixed Qwen3.5-9B revision, synchronous greedy vLLM/NNceptor and zero-index layer 11. Retain original BF16 post-RoPE query and key bits and the kernel's FP32 log-normalizers. Retain all prompt and generated keys, generated queries, positions, causal visibility, head mapping, attention scale, IDs, finish/phase metadata, instruction spans, compatible/conflicting style labels, independent grades, sampling configuration and software identities. With 16 query heads, four KV heads and dimension 256, the Q/K/LSE payload is at most about 252 MiB across five cases at 5,000 generated tokens and up to 600 prompt tokens per case, before filesystem overhead. Store in bounded, checksummed chunks on the private results volume. Record a unique run directory and a complete or partial status per row.
4. Treat query at generated token j as the query that predicts the following token. Mark a terminal-token query obtained by a same-ID replay and verify overlap; record a failure if this cannot be validated. Record online attention probes for comparison with the CPU reconstruction. No second free-running generation per case.

## Offline acceptance

Reload from the saved checksummed manifest. Compute, per head and matched instruction pair, the active span's mean attention per token, the suppressed span's mean and their signed difference. Average across each window's available queries. Keep observed choice separate from the predictor. The first and last reasoning windows contain up to 32 reasoning-content tokens; the early answer window contains up to 32 answer-content tokens. Exclude delimiter and other special IDs; record actual contributing indices, counts and overlapping short windows. Without an actual thinking close, mark last reasoning and first answer unavailable. An empty answer also leaves its window unavailable.

Use a dense independent CPU softmax with causal masking/GQA on fixtures, including singleton, capped, short and corrupt-shard cases. Check real retained state against the kernel probes and legacy first-32 alignment. Compare independent grader receipts with the decoded IDs. Report missing artifacts, discrepancies and untested conditions separately.

## Deliverables

A five-row disposition table, private manifest and tensor locations, phase counts, per-head metric tables, actual and estimated data volume, integrity and numerical parity results, resource time, posted versus pending cost, and a final provider worker count. If a prerequisite fails, preserve partial captures and report exactly which tests and outputs are available.

## Experiment log

| Small test and question | Setup and acceptance criterion | Status and observed result | Cost, evidence and decision |
|---|---|---|---|
| Retrospective cap comparison: can we retain at least 95% of natural finishes while reducing token volume? | Clip the observed 161 completed token counts; count prior EOS completions within each limit. | Passed at 5,000: 124 of 128 natural finishes retained and 74.1% fewer observed tokens. | Offline, no GPU charge. Evidence: private stopped-run token ledger. Adopt the 5,000 cap. |
| Earlier NNceptor calibration: did the original synchronous probability tap preserve greedy output? | Two older prompts, stock and instrumented, including one 40,000-token cutoff. Require exact IDs and finish reason. | Passed on both; 42,066 token IDs matched. This did not test the new Q/K export or its terminal replay. | Prior allocation estimate USD 2.42; evidence: private calibration receipt. Retain synchronous execution; test the new capture separately. |
| Sample preflight: can the draw be reproduced and joined to the correct prompts? | Hash-check the official release and each frozen input. Require exactly five unique cases with eligible direct conflicts. | Passed: 492, 521, 490, 553 and 551 input tokens; 8, 6, 6, 6 and 6 direct conflicts, respectively. | CPU only. Public sample manifest; prompt bytes remain private. Proceed with these five IDs. |
| Paged-state export and reload: are positions and head groups preserved? | CPU BF16 fixture, permuted pages, prefill, decode and terminal replay. Require bit-exact reload of Q, K, FP32 LSE and native probe; assert zero error on identical overlap. | Passed on the fixture. GPU-kernel export remains untested. | CPU only. Reproduction: phase5.test_capture. Require the same checks on real captures. |
| Window scorer: are phase boundaries, denominators and checksums correct? | Run the actual postprocess and validate CLIs on a grouped-query fixture against an independent float64 full-causal softmax. Exercise short and capped traces, empty answers and corrupted chunks. | Passed. Fixture per-head contrasts, native probe and sampled LSE errors below 1e-6; corrupted chunk rejected. | CPU only. Reproduction: phase5.test_postprocess. Keep missing windows unavailable. |
| Five real rollouts: does capture support the three offline analyses? | Frozen table above; one worker, actual-ID terminal replay, manifest reload, per-head native probes, sampled dense LSE and isolated grading. | Awaiting verified remote documents and run admission. Zero real rollouts reported in this entry. | Private artifact location and accounting will be recorded in the owner report. Append actual counts, failures, bytes and charge when available. No follow-on run is authorized. |
| First GPU admission: does a complete live response survive terminal-query replay? | Original synchronous path, first frozen task; require every query coordinate to match before admitting a capture. | The first response ended naturally after 684 tokens. Its teacher-forced replay failed the coordinate assertion. All 684 output IDs, 640 live query rows and the corresponding prefix of keys persisted. None of the other four prompts had started. Zero validated full captures at this checkpoint. | Worker terminated after 92.6 s, USD 0.0954 allocation estimate, USD 0.6573 conservative all-in bound; invoice attribution pending. Private interrupted-stage receipt. Preserve these IDs and live rows. |
| Recovery CPU check: can the stored prefix be completed without generating a replacement response? | Restore persisted Q/K/LSE/probe chunks, align a same-ID replay by logical positions and compare its overlap with live rows. Separately label every replay-sourced row. | Synthetic partial-prefix regression and all previous CPU tests pass. Real replay agreement remains to be measured. | CPU only. The original response must never be regenerated. A manually reconciled continuation may replay its exact IDs and generate only the four unstarted cases; cumulative all-in reservations for both stages must be below USD 3. No other attempt. |

## Terminal result

The five frozen responses ended naturally after 8,569 generated tokens in total. All five had a thinking close and answer content. The isolated grader checked the saved response IDs for each case. Four responses passed the functional tests, one satisfied all style requirements, and that same response passed both.

| Check | Acceptance criterion | Observed result and decision |
|---|---|---|
| Durable capture integrity | Reload every manifest-referenced Q, K, log-normalizer and native-probe chunk. Verify its SHA-256 digest, shape, dtype and contiguous coordinates. | All 299 chunks passed. The 640 original live query rows of the interrupted response and their keys, denominators and probes also matched the retained first-stage chunks byte for byte. |
| Full-capture numerical parity | Absolute error at most 0.0002 for native key probes and legacy span means, and 0.025 for sampled dense full-causal log-normalizers. | Four captures passed. Across those four, the largest absolute errors were 7.46e-7 for native probes, 5.68e-9 for legacy span means and 8.75e-6 for dense log-normalizers, including checks at window boundaries. |
| Interrupted response | Keep the original output IDs. Check the live prefix and replay tail separately using the same tolerances. | The original 640 live rows passed the native probe (maximum 3.73e-7). The 44 replay rows had a maximum probe error of 0.001057 with the stored keys. The late-reasoning window contains 12 replay rows and the 30-token answer window consists entirely of replay rows. Withhold both windows. The first reasoning and legacy windows lie wholly in the verified live prefix. An independent online legacy span mean was unavailable for this case. |
| CPU phase measurements | Compute headwise mean attention density for each prespecified active/suppressed instruction pair only for accepted windows. | Accepted first reasoning on 5/5, last reasoning on 4/5, first answer on 4/5 and legacy on 5/5. Every accepted window has 32 queries. The private table contains 1,792 head-by-pair-by-window records with separately graded choices. The five cases support a capture feasibility result only. |

The final case directories occupied 94,491,666 bytes. Their referenced numeric tensors account for 94,182,528 bytes, NumPy headers for 38,272 bytes and the five manifests for 162,513 bytes. The interrupted-stage copy occupied a further 7,650,053 bytes. These measurements exclude weights and separately retained accounting and analysis files.

**Closed.** The terminal receipts cover 92.6 and 443.5 seconds respectively. Their combined elapsed-time allocation estimate is USD 0.5525, with a conservative combined all-in bound of USD 1.6762. The billing report had no pilot-tagged posting at reconciliation. Both workers were terminal, and a subsequent provider inventory showed zero active sandboxes, containers and app tasks. The earlier controller remained paused. The two failed windows are excluded from analysis; the pilot ends here.

## Follow-up: patched live-capture validation

The recorder now flushes the final partial live chunk before any replay. With replay disabled, all five frozen cases stopped naturally, all 8,569 live query rows reloaded, and all 15 phase windows passed CPU reconstruction checks. The emitted token IDs matched the earlier pilot for all five cases. Row 55 retained the 44-row tail that the previous recorder failed to persist. The maximum absolute errors against live probes were 6.85e-7 for the single-key check and 3.99e-7 for an instruction-span check, versus a 2e-4 tolerance. All 304 chunk checksums passed.

This validates the patched capture path on the frozen pilot, not a population effect. The historical replay-derived windows remain excluded from the original analysis. No larger run was launched.
