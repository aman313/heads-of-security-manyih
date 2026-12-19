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
