# E4 · Interaction screen from layer 11

The requested follow-up directly tests joint editing from zero-based layer 11 onward. It supersedes single-layer nomination for this run. The proposed E4 retention survey and opposite-direction and random controls remain separate. No layer selection or validation-set tuning occurs here.

## Conditions frozen before generation

Use all 100 E2 discovery prompts in manifest order. Partition alternate rows into two disjoint shards and split each into two 25-task batches. Exclude stored completions and grade labels from the worker inputs. Use the first frozen direct pair and the same complete ranked spans as E3. Generate five branches per task from a shared unmodified prompt prefill through the penultimate token. Apply interventions at every prediction starting with the final prompt query and ending with EOS or a 5,000-token total cap. No teacher forcing. Retain the E4 model, precision and seed.

| Code | Full layers | Linear layers |
|---|---|---|
| B | Unmodified | Unmodified |
| Z | Zero transfer | Zero gain |
| F | 50% donor transfer | Unmodified |
| R | Unmodified | +0.50 read gain |
| J | 50% donor transfer | +0.50 read gain |

- F and J shift half the attention mass on the higher-ranked span to the lower-ranked span within each head at 11, 15, 19, 23, 27 and 31. Skip zero donor or recipient heads. Preserve all other weights.
- R and J apply equation R in [the E4 spec](SPEC.md) before gated normalization at 12–14, 16–18, 20–22, 24–26 and 28–30. Form H and L during prompt prefill. After the last instruction, their difference evolves by the common transition alone. Carry that difference in FP32, read it with the current query, and add half its value to the native read without rewriting the native cache. The gain scales direct writes. It cannot restore information already lost. Higher layers receive upstream changes within the same prediction.
- Leave 0–10 unedited. Check reconstruction against independently masked H, L and O on real prefill, chunk versus token recurrence on a representative sequence, nonnegative full-attention probabilities and conservation, coverage on every prediction, and exact B/Z outputs. Log relative read changes and how often BF16 rounding retains them. Preserve original task indices across batch compaction.
- Primary comparison is J minus B in lower-only rate over 100 tasks. Report two-sided exact discordant-pair tests, task bootstrap intervals and full transitions, with the 26 archived higher-only tasks as a descriptive subgroup. Secondary comparisons J minus F and J minus R use Holm correction. Report the additive interaction J − F − R + B on the same paired tasks. Quantify cutoffs, validity and functional passes alongside choices. Do not count a lost answer as a direct switch. This is a discovery screen.
- Use the pinned isolated grader. No untrusted execution on the host. Verify all 500 outputs, hashes and joins before interpretation. No automatic retries. Keep raw responses and runtime records outside Git.
