# E6 · ManyIH on Qwen3-8B

Use the unadapted Qwen3-8B checkpoint and native thinking template, greedy BF16 decoding, seed 20261220, up to 5,000 generated tokens including reasoning and EOS. All 36 layers (0–35) have 32 query heads and eight KV heads. Use the original 100 discovery and 98 disjoint validation tasks, unchanged message text, conflict order and grader. Render with the Qwen3 template, which leaves generation of the reasoning opener to the model. Recompute span masks. Exclude boundary tokens from primary instruction density. Include both ranked tags and boundary tokens for the target edit. Use the 11 list bullets as the separator control because the new tokenizer merges newlines into closing tags.

## Association

Generate fresh baselines on both splits. Replay the saved trajectory and compute mean per-token attention to each instruction in the first and last 32 reasoning content tokens and first 32 answer content tokens, using E2 offsets. Save head-level densities. Across exclusive choices correlate higher minus lower density with higher-only = 1 and lower-only = 0. Use the E2 three scopes of all direct conflicts, first pair, and first pair including tags. Choose the largest signed late-reasoning all-conflict correlation on discovery, breaking ties toward the earlier layer. Freeze before examining validation labels. Report that layer and layer 11 separately. Use 10,000 task bootstrap draws stratified by previous exposure.

## Causal screens

Apply higher-to-lower transfer to the first direct conflict. Keep all assigned tasks in the denominator. For each eligible head remove fraction f of the donor mass, redistribute proportionally on the destination and preserve other weights. Include a zero-dose path, a fresh baseline and neutral destinations. Require baseline and zero-dose tokens to agree. Record requested versus achieved edits. Track cutoffs and functional correctness separately from direct switches.

- Fixed reasoning on both samples. Branch after the first closing token. Test each layer separately at 50% during the answer, with a matched separator control for every layer. Include the E1 first-32-answer 25% and 50% conditions. Cases without remaining answer budget retain their baseline outcome.
- Free generation on discovery. Compare the original layer 11 and the nominated layer. Include early 32 predictions at 25% and continuous 25%, 50% and 90%. Compare all 36 layers at 50% and 90%, neutral and mass-matched edits, and the layer-11-onward full-only condition. No linear read exists in this model. This replication covers the ManyIH Python study. The earlier synthetic color task is a separate pilot.
- Compare lower-only indicators on matched tasks with two-sided exact discordant-pair tests and 95% paired task bootstrap intervals. Correct the layer sweep for multiplicity. Report both switches and lost answers. Interpret discovery screens as exploratory. The difference between checkpoints cannot isolate architecture from training, tokenizer or decoding effects.

Use native Qwen3 projections, normalization and rotary embeddings. Use PyTorch SDPA for causal prefill and replay, and grouped single-query attention with a static KV cache for decoding. Record phase-specific results and all deviations. Keep raw generations and private execution records outside Git.
