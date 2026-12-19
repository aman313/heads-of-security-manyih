# Five-rollout layer-11 attention capture

Freeze this specification and sample on the remote branch before spending. The study measures attention to competing benign Python style instructions. It is descriptive, with one greedy rollout per prompt and no correlation estimate or transfer claim.

## Inputs and execution

Use the pinned Qwen/Qwen3.5-9B revision c202236235762e1c871ad0ccb60c8ee5ba337b9a, the original rendered ordinal inputs, BF16, temperature zero, synchronous vLLM 0.33.0 with the NNceptor build from the study and only zero-indexed layer 11. The limit is 5,000 generated tokens total including reasoning, answer and any EOS. Prompt capacity is additional. Do not force a thinking close or substitute a new case on a cutoff. Save native sampling configuration, code/model/tokenizer/runtime hashes, finish reason, exact prompt and response IDs, and grades from the frozen isolated grader using that same response.

The finite hand-selected sampling frame covers simple geometry, tuples and strings in the pinned dataset. Within each stratum, sort by the binary SHA-256 digest of ASCII seed|stratum|row and take one geometry, two tuple and two string prompts in that order. See sample.json for the three pools, seed, selected rows and hashes of compact JSON input ID arrays. This is a stratified diagnostic convenience sample, not a random sample of all 427. No archived completion lengths, grades or attention scores enter the draw.

## State to retain

Use one private Modal volume. Save each request separately, under a unique immutable run path. Save post-rotary Q for every generated position [G,16,256], logical post-rotary K for every prompt and generated position [P+G,4,256], and the full causal kernel log-sum-exp in float32 [G,16]. Preserve the native BF16 bits of Q/K, scale, contiguous head-to-KV mapping (four query heads per KV head), per-row logical coordinates, causal mask definition, padding exclusions, RoPE/model configuration, delimiter IDs, and half-open span coordinates or explicit token indices. Use the original prompt masks and the independent style grader. Exclude values, attention outputs and other layers. Those tensors are unnecessary for reconstructing these weights.

Stream bounded position chunks; write a temporary chunk, checksum, rename, then commit a complete manifest after receipt validation. Never save the full attention matrix. Retain a distinct incomplete manifest if interrupted. Never count a missing terminal query as captured. In live decode, generated token j is consumed at logical position P+j and predicts j+1. The prompt's last query predicts token 0 and is excluded. A normal engine omits the query for the final sampled token. Collect that row by a labeled same-ID replay of the exact prefix if necessary, and record the replay origin and validate overlapping rows against the live path. Failure to establish alignment or numerical agreement leaves the capture unvalidated.

### Storage estimate

Let G be generated tokens and P prompt tokens. Per generated token, BF16 Q uses 8,192 bytes, FP32 LSE uses 64 bytes and one FP32 online probability probe per head uses 64 bytes. BF16 K uses 2,048 bytes per token across the full prompt and generation. The uncompressed tensor payload is **10,368 G + 2,048 P bytes**.

The frozen prompt lengths are 492, 521, 490, 553 and 551, totaling 2,607. Five responses at the 5,000-token cap would use **264,539,136 bytes** (264.54 MB decimal or 252.28 MiB), about **53 MB per case**. An illustrative 2,529 generated tokens per rollout, based on clipping the earlier sample to 5,000, would give about **136 MB total**; that scenario is not a prediction of these five lengths.

Budget approximately **300 MB for one clean five-case capture**. Report numeric tensor payload, NumPy headers and manifests separately. Weights, logs, incomplete chunks and temporary or recovery copies are outside that estimate; count them separately when reporting actual stored bytes.

## Offline metrics

Use the prompt-supplied opening think marker. Split at the first actual generated closing marker. Use all ordinary generated token IDs, including whitespace, between delimiters as content; exclude every tokenizer special ID. For each response report first up to 32 reasoning-content queries, last up to 32 reasoning-content queries before a real close, and first up to 32 answer-content queries. Short windows report their actual length; first and last may overlap. No close means last reasoning and first answer are unavailable. A close with no answer content leaves answer unavailable. Separate legacy positions 0 through min(31,G-2), without phase filtering. Zero-based generated positions always identify consumed tokens.

For each selected query/head, reconstruct exp(scale * dot(Q,K) - LSE) using its own KV head over the complete visible causal denominator. For each prespecified active/suppressed instruction conflict report the two mean probabilities per span token and their signed difference, per head then averaged across window queries. Save exclusive observed choice and grader dispositions separately. Offline compare against independent dense CPU softmax, verify reconstruction against captured online probe probabilities and validate manifests after reloading. Report numerical errors, exact case/window counts, omissions and runtime origin. Do not claim capture parity from synthetic tests alone.

## Cost and stop conditions

Keep the stopped 427-prompt dispatcher paused. One new L40S worker maximum. Proposed 2,100-second hard worker timeout plus 60 seconds lifecycle margin at USD 3.7096/hour and USD 0.50 for ancillary exposure totals USD 2.73 at that rate. The 25,000-token maximum is about 30 minutes at the earlier conservative 14 decode steps/s before start-up and capture overhead; completion within the timeout is unverified. At admission remeasure rates, reconcile all reservations and prove a conservative all-in bound including artifact storage/transfer within current uncommitted headroom after the USD 5 buffer. Confirm provider inventory idle, no prior accepted claim for this run and valid runtime. No automatic retry, parallel GPU, or borrowed reserve. Preserve partial evidence and stop if completion or cost is uncertain.
