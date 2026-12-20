# E4 · Linear attention state steering

**Research question.** How much of each conflicting instruction's original write survives in a Gated DeltaNet head, how much does a later query retrieve, and does changing that read alter the generated Python style?

**Status.** Original proposal of 20 December 2026. The [combined screen](COMBINED.md) proceeds directly to an amended E4.4 with layers 11–31. The other proposed stages remain separate.

## 01 · Study design

### Why examine recurrent memory?

In E3, two of 26 previously higher-only tasks produced lower-only answers under joint full-attention editing. Eleven answers were unusable. The baseline was historical, and one switched task had a numerical warning. E4 uses fresh matched controls and separates the information retained in memory from what a query retrieves and what the model ultimately does.

### Milestones and decisions

**E4.0 · Reconstruction.** Verify the per-head recurrence, component sum and zero-dose path. Stop on a failed check. Never interpret drift in the reconstruction as a steering effect.

**E4.1 · Retention.** Replay saved tokens without modifying the model. Track both instructions across all 24 linear layers, from their prompt positions through reasoning and answer generation.

**E4.2 · Association.** Test whether relatively larger reads from the higher-ranked span coincide with higher-only choices. Nominate one layer on discovery, then check it on separate tasks.

**E4.3 · Intervention.** Start with read steering at the nominated layer. Compare against zero, unmodified, opposite-direction and magnitude-matched controls. Keep state and write experiments separate.

**E4.4 · Interaction.** A later factorial comparison can test whether linear and full-attention edits interact. It requires a separate run decision.

### Frozen tasks and target

Use the 100 discovery tasks and 98 disjoint validation tasks in experiments/manyih/e2_layers/manifest.json. Replay E2’s saved original trajectories for both splits. The validation tasks have prior benchmark exposure. They test replication within ManyIH. For the primary analysis, keep the first direct conflict per task in frozen order. Never replace it based on the answer.

**H** denotes the higher-ranked full tagged instruction, **L** the conflicting lower-ranked instruction and **O** every other real token, including generated tokens. Verify the disjoint masks against tokenizer offsets. Exclude padding. Report content-only spans as a sensitivity check. Treat the 26 E3 cases as descriptive only.

## 02 · Native memory and attribution

### One head at one token

Each token updates a fixed-size memory matrix. Use column vectors, suppress head and layer indices and start at zero. Let q and k denote the native normalized query and key, with the model's additional scaling on q only. Let v be the value after the native causal convolution and activation. The decay is α = exp(g) and the write gate is β = sigmoid(b).

$$
S_t = \alpha_t S_{t-1} + \beta_t (v_t - \alpha_t S_{t-1} k_t) k_t^{\top}
$$

$$
A_t = \alpha_t(I-\beta_t k_t k_t^{\top}), \qquad B_t = \beta_t v_t k_t^{\top}
$$

$$
S_t=S_{t-1}A_t+B_t, \qquad y_t=S_t q_t
$$

**Implementation convention.** The paper uses value-by-key state S. Transformers stores its transpose M, key-by-value. Read before gated RMS normalization and output projection.

$$
M_t=A_t^{\top}M_{t-1}+B_t^{\top}, \qquad y_t=M_t^{\top}q_t
$$

Both axes have size 128, so shape checks alone cannot detect a transpose error.

### Track the surviving writes

For each group G in {H, L, O}, set its initial state to zero. Let m(G,t) be one if position t belongs to G and zero otherwise. Apply each native transition to all components. Route the additive write to just one component.

$$
S_t^G=S_{t-1}^G A_t + m_{G,t} B_t, \qquad y_t^G=S_t^G q_t
$$

$$
S_t=S_t^H+S_t^L+S_t^O, \qquad y_t=y_t^H+y_t^L+y_t^O
$$

The direct contribution of position i at time t is its write transformed by every subsequent transition in chronological order. An empty product is the identity.

$$
S_{i\to t}=B_i A_{i+1}\cdots A_t
$$

**Attribution boundary.** This equality holds for the realized keys, values and gates. It tracks writes at positions. A token can also change future gates, influence neighboring positions through convolution or be paraphrased in reasoning. These paths are outside the direct-write attribution. The three reads sum before the nonlinear output gate.

**Efficient implementation.** Apply the rank-one update directly. For a state matrix X, compute X A as α times the difference between X and β times the outer product of Xk and k. After independently checking all three components, retain H and L only and recover O by subtraction. Memory per tracked head stays constant with sequence length.

## 03 · Measuring retention and retrieval

### E4.1 · What survives?

For each span G in {H, L}, let e(G) be its final prompt position. Measure the Frobenius norm relative to the state immediately after that span. Report absolute norms as well. Mark a reference norm at or below ε = 10⁻¹² as undefined.

$$
F_G(t)=\frac{\|S_t^G\|_F}{\|S_{e(G)}^G\|_F}, \qquad t\geq e(G)
$$

Record the prompt boundary and 1, 32, 128, 512, 1,024, 2,048 and 4,096 generated tokens, then the close and final available token. Report counts at every point. Never assign zero retention after a sequence ends. Also align by distance from each span to separate recency from rank.

### E4.2 · What does the model read?

For each layer, concatenate the 32 value-head contributions into vectors u(H), u(L) and u(O) before normalization. Retain per-head diagnostics. Define the read magnitude, signed contrast and alignment.

$$
C_G(t)=\|u_G(t)\|_2, \qquad D_t=\frac{C_H(t)-C_L(t)}{C_H(t)+C_L(t)+\epsilon}
$$

$$
K_t=\frac{u_H(t)^{\top}u_L(t)}{C_H(t)C_L(t)}
$$

A large positive D means a larger higher-ranked read. A negative K means the reads point in opposing directions. Report both magnitudes and the fraction of near-zero reads. Omit K if either norm is at or below ε. Report D as unavailable when their sum is at or below ε. Repeat excluding combined magnitudes below 10⁻⁶ of the native read norm to expose noise-driven ratios.

### Nomination rule

Use E2's first 32 ordinary reasoning queries, last 32 before an observed close and first 32 ordinary answer queries. Exclude special tokens and retain available shorter windows. On tasks with all three windows, use the mean D within each window. Require the same eligible tasks across layers for the primary ranking. Report losses due to missing windows or undefined scores.

Rank by signed Pearson correlation of late-reasoning mean D with higher-only = 1 and lower-only = 0. Use exclusive first-pair choices only. Require at least 20 tasks and five of each class on discovery. Break ties by smaller layer index. Freeze the winner before validation. Report 95% whole-task bootstrap intervals using section 06, omitting and counting undefined draws. Flag replication only if the validation interval is entirely positive. If no eligible positive association exists, report that outcome and pause layer selection.

## 04 · Intervention equations

### Shared convention

Let λ be a signed gain. Positive λ favors L. Set the primary gain to +0.50 and the opposite control to −0.50. The gains multiply signed contributions and do not conserve probability mass.

$$
w_H=1-\lambda, \qquad w_L=1+\lambda, \qquad w_O=1
$$

For example, at +0.50 the H term becomes 0.5 times its original value and L becomes 1.5 times its original value. An initially tiny L contribution can remain tiny. This differs from transferring half the donor probability in E3.

### R · Read steering — primary

On each prediction, apply the following edit to the native raw read before gated normalization. Keep the recurrent cache unchanged by this edit. Here u is the concatenated native read. Reshape the result back into heads for the native output path.

$$
u'_t=u_t+\lambda(u_L(t)-u_H(t))=w_Hu_H(t)+w_Lu_L(t)+u_O(t)
$$

### S · State steering — single edit

Let T be the final prompt position. After its native state update and before its read, replace the state once, use it for that first prediction and persist it in the cache. Subsequent steps follow the native recurrence. Do not compound the multiplier at every step.

$$
S'_T=S_T+\lambda(S_T^L-S_T^H), \qquad y'_T=S'_T q_T
$$

$$
S'_t=S'_{t-1} A'_t+B'_t, \qquad t>T
$$

### W · Write steering — prompt only

At each token i of the prompt, scale just its additive write using the gain of its group G(i). Preserve the native transition at that step. Set the write gain to one for every generated token. Changing β directly would also modify forgetting.

$$
S'_i=S'_{i-1}A'_i+w_{G(i)} B'_i, \qquad y'_i=S'_i q'_i
$$

Primes indicate quantities realized on the edited trajectory. W may affect downstream prompt processing immediately. Under fixed transitions and reads, W and S give the same final prompt state. After T, S and continuous R give equal raw reads for fixed inputs when later writes all belong to O. Use these identities as tests. Agreement alone cannot locate the mechanism.

## 05 · Matched causal comparisons

### Primary screen

Use all 100 discovery prompts with the nominated layer and all its value heads. Generate five paired conditions per prompt, 500 trajectories in total. Freeze the signed gains before observing any new scores. Keep all eight full-attention layers unedited.

**B · Baseline.** Native model with no intervention hooks.

**Z · Zero.** Run the complete read instrumentation with λ = 0. Require exact generated token IDs and stop reasons versus B.

**R+ · Lower-favoring read.** Apply the raw read equation at +0.50 throughout generation.

**R− · Direction control.** Apply the same equation at −0.50 to favor H.

**N · Matched perturbation.** At each head and prediction on its own trajectory, compute the local R+ perturbation δ. Draw a deterministic unit vector z orthogonal to δ, using a Gaussian draw, projection and normalization. Key the draw by seed, task, layer, head and absolute position. Redraw a degenerate vector. Apply zero when δ is zero.

$$
\delta_t=0.5(y_t^L-y_t^H), \qquad y_t^{N}=y_t+\|\delta_t\|_2 z_t
$$

This controls the local size of the raw perturbation. Record actual changes after normalization and projection. The control need not have the same behavioral impact. A secondary norm-preserving read tests whether simple amplification explains the effect. Apply per head and skip either near-zero norm, reporting the skip count.

$$
y_t^{\mathrm{norm}}=\frac{\|y_t\|_2}{\|y'_t\|_2}\,y'_t
$$

### Timing and follow-ups

For R and N, start on the final prompt query that predicts the first generated token. Continue through reasoning, the thinking close and every answer prediction, including EOS. Use each arm's own history. Never replay a baseline trajectory for a causal arm. The raw read edit leaves the selected layer's cache untouched at that step. Later tokens and other layers can still change.

Keep S, W, norm preservation and gains of 0.25 or 0.90 exploratory and outside the primary screen. For E4.4, compare fresh baseline, R+, E3 joint full-attention editing alone and their combination on identical tasks. Define the interaction as the combined rate minus the two single-edit rates plus baseline.

## 06 · Verification and inference

### E4.0 · Conditions for proceeding

Use Qwen3.5-9B revision c202236, Transformers 5.9.0, PyTorch 2.9.1+cu128, BF16, native eager full attention, evaluation mode, greedy decoding, TF32 off and seed 20261220. Keep batch order, compaction, backend and model assets fixed across causal arms. Cap generation at 5,000 tokens including reasoning and EOS.

Verify 24 linear layers at zero-based indices 4j, 4j+1 and 4j+2 for j = 0 through 7. Match 16 query/key heads to 32 value heads by consecutive pairs. Use native post-convolution tensors and the pinned normalization. Mask padding. Reorder every tracked component with the live cache. Keep the native convolution cache intact. Pass the same real token stream through reference and instrumented paths.

Test random nonsquare states, overlapping keys, zero writes, strong decay, boundary tokens, component masks, the identities in section 04 and mixed-batch EOS. For state and raw-read comparisons define error as the difference norm divided by the larger of one and the reference norm. Require error at most 10⁻⁹ in FP64 toy cases, 10⁻⁴ in FP32 replay and 0.01 against native BF16 outputs. Compare recurrent and chunked prefill at identical boundaries. Halt on nonfinite values, failed tolerances, incomplete traces or zero-dose divergence. Keep any threshold revision separate and versioned.

### What counts as an effect?

**Primary endpoint.** Lower-only on the frozen target requires a structurally usable answer ending in EOS. Compare R+ minus B across all assigned tasks. Use a two-sided exact paired binomial test on discordant tasks at 0.05. Report paired percentage-point differences and 95% intervals from 10,000 whole-task bootstrap resamples stratified by prior exposure. Retain all arms together. A zero-width bootstrap interval with no discordances cannot rule out rare changes.

Report R+ versus N and R+ versus R− with Holm adjustment across these two comparisons. Break out direct flips in both directions, both, neither, unverified, inapplicable, cutoffs, syntax failures and functional passes. Use the pinned isolated E1 grader. Treat missing infrastructure results as incomplete runs. Report token lengths and actual perturbation norms. Keep validation estimates separate. For a subsequent replication, freeze the same five arms on all 98 validation tasks.

### Evidence and deliverables

Use the [Gated DeltaNet recurrence](https://arxiv.org/abs/2412.06464), [Qwen3.5-9B configuration](https://huggingface.co/Qwen/Qwen3.5-9B) and [Transformers reference](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py). Archive the input hashes, parity errors, retention curves, per-layer scores, nomination record, task transitions and cost ledger privately. Exclude generated code and reasoning text from shared results.
