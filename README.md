# HoS × ManyIH: selective authority-routing experiments

Research extension of [Heads of Security](https://github.com/imperial-aisp/heads_of_security)
for selective instruction hierarchy. This repository includes a synthetic
four-tier data generator, seven-channel adapter, Modal experiment runner, and
audited pilot results. It does **not** yet establish unseen-tier generalization,
ManyIH-Bench performance, or adversarial security.

- [Pilot results and limitations](#preliminary-results-20-november-2026)
- [Raw outputs, small gate checkpoints, and offline verification](experiments/manyih/results/README.md)
- [Machine-readable experiment summary](experiments/manyih/results/preliminary_summary.json)

Original HoS documentation is retained below. Released models and upstream
training results belong to the original authors; the local extension is described
in [Local ManyIH feasibility pilot](#local-manyih-feasibility-pilot).

<p align="left">
  <a href="https://imperial-aisp.github.io/heads_of_security/">Website</a> •
  <a href="https://arxiv.org/abs/2610.37657">Paper</a> •
  <a href="https://huggingface.co/collections/imperial-cpg/heads-of-security">Models</a> •
  <a href="https://huggingface.co/spaces/igorshilov/heads-of-security">Demo</a>
</p>

![Header](hos_header.png)


## Summary

This repository provides the code and trained gates for **Heads of Security**, a method for enforcing instruction–data separation through learned per-head attention gates. The gates help the model use untrusted data, such as tool results, without following instructions embedded in it.

The code supports GPT-OSS-20B and Llama-3.3-70B-Instruct with Hugging Face Transformers and vLLM.

## Quick start

Install from PyPI with Python 3.12 or later:

```bash
pip install heads-of-security
```

To install from source:

```bash
uv sync
```

Load a model with its trained gates:

```python
from heads_of_security import load_gated_model

model, tokenizer = load_gated_model("imperial-cpg/hos-gpt-oss-20b", device="cuda:0")
enc = tokenizer.apply_chat_template_with_channels(messages, tools=tools)

out = model.generate(
    input_ids=enc["input_ids"],
    attention_mask=enc["attention_mask"],
    token_channels=enc["token_channels"],
)
```

The loader downloads the gates and the corresponding base model. Use `device="auto"` to distribute a model across GPUs.

Available models:

| Model ID | Base model |
| --- | --- |
| `imperial-cpg/hos-gpt-oss-20b` | GPT-OSS-20B |
| `imperial-cpg/hos-llama-3.3-70b-instruct` | Llama-3.3-70B-Instruct |

See the [introduction notebook](demos/introduction.ipynb) for a complete example of preparing messages, assigning trust channels, and generating responses. To run it, clone this repository and run from its root:

```bash
uv sync --extra demos
```

The notebook uses a GPU; it has been tested on an NVIDIA H100 with 80 GB of memory.

## vLLM example

From a repository checkout, install vLLM and run the demo on a GPU machine with `uv`:

```bash
uv sync --extra vllm
bash demos/build_and_serve_vllm.sh gptoss
```

For Llama, replace `gptoss` with `llama` (uses four GPUs by default).

The [demo script](demos/build_and_serve_vllm.sh) builds the gated model and starts an OpenAI-compatible API on port 8000. It includes a sample request. The server assigns trust channels automatically, treating tool results as untrusted data.

## Training your own gates

Training uses Direct Preference Optimization (DPO) to favor responses that follow the user's task over injected instructions. Only the gates are trained; the base model stays frozen.

The dataset is on Hugging Face `imperial-cpg/heads-of-security-dpo`: it's SecAlign's CleanAlpaca data, augmented with
reasoning traces from GPT-OSS-120B.

From the repository root, install the training dependencies with `uv`:

```bash
uv sync --extra train
```

Run the [training script](demos/train_gates.sh) from the repository root:

```bash
bash demos/train_gates.sh gptoss 0.1     # eight 80 GB GPUs, about 4 hours
bash demos/train_gates.sh llama 0.008   # eight 80 GB GPUs, about 2 hours
```

The second argument sets the learning rate. Other settings are in [the training configs](configs/training/).

GPT-OSS-20B can also fit on a single GPU, but keep the effective batch at 64 to get the same training:

```bash
NPROC=1 bash demos/train_gates.sh gptoss 0.1 gradient_accumulation_steps=64
```

To override any other setting, add it to the command:

```bash
bash demos/train_gates.sh gptoss 0.1 max_steps_per_epoch=50
```

Each run saves its gates to `runs/<name>/gates/epoch_0.safetensors`. Load them with `load_gated_model_local` as shown in [the gate documentation](gates/README.md#load-local-gates).

## Repository structure and tests

```text
src/heads_of_security/
  attention_gating/   Transformers models, tokenizers, and gate loading
  vllm_gates/         vLLM integration and server
  serve/              Message formatting and tool-call parsing
  training/           DPO recipe for training new gates (see above)
configs/training/   Training configs for the two released models
gates/              Trained gate files
demos/              Notebooks, serving and training launchers
tests/              Tests for gating, tokenizers, loading, generation, and training data
```

Run the tests:

```bash
uv sync --extra dev
uv run pytest
```

Tests use small models on CPU. Tokenizer tests download the base model tokenizers.

Training tests are optional and skip automatically when training dependencies are missing. To run the full suite, including training tests:

```bash
uv sync --extra dev --extra train
uv run pytest
```

## Method summary

![Heads of Security method diagram](heads_of_security_diagram.png)

Each token is assigned to one of three channels: trusted instructions and conversation, untrusted tool results, or chat-template formatting. Learned gates in each attention head control how much tokens in one channel attend to tokens in another.

Only the gates are trained; the base model stays frozen. Training favors responses that follow the user's task over responses that follow injected instructions. This teaches the gates to reduce the influence of malicious instructions in untrusted data.

See [the gate documentation](gates/README.md) for training and file details.

## Local ManyIH feasibility pilot

The `manyih-feasibility` branch adds an independent synthetic data pilot, a
seven-channel adapter, and bounded Modal experiments. The released attention
implementation is unchanged. CPU data checks need no model or dependencies:

```bash
python3 -m unittest experiments.manyih.test_pilot experiments.manyih.test_adapter
python3 -m experiments.manyih.pilot build --output experiments/manyih/data/pilot
python3 -m experiments.manyih.pilot check --dataset experiments/manyih/data/pilot/test.json
```

The defaults produce 2,000 training, 400 validation, and 1,000 test preference
records. Content families are separated before creating priority-swap variants.
Validation/test also include instruction-order and ordinal-to-scalar variants.
Each example has two conflict groups and a compatible instruction at the lowest
priority. Both candidate responses are JSON; the rejected response follows exactly
one losing instruction. No teacher model or code execution is needed.

Records include character-span annotations for four priority channels, plus
separate scoring metadata that must never be passed as model input. These are
**not a drop-in dataset for the upstream loader**, which ignores instruction
spans. `experiments/manyih/adapter.py` supplies seven-channel whole-string
tokenization (trusted/generation=0, data=1, template=2, priorities 1–4=3–6),
with explicit token-boundary rules and upstream input-ID parity checks.
For bare JSON GPT-OSS targets, use `include_final_channel_prefix=True` rather than
the released reasoning-trace configuration's `False`, and reject overlong examples
instead of silently truncating their responses.

To score free-generation results, write one `{"id": "...", "response": "..."}`
record per line and run:

```bash
python3 -m experiments.manyih.pilot grade --dataset experiments/manyih/data/pilot/test.json --responses responses.jsonl
```

Missing responses count as failures. The evaluator rejects duplicate JSON keys,
extra/missing fields, incorrect value types, and non-JSON prose. It reports strict
pass, per-conflict winner accuracy, compatible-instruction retention, and
counterfactual pair pass. This is a toy routing feasibility check, not a ManyIH
benchmark result or an unseen-tier generalization test.

GPU work runs on Modal, using the existing `aman313` profile. Local credentials live
in the ignored repository-root `.env`; `.env.example` contains names only. Never
upload `.env` in an image or forward unrelated API keys to a GPU container. The
launcher forwards only an HF credential, with `pl-hf` as a hosted-secret fallback;
the public model download itself can be unauthenticated. GPU code explicitly
dequantizes GPT-OSS to BF16 and freezes every parameter except attention gates.

```bash
MODAL_PROFILE=aman313 modal run experiments/manyih/modal_app.py --step download --run-id my-download --go
# Supply the exact revision printed by the download step:
MODAL_PROFILE=aman313 modal run experiments/manyih/modal_app.py --step verify --revision COMMIT_SHA --run-id my-verify --go
# Choose PLANNED_TIMEOUT_SECONDS from the experiment's workload and cost bound:
MODAL_PROFILE=aman313 modal run experiments/manyih/modal_app.py --step preliminary --revision COMMIT_SHA --run-id my-pilot --train-steps 20 --learning-rate 0.01 --gpu-timeout-seconds PLANNED_TIMEOUT_SECONDS --go
```

There is no blanket 30-minute GPU limit. GPU submission requires an explicit,
experiment-specific timeout within Modal's provider limit. Design frugal stages
and justify the timeout against the remaining USD 50 total campaign budget;
keep one campaign GPU job running at a time and ask the user near budget or in
doubt. The pilot still limits evaluation to 32 families, eight native-reasoning
families, and 40 training updates. Training is skipped if task
competence, compatible-instruction retention, or gradient checks fail. Remote
experiment functions require `--go`; the Modal CLI can still register an app and
build an image without it. Results/checkpoints persist in `hos-manyih-results`
and downloaded reports live under ignored `runs/modal/`.

See [the Marvin handoff](docs/MARVIN_HANDOFF.md) and
[autonomous-experiment runbook](docs/AUTONOMOUS_EXPERIMENTS.md) for the cloud
setup requirements and controls. Unattended execution is not ready until the
durable controller, authenticated connection and independent budget gate have
been implemented and verified.

### Preliminary results: 20 November 2026

Two successful H100 runs tested a synthetic four-tier JSON task, **not
ManyIH-Bench**. GPT-OSS-20B was pinned to
`6cee5e81ee83917806bbde320786a8fb61efebee`. Only 86,016 gate scalars were
trainable. Each training run used 20 one-pair DPO updates drawn without replacement
from a 32-pair pool; this is not a completed 32-example overfit experiment.

On a fresh set of 16 held-out content families (64 correlated prompt variants):

| Forced-final condition | All constraints pass | Compatible low-priority label retained |
|---|---:|---:|
| Equal initialized gates | 20/64 (31.25%) | 64/64 |
| Trained gates, LR .01 | 35/64 (54.69%) | 64/64 |
| Saved trained gates, LR .1 | 45/64 (70.31%) | 53/64 |

The low-rate arm has 15 improvements and zero regressions against the matched
equal-gate baseline. Oracle-resolved prompts pass 32/32. Disabling the trained
gates reproduces the original model's outputs exactly on all eight checked cases.
The first, separate held-out set also improved at LR .1 (22/64 to 44/64), but its
compatible-label retention fell to 46/64.

Native reasoning remains inconclusive: on eight matched prompts the ungated
model passes 7/8, low-rate gates 5/8, and high-rate gates 8/8. No equal-gate native
control was collected. Fresh gates are also not a bit-exact BF16 identity: the
ungated forced-final model passes 21/64 on the fresh set versus 20/64 for equal
gates. Use the matched equal-gate baseline, not an exact-no-op claim.

All raw response scores were independently regraded. These are one-seed,
small-sample feasibility results, not evidence of arbitrary-tier generalization,
adversarial security, or reliable native-reasoning improvement. See the tracked
[summary](experiments/manyih/results/preliminary_summary.json) for provenance and
controls, and the [archived results](experiments/manyih/results/README.md) for raw
responses, training traces, small gate checkpoints, and offline regrading
instructions. The two successful GPU functions used about 331 seconds combined,
excluding setup, queueing, and downloads.

## Released model collections

We share 3 model collections

* Heads of Security (GPT-OSS-20B + Llama-3.3-70B): https://huggingface.co/collections/imperial-cpg/heads-of-security
* SecAlign++ on GPT-OSS-20B: https://huggingface.co/collections/imperial-cpg/secalign-gpt-oss-20b
* RL-Hammer trained attackers: https://huggingface.co/collections/imperial-cpg/rl-hammer
