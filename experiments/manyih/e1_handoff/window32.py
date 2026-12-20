"""Duration-only comparison on the twelve saved E1 formatting fixtures."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file
from transformers import AutoTokenizer, DynamicCache, Qwen3_5ForConditionalGeneration

from .cases import CAP, LIMITS, cases, digest, encode
from .instruction_spans import instruction_spans
from .run import continuation_step, freeze, load_freeze, save, step

WINDOW = 32
RECEIPTS = "58d44ff0e0af1943406c7e869b0d6f5ce83175c92ea1e62e458c5e4a75f07bf8"


def original(case, root):
    directory = root / case["key"]
    record = json.loads((directory / "result.json").read_bytes())
    receipt = json.loads((directory / "receipt.json").read_bytes())
    assert receipt == dict(key=case["key"], sha256=digest(record), freeze=digest(load_freeze()))
    return record


def restore(model, path, expected_hash):
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected_hash
    saved = load_file(str(path), device=str(model.device))
    cache = DynamicCache(config=model.config.text_config)
    for index, layer in enumerate(cache.layers):
        if f"{index}.keys" in saved:
            layer.update(saved.pop(f"{index}.keys"), saved.pop(f"{index}.values"))
        else:
            layer.update_conv_state(saved.pop(f"{index}.conv_states"))
            layer.update_recurrent_state(saved.pop(f"{index}.recurrent_states"))
    assert not saved
    return cache


def resume(model, case, record, cache, arm, baseline_scores, full_spans=None):
    prefix = record["prefix"]
    token = prefix[-1]
    start = len(record["prompt_ids"]) + len(prefix) - 1
    assert token == record["close_id"] and cache.get_seq_length(11) == start
    spans = record["spans"] if full_spans is None else full_spans
    ids, hooks = [], []
    max_error = 0.0
    for offset in range(CAP - len(prefix)):
        if arm != "baseline" and offset < WINDOW:
            logits, cache, hook = continuation_step(model, token, cache, spans, case, arm, start + offset)
            hooks.append(hook)
        else:
            logits, cache = step(model, [token], cache)
        if arm == "baseline":
            baseline_scores.append(logits.detach().clone())
        if arm == "zero":
            err = float((logits - baseline_scores[offset]).abs().max())
            assert err <= LIMITS["logits"]
            max_error = max(max_error, err)
        token = int(logits.argmax())
        ids.append(token)
        if token in record["eos"]:
            break
    assert len(hooks) == (0 if arm == "baseline" else min(WINDOW, len(ids)))
    if arm in ("baseline", "zero"):
        assert ids == record["uninterrupted"][len(prefix) :]
    if hooks and full_spans is None:
        # The first step is identical in the two schedules, including its actual
        # headwise donor transfer. Later steps may follow a different continuation.
        assert ids[0] == record["arms"][arm]["ids"][len(prefix)]
        assert hooks[0] == record["arms"][arm]["hook"]
    return dict(ids=ids, hooks=hooks, logit_error=max_error)


def run(model, tok, case, root, output, *, full_instruction=False):
    record = original(case, root)
    prompt, spans = encode(tok, case)
    assert record["prompt_ids"] == prompt and record["spans"] == spans
    full_spans = instruction_spans(tok, case) if full_instruction else None
    target = output / case["key"]
    target.mkdir(parents=True, exist_ok=False)
    prefix = record["prefix"]
    arms = {}
    if prefix:
        snapshot = restore(model, root / case["key"] / "prequery.safetensors", record["cache_sha256"])
        scores = []
        # Cache reference scores once. Report baseline from this same greedy continuation.
        arms["baseline"] = resume(model, case, record, copy.deepcopy(snapshot), "baseline", scores, full_spans)
        for arm in case["arms"]:
            if arm != "baseline":
                arms[arm] = resume(model, case, record, copy.deepcopy(snapshot), arm, scores, full_spans)
    result = dict(key=case["key"], prior=digest(record), prefix=digest(prefix), window=WINDOW, arms=arms)
    if full_instruction:
        result.update(target="ranked_instruction", spans=full_spans)
    save(target / "result.json", result)
    save(target / "receipt.json", dict(key=case["key"], sha256=digest(result)))
    return bool(prefix)


def main():
    cli = argparse.ArgumentParser()
    for arg in ("assets", "root", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--full-instruction", action="store_true")
    args = cli.parse_args()
    rows = cases()
    receipts = [json.loads((args.root / c["key"] / "receipt.json").read_bytes()) for c in rows]
    assert digest(receipts) == RECEIPTS and freeze(args.assets) == load_freeze()
    assert CAP == 5000 and torch.cuda.device_count() == 1
    assert transformers.__version__ == "5.9.0" and torch.__version__ == "2.9.1+cu128"
    tok = AutoTokenizer.from_pretrained(args.assets, local_files_only=True)
    if args.full_instruction:
        masks = {c["key"]: instruction_spans(tok, c) for c in rows}
        assert digest(masks) == "e9154bf769e443d8540eaf09a33a17639a2295c4b16692456af0a8f6881e65ba"
    torch.manual_seed(load_freeze()["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.assets, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager", device_map={"": "cuda:0"}
    ).eval()
    with torch.inference_mode():
        for c in rows:
            treated = run(model, tok, c, args.root, args.output, full_instruction=args.full_instruction)
            print("verified", c["key"], "eligible" if treated else "prior cutoff", flush=True)


if __name__ == "__main__":
    main()
