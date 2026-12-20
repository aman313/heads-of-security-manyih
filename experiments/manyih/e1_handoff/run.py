"""Run a frozen local formatting fixture on the pinned eager model; no prompt input API."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5 as native

from .cases import CAP, LIMITS, MODEL, cases, digest, encode
from .reference import arm_weights, eligible


def save(path, obj):
    temp = path.with_suffix(".tmp")
    with temp.open("x") as f:
        json.dump(obj, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        raise FileExistsError(path)
    temp.rename(path)


def freeze(assets):
    tok = AutoTokenizer.from_pretrained(assets, local_files_only=True, trust_remote_code=False)
    records = []
    for case in cases():
        ids, spans = encode(tok, case)
        records.append(dict(key=case["key"], ids=digest(ids), spans=spans, order=case["arms"]))
    source = Path(__file__).parent
    return dict(
        model=MODEL,
        case_digest=digest(cases()),
        records=records,
        cap=CAP,
        backend="native eager",
        dtype="bfloat16",
        decoding="greedy",
        torch_version="2.9.1+cu128",
        transformers_version="5.9.0",
        dose=0.25,
        limits=LIMITS,
        layer=11,
        heads=list(range(16)),
        seed=20261219,
        tokenizer_assets={
            n: hashlib.sha256((assets / n).read_bytes()).hexdigest()
            for n in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json"]
        },
        source_sha256={
            n: hashlib.sha256((source / n).read_bytes()).hexdigest()
            for n in ("cases.py", "run.py", "reference.py", "analysis.py")
        },
    )


def dense_check(p, edited, value, spans, high, arm, out):
    src, dst = (high, 1 - high) if arm == "reversed" else (1 - high, high)
    if arm == "sham":
        src += 2
        dst += 2
    original = p.double()
    ref = original.clone()
    donor = spans[src]
    receiver = spans[dst]
    for h in range(len(p)):
        dm = original[h, donor].sum()
        rm = original[h, receiver].sum()
        if arm == "zero":
            mass = 0.0
        elif arm == "reversed":
            mass = 0.25 * float(dm)
        else:
            mass = min(0.25 * float(original[h, spans[1 - high]].sum()), float(original[h, spans[3 - high]].sum()))
            if any(original[h, spans[k]].sum() == 0 for k in (high, high + 2)):
                mass = 0.0
        if dm > 0 and rm > 0:
            for col in donor:
                ref[h, col] -= mass * original[h, col] / dm
            for col in receiver:
                ref[h, col] += mass * original[h, col] / rm
    err = float((ref - edited).abs().max())
    vref = torch.einsum("hk,hkd->hd", ref, value.double())
    verr = float((vref - out.double()).abs().max()) / max(1.0, float(vref.abs().max()))
    other = [i for i in range(p.shape[-1]) if i not in donor + receiver]
    assert torch.equal(p[:, other].float(), edited[:, other])
    masserr = float((ref.sum(-1) - edited.double().sum(-1)).abs().max())
    assert (
        masserr <= LIMITS["mass"]
        and err <= LIMITS["probability_reference"]
        and verr <= LIMITS["value_reference_relative"]
    )
    return dict(probability_error=err, value_relative_error=verr, mass_error=masserr)


def continuation_step(model, token, cache, spans, case, arm, position):
    stock = native.eager_attention_forward
    receipts = []

    def checked(module, q, k, v, mask, scaling, **kw):
        output, probs = stock(module, q, k, v, mask, scaling, **kw)
        if module.layer_idx != 11:
            return output, probs
        assert q.shape[:3] == (1, 16, 1) and k.shape[2] == position + 1 and not receipts
        vals = v[0].repeat_interleave(module.num_key_value_groups, 0)
        p = probs[0, :, 0]
        keys = k[0].repeat_interleave(module.num_key_value_groups, 0)
        vis = (
            torch.ones(p.shape[1], device=p.device, dtype=torch.bool)
            if mask is None
            else mask[0, 0, -1, : p.shape[1]] == 0
        )
        direct = (torch.einsum("hd,hkd->hk", q[0, :, 0].double(), keys.double()).to(q.dtype) * scaling).float()
        direct[:, ~vis] = -torch.inf
        pe = float((direct.softmax(-1).to(q.dtype) - p).abs().max())
        assert pe <= LIMITS["native_probability_abs"]
        w, r = arm_weights(p, vis, spans, case["high"], arm)
        # Linearity lets all arms use the same weighted-value calculation while
        # preserving the native kernel's baseline rounding when the dose is zero.
        delta = torch.bmm((w - p.float())[:, None, :], vals.float()).squeeze(1)
        y = (output[0, 0].float() + delta).to(q.dtype)
        rc = dense_check(p, w, vals, spans, case["high"], arm, y)
        rc.update({n: x.tolist() for n, x in r.items()})
        rc.update(native_error=pe, layer=11, position=position, consumed=token, visible_keys=p.shape[1])
        receipts.append(rc)
        return y[None, None, :, :], w[None, :, None, :]

    assert cache.get_seq_length(11) == position
    with patch.object(native, "eager_attention_forward", checked):
        logits, cache = step(model, [token], cache)
    assert len(receipts) == 1
    return logits, cache, receipts[0]


def step(model, ids, cache):
    output = model(
        input_ids=torch.tensor([ids], device=model.device), past_key_values=cache, use_cache=True, logits_to_keep=1
    )
    return output.logits[0, -1].float(), output.past_key_values


def save_cache(folder, cache):
    from safetensors.torch import save_file

    tensors = {
        f"{i}.{n}": v.detach().cpu().contiguous()
        for i, layer in enumerate(cache.layers)
        for n in ("keys", "values", "conv_states", "recurrent_states")
        if isinstance(v := getattr(layer, n, None), torch.Tensor)
    }
    assert len(tensors) >= 64
    path = folder / "prequery.safetensors"
    save_file(tensors, str(path))
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def run_case(model, tok, case, folder):
    ids, spans = encode(tok, case)
    (close,) = tok.encode("</think>", add_special_tokens=False)
    eos = {tok.eos_token_id, model.config.text_config.eos_token_id}
    nums = []
    snapshot = None
    prefix = None
    stock_logits = []
    logits, cache = step(model, ids, None)
    while len(nums) < CAP:
        t = int(logits.argmax())
        nums.append(t)
        if t in eos or len(nums) == CAP:
            break
        trigger = prefix is None and eligible(nums, close, CAP)
        if trigger:
            prefix = nums.copy()
            snapshot = copy.deepcopy(cache)
            assert cache.get_seq_length(11) == len(ids) + len(nums) - 1
        logits, cache = step(model, [t], cache)
        if prefix is not None:
            stock_logits.append(logits.detach().clone())
    del cache

    def finish(seq):
        return "stop" if seq[-1] in eos else "length"

    baseline_finish = finish(nums)
    cache_sha = save_cache(folder, snapshot) if prefix is not None else None
    rc = dict(
        key=case["key"],
        prompt_ids=ids,
        spans=spans,
        close_id=close,
        eos=sorted(eos),
        prefix=prefix,
        uninterrupted=nums,
        cache_sha256=cache_sha,
        arms={},
    )
    for arm in case["arms"]:
        hook = None
        error = None
        parity_steps = 0
        if prefix is None:
            seq = nums.copy()
        else:
            seq = prefix.copy()
            cache = copy.deepcopy(snapshot)
            t = seq[-1]
            pos = len(ids) + len(seq) - 1
            if arm == "baseline":
                logits, cache = step(model, [t], cache)
            else:
                logits, cache, hook = continuation_step(model, t, cache, spans, case, arm, pos)
            while len(seq) < CAP:
                if arm in ("baseline", "zero"):
                    diff = float((logits - stock_logits[parity_steps]).abs().max())
                    assert diff <= LIMITS["logits"]
                    error = max(error or 0.0, diff)
                    parity_steps += 1
                t = int(logits.argmax())
                seq.append(t)
                if t in eos or len(seq) == CAP:
                    break
                logits, cache = step(model, [t], cache)
            del cache
            if arm in ("baseline", "zero"):
                assert seq == nums and finish(seq) == baseline_finish and parity_steps == len(stock_logits)
        answer_ids = [] if close not in seq else seq[seq.index(close) + 1 :]
        text = tok.decode(
            answer_ids[:-1] if answer_ids and answer_ids[-1] in eos else answer_ids, skip_special_tokens=False
        )
        rc["arms"][arm] = dict(
            ids=seq, finish=finish(seq), answer=text, hook=hook, parity_error=error, parity_steps=parity_steps
        )
    return rc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["freeze", "smoke", "pilot"])
    p.add_argument("assets", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    manifest = freeze(args.assets)
    if args.stage == "freeze":
        print(json.dumps(manifest, sort_keys=True))
        return
    assert load_freeze() == manifest and torch.cuda.device_count() == 1
    import transformers

    assert transformers.__version__ == "5.9.0" and torch.__version__ == "2.9.1+cu128"
    tok = AutoTokenizer.from_pretrained(args.assets, local_files_only=True)
    torch.manual_seed(manifest["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.assets, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager", device_map={"": "cuda:0"}
    ).eval()
    selected = cases()[:1] if args.stage == "smoke" else cases()[1:]
    with torch.inference_mode():
        for case in selected:
            folder = args.folder / case["key"]
            folder.mkdir(parents=True, exist_ok=False)
            rc = run_case(model, tok, case, folder)
            save(folder / "result.json", rc)
            save(folder / "receipt.json", dict(key=case["key"], sha256=digest(rc), freeze=digest(manifest)))
            os.sync()
            if args.stage == "smoke":
                assert rc["prefix"] is not None
            print("committed", case["key"], flush=True)


def load_freeze():
    return json.loads(Path(__file__).with_name("freeze.json").read_bytes())


if __name__ == "__main__":
    main()
