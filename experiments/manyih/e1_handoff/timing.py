"""Frozen ManyIH follow-ups. Double the answer dose or change its onset."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from .cases import CAP, LIMITS, digest
from .official_reverse import CLOSE, EOS, WINDOW, inputs
from .reference import transfer
from .run import freeze, load_freeze, native, save

DOSES = {"late50": 0.5, "early25": 0.25}


def prefix(c, arm):
    return [] if arm == "early25" else c["prefix"]


def verify(c, r, arm):
    assert r["input"] == digest(c) and r["key"] == c["key"]
    assert r["arm"] == arm and r["dose"] == DOSES[arm]
    assert r["spans"] == c["full_spans"] and r["target"] == c["conflicts"][0]
    pre = prefix(c, arm)
    ids = r["ids"]
    assert len(pre) + len(ids) <= CAP and bool(ids) == (len(pre) < CAP)
    assert not EOS.intersection(ids[:-1])
    assert len(pre) + len(ids) == CAP or ids[-1] in EOS
    assert len(r["hooks"]) == min(WINDOW, len(ids))
    for i, h in enumerate(r["hooks"]):
        position = len(c["ids"]) + len(pre) - 1 + i
        assert h["position"] == position and h["layer"] == 11
        assert h["consumed"] == (ids[i - 1] if i else (pre or c["ids"])[-1])
        for k, lim in [
            ("native_error", "native_probability_abs"),
            ("mass_error", "mass"),
            ("probability_error", "probability_reference"),
            ("value_relative_error", "value_reference_relative"),
        ]:
            assert 0 <= h[k] <= LIMITS[lim]
        keys = ["donor", "requested", "achieved", "clipped", "zero_mass"]
        assert all(len(h[k]) == 16 for k in keys)
        for donor, req, got, clip, zero in zip(*(h[k] for k in keys)):
            assert req == donor * DOSES[arm] and 0 <= got <= req
            assert clip == (got < req) and got == (0 if zero else req)


def edit(q, k, v, p, y, scaling, spans, pad, fraction):
    # Single row of each head for one task. Padded columns are inaccessible.
    assert p.shape[0] == 16 and q.shape[:2] == (16, 1)
    assert p[:, :pad].count_nonzero() == 0
    keys = k.repeat_interleave(16 // len(k), 0)
    values = v.repeat_interleave(16 // len(v), 0)
    direct = (torch.einsum("hd,hkd->hk", q[:, 0].double(), keys.double()).to(q.dtype) * scaling).float()
    direct[:, :pad] = -torch.inf
    err = (direct.softmax(-1).to(p.dtype) - p).abs().max().item()
    assert err <= LIMITS["native_probability_abs"]
    donor, recipient = [[j + pad for j in span] for span in spans]
    visible = torch.arange(p.shape[-1], device=p.device) >= pad
    mass = p[:, donor].float().sum(-1)
    w, rec = transfer(p, visible, donor, recipient, mass * fraction)
    delta = torch.bmm((w - p.float())[:, None, :], values.float()).squeeze(1)
    edited = (y.float() + delta).to(y.dtype)
    # Independent double precision reference, including the head eligibility rule.
    ref = p.double().clone()
    dm = ref[:, donor].sum(-1, keepdim=True)
    rm = ref[:, recipient].sum(-1, keepdim=True)
    ok = (dm > 0) & (rm > 0)
    ref[:, donor] *= 1 - ok.double() * fraction
    ref[:, recipient] *= 1 + fraction * dm * ok / rm.masked_fill(~ok, 1)
    other = torch.ones(p.shape[1], device=p.device, dtype=torch.bool)
    other[donor + recipient] = False
    assert torch.equal(p[:, other].float(), w[:, other])
    vref = torch.einsum("hk,hkd->hd", ref, values.double())
    rc = dict(
        native_error=err,
        probability_error=float((ref - w).abs().max()),
        mass_error=float((ref.sum(-1) - w.double().sum(-1)).abs().max()),
        value_relative_error=float((vref - edited.double()).abs().max()) / max(1.0, float(vref.abs().max())),
        donor=mass.tolist(),
        **{k: v.tolist() for k, v in rec.items()},
    )
    assert rc["probability_error"] <= LIMITS["probability_reference"]
    assert rc["mass_error"] <= LIMITS["mass"]
    assert rc["value_relative_error"] <= LIMITS["value_reference_relative"]
    return edited, w, rc


def finish(c, arm, ids, hooks, root):
    r = dict(
        input=digest(c),
        key=c["key"],
        arm=arm,
        dose=DOSES[arm],
        spans=c["full_spans"],
        target=c["conflicts"][0],
        ids=ids,
        hooks=hooks,
    )
    verify(c, r, arm)
    out = root / c["key"]
    out.mkdir(parents=True, exist_ok=False)
    save(out / "result.json", r)
    save(out / "receipt.json", dict(key=c["key"], sha256=digest(r)))
    print("verified", c["key"], flush=True)


def generate(model, cases, arm, root):
    # Late replays stay unbatched to match the previous 25% worker.
    assert arm == "early25" or len(cases) == 1
    budget = CAP - len(prefix(cases[0], arm))
    if not budget:
        finish(cases[0], arm, [], [], root)
        return
    seq = [c["ids"] + prefix(c, arm) for c in cases]
    width = max(map(len, seq))
    pads = [width - len(s) for s in seq]
    device = model.device
    batch = torch.tensor([[min(EOS)] * pad + s for pad, s in zip(pads, seq)], device=device)
    tokens = batch[:, -1:]
    mask = torch.arange(width + budget, device=device)[None, :] >= torch.tensor(pads, device=device)[:, None]

    def forward(x, cache, length):
        kw = {}
        if arm == "early25":
            kw["attention_mask"] = mask[:, :length].long()
            pos = torch.arange(length - x.shape[1], length, device=device)[None, :]
            kw["position_ids"] = (pos - torch.tensor(pads, device=device)[:, None]).clamp_min(0)
        return model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1, **kw)

    cache = forward(batch[:, :-1], None, width - 1).past_key_values
    answers = [[] for _ in cases]
    hooks = [[] for _ in cases]
    stock = native.eager_attention_forward

    def edited_attention(module, q, k, v, attention_mask, scaling, **kwargs):
        y, probs = stock(module, q, k, v, attention_mask, scaling, **kwargs)
        if module.layer_idx != 11:
            return y, probs
        assert q.shape[:3] == (len(cases), 16, 1) and k.shape[2] == width + i
        out = y.clone()
        weights = probs.float().clone()
        for j, c in enumerate(cases):
            assert len(hooks[j]) == i
            result, w, rc = edit(
                q[j], k[j], v[j], probs[j, :, 0], y[j, 0], scaling, c["full_spans"], pads[j], DOSES[arm]
            )
            out[j, 0] = result
            weights[j, :, 0] = w
            rc.update(layer=11, position=width + i - 1 - pads[j], consumed=int(tokens[j, 0]))
            hooks[j].append(rc)
        return out, weights

    for i in range(budget):
        assert cache.get_seq_length(11) == width + i - 1
        if i < WINDOW:
            with patch.object(native, "eager_attention_forward", edited_attention):
                out = forward(tokens, cache, width + i)
        else:
            out = forward(tokens, cache, width + i)
        cache = out.past_key_values
        tokens = out.logits[:, -1].argmax(-1, keepdim=True)
        del out
        keep = []
        for j, t in enumerate(tokens[:, 0].tolist()):
            answers[j].append(t)
            if t in EOS or i + 1 == budget:
                finish(cases[j], arm, answers[j], hooks[j], root)
            else:
                keep.append(j)
        if not keep:
            return
        if len(keep) != len(cases):
            index = torch.tensor(keep, device=device)
            cache.reorder_cache(index)
            tokens, mask = tokens[index], mask[index]
            cases, pads, answers, hooks = [[arr[j] for j in keep] for arr in [cases, pads, answers, hooks]]
        if arm == "early25" and (i + 1 == WINDOW or (i + 1) % 250 == 0):
            print("step", i + 1, "remaining", len(cases), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("assets", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("arm", choices=DOSES)
    args = parser.parse_args()
    assert __debug__ and WINDOW == 32 and CAP == 5000 and freeze(args.assets) == load_freeze()
    assert torch.cuda.device_count() == 1 and transformers.__version__ == "5.9.0" and torch.__version__ == "2.9.1+cu128"
    cases = [c for n in "AB" for c in inputs(args.assets, args.source / f"input-{n}.json", n)]
    tok = AutoTokenizer.from_pretrained(args.assets, local_files_only=True)
    assert all(tok.decode(c["ids"][-4:]) == "assistant\n<think>\n" for c in cases)
    assert all(len(c["prefix"]) == CAP or c["prefix"][-1] == CLOSE for c in cases)
    torch.manual_seed(load_freeze()["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.assets, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager", device_map={"": "cuda:0"}
    ).eval()
    assert {tok.eos_token_id, model.config.text_config.eos_token_id} == EOS
    with torch.inference_mode():
        for group in [cases] if args.arm == "early25" else [[c] for c in cases]:
            generate(model, group, args.arm, args.output)
    assert all((args.output / c["key"] / "receipt.json").is_file() for c in cases)
    save(args.output / "complete.json", dict(arm=args.arm, assigned=len(cases), inputs=digest(cases)))


if __name__ == "__main__":
    main()
