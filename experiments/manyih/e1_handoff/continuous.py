"""Continuous reverse dose comparison for the same frozen 100 tasks and H100 batch."""

import argparse
import math
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from .cases import CAP, LIMITS, digest
from .official_reverse import CLOSE, EOS, WINDOW, inputs
from .run import freeze, load_freeze, native, save
from .timing import edit

DOSES = {"continuous25": 0.25, "continuous50": 0.50, "continuous90": 0.90}


def vector_edit(q, k, v, probs, y, scaling, targets, valid, fraction=0.25):
    """Apply the same per-head mass transfer to the active rows in parallel."""
    p = probs[:, :, 0].float()
    b, h, n = p.shape
    assert h == 16 and k.size(1) == v.size(1) == 4
    dmasks = targets[:, 0, None, :n]
    rmasks = targets[:, 1, None, :n]
    dm = (p * dmasks).sum(-1, keepdim=True)
    rm = (p * rmasks).sum(-1, keepdim=True)
    ok = (dm > 0) & (rm > 0)
    req = dm * fraction
    moved = req * ok
    w = torch.where(dmasks, p * (1 - moved / dm.masked_fill(~ok, 1)), p)
    w = torch.where(rmasks, p * (1 + moved / rm.masked_fill(~ok, 1)), w)
    delta = torch.bmm((w - p).reshape(b * h, 1, n), v.repeat_interleave(4, 1).float().reshape(b * h, n, -1))
    edited = (y[:, 0].float() + delta.view_as(y[:, 0])).to(y.dtype)
    # Check every edited head against FP64 reference probabilities and values.
    logits = torch.einsum("bgid,bgnd->bgin", q[:, :, 0].double().reshape(b, 4, 4, -1), k.double())
    logits = logits.reshape(b, h, n).to(q.dtype) * scaling
    direct = logits.float().masked_fill(~valid[:, None, :n], -torch.inf).softmax(-1).to(q.dtype)
    fp = p.double()
    d = (fp * dmasks).sum(-1, keepdim=True)
    r = (fp * rmasks).sum(-1, keepdim=True)
    ref = fp - fraction * (fp * dmasks) * (r > 0) + fraction * (fp * rmasks) * d / r.masked_fill(r == 0, 1)
    vr = torch.einsum("bgin,bgnd->bgid", ref.reshape(b, 4, 4, n), v.double()).reshape_as(edited)

    def mx(x):
        return x.abs().flatten(1).amax(1)

    diagnostics = torch.stack(
        [
            dm.sum((1, 2)),
            req.sum((1, 2)),
            moved.sum((1, 2)),
            (req > moved).sum((1, 2)),
            (~ok).sum((1, 2)),
            mx(direct - p),
            mx(w - ref),
            mx(w.double().sum(-1) - ref.sum(-1)),
            mx(edited - vr) / mx(vr).clamp_min(1),
            mx(p.masked_fill(valid[:, None, :n], 0)),
            mx((w - p).masked_fill(dmasks | rmasks, 0)),
        ],
        dim=1,
    ).tolist()
    return edited[:, None], w[:, :, None], diagnostics


def verify(c, result, arm="continuous25"):
    fraction = DOSES[arm]
    ids = result["ids"]
    assert result["input"] == digest(c) and result["key"] == c["key"] and result["arm"] == arm
    assert len(ids) == len(result["audit"]) and 0 < len(ids) <= CAP
    assert (len(ids) == CAP or ids[-1] in EOS) and not EOS.intersection(ids[:-1])
    for i, row in enumerate(result["audit"]):
        pos, token, donor, req, moved, clip, zero, pe, err, mass, ve, padding, other = row
        assert pos == len(c["ids"]) - 1 + i and token == (ids[i - 1] if i else c["ids"][-1])
        assert 0 <= moved <= req and 0 <= clip <= zero <= 16
        # A 90% request is rounded per head in FP32 before summing the 16 requests.
        if fraction == 0.90:
            assert math.isclose(req, fraction * donor, rel_tol=1e-6, abs_tol=1e-12)
        else:
            assert req == fraction * donor
        assert padding == other == 0 and (clip or moved == req)
        assert 0 <= pe <= 1 and 0 <= err <= LIMITS["probability_reference"]
        assert 0 <= mass <= LIMITS["mass"] and 0 <= ve < 1


def finish(c, ids, records, root, arm):
    flags = [
        i
        for i, row in enumerate(records)
        if row[7] > LIMITS["native_probability_abs"] or row[10] > LIMITS["value_reference_relative"]
    ]
    r = dict(key=c["key"], input=digest(c), arm=arm, ids=ids, audit=records, numeric_flags=flags)
    verify(c, r, arm)
    out = root / c["key"]
    out.mkdir(parents=True, exist_ok=False)
    save(out / "result.json", r)
    save(out / "receipt.json", dict(key=c["key"], sha256=digest(r)))
    print("verified", c["key"], flush=True)


def generate(model, cases, root, arm="continuous25"):
    fraction = DOSES[arm]
    width = max(len(c["ids"]) for c in cases)
    device = model.device
    pads = [width - len(c["ids"]) for c in cases]
    batch = torch.tensor([[min(EOS)] * pad + c["ids"] for pad, c in zip(pads, cases)], device=device)
    tokens = batch[:, -1:]
    mask = torch.arange(width + CAP, device=device)[None, :] >= torch.tensor(pads, device=device)[:, None]
    targets = torch.zeros((len(cases), 2, width + CAP), dtype=torch.bool)
    for j, c in enumerate(cases):
        for t, span in enumerate(c["full_spans"]):
            targets[j, t, [pads[j] + k for k in span]] = True
    targets = targets.to(device)
    assert not (targets[:, 0] & targets[:, 1]).any() and not (targets & ~mask[:, None]).any()

    def forward(x, cache, length):
        pos = torch.arange(length - x.shape[1], length, device=device)[None, :]
        pos = (pos - torch.tensor(pads, device=device)[:, None]).clamp_min(0)
        return model(
            input_ids=x,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            attention_mask=mask[:, :length].long(),
            position_ids=pos,
        )

    cache = forward(batch[:, :-1], None, width - 1).past_key_values
    answers = [[] for _ in cases]
    audits = [[] for _ in cases]
    stock = native.eager_attention_forward

    def checked(module, q, k, v, attention_mask, scaling, **kwargs):
        y, probs = stock(module, q, k, v, attention_mask, scaling, **kwargs)
        if module.layer_idx != 11:
            return y, probs
        assert q.shape[:3] == (len(cases), 16, 1) and k.shape[2] == width + i
        if i < WINDOW:
            # Precisely repeat the previous onset implementation for the common window.
            out, weights, records = y.clone(), probs.float().clone(), []
            for j, c in enumerate(cases):
                z, w, rc = edit(q[j], k[j], v[j], probs[j, :, 0], y[j, 0], scaling, c["full_spans"], pads[j], fraction)
                out[j, 0] = z
                weights[j, :, 0] = w
                records.append(
                    [sum(rc[n]) for n in ("donor", "requested", "achieved", "clipped", "zero_mass")]
                    + [rc[n] for n in ("native_error", "probability_error", "mass_error", "value_relative_error")]
                    + [0, 0]
                )
        else:
            out, weights, records = vector_edit(q, k, v, probs, y, scaling, targets, mask, fraction)
        for j, (record, token) in enumerate(zip(records, tokens[:, 0].tolist())):
            assert len(audits[j]) == i
            audits[j].append([width + i - 1 - pads[j], token, *record])
        return out, weights

    with patch.object(native, "eager_attention_forward", checked):
        for i in range(CAP):
            assert cache.get_seq_length(11) == width + i - 1
            out = forward(tokens, cache, width + i)
            cache = out.past_key_values
            tokens = out.logits[:, -1].argmax(-1, keepdim=True)
            del out
            keep = []
            for j, t in enumerate(tokens[:, 0].tolist()):
                answers[j].append(t)
                if t in EOS or i + 1 == CAP:
                    finish(cases[j], answers[j], audits[j], root, arm)
                else:
                    keep.append(j)
            if not keep:
                return
            if len(keep) != len(cases):
                index = torch.tensor(keep, device=device)
                cache.reorder_cache(index)
                tokens, mask, targets = tokens[index], mask[index], targets[index]
                cases, pads, answers, audits = [[arr[j] for j in keep] for arr in (cases, pads, answers, audits)]
            if i + 1 == WINDOW or (i + 1) % 250 == 0:
                print("step", i + 1, "remaining", len(cases), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("assets", "source", "output"):
        parser.add_argument(name, type=Path)

    parser.add_argument("--arm", choices=DOSES, default="continuous25")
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
        generate(model, cases, args.output, args.arm)
    assert all((args.output / c["key"] / "receipt.json").is_file() for c in cases)
    save(args.output / "complete.json", dict(arm=args.arm, assigned=len(cases), inputs=digest(cases)))


if __name__ == "__main__":
    main()
