"""Qwen3.5-9B paired full and linear screen, frozen inputs from E2 discovery."""

import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from tokenizers import Tokenizer
from transformers import Qwen3_5ForConditionalGeneration

from ..e1_handoff.official_reverse import CLOSE, EOS, masks
from ..e1_handoff.run import freeze, load_freeze, native, save
from ..e2_layers.sweep import edit

FULL = tuple(range(11, 32, 4))
LINEAR = tuple(i for i in range(11, 32) if i not in FULL)
ARMS = ("B", "Z", "F", "R", "J")
CAP = 5000


def load(source, assets, split):
    manifest = json.loads(Path(__file__).with_name("inputs.json").read_bytes())
    raw = (source / f"input-{split}.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest[split]
    cases = json.loads(raw)["cases"]
    tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
    assert len(cases) == len({c["task"] for c in cases}) == 50
    for c in cases:
        assert masks(tok, c) == c["full"] and "gen" not in c
        assert tok.decode(c["ids"][-4:], skip_special_tokens=False) == "assistant\n<think>\n"
    return cases


def rel(x, ref):
    def norm(t):
        return t.float().flatten(1).norm(dim=1)

    return norm(x.float() - ref.float()) / norm(ref).clamp_min(1)


def split_prefill(q, k, v, g, beta, mask, y, state, check_scan):
    # Use exactly the pinned kernel's order of normalization and dtype conversion.
    q, k = native.l2norm(q).float(), native.l2norm(k).float()

    def chunk(values):
        return native.torch_chunk_gated_delta_rule(q, k, values, g, beta, output_final_state=True)

    h, lower = mask[:, 0], mask[:, 1]
    yy, ss = chunk(v.float())
    yh, sh = chunk(v.float() * h[:, :, None, None])
    yl, sl = chunk(v.float() * lower[:, :, None, None])
    yo, so = chunk(v.float() * (~(h | lower))[:, :, None, None])
    errors = [rel(sh + sl + so, ss).max(), rel(yh + yl + yo, yy).max(), rel(ss, state).max(), rel(yy, y).max()]
    if check_scan:
        yr, sr = native.torch_recurrent_gated_delta_rule(q[:1], k[:1], v[:1].float(), g[:1], beta[:1], None, True)
        errors.extend([rel(yr, yy[:1]).max(), rel(sr, ss[:1]).max()])
    numbers = torch.stack(errors).tolist()
    assert all(0 <= x <= (0.01 if i in (2, 3) else 0.0001) for i, x in enumerate(numbers)), numbers
    return sl - sh, numbers


def transition(diff, q, k, g, beta):
    # The HF cache stores K x V. No new target write occurs during decoding.
    k = native.l2norm(k[:, 0]).float()
    q = native.l2norm(q[:, 0]).float() * (q.shape[-1] ** -0.5)
    diff.mul_(g[:, 0].float().exp()[..., None, None])
    pred = (diff * k[..., None]).sum(-2)
    diff.sub_(k[..., None] * (pred * beta[:, 0].float()[..., None])[..., None, :])
    return (diff * q[..., None]).sum(-2)


def modules(model):
    m = {x.layer_idx: x for x in model.modules() if isinstance(x, native.Qwen3_5GatedDeltaNet) and x.layer_idx >= 11}
    assert tuple(m) == LINEAR
    return m


def prefill_hook(fn, layer, target, states, errors, check):
    def wrapped(q, k, v, g, beta, **kw):
        assert kw["initial_state"] is None and kw["use_qk_l2norm_in_kernel"]
        out, st = fn(q, k, v, g=g, beta=beta, **kw)
        states[layer], errors[layer] = split_prefill(q, k, v, g, beta, target, out, st, check)
        return out, st

    return wrapped


class Edits:
    def __init__(self, states, span, arms):
        self.states = states
        self.span = span
        self.arms = arms
        self.fraction = torch.tensor([0.5 if a in ("F", "J") else 0.0 for a in arms], device=span.device)[:, None, None]
        self.gain = torch.tensor([0.5 if a in ("R", "J") else 0.0 for a in arms], device=span.device)[:, None, None]
        self.instrument = torch.tensor([a != "B" for a in arms], device=span.device)[:, None, None]

    def compact(self, ix, keep):
        self.span, self.fraction, self.gain, self.instrument = [
            x[ix] for x in (self.span, self.fraction, self.gain, self.instrument)
        ]
        self.arms = [self.arms[i] for i in keep]
        for layer in LINEAR:
            self.states[layer] = self.states[layer].index_select(0, ix)

    def linear(self, fn, layer):
        def wrapped(q, k, v, g, beta, **kw):
            assert q.size(1) == 1 and kw["use_qk_l2norm_in_kernel"]
            y, st = fn(q, k, v, g=g, beta=beta, **kw)
            delta = transition(self.states[layer], q, k, g, beta)
            raw = y[:, 0]
            changed = (raw.float() + self.gain * delta).to(raw.dtype)
            actual = torch.where(self.instrument, changed, raw)
            self.lin[layer] = torch.stack(
                [rel(actual, raw), (actual != raw).flatten(1).any(1).float(), delta.flatten(1).norm(dim=1)], dim=1
            )
            return actual[:, None].contiguous(), st

        return wrapped

    def full(self, fn):
        def wrapped(module, q, k, v, attention_mask, scaling, **kw):
            y, p = fn(module, q, k, v, attention_mask, scaling, **kw)
            layer = module.layer_idx
            if layer < 11:
                return y, p
            n = self.span.size(-1)
            assert q.shape[:3] == (len(self.arms), 16, 1) and p.size(-1) >= n
            z, diag = edit(
                p[:, :, 0, :n], v[:, :, :n], y[:, 0], self.span[:, 0, None], self.span[:, 1, None], self.fraction
            )
            self.att[layer] = diag
            return torch.where(self.instrument, z, y[:, 0])[:, None].contiguous(), p

        return wrapped


def generate(model, cases, root, check_scan=True, cap=CAP, eos=EOS, arms=ARMS):
    dev = model.device
    layers = modules(model)
    width = max(len(c["ids"]) for c in cases)
    pads = [width - len(c["ids"]) for c in cases]
    x = torch.tensor([[min(eos)] * n + c["ids"] for n, c in zip(pads, cases)], device=dev)
    pad = torch.tensor(pads, device=dev)[:, None]
    valid = torch.arange(width + cap, device=dev)[None] >= pad
    span = torch.zeros((len(cases), 2, width - 1), dtype=torch.bool)
    for j, c in enumerate(cases):
        for i, t in enumerate(c["full"]):
            span[j, i, [pads[j] + pos for pos in t]] = True
    span = span.to(dev)
    assert not (span[:, 0] & span[:, 1]).any() and not (span & ~valid[:, None, : width - 1]).any()

    def forward(inp, cache, n):
        pos = (torch.arange(n - inp.size(1), n, device=dev)[None] - pad).clamp_min(0)
        return model(
            input_ids=inp,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            attention_mask=valid[:, :n].long(),
            position_ids=pos,
        )

    states, errors = {}, {}
    with ExitStack() as stack:
        for i, m in layers.items():
            fn = m.chunk_gated_delta_rule
            stack.enter_context(
                patch.object(m, "chunk_gated_delta_rule", prefill_hook(fn, i, span, states, errors, check_scan))
            )
        cache = forward(x[:, :-1], None, width - 1).past_key_values
    assert tuple(states) == LINEAR
    print("prefill verified", len(cases), flush=True)
    rows = [(c["key"], a) for c in cases for a in arms]
    answers = {r: [] for r in rows}
    idx = torch.arange(len(cases), device=dev).repeat_interleave(len(arms))
    cache.reorder_cache(idx)
    tok = x[idx, -1:]
    pad, valid = pad[idx], valid[idx]
    for layer in LINEAR:
        states[layer] = states[layer].index_select(0, idx)
    hooks = Edits(states, span[idx], [a for _, a in rows])
    # Per-layer counters for pre-close and answer predictions. Keep all reductions on device.
    nrow = len(rows)
    ri = torch.arange(nrow, device=dev)
    phase = torch.zeros(nrow, device=dev, dtype=torch.long)
    linear = torch.zeros(nrow, 2, len(LINEAR), 4, device=dev, dtype=torch.float64)
    full = torch.zeros(nrow, 2, len(FULL), 6, device=dev, dtype=torch.float64)
    with ExitStack() as stack:
        stack.enter_context(patch.object(native, "eager_attention_forward", hooks.full(native.eager_attention_forward)))
        for layer, m in layers.items():
            stack.enter_context(
                patch.object(m, "recurrent_gated_delta_rule", hooks.linear(m.recurrent_gated_delta_rule, layer))
            )
        for step in range(cap):
            assert cache.get_seq_length(11) == width + step - 1
            hooks.att, hooks.lin = {}, {}
            result = forward(tok, cache, width + step)
            cache = result.past_key_values
            tok = result.logits[:, -1].argmax(-1, keepdim=True)
            del result
            assert tuple(hooks.att) == FULL and tuple(hooks.lin) == LINEAR
            ld = torch.stack(list(hooks.lin.values()), 1)
            fd = torch.stack(list(hooks.att.values()), 1)
            la = linear[ri, phase]
            la[:, :, :3] += ld
            la[:, :, 3] += 1
            linear[ri, phase] = la
            fa = full[ri, phase]
            fa[:, :, :3] += fd[:, :, :3]
            fa[:, :, 3:5] = torch.maximum(fa[:, :, 3:5], fd[:, :, 3:].double())
            fa[:, :, 5] += 1
            full[ri, phase] = fa
            phase = torch.maximum(phase, (tok[:, 0] == CLOSE).long())
            keep = []
            for j, (r, t) in enumerate(zip(rows, tok[:, 0].tolist())):
                answers[r].append(t)
                if t not in eos and step + 1 < cap:
                    keep.append(j)
            if not keep:
                break
            if len(keep) < len(rows):
                ix = torch.tensor(keep, device=dev)
                cache.reorder_cache(ix)
                hooks.compact(ix, keep)
                tok, pad, valid, phase, ri = tok[ix], pad[ix], valid[ix], phase[ix], ri[ix]
                rows = [rows[j] for j in keep]
            if step == 0 or (step + 1) % 250 == 0:
                print("step", step + 1, "remaining", len(rows), flush=True)

    assert torch.isfinite(linear).all() and torch.isfinite(full).all()
    assert full[:, :, :, 3].max() <= 2e-6 and full[:, :, :, 4].max() == 0
    records = {}
    for j, c in enumerate(cases):
        key = c["key"]
        a = {arm: answers[key, arm] for arm in arms}
        assert a["B"] == a["Z"]
        r = dict(key=key, task=c["task"], answers=a, errors=errors, linear={}, full={})
        for m, arm in enumerate(arms):
            pos = j * len(arms) + m
            r["linear"][arm] = linear[pos].tolist()
            r["full"][arm] = full[pos].tolist()
            assert all(
                sum(z[i][-1] for z in r[typ][arm]) == len(a[arm])
                for typ, ids in [("linear", LINEAR), ("full", FULL)]
                for i in range(len(ids))
            )
        path = root / (key + ".json")
        save(path, r)
        records[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        print("verified", key, flush=True)
    return records


def main(assets, source, root, split):
    assert __debug__ and freeze(assets) == load_freeze()
    assert torch.cuda.device_count() == 1 and transformers.__version__ == "5.9.0" and torch.__version__ == "2.9.1+cu128"
    cases = load(source, assets, split)
    torch.manual_seed(20261220)
    torch.backends.cuda.matmul.allow_tf32 = False
    root.mkdir(parents=True, exist_ok=False)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        assets, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager", device_map={"": "cuda:0"}
    ).eval()
    receipts = {}
    with torch.inference_mode():
        for start in [0, 25]:
            receipts.update(generate(model, cases[start : start + 25], root, check_scan=start == 0))
            torch.cuda.empty_cache()
    assert len(receipts) == len(cases)
    save(root / "complete.json", dict(assigned=len(cases), hashes=receipts, split=split))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
