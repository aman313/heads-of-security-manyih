"""E5 full-attention dose response on the E4 prompt frame."""

import hashlib
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from transformers import Qwen3_5ForConditionalGeneration

from ..e1_handoff.official_reverse import CLOSE, EOS
from ..e1_handoff.run import freeze, load_freeze, native, save
from ..e2_layers.sweep import LAYERS as FULL
from ..e2_layers.sweep import edit
from ..e4_linear.combined import CAP, load

DOSE = {"B": 0.0, "Z": 0.0, "F": 0.5, "N": 0.90}
ARMS = tuple(DOSE)


class Transfer:
    def __init__(self, span, arms):
        self.span = span
        self.fraction = torch.tensor([DOSE[a] for a in arms], device=span.device)[:, None, None]
        self.instrument = torch.tensor([a != "B" for a in arms], device=span.device)[:, None, None]

    def compact(self, ix):
        self.span, self.fraction, self.instrument = self.span[ix], self.fraction[ix], self.instrument[ix]

    def full(self, fn):
        def wrapped(module, q, k, v, attention_mask, scaling, **kw):
            y, p = fn(module, q, k, v, attention_mask, scaling, **kw)
            n = self.span.size(-1)
            assert q.shape[:3] == (len(self.span), 16, 1) and p.size(-1) >= n
            z, diag = edit(
                p[:, :, 0, :n], v[:, :, :n], y[:, 0], self.span[:, 0, None], self.span[:, 1, None], self.fraction
            )
            assert module.layer_idx not in self.att
            self.att[module.layer_idx] = diag
            return torch.where(self.instrument, z, y[:, 0])[:, None].contiguous(), p

        return wrapped


def generate(model, cases, root, cap=CAP, eos=EOS, arms=ARMS):
    dev = model.device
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

    cache = forward(x[:, :-1], None, width - 1).past_key_values
    print("prefill verified", len(cases), flush=True)
    rows = [(c["key"], a) for c in cases for a in arms]
    answers = {r: [] for r in rows}
    idx = torch.arange(len(cases), device=dev).repeat_interleave(len(arms))
    cache.reorder_cache(idx)
    tok = x[idx, -1:]
    pad, valid = pad[idx], valid[idx]
    hooks = Transfer(span[idx], [a for _, a in rows])
    # Per-layer counters for pre-close and answer predictions. Keep all reductions on device.
    nrow = len(rows)
    ri = torch.arange(nrow, device=dev)
    phase = torch.zeros(nrow, device=dev, dtype=torch.long)
    full = torch.zeros(nrow, 2, len(FULL), 6, device=dev, dtype=torch.float64)
    with ExitStack() as stack:
        stack.enter_context(patch.object(native, "eager_attention_forward", hooks.full(native.eager_attention_forward)))
        for step in range(cap):
            assert cache.get_seq_length(3) == width + step - 1
            hooks.att = {}
            result = forward(tok, cache, width + step)
            cache = result.past_key_values
            tok = result.logits[:, -1].argmax(-1, keepdim=True)
            del result
            assert tuple(hooks.att) == FULL
            fd = torch.stack(list(hooks.att.values()), 1)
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
                hooks.compact(ix)
                tok, pad, valid, phase, ri = tok[ix], pad[ix], valid[ix], phase[ix], ri[ix]
                rows = [rows[j] for j in keep]
            if step == 0 or (step + 1) % 250 == 0:
                print("step", step + 1, "remaining", len(rows), flush=True)

    assert torch.isfinite(full).all()
    assert full[:, :, :, 3].max() <= 2e-6 and full[:, :, :, 4].max() == 0
    records = {}
    for j, c in enumerate(cases):
        key = c["key"]
        a = {arm: answers[key, arm] for arm in arms}
        assert a["B"] == a["Z"]
        r = dict(key=key, task=c["task"], answers=a, full={})
        for m, arm in enumerate(arms):
            pos = j * len(arms) + m
            r["full"][arm] = full[pos].tolist()
            assert all(sum(z[i][-1] for z in r["full"][arm]) == len(a[arm]) for i in range(len(FULL)))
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
    with torch.inference_mode():
        receipts = generate(model, cases, root)
    assert len(receipts) == len(cases)
    save(root / "complete.json", dict(assigned=len(cases), hashes=receipts, split=split))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
