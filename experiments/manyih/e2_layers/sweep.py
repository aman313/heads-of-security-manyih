"""E2 fixed-input replay and matched answer branches on the frozen ManyIH frame."""

import hashlib, json, sys
from pathlib import Path
from unittest.mock import patch
import torch
import transformers
from tokenizers import Tokenizer
from transformers import Qwen3_5ForConditionalGeneration
from ..e1_handoff.official_reverse import CLOSE, EOS, masks
from ..e1_handoff.run import native, save, freeze, load_freeze
from ..phase5.postprocess import windows

LAYERS = tuple(range(3, 32, 4))
ARMS = ["base", "zero"] + [f"{mode}{l}" for l in LAYERS for mode in ("pair", "neutral")]
CAP = 5000


def positions(c, special):
    g = c["gen"]
    return {
        p: x for p, x in windows(g, CLOSE, special, "stop" if g[-1] in EOS else "length").items() if p != "legacy" and x
    }


def replay(model, c, special):
    phases = positions(c, special)
    length = len(c["ids"])
    spans = [s["primary"] for s in c["span_records"]] + c["full"]
    dev = model.device
    selectors = torch.zeros((len(spans), length))
    for i, idx in enumerate(spans):
        selectors[i, idx] = 1 / len(idx)
    selectors = selectors.to(dev)
    queries = {p: torch.tensor(x, device=dev) + length for p, x in phases.items()}
    stop = 1 + max(max(x) for x in phases.values())
    inp = torch.tensor([c["ids"] + c["gen"][:stop]], device=dev)
    stock = native.eager_attention_forward
    readings = {}

    def observe(module, *args, **kw):
        y, p = stock(module, *args, **kw)
        layer = module.layer_idx
        assert layer not in readings and p.shape == (1, 16, length + stop, length + stop)
        readings[layer] = torch.stack(
            [p[0, :, :, :length].index_select(1, ix).float().mean(1).mean(0) @ selectors.T for ix in queries.values()]
        )
        return y, p

    with patch.object(native, "eager_attention_forward", observe):
        model(input_ids=inp, use_cache=False, logits_to_keep=1)
    assert tuple(readings) == LAYERS
    return dict(windows=phases, density=torch.stack(list(readings.values())).tolist(), phase_order=list(phases))


def edit(p, v, y, src, dst, fraction):
    # Restrict the delta to prompt positions. All other coefficients stay exactly zero.
    b, h, n = p.shape
    assert h == 16 and v.shape[:3] == (b, 4, n)
    p = p.float()
    dm = (p * src).sum(-1, keepdim=True)
    rm = (p * dst).sum(-1, keepdim=True)
    ok = (dm > 0) & (rm > 0)
    moved = dm * fraction * ok
    delta = p * (dst * (moved / rm.masked_fill(~ok, 1)) - src * (fraction * ok))
    dv = torch.matmul(delta.reshape(b, 4, 4, n), v.float()).reshape_as(y)
    edited = (y.float() + dv).to(y.dtype)
    diagnostics = torch.stack(
        [
            dm.sum((1, 2)),
            moved.sum((1, 2)),
            (~ok).sum((1, 2)),
            delta.sum(-1).abs().amax(1),
            (-p - delta).clamp_min(0).amax((1, 2)),
        ],
        1,
    )
    return edited, diagnostics


def decode(model, group, branch):
    dev = model.device
    prompts = [c["ids"] + (c["gen"][: c["gen"].index(CLOSE) + 1] if branch else []) for c in group]
    width = max(map(len, prompts))
    pads = [width - len(seq) for seq in prompts]
    data = torch.tensor([[min(EOS)] * pad + seq for pad, seq in zip(pads, prompts)], device=dev)
    pad = torch.tensor(pads, device=dev)[:, None]
    valid = torch.arange(width + CAP, device=dev)[None] >= pad
    end = max(p + len(c["ids"]) for p, c in zip(pads, group))
    masks0 = torch.zeros(len(group), 3, end, dtype=torch.bool)
    for i, c in enumerate(group):
        for j, span in enumerate(c["full"] + [c["neutral"]]):
            masks0[i, j, [pads[i] + t for t in span]] = True
    assert masks0.sum(1).max() == 1
    masks0 = masks0.to(dev)

    def forward(x, state, n):
        pos = (torch.arange(n - x.shape[1], n, device=dev)[None] - pad).clamp_min(0)
        return model(
            input_ids=x,
            past_key_values=state,
            use_cache=True,
            logits_to_keep=1,
            attention_mask=valid[:, :n].long(),
            position_ids=pos,
        )

    state = forward(data[:, :-1], None, width - 1).past_key_values
    arms = ARMS if branch else ["gen"]
    rows = [(i, a) for i in range(len(group)) for a in arms]
    ans = {r: [] for r in rows}
    idx = torch.arange(len(group), device=dev).repeat_interleave(len(arms))
    if branch:
        state.reorder_cache(idx)
    tokens = data[idx, -1:]
    pad, valid = pad[idx], valid[idx]
    limits = [CAP - (len(seq) - len(c["ids"])) for seq, c in zip(prompts, group)]
    audit = torch.zeros(len(rows), 6, dtype=torch.float64, device=dev)
    source_rows = torch.arange(len(rows), device=dev)
    stock = native.eager_attention_forward

    def schedule():
        plans = {}
        for l in LAYERS:
            take = [j for j, (i, a) in enumerate(rows) if a in ("zero", f"pair{l}", f"neutral{l}")]
            if not take:
                continue
            sel = torch.tensor(take, device=dev)
            tasks = torch.tensor([rows[j][0] for j in take], device=dev)
            dest = torch.tensor([2 if rows[j][1].startswith("neutral") else 1 for j in take], device=dev)
            dose = torch.tensor([0.0 if rows[j][1] == "zero" else 0.5 for j in take], device=dev)[:, None, None]
            plans[l] = sel, source_rows[sel], masks0[tasks, 0, None, :], masks0[tasks, dest, None, :], dose
        return plans

    plans = schedule() if branch else {}

    def observer(module, q, k, v, attention_mask, scaling, **kw):
        y, p = stock(module, q, k, v, attention_mask, scaling, **kw)
        l = module.layer_idx
        if l not in plans:
            return y, p
        sel, rec, src, dst, dose = plans[l]
        assert p.shape == (len(rows), 16, 1, width + step)
        out, diag = edit(p[sel, :, 0, :end], v[sel, :, :end], y[sel, 0], src, dst, dose)
        y = y.clone()
        y[sel, 0] = out
        a = audit[rec]
        a[:, :3] += diag[:, :3]
        a[:, 3:5] = torch.maximum(a[:, 3:5], diag[:, 3:].double())
        a[:, 5] += 1
        audit[rec] = a
        return y, p

    with patch.object(native, "eager_attention_forward", observer):
        for step in range(CAP):
            assert state.get_seq_length(11) == width + step - 1
            result = forward(tokens, state, width + step)
            state = result.past_key_values
            tokens = result.logits[:, -1].argmax(-1, keepdim=True)
            del result
            keep = []
            for j, (r, t) in enumerate(zip(rows, tokens[:, 0].tolist())):
                ans[r].append(t)
                if t not in EOS and step + 1 < limits[r[0]]:
                    keep.append(j)
            if not keep:
                break
            if len(rows) != len(keep):
                ix = torch.tensor(keep, device=dev)
                state.reorder_cache(ix)
                tokens, pad, valid, source_rows = tokens[ix], pad[ix], valid[ix], source_rows[ix]
                rows = [rows[j] for j in keep]
                if branch:
                    plans = schedule()
            if (step + 1) % 250 == 0:
                print("step", step + 1, "remaining", len(rows), flush=True)
    for i, c in enumerate(group):
        if not branch:
            c["gen"] = ans[i, "gen"]
            continue
        c["answers"] = {a: ans[i, a] for a in arms}
        c["audit"] = {}
        for j, a in enumerate(arms):
            donor, moved, zeros, err, neg, count = audit[i * len(arms) + j].tolist()
            assert err < 2e-6 and neg == 0 and 0 <= moved <= donor and (a != "zero" or moved == 0)
            assert count == len(ans[i, a]) * (8 if a == "zero" else 0 if a == "base" else 1)
            c["audit"][a] = [donor, moved, zeros, err, neg, count]


def run(model, cases, special, root, split):
    if split == "valid":
        decode(model, cases, False)
    hashes = {}

    def finish(c):
        path = root / (c["key"] + ".json")
        save(path, {name: c.get(name, {}) for name in ("gen", "attention", "answers", "audit")})
        hashes[c["key"]] = hashlib.sha256(path.read_bytes()).hexdigest()
        print("verified", c["key"], flush=True)

    ready = []
    for i, c in enumerate(cases):
        c["attention"] = replay(model, c, special)
        if CLOSE in c["gen"][:-1]:
            ready.append(c)
        else:
            finish(c)
        if (i + 1) % 10 == 0:
            print("step", i + 1, "remaining", len(cases) - i, flush=True)
    ready.sort(key=lambda c: len(c["ids"]) + c["gen"].index(CLOSE))
    for i in range(0, len(ready), 6):
        group = ready[i : i + 6]
        decode(model, group, True)
        for c in group:
            finish(c)
    assert len(hashes) == len(cases)
    save(root / "complete.json", dict(assigned=len(cases), hashes=hashes))


def main(assets, source, root, split):
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_bytes())[split]
    data = (source / f"input-{split}.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == manifest["sha"]
    bundle = json.loads(data)
    cases = bundle["cases"]
    assert [c["task"] for c in cases] == manifest["tasks"]
    assert __debug__ and freeze(assets) == load_freeze()
    assert torch.cuda.device_count() == 1 and transformers.__version__ == "5.9.0" and torch.__version__ == "2.9.1+cu128"
    tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
    assert all(c["full"] == masks(tok, c) for c in cases)
    torch.manual_seed(20261219)
    torch.backends.cuda.matmul.allow_tf32 = False
    root.mkdir(parents=True, exist_ok=False)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        assets, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager", device_map={"": "cuda:0"}
    ).eval()
    with torch.inference_mode():
        run(model, cases, bundle["specials"], root, split)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
