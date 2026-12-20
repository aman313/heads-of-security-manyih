"""Pair, separator, single-layer and simultaneous transfer for Qwen3."""

import sys
from pathlib import Path

import torch

from .engine import CAP, CLOSE, EOS, LAYERS, PROMPT, Engine, load, model_from, read, replay, save


def change(p, v, src, dst, fraction):
    # Shapes [batch,8,4,key] and [batch,8,key,128].
    p = p.float()
    donor = (p * src).sum(-1, keepdim=True)
    recipient = (p * dst).sum(-1, keepdim=True)
    ok = (donor > 0) & (recipient > 0)
    moved = donor * fraction * ok
    diff = p * (dst * (moved / recipient.masked_fill(~ok, 1)) - src * (fraction * ok))
    stats = torch.stack(
        [
            donor.sum((1, 2, 3)),
            moved.sum((1, 2, 3)),
            (~ok).sum((1, 2, 3)),
            diff.sum(-1).abs().amax((1, 2)),
            (-p - diff).clamp_min(0).amax((1, 2, 3)),
        ],
        1,
    )
    return diff @ v.float(), stats


def plan(kind, selected):
    # Each tuple holds name, layers, fraction, duration and destination.
    native = [("B", (), 0.0, 0, "lower"), ("Z", LAYERS, 0.0, CAP, "lower")]
    if kind in ("pair", "neutral"):
        arms = native + [(kind + str(i), (i,), 0.5, CAP, kind) for i in LAYERS]
        for i in dict.fromkeys([11, selected]):
            arms.extend((f"late{i}_{d}", (i,), d / 100, 32, "lower") for d in (25, 50))
        return arms
    if kind == "single":
        arms = native
        for i in dict.fromkeys([11, selected]):
            arms.append((f"early{i}", (i,), 0.25, 32, "lower"))
            arms.extend((f"L{i}_{d}", (i,), d / 100, CAP, "lower") for d in (25, 50, 90))
        return arms
    assert kind == "joint"
    return native + [
        ("L11_50", (11,), 0.5, CAP, "lower"),
        ("J50", LAYERS, 0.5, CAP, "lower"),
        ("J90", LAYERS, 0.9, CAP, "lower"),
        ("neutral", LAYERS, 0.5, CAP, "neutral"),
        ("matched", LAYERS, 0.0, CAP, "matched"),
        ("from11", tuple(range(11, 36)), 0.5, CAP, "lower"),
    ]


class Transfer:
    def __init__(self, arms, b, dev):
        self.device = dev
        self.b = b
        self.arms = arms
        self.span = torch.zeros(b, 3, PROMPT, dtype=torch.bool, device=dev)
        self.t = torch.zeros((), device=dev, dtype=torch.long)
        self.budget = torch.zeros(b, 1, 1, 1, device=dev)
        self.live = torch.zeros(36, b, 6, device=dev)
        self.trace = torch.empty(CAP, b, 6, device=dev)
        self.schedule = {}
        for layer in LAYERS:
            ids = [i for i in range(b) if layer in arms[i % len(arms)][1]]
            if not ids:
                continue
            chosen = [arms[i % len(arms)] for i in ids]

            def shaped(vals):
                return torch.tensor(vals, device=dev)[:, None, None, None]

            self.schedule[layer] = (
                torch.tensor(ids, device=dev),
                shaped([x[2] for x in chosen]),
                shaped([x[3] for x in chosen]),
                shaped([x[4] == "neutral" for x in chosen]),
                shaped([x[4] == "matched" for x in chosen]) if any(x[4] == "matched" for x in chosen) else None,
            )

    def reset(self, cases, prompts, budgets):
        self.live.zero_()
        spans = torch.zeros_like(self.span, device="cpu")
        self.budgets = None
        width = max(map(len, prompts))
        for i, c in enumerate(cases):
            offset = width - len(prompts[i])
            for j, mask in enumerate([*c["full"], c["neutral"]]):
                spans[i * len(self.arms) : (i + 1) * len(self.arms), j, [offset + t for t in mask]] = True
        self.span.copy_(spans)
        if budgets is not None:
            limits = torch.zeros(CAP, self.b)
            for i, c in enumerate(cases):
                v = torch.tensor(budgets[c["key"]])
                limits[:, i * len(self.arms) : (i + 1) * len(self.arms)] = v.mean()
                limits[: len(v), i * len(self.arms) : (i + 1) * len(self.arms)] = v[:, None]
            self.budgets = limits.to(self.device)

    def before(self, t):
        self.t.fill_(t)
        if self.budgets is not None:
            self.budget[:, 0, 0, 0].copy_(self.budgets[t] / 36)

    def apply(self, i, y, p, v):
        if i not in self.schedule:
            return y
        ix, dose, end, neutral, match = self.schedule[i]
        src, lo, sep = self.span.index_select(0, ix)[:, :, None, None, :].unbind(1)
        dst = torch.where(neutral, sep, lo)
        prob = p[:, :, :, :PROMPT].index_select(0, ix)
        value = v[:, :, :PROMPT].index_select(0, ix)
        if match is not None:
            donor = (prob.float() * src).sum(-1, keepdim=True)
            ok = (prob.float() * dst).sum(-1, keepdim=True) > 0
            available = (donor * ok).sum((1, 2), keepdim=True)
            dose = torch.where(match, (self.budget.index_select(0, ix) / available.clamp_min(1e-30)).clamp(0, 1), dose)
        on = self.t < end
        delta, stats = change(prob, value, src, dst, dose * on)
        self.live[i, :, :5].index_copy_(0, ix, stats * on[:, 0, 0].float())
        self.live[i, :, 5].index_copy_(0, ix, on[:, 0, 0, 0].float())
        out = y.clone()
        out.index_copy_(0, ix, (y.index_select(0, ix).float() + delta).to(y.dtype))
        return out

    def after(self, t, ids):
        row = self.live.sum(0)
        row[:, 3:5] = self.live[:, :, 3:5].amax(0)
        self.trace[t].copy_(row)

    def summarize(self, seqs):
        length = max(map(len, seqs))
        tr = self.trace[:length]
        assert torch.isfinite(tr).all()
        assert tr[:, :, 3].max() <= 2e-6 and tr[:, :, 4].max() == 0
        out = []
        for i, seq in enumerate(seqs):
            a = self.arms[i % len(self.arms)]
            z = tr[: len(seq), i]
            dur = min(len(seq), a[3])
            assert (z[:dur, 5] == len(a[1])).all() and (z[dur:, 5] == 0).all()
            stats = z.double().sum(0)
            stats[3:5] = z[:, 3:5].amax(0)
            out.append((stats.tolist(), z[:, 1].tolist() if a[0] in ("L11_50", "matched") else []))
        return out


def rollout(engine, group, prompts, limits, budgets=None, verbose=True):
    edit = engine.edit
    edit.reset(group, prompts, budgets)
    n = len(edit.arms)
    assign = [i for i in range(len(group)) for _ in edit.arms]
    seqs = engine.decode(prompts, assign, [limits[i] for i in assign], verbose=verbose)
    audit = edit.summarize(seqs)
    results = []
    for i, c in enumerate(group):
        r = dict(key=c["key"], task=c["task"], answers={}, audit={}, traces={})
        for j, (name, *_) in enumerate(edit.arms):
            idx = i * n + j
            r["answers"][name] = seqs[idx]
            r["audit"][name], trace = audit[idx]
            if trace:
                r["traces"][name] = trace
        assert r["answers"]["B"] == r["answers"]["Z"]
        results.append(r)
    return results


def fixed(model, cases, config, root, selected):
    base = config["base"]
    ready = []
    rows = {}
    for c in cases:
        k = c["key"]
        seq = base[k]
        prefix = seq[: seq.index(CLOSE) + 1] if CLOSE in seq else seq
        rows[k] = dict(key=k, task=c["task"], prefix=prefix, answers={}, audit={}, traces={})
        if len(prefix) < CAP and CLOSE in prefix:
            ready.append(c)
            # Opening marker and its newline were part of the template in E2.
            # Recompute the first content window without these two emitted tokens.
            assert seq[:2] == [151667, 198]
            aligned = dict(c, ids=c["ids"] + seq[:2])
            first = replay(model, aligned, seq[2:34], set())
            assert first["phase_order"] == ["first_reasoning"]
            rows[k]["early"] = [x[0] for x in first["heads"]]
    for kind in ("pair", "neutral"):
        arms = plan(kind, selected)
        eng = Engine(model, len(arms), Transfer(arms, len(arms), model.device))
        for j, c in enumerate(ready):
            row = rows[c["key"]]
            p = row["prefix"]
            trial = rollout(eng, [c], [c["ids"] + p], [CAP - len(p)], verbose=False)[0]
            for a, seq in trial["answers"].items():
                if a in row["answers"]:
                    assert row["answers"][a] == seq
                row["answers"][a] = seq
                row["audit"][a] = trial["audit"][a]
            print("branch", kind, j + 1, len(ready), flush=True)
        del eng
        torch.cuda.empty_cache()
    return rows


def free(model, cases, config, root, selected):
    kind = config["kind"]
    arms = plan(kind, selected)
    size = 5 if len(arms) > 8 else 6
    while len(cases) % size and size > 4:
        size -= 1
    batch = size * len(arms)
    eng = Engine(model, batch, Transfer(arms, batch, model.device))
    results = {}
    for start in range(0, len(cases), size):
        group = cases[start : start + size]
        assert len(group) == size
        print("batch", start, size, kind, flush=True)
        for r in rollout(eng, group, [c["ids"] for c in group], [CAP] * len(group), config.get("budgets")):
            results[r["key"]] = r
    return results


def main(assets, source, root, shard):
    cases, _ = load(source, shard)
    config = read(source / "plan.json")
    selected = config["selected"]
    root.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        model = model_from(assets)
        func = fixed if config["kind"] == "fixed" else free
        results = func(model, cases, config, root, selected)
    receipts = {k: save(root / (k + ".json"), r) for k, r in results.items()}
    assert len(receipts) == len(cases)
    save(root / "complete.json", dict(hashes=receipts, assigned=len(cases), split=shard))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4])


def verify(root, stage, split, c, r):
    selected = read(root / "nomination.json")["layer"]
    kind = "fixed" if stage.startswith("fixed") else stage
    configs = ["pair", "neutral"] if kind == "fixed" else [kind]
    layout = {
        name: (layers, f, duration, dst) for cfg in configs for name, layers, f, duration, dst in plan(cfg, selected)
    }
    if kind == "fixed":
        seq = r["prefix"]
        assert seq[-1] == CLOSE or len(seq) == CAP or seq[-1] in EOS
        if CLOSE not in seq or len(seq) == CAP:
            assert not r["answers"] and not r["audit"]
            r["answers"] = {name: seq for name in layout}
            return
        assert seq[-1] == CLOSE and seq.count(CLOSE) == 1
    assert set(r["answers"]) == set(layout) == set(r["audit"])
    assert r["answers"]["B"] == r["answers"]["Z"]
    for a, (layers, f, duration, dst) in layout.items():
        donor, moved, skip, err, neg, count = r["audit"][a]
        assert count == len(layers) * min(duration, len(r["answers"][a]))
        assert err <= 2e-6 and neg == 0 and 0 <= skip <= count * 32 and donor >= 0 and 0 <= moved <= donor + 1e-6
        if dst != "matched":
            assert moved <= (f + 1e-6) * donor
            if not skip:
                assert abs(moved - f * donor) <= 1e-6 * (1 + donor)
        if a in r["traces"]:
            trace = r["traces"][a]
            assert len(trace) == len(r["answers"][a]) and abs(moved - sum(trace)) < 1e-6 * (1 + donor)
        if kind == "fixed":
            r["answers"][a] = seq + r["answers"][a]
