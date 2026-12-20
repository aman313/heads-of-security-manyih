"""Outcome-blind nomination and separate reporting for the E2 experiment."""

import csv
import hashlib
import json
import math
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

LAYERS = list(range(3, 32, 4))
PHASES = ["first_reasoning", "last_reasoning", "first_answer"]
HIGH = "active_only"
LOW = "suppressed_only"
MODES = ["all", "target", "target_full"]
ARMS = ["base", "zero"] + [f"{m}{layer_id}" for layer_id in LAYERS for m in ("pair", "neutral")]


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, d):
    raw = json.dumps(d, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if path.exists():
        assert path.read_text() == raw
    else:
        path.write_text(raw)


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def interval(a):
    good = a[np.isfinite(a)]
    lo, hi = np.quantile(good, [0.025, 0.975]) if len(good) else (None, None)
    return dict(lo=lo, hi=hi, defined=len(good))


def weights(cases):
    rng = np.random.default_rng(20261219)
    w = np.zeros((10000, len(cases)))
    for cohort in sorted({c["cohort"] for c in cases}):
        idx = [j for j, c in enumerate(cases) if c["cohort"] == cohort]
        w[:, idx] = rng.multinomial(len(idx), [1 / len(idx)] * len(idx), size=len(w))
    return w


def pearson(m):
    n, y = m[..., 0:1], m[..., 1:2]
    x, xx, xy = np.split(m[..., 2:], 3, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (xy - np.divide(x * y, n)) / np.sqrt((xx - x * x / n) * (y - y * y / n))


def live_results(root):
    run = root.parent / "phase5-private/hundred-run"
    z = run / "ManyIH-100-live-evidence.zip"
    assert sha(z) == read(run / "final/artifacts.json")[z.name]
    edges = defaultdict(dict)
    with zipfile.ZipFile(z) as f:
        assert f.read("head-edge-results.csv") == (run / "head-edge-results.csv").read_bytes()
    for x in csv.DictReader((run / "head-edge-results.csv").open()):
        e = x["row"], x["higher"], x["lower"], x["phase"]
        edges[e][int(x["head"])] = float(x["difference"])
    assert all(len(z) == 16 for z in edges.values())
    return {e: float(np.mean(list(x.values()))) for e, x in edges.items()}


def inputs(root, split):
    out = root / split
    if split == "valid":
        assert (root / "nomination.json").exists()
    m = read(Path(__file__).with_name("manifest.json"))[split]
    assert sha(root / f"input-{split}.json") == m["sha"]
    cases = read(root / f"input-{split}.json")["cases"]
    h = read(out / "complete.json")["hashes"]
    result = {}
    for c in cases:
        k = c["key"]
        assert sha(out / f"{k}.json") == h[k]
        result[k] = read(out / f"{k}.json")
        assert c.get("gen", result[k]["gen"]) == result[k]["gen"]
    return cases, result


def associations(root, split):
    out = root / split
    cases, result = inputs(root, split)
    if split == "discover":
        live = live_results(root)
        choices = {
            c["key"]: [
                [x["active"], x["suppressed"], x["disposition"]]
                for x in read(root.parent / "phase5-private/hundred-run" / ("graded-" + c["key"] + ".json"))[
                    "observed_choices"
                ]
            ]
            for c in cases
        }
    else:
        choices = {k: x["original"]["choices"] for k, x in read(out / "scores.json").items()}
    sanity = []
    data = []
    trials = weights(cases)
    matched = 0
    for j, c in enumerate(cases):
        k = c["key"]
        obs = result[k]["attention"]
        if set(obs["phase_order"]) != set(PHASES):
            continue
        matched += 1
        density = np.array(obs["density"])[:, [obs["phase_order"].index(p) for p in PHASES]].transpose(1, 0, 2)
        assert density.shape == (3, 8, 14) and np.isfinite(density).all()
        index = {v["style"]: i for i, v in enumerate(c["span_records"])}
        for e, (h, low, outcome) in enumerate(choices[k]):
            assert c["conflicts"][e] == dict(active=h, suppressed=low)
            if outcome not in (HIGH, LOW):
                continue
            x = density[:, :, index[h]] - density[:, :, index[low]]
            full = density[:, :, -2] - density[:, :, -1]
            if split == "discover":
                old = np.array([live[k, h, low, p] for p in PHASES])
                sanity.append((old, x[:, 2], int(outcome == HIGH)))
            data.append((j, e, int(outcome == HIGH), x, full))
    if split == "discover":
        assert len(data) == 210 and matched == 66 and len({j for j, *_ in data}) == 61
        assert sum(e == 0 for j, e, *_ in data) == 31
        old, new, labels = map(np.array, zip(*sanity))
        check = []
        for i, p in enumerate(PHASES):
            a, b = old[:, i], new[:, i]
            check.append(
                dict(
                    phase=p,
                    live_r=np.corrcoef(a, labels)[0, 1],
                    replay_r=np.corrcoef(b, labels)[0, 1],
                    agreement=np.corrcoef(a, b)[0, 1],
                    mae=np.abs(a - b).mean(),
                    max_error=np.abs(a - b).max(),
                )
            )
        table(out / "replay.csv", check)
        assert np.allclose([r["live_r"] for r in check], [-0.079, 0.181, 0.175], atol=0.001)
    rows = []
    for mode in MODES:
        values = np.zeros((len(cases), 2 + 3 * 24))
        for j, e, y, x, full in data:
            if mode != "all" and e != 0:
                continue
            a = (full if mode == "target_full" else x).ravel()
            values[j] += np.r_[1, y, a, a * a, a * y]
        r = pearson(values.sum(0)).reshape(3, 8)
        draws = pearson(trials @ values).reshape(-1, 3, 8)
        if mode == "all":
            if split == "discover":
                best = LAYERS[int(np.nanargmax(r[1]))]
                save(
                    root / "nomination.json",
                    dict(
                        layer=best,
                        criterion="highest signed late reasoning all-conflict r",
                        discovery_manifest=sha(out / "complete.json"),
                    ),
                )
            else:
                best = read(root / "nomination.json")["layer"]
        for i, p in enumerate(PHASES):
            ok = np.isfinite(draws[:, i]).all(axis=1)
            wins = np.argmax(draws[ok, i], axis=1)
            for idx, layer in enumerate(LAYERS):
                diff = interval(draws[:, i, idx] - draws[:, i, 2])
                rows.append(
                    dict(
                        split=split,
                        scope=mode,
                        phase=p,
                        layer=layer,
                        matched=matched,
                        tasks=np.count_nonzero(values[:, 0]),
                        exclusive=int(values[:, 0].sum()),
                        higher=int(values[:, 1].sum()),
                        lower=int(values[:, 0].sum() - values[:, 1].sum()),
                        r=r[i, idx],
                        **interval(draws[:, i, idx]),
                        delta11=r[i, idx] - r[i, 2],
                        delta_lo=diff["lo"],
                        delta_hi=diff["hi"],
                        delta_defined=diff["defined"],
                        top_share=(wins == idx).mean() if len(wins) else None,
                    )
                )
    table(out / "correlations.csv", rows)
    print(split, "nomination", best, "matched", matched, flush=True)
    for r in rows:
        if r["phase"] == "last_reasoning" and r["scope"] == "all":
            print(
                r["layer"], *[round(r[x], 4) for x in ["r", "lo", "hi", "delta11", "delta_lo", "delta_hi", "top_share"]]
            )
    return rows


def exact(g, losses):
    n = g + losses
    return min(1, 2 * sum(math.comb(n, i) for i in range(min(g, losses) + 1)) / 2**n)


def causal(root, split):
    out = root / split
    cases, result = inputs(root, split)
    scores = read(out / "scores.json")
    w = weights(cases)
    keys = [c["key"] for c in cases]
    counts = []
    comparisons = []
    bytask = []
    for a in ["original"] + ARMS:
        responses = [scores[k][a] for k in keys]
        choices = [r["choices"][0][2] for r in responses]
        assert all(r["usable"] or x not in (HIGH, LOW) for r, x in zip(responses, choices))
        audit = np.array([result[k]["audit"].get(a, [0] * 6) for k in keys])
        count = audit[:, 5].sum()
        changed = (
            sum(result[k]["answers"].get(a) != result[k]["answers"].get("base") for k in keys)
            if a != "original"
            else None
        )
        counts.append(
            dict(
                split=split,
                arm=a,
                n=len(keys),
                handoff=sum(bool(result[k]["answers"]) for k in keys),
                usable=sum(r["usable"] for r in responses),
                eos=sum(r["eos"] for r in responses),
                higher=choices.count(HIGH),
                lower=choices.count(LOW),
                missing=choices.count("missing"),
                other=sum(x not in (HIGH, LOW, "missing") for x in choices),
                different_from_base=changed,
                total_hooks=int(count),
                mean_mass_pct=audit[:, 1].sum() * 100 / (16 * count) if count else None,
                skipped_heads=int(audit[:, 2].sum()),
                max_mass_error=audit[:, 3].max(),
            )
        )
        for k, r in zip(keys, responses):
            bytask.append(
                dict(
                    split=split,
                    row=k,
                    arm=a,
                    usable=r["usable"],
                    eos=r["eos"],
                    target=r["choices"][0][2],
                    has_close=bool(result[k]["answers"]),
                    answer_tokens=len(result[k]["answers"].get(a, [])) if a != "original" else None,
                )
            )
        if not a.startswith("pair"):
            continue
        for ctl in ("neutral" + a[4:], "base"):
            ref = [scores[k][ctl]["choices"][0][2] for k in keys]
            d = np.array([int(x == LOW) - int(y == LOW) for x, y in zip(choices, ref)])
            g, losses = int(sum(d == 1)), int(sum(d == -1))
            comparisons.append(
                dict(
                    split=split,
                    layer=int(a[4:]),
                    control=ctl,
                    n=len(keys),
                    pair_lower=choices.count(LOW),
                    control_lower=ref.count(LOW),
                    gains=g,
                    losses=losses,
                    higher_to_lower=sum(x == LOW and y == HIGH for x, y in zip(choices, ref)),
                    lower_to_higher=sum(x == HIGH and y == LOW for x, y in zip(choices, ref)),
                    delta_pp=100 * d.mean(),
                    **interval(w @ d * 100 / len(keys)),
                    p=exact(g, losses),
                    holm=None,
                )
            )
    for ctl in ["base", "neutral"]:
        cum = 0
        for i, row in enumerate(sorted([r for r in comparisons if r["control"].startswith(ctl)], key=lambda r: r["p"])):
            cum = max(cum, min(1, (8 - i) * row["p"]))
            row["holm"] = cum
    table(out / "causal.csv", comparisons)
    table(out / "arms.csv", counts)
    table(out / "task_outcomes.csv", bytask)
    print(
        split,
        "handoffs",
        counts[1]["handoff"],
        "zero discrepancies",
        counts[2]["different_from_base"],
        "usable",
        counts[1]["usable"],
    )
    for r in comparisons[::2]:
        print(r["layer"], r["pair_lower"], r["control_lower"], r["gains"], r["losses"], r["p"])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    split = sys.argv[2]
    if sys.argv[3] == "assoc":
        associations(root, split)
    else:
        causal(root, split)
