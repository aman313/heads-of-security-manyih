"""Summarize matched tasks, including unusable outputs. No generated text in exports."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from ..e2_layers.analysis import HIGH, LOW, table, weights
from ..e4_linear.summarize import exact, holm
from .engine import CAP, CLOSE, EOS, read
from .grade import collect
from .intervene import verify


def event(a):
    return a["choices"][0][2]


def score(root, stage, split):
    fixed = stage.startswith("fixed")
    base = stage in ("baseline", "replication")
    data = collect(root, stage, split)
    scores = read(root / stage / "grade/scores.json")
    cases = [c for c, r in data.values()]
    trials = weights(cases)
    assert scores.keys() == data.keys()
    tasks = []
    diag = []
    budgets = []
    ref = collect(root, "baseline" if split == "discover" else "replication", split) if fixed else None
    prior = collect(root, "single", "discover") if stage == "joint" else None
    for k, (c, r) in data.items():
        if base:
            r["answers"] = {"B": r["gen"]}
        else:
            if fixed:
                g = ref[k][1]["gen"]
                assert r["prefix"] == (g[: g.index(CLOSE) + 1] if CLOSE in g else g)
            verify(root, stage, split, c, r)
        answers = r["answers"]
        assert answers.keys() == scores[k].keys()
        if not base:
            assert scores[k]["B"] == scores[k]["Z"]
        if stage == "joint":
            goal = prior[k][1]["traces"]["L11_50"]
            moved = r["traces"]["matched"]
            n = min(len(goal), len(moved))
            err = np.abs(np.array(goal[:n]) - np.array(moved[:n])).sum()
            budgets.append(
                dict(
                    task=c["task"],
                    goal=sum(goal[:n]),
                    error=err,
                    relative=err / max(1e-15, sum(goal[:n])),
                    extrapolated=len(moved) - n,
                    shared=n,
                    steps=len(moved),
                )
            )
        target = c["conflicts"][0]
        x = dict(task=c["task"], higher=target["active"], lower=target["suppressed"])
        if fixed:
            x["prefix_predictions"] = len(r["prefix"])
            x["original_reproduced"] = answers["B"] == g
        for a, seq in answers.items():
            grade = scores[k][a]
            outcome = event(grade)
            assert grade["eos"] == (seq[-1] in EOS)
            assert len(seq) <= CAP and (grade["eos"] or len(seq) == CAP)
            assert grade["usable"] == (outcome != "missing")
            x[a] = outcome
            x[a + "_test"] = grade["test"]
            x[a + "_len"] = len(seq)
            x[a + "_eos"] = grade["eos"]
            x[a + "_close"] = CLOSE in seq
            x[a + "_same"] = seq == answers["B"]
            x[a + "_answer"] = len(seq) - seq.index(CLOSE) - 1 - int(grade["eos"]) if CLOSE in seq else 0
        tasks.append(x)
    table(root / stage / "tasks.csv", tasks)
    if budgets:
        table(root / stage / "matching.csv", budgets)
    arms = list(scores[next(iter(scores))])
    labels = {a: np.array([x[a] for x in tasks]) for a in arms}
    for a in arms:
        y = labels[a]
        orig = labels["B"]
        cut = sum(not x[a + "_eos"] for x in tasks)
        changed = [x for x in tasks if x["B"] == HIGH and x[a] == LOW]
        flags = [s[a] for s in scores.values()]
        obs = [r["audit"][a] for c, r in data.values() if a in r.get("audit", {})]
        asks = sum(z[5] for z in obs)
        delivered = sum(z[1] for z in obs)
        count = Counter(y)
        diag.append(
            dict(
                stage=stage,
                split=split,
                arm=a,
                n=len(tasks),
                higher=count[HIGH],
                lower=count[LOW],
                both=count["both"],
                neither=count["neither"],
                unverified=count["absence_or_unverified_marker"],
                inapplicable=count["vacuous_or_inapplicable"],
                missing=count["missing"],
                usable=sum(g["usable"] for g in flags),
                cutoffs=cut,
                before_close=sum(not x[a + "_eos"] and not x[a + "_close"] for x in tasks),
                functional=sum(g["test"] for g in flags),
                style=sum(g["style"] for g in flags),
                overall=sum(g["overall"] for g in flags),
                lower_pass=sum(event(g) == LOW and g["test"] for g in flags),
                median_tokens=np.median([x[a + "_len"] for x in tasks]),
                direct=len(changed),
                direct_pass=sum(x[a + "_test"] for x in changed),
                opposite=int(((orig == LOW) & (y == HIGH)).sum()),
                choice_changes=int((orig != y).sum()),
                token_changes=sum(not x[a + "_same"] for x in tasks),
                layer_visits=int(asks),
                mean_mass=delivered / max(32 * asks, 1),
                skipped=sum(z[2] for z in obs),
                max_error=max([z[3] for z in obs], default=0),
            )
        )
    table(root / stage / "summary.csv", diag)
    if base:
        return
    pairs = []
    if fixed:
        pairs += [("pair" + str(i), "neutral" + str(i), "layers") for i in range(36)]
    pairs += [(a, "B", "baseline") for a in arms if a not in ("B", "Z")]
    if stage == "joint":
        pairs += [
            (a, b, "joint")
            for a, b in [("J50", "L11_50"), ("J90", "J50"), ("J50", "neutral"), ("J50", "matched"), ("J50", "from11")]
        ]
    if stage == "single":
        chosen = read(root / "nomination.json")["layer"]
        if chosen != 11:
            pairs += [(f"L{chosen}_{p}", f"L11_{p}", "single") for p in (25, 50, 90)]
    desc = []
    trans = []
    for a, b, fam in pairs:
        z = (labels[a] == LOW).astype(int) - (labels[b] == LOW).astype(int)
        lo, hi = np.quantile(trials @ z * 100 / len(z), [0.025, 0.975])
        up, down = int((z == 1).sum()), int((z == -1).sum())
        desc.append(
            dict(
                stage=stage,
                split=split,
                arm=a,
                control=b,
                family=fam,
                n=len(tasks),
                gained=up,
                lost=down,
                pp=round(100 * z.mean(), 4),
                lo=round(lo, 4),
                hi=round(hi, 4),
                p=exact(up, down),
            )
        )
        for (src, dst), n in sorted(Counter(zip(labels[b], labels[a])).items()):
            trans.append(dict(stage=stage, split=split, arm=a, control=b, src=src, dst=dst, n=n))
    for family in set(t["family"] for t in desc):
        for i, p in holm({i: r["p"] for i, r in enumerate(desc) if r["family"] == family}).items():
            desc[i]["holm"] = p
    table(root / stage / "effects.csv", desc)
    table(root / stage / "transitions.csv", trans)


if __name__ == "__main__":
    score(Path(sys.argv[1]), *sys.argv[2:])
