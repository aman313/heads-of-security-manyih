"""Matched E4 task outcomes and intervention diagnostics. No generated text in exports."""

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .score_combined import ARMS, CLOSE, FULL, LINEAR, read, validate

HIGH = "active_only"
LOW = "suppressed_only"


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def exact(up, down):
    n = up + down
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(up, down) + 1)) / (2**n))


def holm(ps):
    out = {}
    prev = 0.0
    for i, k in enumerate(sorted(ps, key=ps.get)):
        prev = max(prev, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = prev
    return out


def contrast(rows):
    cohort = np.array([r["cohort"] for r in rows])
    rng = np.random.default_rng(20261220)
    draws = np.concatenate(
        [
            rng.choice(index, (10000, len(index)))
            for label in sorted(set(cohort))
            for index in [np.flatnonzero(cohort == label)]
        ],
        axis=1,
    )

    def summarize(delta):
        lo, hi = np.percentile(delta[draws].mean(axis=1) * 100, [2.5, 97.5])
        return dict(pp=round(float(delta.mean() * 100), 4), lo=round(float(lo), 4), hi=round(float(hi), 4))

    x = {a: np.array([r[a] == LOW for r in rows], int) for a in ARMS}
    out = {}
    for a in ("B", "F", "R"):
        d = x["J"] - x[a]
        up, down = int((d == 1).sum()), int((d == -1).sum())
        out[a] = dict(
            **summarize(d),
            up=up,
            down=down,
            p=exact(up, down),
            transitions={k: dict(Counter(r["J"] for r in rows if r[a] == k)) for k in sorted({r[a] for r in rows})},
        )
    for k, p in holm({k: out[k]["p"] for k in ["F", "R"]}).items():
        out[k]["holm"] = p
    out["interaction"] = summarize(x["J"] - x["F"] - x["R"] + x["B"])
    return out


def table(rows, arms=ARMS):
    out = {"n": len(rows)}
    for a in arms:
        v = dict(Counter(r[a] for r in rows))
        for field in ["eos", "usable", "test", "style", "overall", "close", "equal_B", "equal_F", "multi_close"]:
            v[field] = sum(r[a + "_" + field] for r in rows)
        v["tokens_median"] = float(np.median([r[a + "_tokens"] for r in rows])) if rows else None
        v["lower_test"] = sum(r[a] == LOW and r[a + "_test"] for r in rows)
        out[a] = v
    return out


def layer_audit(cases):
    rows = []
    for a in ARMS:
        for phase, phase_name in enumerate(("through_close", "after_close")):
            for kind, layers in [("linear", LINEAR), ("full", FULL)]:
                array = np.array([r[kind][a][phase] for c, r in cases.values()])
                for i, layer in enumerate(layers):
                    x = array[:, i]
                    totals = x.sum(0)
                    row = dict(
                        arm=a,
                        phase=phase_name,
                        layer=layer,
                        kind=kind,
                        steps=int(totals[-1]),
                        read_change_sum="",
                        changed_steps="",
                        raw_signal_sum="",
                        donor="",
                        moved="",
                        skipped_heads="",
                        max_error="",
                        max_negative="",
                    )
                    if kind == "linear":
                        row.update(read_change_sum=totals[0], changed_steps=int(totals[1]), raw_signal_sum=totals[2])
                    else:
                        row.update(
                            donor=totals[0],
                            moved=totals[1],
                            skipped_heads=int(totals[2]),
                            max_error=x[:, 3].max(),
                            max_negative=x[:, 4].max(),
                        )
                    rows.append(row)
    return sorted(rows, key=lambda x: (x["arm"], x["phase"], x["layer"]))


def task_rows(root, cases, arms):
    scores = read(root / "grade/scores.json")
    assert scores.keys() == cases.keys()
    rows = []
    for k, (c, r) in cases.items():
        row = dict(
            task=c["task"],
            cohort=c["cohort"],
            archived=c["archived"],
            higher=c["conflicts"][0]["active"],
            lower=c["conflicts"][0]["suppressed"],
        )
        assert scores[k]["B"] == scores[k]["Z"]
        for a in arms:
            score = scores[k][a]
            seq = r["answers"][a]
            h, low, label = score["choices"][0]
            assert (h, low) == (row["higher"], row["lower"])
            row[a] = label
            fields = {f: score[f] for f in ("eos", "usable", "test", "style", "overall")}
            fields.update(
                tokens=len(seq),
                close=CLOSE in seq,
                multi_close=seq.count(CLOSE) > 1,
                after_close=len(seq) - seq.index(CLOSE) - 1 if CLOSE in seq else 0,
                equal_B=seq == r["answers"]["B"],
                equal_F=seq == r["answers"]["F"],
            )
            row.update({a + "_" + f: v for f, v in fields.items()})
        rows.append(row)
    return rows


def main(root, assets):
    cases = validate(root, assets)
    rows = task_rows(root, cases, ARMS)
    write(root / "E4-tasks.csv", rows)
    audit = layer_audit(cases)
    write(root / "E4-layers.csv", audit)
    err = [max(x[i] for c, r in cases.values() for x in r["errors"].values() if len(x) > i) for i in range(6)]
    summary = dict(
        all=table(rows),
        archived=table([r for r in rows if r["archived"]]),
        fresh=table([r for r in rows if r["B"] == HIGH]),
        contrasts=contrast(rows),
        max_errors=err,
    )
    (root / "aggregate.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Verified paired report", len(rows), len(audit))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
