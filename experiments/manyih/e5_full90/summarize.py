"""Whole-task comparison of 90% with 50% and a fresh baseline."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from ..e4_linear.score_combined import validate
from ..e4_linear.summarize import HIGH, LOW, exact, holm, table, task_rows, write
from .run import ARMS, FULL
from .score import audit


def compare(rows):
    cohort = np.array([r["cohort"] for r in rows])
    rng = np.random.default_rng(20261220)
    draws = np.concatenate(
        [rng.choice(ix, (10000, len(ix))) for group in sorted(set(cohort)) for ix in [np.flatnonzero(cohort == group)]],
        axis=1,
    )
    results = {}
    for a in ("B", "F"):
        x = np.array([int(r["N"] == LOW) - int(r[a] == LOW) for r in rows])
        up, down = int((x == 1).sum()), int((x == -1).sum())
        lo, hi = np.percentile(x[draws].mean(axis=1) * 100, [2.5, 97.5])
        results[a] = dict(
            up=up,
            down=down,
            pp=round(float(x.mean() * 100), 4),
            lo=round(float(lo), 4),
            hi=round(float(hi), 4),
            p=exact(up, down),
            transitions={k: dict(Counter(r["N"] for r in rows if r[a] == k)) for k in sorted({r[a] for r in rows})},
        )
    for a, p in holm({k: v["p"] for k, v in results.items()}).items():
        results[a]["holm"] = p
    return results


def layer_stats(cases):
    for arm in ARMS:
        for phase, name in enumerate(("through_close", "after_close")):
            x = np.array([r["full"][arm][phase] for _, r in cases.values()])
            for i, layer in enumerate(FULL):
                donor, moved, skips, _, _, steps = x[:, i].sum(0)
                yield dict(
                    arm=arm,
                    phase=name,
                    layer=layer,
                    steps=int(steps),
                    donor=donor,
                    moved=moved,
                    skipped_heads=int(skips),
                    max_error=x[:, i, 3].max(),
                    max_negative=x[:, i, 4].max(),
                )


def describe(rows):
    out = table(rows, ARMS)
    for a in ARMS:
        out[a]["cutoffs"] = sum(not r[a + "_eos"] for r in rows)
        out[a]["before_answer_cutoffs"] = sum(not r[a + "_eos"] and not r[a + "_after_close"] for r in rows)
        out[a]["direct_switches"] = sum(r["B"] == HIGH and r[a] == LOW for r in rows)
        out[a]["direct_passed"] = sum(r["B"] == HIGH and r[a] == LOW and r[a + "_test"] for r in rows)
    return out


def main(root, assets):
    assert __debug__
    cases = validate(root, assets, audit)
    rows = task_rows(root, cases, ARMS)
    write(root / "E5-tasks.csv", rows)
    write(root / "E5-layers.csv", list(layer_stats(cases)))
    result = dict(
        all=describe(rows),
        fresh=describe([r for r in rows if r["B"] == HIGH]),
        archived=describe([r for r in rows if r["archived"]]),
        contrasts=compare(rows),
    )
    (root / "aggregate.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Verified", len(rows), "tasks")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
