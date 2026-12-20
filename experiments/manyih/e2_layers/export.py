"""Write public-task indices and derived summaries without any prompt or response text."""

import sys
from pathlib import Path

import numpy as np

from .analysis import HIGH, LAYERS, LOW, PHASES, inputs, read, table


def export(root, split):
    out = root / split
    cases, results = inputs(root, split)
    scores = read(out / "scores.json")
    observations = []
    pairs = []
    for c in cases:
        k = c["key"]
        record = results[k]
        att = record["attention"]
        gen = record["gen"]
        if record["answers"]:
            base = record["answers"]["base"]
            assert base == record["answers"]["zero"]
            orig = gen[gen.index(248069) + 1 :]
            for layer in LAYERS:
                control = record["answers"][f"neutral{layer}"]
                pair = record["answers"][f"pair{layer}"]
                pairs.append(
                    dict(
                        split=split,
                        row=k,
                        layer=layer,
                        base_diff_original=base != orig,
                        pair_diff_base=pair != base,
                        neutral_diff_base=control != base,
                        pair_diff_neutral=pair != control,
                    )
                )
        if set(att["phase_order"]) != set(PHASES):
            continue
        z = np.array(att["density"])[:, [att["phase_order"].index(p) for p in PHASES]]
        index = {v["style"]: i for i, v in enumerate(c["span_records"])}
        for e, (hi, lo, label) in enumerate(scores[k]["original"]["choices"]):
            if label not in (HIGH, LOW):
                continue
            for span in ["primary", "full"] if e == 0 else ["primary"]:
                h, lidx = (index[hi], index[lo]) if span == "primary" else (-2, -1)
                for phase_i, name in enumerate(PHASES):
                    contrasts = z[:, phase_i, h] - z[:, phase_i, lidx]
                    observations.append(
                        dict(
                            split=split,
                            row=k,
                            edge=e,
                            span=span,
                            phase=name,
                            higher=int(label == HIGH),
                            **{f"L{layer}": x for layer, x in zip(LAYERS, contrasts)},
                        )
                    )
    table(out / "contrasts.csv", observations)
    table(out / "token_differences.csv", pairs)
    table(
        out / "task_index.csv",
        [dict(row=c["key"], task=c["task"], cohort=c["cohort"], conflicts=len(c["conflicts"])) for c in cases],
    )
    for name in ["base_diff_original", "pair_diff_base", "pair_diff_neutral", "neutral_diff_base"]:
        print(
            split,
            name,
            "unique tasks",
            len({r["row"] for r in pairs if r[name]}),
            "by layer",
            [sum(r[name] for r in pairs if r["layer"] == j) for j in LAYERS],
        )


if __name__ == "__main__":
    export(Path(sys.argv[1]), sys.argv[2])
