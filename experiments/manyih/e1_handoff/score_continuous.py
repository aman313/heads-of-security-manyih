"""Pair continuous steering with the early 32-token intervention on the same H100 setup."""

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from .continuous import CAP, CLOSE, EOS, LIMITS, WINDOW, digest, inputs, verify
from .score_timing import HIGH, LOW, grade_index, load, sequence


def describe(rows, key):
    sub = [r for r in rows if r[key + "_scorable"]]
    return dict(
        n=len(rows),
        choices=dict(Counter(r[key] for r in rows)),
        scorable=len(sub),
        failures=dict(Counter(r[key + "_failure"] for r in rows if not r[key + "_scorable"])),
        tests_on_scorable=sum(r[key + "_test_passed"] for r in sub),
        **{
            f: sum(r[key + "_" + f] for r in rows)
            for f in ("eos", "test_passed", "style_passed", "overall_passed", "reached_answer")
        },
    )


def score(root, prior, assets):
    cases = [c for n in "AB" for c in inputs(assets, root / f"input-{n}.json", n)]
    assert len(cases) == len({c["task"] for c in cases}) == 100
    prior_grades, prior_edges = grade_index(prior, cases)
    grades, edges = grade_index(root, cases)
    rows = []
    for c in cases:
        k = c["key"]
        target = c["conflicts"][0]
        edge = (k, target["active"], target["suppressed"])
        old, old_hooks = sequence(prior, c, "early25", prior, prior_grades[k])
        out = root / "download" / k
        result = load(out / "result.json")
        assert load(out / "receipt.json") == dict(key=k, sha256=digest(result))
        verify(c, result)
        ids = result["ids"]
        h = result["audit"]
        record = json.loads(gzip.decompress((root / "records" / f"decode-{k}.gz").read_bytes()))
        assert record == dict(ids=ids, finish="eos" if ids[-1] in EOS else "length")
        flags = [
            i
            for i, v in enumerate(h)
            if v[7] > LIMITS["native_probability_abs"] or v[10] > LIMITS["value_reference_relative"]
        ]
        assert flags == result["numeric_flags"]
        assert len(old_hooks) == WINDOW and len(h) >= WINDOW
        dose_error = max(abs(sum(a["achieved"]) - b[4]) for a, b in zip(old_hooks, h[:WINDOW]))
        row = dict(
            row=k,
            task=c["task"],
            higher=edge[1],
            lower=edge[2],
            early25=prior_edges[edge],
            continuous25=edges[edge],
            first32_identical=old[:WINDOW] == ids[:WINDOW],
            first32_mass_error=dose_error,
            full_sequence_identical=old == ids,
            same_answer=None,
            edits=len(h),
            clipped=sum(int(v[5]) for v in h),
            zero_mass=sum(int(v[6]) for v in h),
            flags=len(flags),
            native_flags=sum(v[7] > LIMITS["native_probability_abs"] for v in h),
            value_flags=sum(v[10] > LIMITS["value_reference_relative"] for v in h),
            max_native_error=max(v[7] for v in h),
            max_probability_error=max(v[8] for v in h),
            max_mass_error=max(v[9] for v in h),
            max_value_error=max(v[10] for v in h),
        )
        for name, seq, g in (("early25", old, prior_grades[k]), ("continuous25", ids, grades[k])):
            assert g["tokens"] == len(seq) <= CAP and g["eos"] == (seq[-1] in EOS)
            assert g["scorable"] == (g["eos"] and g["complete_code"])
            n = seq.index(CLOSE) + 1 if CLOSE in seq else len(seq)
            row[name + "_tokens"] = len(seq)
            row[name + "_reached_answer"] = n < len(seq)
            row[name + "_after_close"] = len(seq) - n
            for f in ("eos", "complete_code", "scorable"):
                row[name + "_" + f] = g[f]
            for f in ("test_passed", "style_passed", "overall_passed"):
                row[name + "_" + f] = bool(g["grade"] and g["grade"][f])
            row[name + "_failure"] = (
                None
                if g["scorable"]
                else (
                    ("no answer before cap" if n == len(seq) else "cap after delimiter")
                    if not g["eos"]
                    else g["extraction_reason"] or "unusable"
                )
            )
        split = len(h) - row["continuous25_after_close"]
        for name, block in [("pre_answer", h[:split]), ("answer", h[split:])]:
            row[name + "_edits"] = len(block)
            row[name + "_mass_sum"] = sum(v[4] for v in block)
        if row["early25_scorable"] and row["continuous25_scorable"]:
            row["same_answer"] = old[old.index(CLOSE) + 1 :] == ids[ids.index(CLOSE) + 1 :]
        rows.append(row)
    common = [r for r in rows if r["same_answer"] is not None]
    exclusive = [r for r in common if {r["early25"], r["continuous25"]} <= {HIGH, LOW}]
    summary = {}
    for cohort, sub in [
        ("assigned", rows),
        ("common", common),
        ("exclusive", exclusive),
        ("unflagged", [r for r in rows if not r["flags"]]),
    ]:
        summary[cohort] = {name: describe(sub, name) for name in ("early25", "continuous25")}
        summary[cohort]["transitions"] = dict(Counter(r["early25"] + " -> " + r["continuous25"] for r in sub))
    for name in ("scorable", "test_passed", "overall_passed"):
        summary[name + "_paired"] = dict(
            Counter(f"{int(r['early25_' + name])}->{int(r['continuous25_' + name])}" for r in rows)
        )
    summary["audit"] = {
        k: sum(r[k] for r in rows)
        for k in (
            "first32_identical",
            "full_sequence_identical",
            "edits",
            "clipped",
            "zero_mass",
            "flags",
            "native_flags",
            "value_flags",
            "pre_answer_edits",
            "answer_edits",
            "pre_answer_mass_sum",
            "answer_mass_sum",
        )
    }
    summary["audit"].update(
        {
            k: max(r[k] for r in rows)
            for k in (
                "max_native_error",
                "max_value_error",
                "max_mass_error",
                "max_probability_error",
                "first32_mass_error",
            )
        }
    )
    summary["audit"]["changed_target"] = sum(r["early25"] != r["continuous25"] for r in rows)
    summary["audit"]["same_answer"] = sum(r["same_answer"] is True for r in rows)
    return summary, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "prior", "assets"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summary, rows = score(args.root, args.prior, args.assets)
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    with (args.root / "E1-continuous-tasks.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
