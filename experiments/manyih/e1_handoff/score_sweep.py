"""Task-paired continuous dose comparisons, anchored on the archived 25% run."""

import argparse
import csv
import gzip
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

from .continuous import CAP, CLOSE, DOSES, EOS, LIMITS, digest, inputs, verify
from .score_continuous import describe
from .score_timing import HIGH, LOW, grade_index, load


def extract(c, root, arm, grade, choice):
    k = c["key"]
    folder = root / "download" / k
    r = load(folder / "result.json")
    assert load(folder / "receipt.json") == dict(key=k, sha256=digest(r))
    verify(c, r, arm)
    ids, h = r["ids"], r["audit"]
    terminal = ids[-1] in EOS
    payload = json.loads(gzip.decompress((root / "records" / f"decode-{k}.gz").read_bytes()))
    assert payload == dict(ids=ids, finish="eos" if terminal else "length")
    assert len(ids) == grade["tokens"] <= CAP and grade["eos"] == terminal
    assert grade["scorable"] == (terminal and grade["complete_code"])
    flags = [
        i
        for i, v in enumerate(h)
        if v[7] > LIMITS["native_probability_abs"] or v[10] > LIMITS["value_reference_relative"]
    ]
    assert flags == r["numeric_flags"]
    n = ids.index(CLOSE) + 1 if CLOSE in ids else len(ids)
    failure = ""
    if not terminal:
        failure = "cap after delimiter" if n < len(ids) else "no answer before cap"
    elif not grade["scorable"]:
        failure = grade["extraction_reason"] or "unusable"
    item = dict(
        tokens=len(ids),
        reached_answer=n < len(ids),
        eos=terminal,
        scorable=grade["scorable"],
        failure=failure,
        pre_answer=n,
        answer_tokens=len(ids) - n,
        pre_mass=sum(v[4] for v in h[:n]),
        answer_mass=sum(v[4] for v in h[n:]),
        first_donor=h[0][2],
        first_moved=h[0][4],
        clipped=sum(int(v[5]) for v in h),
        flags=len(flags),
        native_flags=sum(v[7] > LIMITS["native_probability_abs"] for v in h),
        value_flags=sum(v[10] > LIMITS["value_reference_relative"] for v in h),
        max_native=max(v[7] for v in h),
        max_probability=max(v[8] for v in h),
        max_mass=max(v[9] for v in h),
        max_value=max(v[10] for v in h),
    )
    for f in ("test_passed", "style_passed", "overall_passed"):
        item[f] = bool(grade["grade"] and grade["grade"][f])
    return {arm: choice, **{arm + "_" + k: v for k, v in item.items()}}, ids, ids[n:] if grade["scorable"] else None


def stats(rows, arm):
    result = describe(rows, arm)

    def col(key):
        return [r[arm + "_" + key] for r in rows]

    for k in ("tokens", "pre_answer", "answer_tokens", "flags", "clipped", "native_flags", "value_flags"):
        result[k] = sum(col(k))
    for k in ("max_native", "max_probability", "max_mass", "max_value"):
        result[k] = max(col(k), default=None)
    result["flagged_tasks"] = sum(bool(x) for x in col("flags"))
    result["valid_flagged"] = sum(bool(r[arm + "_flags"]) and r[arm + "_scorable"] for r in rows)
    pre, post = sum(col("pre_mass")), sum(col("answer_mass"))
    result["moved_pct"] = 100 * (pre + post) / max(1, 16 * result["tokens"])
    result["first_pct"] = 100 * sum(col("first_moved")) / max(1, 16 * len(rows))
    result["pre_pct"] = 100 * pre / max(1, 16 * result["pre_answer"])
    result["post_pct"] = 100 * post / max(1, 16 * result["answer_tokens"])
    lens = [r[arm + "_answer_tokens"] - 1 for r in rows if r[arm + "_scorable"]]
    result["median_answer"] = median(lens) if lens else None
    return result


def paired(rows, a, b):
    valid = [r for r in rows if r[a + "_scorable"] and r[b + "_scorable"]]
    exclusive = [r for r in valid if {r[a], r[b]} <= {HIGH, LOW}]
    result = dict(
        n=len(rows),
        common_valid=len(valid),
        common_exclusive=len(exclusive),
        high_to_low=sum(r[a] == HIGH and r[b] == LOW for r in exclusive),
        low_to_high=sum(r[a] == LOW and r[b] == HIGH for r in exclusive),
        common_lowers=[sum(r[arm] == LOW for r in valid) for arm in (a, b)],
        matched_answer=sum(r[a + "_vs_" + b + "_answer_equal"] for r in valid),
        targeted_changes=sum(r[a] != r[b] for r in rows),
        first_donor_error=max((abs(r[a + "_first_donor"] - r[b + "_first_donor"]) for r in rows), default=None),
        transitions=dict(Counter(r[a] + " -> " + r[b] for r in rows)),
    )
    for f in ("scorable", "test_passed", "style_passed", "overall_passed"):
        result[f] = dict(Counter(f"{int(r[a + '_' + f])}->{int(r[b + '_' + f])}" for r in rows))
    return result


def score(root, prior, assets):
    cases = [c for n in "AB" for c in inputs(assets, root / f"input-{n}.json", n)]
    assert len(cases) == len({c["task"] for c in cases}) == 100
    folders = {a: (prior if a == "continuous25" else root / a) for a in DOSES}
    index = {a: grade_index(folder, cases) for a, folder in folders.items()}
    rows = []
    for c in cases:
        pair = c["conflicts"][0]
        edge = (c["key"], pair["active"], pair["suppressed"])
        row = dict(row=edge[0], task=c["task"], higher=edge[1], lower=edge[2])
        full, answer = {}, {}
        for arm, folder in folders.items():
            grades, edges = index[arm]
            item, full[arm], answer[arm] = extract(c, folder, arm, grades[edge[0]], edges[edge])
            row.update(item)
        for a, b in combinations(DOSES, 2):
            row[a + "_vs_" + b + "_sequence_equal"] = full[a] == full[b]
            row[a + "_vs_" + b + "_answer_equal"] = (
                answer[a] == answer[b] if answer[a] is not None and answer[b] is not None else None
            )
        rows.append(row)
    summary = {}
    for key, sub in [
        ("all", rows),
        ("valid_all", [r for r in rows if all(r[a + "_scorable"] for a in DOSES)]),
        ("unflagged", [r for r in rows if not any(r[a + "_flags"] for a in DOSES)]),
    ]:
        summary[key] = {a: stats(sub, a) for a in DOSES}
        for a, b in combinations(DOSES, 2):
            summary[key][a + "_vs_" + b] = paired(sub, a, b)
    return summary, rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("root", "prior", "assets"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    summary, rows = score(args.root, args.prior, args.assets)
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    with (args.root / "E1-continuous-dose-tasks.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
