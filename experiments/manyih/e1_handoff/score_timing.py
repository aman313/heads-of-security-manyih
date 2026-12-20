"""Join the two frozen timing runs to the archived late25 grades by task and edge."""

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from .official_reverse import validate as validate_late25
from .timing import CAP, CLOSE, EOS, WINDOW, digest, inputs, prefix, verify

HIGH = "active_only"
LOW = "suppressed_only"


def load(path):
    return json.loads(path.read_bytes())


def grade_index(root, cases):
    grades = load(root / "styles.json")
    scores = {r["key"]: r for r in grades}
    assert len(scores) == len(grades) == len(cases)
    with (root / "edges.csv").open() as f:
        edges = list(csv.DictReader(f))
    by_edge = {(e["key"], e["higher"], e["lower"]): e["choice"] for e in edges}
    expected = {(c["key"], e["active"], e["suppressed"]) for c in cases for e in c["conflicts"]}
    assert set(by_edge) == expected and len(edges) == len(by_edge)
    return scores, by_edge


def sequence(root, c, arm, graded, grade):
    k = c["key"]
    folder = root / "download" / k
    r = load(folder / "result.json")
    assert load(folder / "receipt.json") == dict(key=k, sha256=digest(r))
    if arm == "late25":
        validate_late25(c, r)
    else:
        verify(c, r, arm)
    ids = prefix(c, arm) + r["ids"]
    dec = json.loads(gzip.decompress((graded / "records" / f"decode-{k}.gz").read_bytes()))
    eos = ids[-1] in EOS
    assert dec == dict(ids=ids, finish="eos" if eos else "length")
    assert len(ids) == grade["tokens"] <= CAP and eos == grade["eos"]
    return ids, r["hooks"]


def stats(rows, arm):
    def count(field):
        return sum(r[arm + "_" + field] for r in rows)

    return dict(
        n=len(rows),
        choices=dict(Counter(r[arm] for r in rows)),
        transitions=dict(Counter(r["late25"] + " -> " + r[arm] for r in rows)),
        **{
            k: count(k)
            for k in ("eligible", "eos", "scorable", "test_passed", "style_passed", "overall_passed", "same_as_late25")
        },
    )


def compare(root, prior, assets, arms):
    cases = [c for n in "AB" for c in inputs(assets, root / f"input-{n}.json", n)]
    assert len({c["task"] for c in cases}) == len(cases) == 100
    dirs = {"late25": prior, **{a: root / a for a in arms}}
    grades = {a: (p / "graded" if a == "late25" else p) for a, p in dirs.items()}
    indexes = {a: grade_index(g, cases) for a, g in grades.items()}
    rows = []
    logs = {a: [] for a in dirs}
    for c in cases:
        k = c["key"]
        edge = c["conflicts"][0]
        target = (k, edge["active"], edge["suppressed"])
        row = dict(row=k, task=c["task"], higher=target[1], lower=target[2])
        for arm, path in dirs.items():
            scores, choices = indexes[arm]
            grade = scores[k]
            ids, hooks = sequence(path, c, arm, grades[arm], grade)
            if arm == "late25":
                base, baseline_hooks = ids, hooks
            elif arm == "late50" and hooks:
                diff = max(abs(2 * x - y) for x, y in zip(baseline_hooks[0]["requested"], hooks[0]["requested"]))
                row["first_dose_max_abs_error"] = diff
                assert diff <= 1e-7
            close = ids.index(CLOSE) + 1 if CLOSE in ids else None
            row[arm] = choices[target]
            row[arm + "_tokens"] = len(ids)
            row[arm + "_prefix_length"] = close
            row[arm + "_eligible"] = close is not None and close < CAP
            row[arm + "_same_as_late25"] = ids == base
            row[arm + "_queries"] = len(hooks)
            row[arm + "_mean_percent"] = 100 * mean(x for h in hooks for x in h["achieved"]) if hooks else None
            for field in ("eos", "scorable"):
                row[arm + "_" + field] = grade[field]
            for field in ("test_passed", "style_passed", "overall_passed"):
                row[arm + "_" + field] = bool(grade["grade"] and grade["grade"][field])
            if arm == "early25":
                row["early25_changed_first_32"] = ids[:WINDOW] != base[:WINDOW]
            if hooks:
                logs[arm].append(hooks)
        rows.append(row)
    cohorts = dict(
        assigned=rows,
        original_eligible=[r for r in rows if r["late25_eligible"]],
        original_cutoffs=[r for r in rows if not r["late25_eligible"]],
    )
    assert [len(c) for c in cohorts.values()] == [100, 66, 34]
    reference = indexes["late25"][1]
    summary = {key: {a: stats(sub, a) for a in dirs} for key, sub in cohorts.items()}
    for a, blocks in logs.items():
        h = [x for b in blocks for x in b]
        changes = [k for k, v in indexes[a][1].items() if reference[k] != v]
        summary[a] = dict(
            triggered=len(blocks),
            queries=len(h),
            clipped=sum(sum(x["clipped"]) for x in h),
            mean_pct=100 * mean(y for x in h for y in x["achieved"]),
            first_pct=100 * mean(y for b in blocks for y in b[0]["achieved"]),
            zero_mass=sum(sum(x["zero_mass"]) for x in h),
            changed_edges=len(changes),
            tasks_with_changed_edges=len({k[0] for k in changes}),
            changed_target=sum(r[a] != r["late25"] for r in rows),
        )
    if "early25" in arms:
        summary["early25"].update(
            changed_first_32=sum(r["early25_changed_first_32"] for r in rows),
            closed_in_window=sum((r["early25_prefix_length"] or CAP) <= WINDOW for r in rows),
        )
    return summary, rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for p in ("root", "prior", "assets"):
        cli.add_argument(p, type=Path)
    cli.add_argument("arms", nargs="+", choices=["late50", "early25"])
    args = cli.parse_args()
    summary, rows = compare(args.root, args.prior, args.assets, args.arms)
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    with (args.root / "E1-dose-onset-tasks.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
