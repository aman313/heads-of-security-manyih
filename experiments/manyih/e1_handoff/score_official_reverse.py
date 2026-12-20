"""Compare only the targeted edge, using each assigned task exactly once."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from .official_reverse import CAP, EOS, digest, inputs, validate


def load(path):
    return json.loads(path.read_bytes())


def summarize(rows):
    out = {"assigned": len(rows)}
    for key in ("archived", "reversed"):
        out[key] = dict(Counter(r[key] for r in rows))
        out[key + "_tests"] = {
            field: sum(r[key + "_" + field] for r in rows)
            for field in ("eos", "scorable", "test_passed", "style_passed", "overall_passed")
        }
    out["paired"] = dict(Counter(r["archived"] + " -> " + r["reversed"] for r in rows))
    out["same_tokens"] = sum(r["same_tokens"] for r in rows)
    return out


def analyze(root, archive, assets):
    cases = [c for n in "AB" for c in inputs(assets, root / f"input-{n}.json", n)]
    graded = root / "graded"
    scores = load(graded / "styles.json")
    by_key = {s["key"]: s for s in scores}
    assert len(scores) == len(by_key) == len({c["task"] for c in cases}) == len(cases) == 100
    edges = {}
    with (graded / "edges.csv").open() as f:
        for e in csv.DictReader(f):
            target = e["key"], e["higher"], e["lower"]
            assert target not in edges
            edges[target] = e["choice"]
    assert len(edges) == sum(len(c["conflicts"]) for c in cases)
    rows, hooks, first = [], [], []
    for c in cases:
        k = c["key"]
        folder = root / "download" / k
        r = load(folder / "result.json")
        validate(c, r)
        assert load(folder / "receipt.json") == dict(key=k, sha256=digest(r))
        old = load(archive / f"graded-{k}.json")
        saved = load(root / "original" / f"{k}.json")
        original = dict(ids=saved["ids"], finish="eos" if saved["finish"] == "stop" else saved["finish"])
        assert (
            hashlib.sha256(json.dumps(original, separators=(",", ":")).encode()).hexdigest()
            == old["graded_input_sha256"]
        )
        assert original["ids"][: len(c["prefix"])] == c["prefix"]
        current = c["prefix"] + r["ids"]
        decoded = json.loads(gzip.decompress((graded / "records" / f"decode-{k}.gz").read_bytes()))
        assert decoded == dict(ids=current, finish="eos" if current[-1] in EOS else "length")
        assert by_key[k]["tokens"] == len(current) <= CAP and by_key[k]["eos"] == (current[-1] in EOS)
        previous = {(e["active"], e["suppressed"]): e["disposition"] for e in old["observed_choices"]}
        assert set(previous) == {(e["active"], e["suppressed"]) for e in c["conflicts"]}
        assert all((k, hi, lo) in edges for hi, lo in previous)
        hi, lo = r["target"]["active"], r["target"]["suppressed"]
        row = dict(
            row=k,
            task=c["task"],
            higher=hi,
            lower=lo,
            triggered=bool(r["hooks"]),
            queries=len(r["hooks"]),
            tokens_after_close=len(r["ids"]),
            archived=previous[hi, lo],
            reversed=edges[k, hi, lo],
            same_tokens=current == original["ids"],
        )
        for label, rec in (("archived", old["grade"]), ("reversed", by_key[k])):
            for key in ("eos", "scorable"):
                row[label + "_" + key] = rec[key]
            for key in ("test_passed", "style_passed", "overall_passed"):
                row[label + "_" + key] = bool(rec["grade"] and rec["grade"][key])
        if r["hooks"]:
            hooks.extend(r["hooks"])
            first.append(r["hooks"][0])
        else:
            assert row["same_tokens"] and row["archived"] == row["reversed"] == "missing"
        rows.append(row)
    eligible = [r for r in rows if r["triggered"]]
    lower, higher = "suppressed_only", "active_only"
    matched = [r for r in eligible if {r["archived"], r["reversed"]} <= {lower, higher}]
    assert len(eligible) == 66
    info = dict(
        all=summarize(rows),
        eligible=summarize(eligible),
        matched_exclusive=summarize(matched),
        queries=len(hooks),
        heads=len(hooks) * 16,
        clipped=sum(sum(h["clipped"]) for h in hooks),
        zero_mass=sum(sum(h["zero_mass"]) for h in hooks),
        first_percent=100 * mean(v for h in first for v in h["achieved"]),
        overall_percent=100 * mean(v for h in hooks for v in h["achieved"]),
        max_errors={
            key: max(h[key] for h in hooks)
            for key in ("native_error", "probability_error", "mass_error", "value_relative_error")
        },
    )
    return info, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "archive", "assets"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    info, rows = analyze(args.root, args.archive, args.assets)
    (args.root / "summary.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    with (args.root / "E1-reverse-100-tasks.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
