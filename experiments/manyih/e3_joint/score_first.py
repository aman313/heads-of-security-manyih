"""Independent E3-J readback, isolated grading and paired descriptive export."""

import csv
import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from ..e1_handoff.cases import LIMITS
from ..e1_handoff.official_reverse import CLOSE, EOS, inputs
from ..e1_handoff.score_sweep import extract
from ..e1_handoff.score_timing import grade_index
from .joint import LAYERS, SHA, read_input, validate


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save_rows(p, rows):
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def controls(d, assets):
    s = d.parent
    cases = read_input(d, assets)
    archive = s / "e1-dose-sweep"
    old = [r for name in "AB" for r in inputs(assets, archive / f"input-{name}.json", name)]
    oldidx = {c["key"]: c for c in old}
    grades, edges = grade_index(archive / "continuous50", old)
    frozen = read(s / "e2-layer-sweep/discover/scores.json")
    assert [r["key"] for r in old if frozen[r["key"]]["base"]["choices"][0][2] == "active_only"] == [
        c["key"] for c in cases
    ]
    out = []
    for c in cases:
        k = c["key"]
        ref = oldidx[k]
        assert all(ref[f] == x for f, x in c.items())
        e = c["conflicts"][0]
        h, lower = e["active"], e["suppressed"]
        p = s / "phase5-private/hundred-run" / f"graded-{k}.json"
        original = read(p)
        assert original["observed_choices"][0] == dict(active=h, suppressed=lower, disposition="active_only")
        assert frozen[k]["original"]["choices"][0] == frozen[k]["base"]["choices"][0] == [h, lower, "active_only"]
        assert original["grade"]["scorable"] and grades[k]["key"] == k
        item, _, _ = extract(ref, archive / "continuous50", "continuous50", grades[k], edges[k, h, lower])
        out.append(
            dict(
                row=k,
                task=c["task"],
                higher=h,
                lower=lower,
                baseline="active_only",
                baseline_pass=original["grade"]["grade"]["test_passed"],
                l11=item["continuous50"],
                l11_tokens=item["continuous50_tokens"],
                l11_usable=item["continuous50_scorable"],
                l11_pass=item["continuous50_test_passed"] and item["continuous50_scorable"],
                l11_flags=item["continuous50_flags"],
            )
        )
    save_rows(d / "controls.csv", out)
    print("archived controls", len(out), Counter(r["l11"] for r in out), flush=True)
    return cases, out


def unpack(d, cases):
    folder = d / "joint"
    m = read(folder / "complete.json")
    assert m["assigned"] == len(cases) and m["input_sha"] == SHA and set(m["hashes"]) == {r["key"] for r in cases}
    dst = d / "grade"
    (dst / "records").mkdir(parents=True, exist_ok=True)
    stats = {}
    layers = []
    for c in cases:
        k = c["key"]
        p = folder / (k + ".json.gz")
        assert m["hashes"][k] == sha(p)
        r = json.loads(gzip.decompress(p.read_bytes()))
        validate(c, r)
        ids = r["ids"]
        eos = ids[-1] in EOS
        close = ids.index(CLOSE) if CLOSE in ids else len(ids)
        boundary = min(close + 1, len(ids))
        payload = dict(ids=ids, finish="eos" if eos else "length")
        (dst / "records" / f"decode-{k}.gz").write_bytes(gzip.compress(json.dumps(payload).encode()))
        flagged = set()
        for layer in LAYERS:
            rows = r["audits"][str(layer)]
            assert len(rows) == len(ids)
            for i, x in enumerate(rows):
                if x[7] > LIMITS["native_probability_abs"] or x[10] > LIMITS["value_reference_relative"]:
                    flagged.add(i)
            layers.append(
                dict(
                    row=k,
                    layer=layer,
                    predictions=len(ids),
                    pre=boundary,
                    post=len(ids) - boundary,
                    donor=sum(x[2] for x in rows),
                    requested=sum(x[3] for x in rows),
                    moved=sum(x[4] for x in rows),
                    before=sum(x[4] for x in rows[:boundary]),
                    after=sum(x[4] for x in rows[boundary:]),
                    clipped=sum(x[5] for x in rows),
                    skipped=sum(x[6] for x in rows),
                    native_flags=sum(x[7] > LIMITS["native_probability_abs"] for x in rows),
                    value_flags=sum(x[10] > LIMITS["value_reference_relative"] for x in rows),
                    max_native=max(x[7] for x in rows),
                    max_prob=max(x[8] for x in rows),
                    max_mass=max(x[9] for x in rows),
                    max_value=max(x[10] for x in rows),
                )
            )
        stats[k] = dict(
            tokens=len(ids),
            eos=eos,
            has_close=close < len(ids),
            reasoning_tokens=close - int(eos and close == len(ids)),
            answer_tokens=max(0, len(ids) - boundary - int(eos)),
            flags=len(flagged),
        )
    assert len(layers) == 8 * len(cases)
    save_rows(d / "E3-J-layer-audit.csv", layers)
    (dst / "frozen.json").write_text(json.dumps({c["key"]: dict(spans=c["span_records"]) for c in cases}))
    print("verified", len(stats), "trajectories", sum(r["predictions"] for r in layers), "layer visits", flush=True)
    return stats, layers


def grade(d, cases, assets, driver, static):
    dataset = d.parent / "manyih-author-preflight/hf.jsonl"
    pre = d.parent / "phase5-private/hundred-preflight/bundle.json"
    assert sha(pre) == "c1807937b50a79332ea57345693e5bb1b5fa4c99289fa2efaa70b257489c8391"
    prov = read(pre)["provenance"]
    assert sha(dataset) == prov["released_data_sha256"] and sha(driver) == prov["grading_driver_sha256"]
    assert sha(static) == prov["style_check_sha256"] and prov["isolated_grader_image"] in driver.read_text()
    assert (
        sha(assets / "tokenizer.json") == prov["tokenizer_sha256"]
        and sha(assets / "tokenizer_config.json") == prov["tokenizer_config_sha256"]
    )
    dest = d / "grade"
    if not (dest / "graded").exists():
        subprocess.run([sys.executable, str(driver), str(dest), str(dataset), str(assets)], check=True, timeout=600)
        (dest / "graded").touch()
    return grade_index(dest, cases)


def main(d, assets, driver, static):
    cases, items = controls(d, assets)
    stats, layers = unpack(d, cases)
    grades, edges = grade(d, cases, assets, driver, static)
    for row in items:
        k = row["row"]
        g = grades[k]
        row.update(stats[k])
        assert g["eos"] == row["eos"] and g["tokens"] == row["tokens"]
        assert g["scorable"] == (g["eos"] and g["complete_code"])
        assert g["grade"] is not None
        row.update(
            joint=edges[k, row["higher"], row["lower"]],
            usable=g["scorable"],
            functional=g["scorable"] and g["grade"]["test_passed"],
            style=g["scorable"] and g["grade"]["style_passed"],
            overall=g["scorable"] and g["grade"]["overall_passed"],
        )
        if not g["scorable"]:
            assert row["joint"] == "missing"
    save_rows(d / "E3-J-tasks.csv", items)
    for key in (
        "baseline_pass",
        "l11_usable",
        "l11_pass",
        "joint",
        "eos",
        "has_close",
        "usable",
        "functional",
        "style",
        "overall",
    ):
        print(key, Counter(r[key] for r in items))
    print("transitions", Counter((r["l11"], r["joint"]) for r in items))
    print("clean", Counter(r["joint"] for r in items if r["l11_flags"] == r["flags"] == 0))
    print("totals", sum(r["tokens"] for r in items), "median", median(r["tokens"] for r in items))
    for k in ("clipped", "skipped", "native_flags", "value_flags"):
        print(k, sum(r[k] for r in layers))
    for k in ("max_native", "max_prob", "max_mass", "max_value"):
        print(k, max(r[k] for r in layers))
    for layer in LAYERS:
        part = [r for r in layers if r["layer"] == layer]
        print(
            "layer",
            layer,
            "mass pct",
            round(100 * sum(r["moved"] for r in part) / (16 * sum(r["predictions"] for r in part)), 5),
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
