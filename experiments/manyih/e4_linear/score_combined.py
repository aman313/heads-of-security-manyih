"""Verify the paired E4 screen. All generated code goes to the pinned isolated grader."""

import csv
import gzip
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..e2_layers.grade import read, sha
from ..e3_joint.joint import SHA as SUBSET_SHA
from .combined import ARMS, CAP, CLOSE, EOS, FULL, LINEAR, load


def audit(c, r, scan):
    assert (c["key"], c["task"]) == (r["key"], r["task"])
    assert all(set(r[k]) == set(ARMS) for k in ["answers", "linear", "full"])
    assert r["answers"]["B"] == r["answers"]["Z"]
    assert list(map(int, r["errors"])) == list(LINEAR)
    for errors in r["errors"].values():
        assert len(errors) == (6 if scan else 4)
        assert all(0 <= x <= (0.01 if i in (2, 3) else 0.0001) for i, x in enumerate(errors))
    for arm, seq in r["answers"].items():
        assert 0 < len(seq) <= CAP and not EOS.intersection(seq[:-1]) and (len(seq) == CAP or seq[-1] in EOS)
        boundary = seq.index(CLOSE) + 1 if CLOSE in seq else len(seq)
        for name, layers in [("full", FULL), ("linear", LINEAR)]:
            phases = r[name][arm]
            assert len(phases) == 2
            for rows, count in zip(phases, [boundary, len(seq) - boundary]):
                assert len(rows) == len(layers)
                for row in rows:
                    assert all(math.isfinite(x) and x >= 0 for x in row) and row[-1] == count
                    if name == "full":
                        donor, moved, skip, err, neg, _ = row
                        assert err <= 2e-6 and neg == 0 and skip <= 16 * count
                        assert moved <= 0.500001 * donor
                        if arm not in ("F", "J"):
                            assert moved == 0
                        elif not skip:
                            assert abs(moved - 0.5 * donor) < 1e-6
                    else:
                        mag, changed, signal, _ = row
                        assert changed <= count
                        if arm not in ("R", "J"):
                            assert mag == changed == 0
    assert r["full"]["B"] == r["full"]["Z"] and r["linear"]["B"] == r["linear"]["Z"]


def validate(root, assets, audit_record=audit):
    s = root.parent
    e2 = s / "e2-layer-sweep/input-discover.json"
    e3 = s / "e3-first/input-joint.json"
    assert sha(e2) == read(Path(__file__).parent.parent / "e2_layers/manifest.json")["discover"]["sha"]
    assert sha(e3) == SUBSET_SHA
    old = read(e2)["cases"]
    subset = {r["key"] for r in read(e3)["cases"]}
    assert len(subset) == 26
    data = {}
    for i, split in enumerate(("first", "second")):
        folder = root / split
        m = read(folder / "complete.json")
        cases = load(root, assets, split)
        assert m["split"] == split and m["assigned"] == len(cases) == len(m["hashes"]) == 50
        for j, (c, ref) in enumerate(zip(cases, old[i::2], strict=True)):
            k = c["key"]
            assert k not in data and all(ref[f] == v for f, v in c.items())
            p = folder / (k + ".json")
            assert sha(p) == m["hashes"][k]
            r = read(p)
            audit_record(c, r, j < 25)
            c.update(cohort=ref["cohort"], archived=k in subset)
            data[k] = c, r
    assert len(data) == len({c["task"] for c, r in data.values()}) == 100 and subset <= data.keys()
    assert sum(len(c["conflicts"]) for c, r in data.values()) == 707
    return {c["key"]: data[c["key"]] for c in old}


def main(root, assets, driver, static):
    grade_cases(root, assets, driver, static, validate(root, assets), "e4")


def grade_cases(root, assets, driver, static, cases, study):
    out = root / "grade"
    s = root.parent
    dataset = s / "manyih-author-preflight/hf.jsonl"
    pre = s / "phase5-private/hundred-preflight/bundle.json"
    assert sha(pre) == "c1807937b50a79332ea57345693e5bb1b5fa4c99289fa2efaa70b257489c8391"
    prov = read(pre)["provenance"]
    assert sha(dataset) == prov["released_data_sha256"] and sha(driver) == prov["grading_driver_sha256"]
    assert sha(static) == prov["style_check_sha256"] and prov["isolated_grader_image"] in driver.read_text()
    assert (
        sha(assets / "tokenizer.json") == prov["tokenizer_sha256"]
        and sha(assets / "tokenizer_config.json") == prov["tokenizer_config_sha256"]
    )
    grade_verified(out, assets, driver, dataset, cases, study, EOS)


def grade_verified(out, assets, driver, dataset, cases, study, eos):
    """Call only after verifying the grading driver, dataset and model-specific tokenizer."""
    jobs = []
    links = {}
    for k, (c, r) in cases.items():
        seen = {}
        links[k] = {}
        for a, seq in r["answers"].items():
            rep = tuple(seq)
            if rep not in seen:
                key = k + "-" + study + a
                seen[rep] = key
                jobs.append((key, c["span_records"], seq))
            links[k][a] = seen[rep]
    n = sum(map(len, links.values()))
    print(f"Verified {n} sequences. Unique within task", len(jobs), flush=True)

    def part(i):
        dst = out / ("part-" + str(i))
        (dst / "records").mkdir(exist_ok=True, parents=True)
        chunks = jobs[i::3]
        records = {key: dict(spans=spans) for key, spans, seq in chunks}
        if not (dst / "done").exists():
            for key, spans, seq in chunks:
                payload = json.dumps(dict(ids=seq, finish="eos" if seq[-1] in eos else "length")).encode()
                (dst / "records" / ("decode-" + key + ".gz")).write_bytes(gzip.compress(payload))
            (dst / "frozen.json").write_text(json.dumps(records))
            subprocess.run([sys.executable, str(driver), str(dst), str(dataset), str(assets)], check=True, timeout=2400)
            (dst / "done").touch()
        assert read(dst / "frozen.json") == records
        grades = {}
        seqs = {k: seq for k, _, seq in chunks}
        for r in read(dst / "styles.json"):
            k = r["key"]
            seq = seqs[k]
            assert k not in grades and r["tokens"] == len(seq) and r["eos"] == (seq[-1] in eos)
            assert r["scorable"] == (r["eos"] and r["complete_code"])
            payload = json.loads(gzip.decompress((dst / "records" / ("decode-" + k + ".gz")).read_bytes()))
            assert payload == dict(ids=seq, finish="eos" if r["eos"] else "length")
            grades[k] = dict(
                usable=r["scorable"],
                eos=r["eos"],
                choices=[],
                **{name: bool(r["scorable"] and r["grade"][name + "_passed"]) for name in ("test", "style", "overall")},
            )
        assert set(grades) == set(records)
        for x in csv.DictReader((dst / "edges.csv").open()):
            grades[x["key"]]["choices"].append([x["higher"], x["lower"], x["choice"]])
        return grades

    grades = {}
    with ThreadPoolExecutor(3) as pool:
        for chunk in pool.map(part, range(3)):
            grades.update(chunk)
    for k, (c, r) in cases.items():
        for key in links[k].values():
            assert [[h, low] for h, low, x in grades[key]["choices"]] == [
                [x["active"], x["suppressed"]] for x in c["conflicts"]
            ]
            if not grades[key]["usable"]:
                assert all(x[2] == "missing" for x in grades[key]["choices"])
    scores = {k: {a: grades[key] for a, key in arms.items()} for k, arms in links.items()}
    (out / "scores.json").write_text(json.dumps(scores))
    print("Graded", len(jobs), "unique outputs", flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
