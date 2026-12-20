"""Validate downloaded E2 results. Grade unique continuations in the pinned isolated grader only."""

import csv
import gzip
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .sweep import ARMS, CAP, CLOSE, EOS, positions


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validate(root, split):
    m = read(Path(__file__).with_name("manifest.json"))[split]
    p = root / f"input-{split}.json"
    assert sha(p) == m["sha"]
    b = read(p)
    out = root / split
    h = read(out / "complete.json")
    assert m["n"] == h["assigned"] == len(h["hashes"])
    results = {}
    for c in b["cases"]:
        k = c["key"]
        p = out / (k + ".json")
        assert sha(p) == h["hashes"][k]
        r = read(p)
        g = r["gen"]
        assert 0 < len(g) <= CAP and not EOS.intersection(g[:-1]) and (len(g) == CAP or g[-1] in EOS)
        assert g == c.get("gen", g)
        c["gen"] = g
        assert r["attention"]["windows"] == positions(c, b["specials"])
        assert set(r["attention"]["phase_order"]) == set(r["attention"]["windows"])
        assert len(r["attention"]["density"]) == 8
        if CLOSE in g[:-1]:
            assert set(r["answers"]) == set(r["audit"]) == set(ARMS)
            for a, x in r["answers"].items():
                n = g.index(CLOSE) + 1 + len(x)
                assert n <= CAP and not EOS.intersection(x[:-1]) and (n == CAP or x[-1] in EOS)
                donor, moved, skipped, err, neg, count = r["audit"][a]
                assert count == len(x) * (8 if a == "zero" else 0 if a == "base" else 1)
                assert err < 2e-6 and neg == 0 and 0 <= skipped <= 16 * count
                assert 0 <= moved <= donor * 0.500001 and (a != "zero" or moved == 0)
                if not skipped and a not in ["base", "zero"]:
                    assert abs(0.5 * donor - moved) < 1e-6
        else:
            assert r["answers"] == r["audit"] == {}
        results[k] = c, r
    return results


def main(root, split, assets, driver, static):
    out = root / split
    if split == "valid":
        assert (root / "nomination.json").is_file()
    cases = validate(root, split)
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
    jobs = []
    links = {}
    parity = 0
    for k, (c, r) in cases.items():
        g = c["gen"]
        prefix = g[: g.index(CLOSE) + 1] if CLOSE in g else g
        seqs = {"original": g}
        for a in ARMS:
            seqs[a] = prefix + r["answers"][a] if r["answers"] else g
        parity += seqs["base"] != seqs["zero"]
        seen = {}
        links[k] = {}
        for a, seq in seqs.items():
            rep = tuple(seq)
            if rep not in seen:
                key = k + "-" + a
                seen[rep] = key
                jobs.append((key, c["span_records"], seq))
            links[k][a] = seen[rep]
    print(split, "verified", len(cases), "parity discrepancies", parity, "unique to grade", len(jobs), flush=True)

    def part(i):
        dst = out / ("part-" + str(i))
        (dst / "records").mkdir(exist_ok=True, parents=True)
        chunks = jobs[i::3]
        records = {key: dict(spans=spans) for key, spans, seq in chunks}
        if not (dst / "done").exists():
            for key, spans, seq in chunks:
                payload = json.dumps(dict(ids=seq, finish="eos" if seq[-1] in EOS else "length")).encode()
                (dst / "records" / ("decode-" + key + ".gz")).write_bytes(gzip.compress(payload))
            (dst / "frozen.json").write_text(json.dumps(records))
            subprocess.run([sys.executable, str(driver), str(dst), str(dataset), str(assets)], check=True, timeout=2400)
            (dst / "done").touch()
        assert read(dst / "frozen.json") == records
        grades = {r["key"]: dict(usable=r["scorable"], eos=r["eos"], choices=[]) for r in read(dst / "styles.json")}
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
        if split == "discover":
            orig = read(s / "phase5-private/hundred-run" / f"graded-{k}.json")
            assert [[x["active"], x["suppressed"], x["disposition"]] for x in orig["observed_choices"]] == grades[
                links[k]["original"]
            ]["choices"]
    (out / "scores.json").write_text(
        json.dumps({k: {a: grades[key] for a, key in byarm.items()} for k, byarm in links.items()})
    )
    print(split, "graded", len(jobs), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], *map(Path, sys.argv[3:]))
