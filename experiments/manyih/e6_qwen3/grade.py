"""Check paired records and run the pinned isolated grader with Qwen3 token IDs."""

import sys
from pathlib import Path

from ..e4_linear.score_combined import grade_verified
from .engine import CAP, EOS, HERE, load, read, sha


def collect(root, stage, split):
    cases = {}
    for i in range(2):
        shard = f"{split}{i}"
        group, _ = load(root, shard)
        d = root / stage / shard
        m = read(d / "complete.json")
        assert m["split"] == shard and m["assigned"] == len(group) == len(m["hashes"])
        for c in group:
            k = c["key"]
            p = d / (k + ".json")
            assert sha(p) == m["hashes"][k] and k not in cases
            r = read(p)
            assert r["task"] == c["task"] and r["key"] == k
            cases[k] = c, r
    order = read(HERE.parent / "e2_layers/manifest.json")[split]["tasks"]
    ix = {c["task"]: c["key"] for c, r in cases.values()}
    assert len(ix) == len(order) == len(cases)
    return {ix[t]: cases[ix[t]] for t in order}


def grade(root, assets, driver, static, stage, split):
    assert __debug__
    out = root / stage / "grade"
    dataset = root.parent / "manyih-author-preflight/hf.jsonl"
    bundle = root.parent / "phase5-private/hundred-preflight/bundle.json"
    assert sha(bundle) == "c1807937b50a79332ea57345693e5bb1b5fa4c99289fa2efaa70b257489c8391"
    prov = read(bundle)["provenance"]
    assert sha(dataset) == prov["released_data_sha256"] and sha(driver) == prov["grading_driver_sha256"]
    assert sha(static) == prov["style_check_sha256"] and prov["isolated_grader_image"] in driver.read_text()
    for file, digest in read(HERE / "assets.json")["files"].items():
        if not file.endswith(".safetensors"):
            assert sha(assets / file) == digest
    if split == "valid":
        assert (root / "nomination.json").exists()
    data = collect(root, stage, split)
    for k, (c, r) in data.items():
        if "gen" in r:
            r["answers"] = {"B": r["gen"]}
        else:
            from .intervene import verify

            verify(root, stage, split, c, r)
        for a, seq in r["answers"].items():
            assert 0 < len(seq) <= CAP and (seq[-1] in EOS or len(seq) == CAP) and not EOS.intersection(seq[:-1])
    grade_verified(out, assets, driver, dataset, data, "e6", EOS)
    scores = read(out / "scores.json")
    assert all(set(scores[k]) == set(r["answers"]) for k, (c, r) in data.items())
    print("checked", len(scores), sum(len(c["conflicts"]) for c, _ in data.values()), flush=True)


if __name__ == "__main__":
    grade(*map(Path, sys.argv[1:5]), *sys.argv[5:])
