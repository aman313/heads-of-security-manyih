"""Freeze the first E3 joint-only screen on original higher-only target decisions."""

import hashlib
import json
import sys
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def prepare(s, out):
    from ..e1_handoff.official_reverse import inputs

    d = s / "e2-layer-sweep"
    p = d / "input-discover.json"
    manifest = read(Path(__file__).parents[1] / "e2_layers/manifest.json")["discover"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest["sha"]
    bykey = {r["key"]: r for r in read(p)["cases"]}
    baseline = read(d / "discover/scores.json")
    cases = [
        r for name in "AB" for r in inputs(Path("/tmp/q35-pinned"), s / "e1-dose-sweep" / f"input-{name}.json", name)
    ]
    assert len(cases) == len(bykey) == len(baseline) == 100
    selected = []
    for c in cases:
        k = c["key"]
        x = bykey[k]
        assert all(x[n] == c[n] for n in ("ids", "task", "conflicts", "span_records"))
        assert c["full_spans"] == x["full"]
        original = read(s / "phase5-private/hundred-run" / f"graded-{k}.json")
        edge = original["observed_choices"][0]
        assert c["conflicts"][0] == {name: edge[name] for name in ["active", "suppressed"]}
        for arm in ["original", "base"]:
            assert baseline[k][arm]["choices"][0] == [edge["active"], edge["suppressed"], edge["disposition"]]
        if edge["disposition"] == "active_only":
            assert original["grade"]["scorable"] and baseline[k]["base"]["usable"]
            selected.append({f: c[f] for f in ("key", "task", "ids", "conflicts", "span_records", "full_spans")})
    assert len(selected) == len(set(r["task"] for r in selected)) == 26
    raw = json.dumps(dict(cases=selected), sort_keys=True, separators=(",", ":")).encode()
    (out / "input-joint.json").write_bytes(raw)
    print("selected", len(selected), hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
