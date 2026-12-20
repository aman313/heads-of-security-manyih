"""Standalone check of the three exported task conditions and joint transfer totals."""

import csv
import math
import sys
from collections import Counter
from pathlib import Path


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(folder):
    cases = rows(folder / "E3-J-tasks.csv")
    audit = rows(folder / "E3-J-layer-audit.csv")
    assert len(cases) == len({r["row"] for r in cases}) == len({r["task"] for r in cases}) == 26
    assert all(r["baseline"] == "active_only" for r in cases)
    assert len(audit) == 26 * 8
    assert {r["row"] for r in cases} == {r["row"] for r in audit}
    for c in cases:
        part = [x for x in audit if x["row"] == c["row"]]
        assert sorted(int(z["layer"]) for z in part) == list(range(3, 32, 4))
        assert (c["joint"] == "missing") == (c["usable"] == "False")
        assert c["eos"] == "True" or int(c["tokens"]) == 5000
        assert c["functional"] == "False" or c["usable"] == "True"
        for x in part:
            assert int(x["predictions"]) == int(c["tokens"]) == int(x["pre"]) + int(x["post"])
            assert float(x["max_mass"]) <= 2e-6 and float(x["max_prob"]) <= 2e-6
            assert math.isclose(float(x["requested"]), 0.5 * float(x["donor"]), rel_tol=1e-6)
            assert math.isclose(float(x["moved"]), float(x["before"]) + float(x["after"]), rel_tol=1e-6)
            if int(float(x["clipped"])) == 0:
                assert math.isclose(float(x["moved"]), float(x["requested"]), rel_tol=1e-6)
    for condition in ["baseline", "l11", "joint"]:
        print(condition, dict(Counter(c[condition] for c in cases)))
    for condition in ["l11", "joint"]:
        print(condition, "lower-only tasks", [c["task"] for c in cases if c[condition] == "suppressed_only"])
    print(
        "functional passes",
        *[sum(c[name] == "True" for c in cases) for name in ["baseline_pass", "l11_pass", "functional"]],
    )
    print("flagged tasks", *[sum(int(c[name]) > 0 for c in cases) for name in ["l11_flags", "flags"]])
    for name, count in [("moved", "predictions"), ("before", "pre"), ("after", "post")]:
        n = sum(int(x[count]) for x in audit)
        print(
            name,
            "visits",
            n,
            "mean percent moved",
            round(100 * sum(float(x[name]) for x in audit) / (16 * n), 5) if n else None,
        )
    print("checked", len(cases), "tasks and", len(audit), "layer records")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
