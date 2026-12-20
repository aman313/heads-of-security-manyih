"""Run with python verify_tables.py <results-directory> using only the standard library."""

import csv
import math
import statistics
import sys
from pathlib import Path


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(folder):
    index = load(folder / "task_index.csv")
    obs = load(folder / "contrasts.csv")
    outcomes = load(folder / "task_outcomes.csv")
    corr = load(folder / "correlations.csv")
    causal = load(folder / "causal.csv")
    assert len(corr) == 72 and len(causal) == 16
    for rec in corr:
        mode = rec["scope"]
        rows = [
            r
            for r in obs
            if r["phase"] == rec["phase"]
            and r["span"] == ("full" if mode == "target_full" else "primary")
            and (mode == "all" or r["edge"] == "0")
        ]
        assert len(rows) == int(rec["exclusive"])
        assert len({r["row"] for r in rows}) == int(rec["tasks"])
        y = [int(r["higher"]) for r in rows]
        assert sum(y) == int(rec["higher"])
        x = [float(r["L" + rec["layer"]]) for r in rows]
        rvalue = statistics.correlation(x, y)
        assert math.isclose(float(rec["r"]), rvalue, abs_tol=1e-10)
    outcomes_by_key = {(r["row"], r["arm"]): r["target"] for r in outcomes}
    assert len(outcomes_by_key) == len(outcomes) == 19 * len(index)
    high, low = "active_only", "suppressed_only"
    for rec in causal:
        edited = [outcomes_by_key[r["row"], "pair" + rec["layer"]] for r in index]
        ctl = [outcomes_by_key[r["row"], rec["control"]] for r in index]
        gains = sum(a == low and b != low for a, b in zip(edited, ctl))
        losses = sum(a != low and b == low for a, b in zip(edited, ctl))
        assert gains == int(rec["gains"]) and losses == int(rec["losses"])
        assert edited.count(low) == int(rec["pair_lower"]) and ctl.count(low) == int(rec["control_lower"])
        assert sum(a == low and b == high for a, b in zip(edited, ctl)) == int(rec["higher_to_lower"])
        assert sum(a == high and b == low for a, b in zip(edited, ctl)) == int(rec["lower_to_higher"])
        assert math.isclose(100 * (gains - losses) / len(index), float(rec["delta_pp"]), abs_tol=1e-10)
        n = gains + losses
        tail = sum(math.comb(n, i) for i in range(n + 1) if abs(2 * i - n) >= abs(gains - losses))
        assert math.isclose(tail / 2**n, float(rec["p"]))
    print(folder.name, len(index), "tasks. Point estimates and paired outcomes verified.")
    return {r["task"] for r in index}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    disc = verify(root / "discover")
    valid = verify(root / "valid")
    assert len(disc) == 100 and len(valid) == 98 and disc.isdisjoint(valid)
