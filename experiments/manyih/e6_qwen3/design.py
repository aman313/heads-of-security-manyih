"""Freeze each stage from completed, integrity-checked prior records."""

import sys
from pathlib import Path

from .engine import load, read, save, sha


def build(root, stage, split):
    selected = read(root / "nomination.json")["layer"]
    for i in range(2):
        shard = split + str(i)
        cases, _ = load(root, shard)
        params = dict(selected=selected, kind="fixed" if stage.startswith("fixed") else stage)
        if params["kind"] == "fixed" or stage == "joint":
            source = ("baseline" if split == "discover" else "replication") if stage != "joint" else "single"
            folder = root / source / shard
            hashes = read(folder / "complete.json")["hashes"]
            values = {}
            for c in cases:
                k = c["key"]
                p = folder / (k + ".json")
                assert sha(p) == hashes[k]
                r = read(p)
                assert (r["task"], r["key"]) == (c["task"], k)
                values[k] = r["gen"] if stage != "joint" else r["traces"]["L11_50"]
            params["base" if stage != "joint" else "budgets"] = values
        path = root / f"{stage}-{shard}.json"
        if path.exists():
            assert read(path) == params
        else:
            save(path, params)
        print("frozen", stage, shard, selected, sha(path))


if __name__ == "__main__":
    build(Path(sys.argv[1]), *sys.argv[2:])
