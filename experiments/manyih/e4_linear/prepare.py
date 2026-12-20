"""Regenerate the two observation-free inputs from the hashed E2 discovery frame."""

import hashlib
import json
import sys
from pathlib import Path


def prepare(frame, destination):
    here = Path(__file__).parent
    meta = json.loads((here.parent / "e2_layers/manifest.json").read_bytes())["discover"]
    raw = frame.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == meta["sha"]
    cases = json.loads(raw)["cases"]
    assert [x["task"] for x in cases] == meta["tasks"]
    frozen = json.loads((here / "inputs.json").read_bytes())
    fields = ("task", "key", "ids", "conflicts", "span_records", "full")
    destination.mkdir(exist_ok=True, parents=True)
    for i, split in enumerate(("first", "second")):
        clean = [{k: c[k] for k in fields} for c in cases[i::2]]
        payload = json.dumps({"cases": clean}, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(payload).hexdigest() == frozen[split]
        with (destination / f"input-{split}.json").open("xb") as f:
            f.write(payload)


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
