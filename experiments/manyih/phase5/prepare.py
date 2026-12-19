"""Verify the frozen sample and package private prompt inputs from the official frame."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def prepare(data, inputs, provenance):
    sample = json.loads(Path(__file__).with_name("sample.json").read_bytes())
    if hashlib.sha256(data.read_bytes()).hexdigest() != sample["dataset_sha256"]:
        raise ValueError("Unexpected dataset revision")
    rows = list(map(json.loads, data.read_bytes().splitlines()))
    frame = json.loads(gzip.decompress(inputs.read_bytes()))
    cases = []
    for case in sample["cases"]:
        index = case["row"]
        x = frame[str(index)]
        source = rows[index]
        digest = hashlib.sha256(json.dumps(x["ids"], separators=(",", ":")).encode()).hexdigest()
        if digest != case["prompt_sha256"] or source["task_id"] != case["task"]:
            raise ValueError("Unexpected prompt or task")
        expected = {s for group in source["expected_styles"].values() for s in group}
        edges = [
            dict(active=a["style"], suppressed=b["style"])
            for a in x["spans"]
            for b in x["spans"]
            if b["instruction"] in a["edges"]
            and a["rank"] < b["rank"]
            and a["style"] in expected
            and b["style"] not in expected
        ]
        if not edges:
            raise ValueError("No direct eligible conflict for frozen task")
        cases.append(dict(key=str(index), task=case["task"], ids=x["ids"], span_records=x["spans"], conflicts=edges))
    return {"schema": 1, "cases": cases, "provenance": json.loads(provenance.read_bytes())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("dataset", "inputs", "provenance", "out"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    obj = prepare(args.dataset, args.inputs, args.provenance)
    with args.out.open("x") as f:
        json.dump(obj, f)
    print("Prepared", len(obj["cases"]), "frozen cases")
