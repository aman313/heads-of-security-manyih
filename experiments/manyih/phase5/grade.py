"""Join isolated, pinned grader outcomes to the exact IDs of a complete recorded rollout."""

import argparse
import csv
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .validate import validate


def report(folder, driver, dataset, assets):
    m = json.loads((folder / "manifest.json").read_bytes())
    provenance = m["provenance"]
    for path, key in (
        (driver, "grading_driver_sha256"),
        (dataset, "released_data_sha256"),
        (assets / "tokenizer.json", "tokenizer_sha256"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != provenance[key]:
            raise ValueError(f"Unexpected {key}")
    out = validate(folder)
    record = {"ids": m["generated_ids"], "finish": "eos" if m["finish"] == "stop" else m["finish"]}
    raw = json.dumps(record, separators=(",", ":")).encode()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        key = m["key"]
        (root / "records").mkdir()
        (root / "records" / f"decode-{key}.gz").write_bytes(gzip.compress(raw))
        (root / "frozen.json").write_text(json.dumps({key: {"spans": m["span_records"]}}))
        subprocess.run(
            [sys.executable, str(driver), str(root), str(dataset), str(assets)], check=True, stdout=sys.stderr
        )
        with (root / "edges.csv").open() as f:
            choices = {(r["higher"], r["lower"]): r["choice"] for r in csv.DictReader(f)}
        styles = json.loads((root / "styles.json").read_bytes())
    if len(styles) != 1 or styles[0]["key"] != key or styles[0]["tokens"] != len(m["generated_ids"]):
        raise ValueError("Grader output does not match the archived completion")
    if set(choices) != {(e["active"], e["suppressed"]) for e in m["conflicts"]}:
        raise ValueError("Recorded and graded conflicts differ")
    out["observed_choices"] = [{"active": a, "suppressed": b, "disposition": c} for (a, b), c in choices.items()]
    for window in out["metrics"]["windows"].values():
        for pair in window["contrasts"]:
            pair["observed_choice"] = choices[pair["active"], pair["suppressed"]]
    out["grade"] = styles[0]
    out["grader_cap_parameter"] = out["grade"].pop("cap")  # independent scorer's historical ceiling
    out["generation_cap"] = m["sampling"]["max_tokens"]
    out["graded_input_sha256"] = hashlib.sha256(raw).hexdigest()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("rollout", "pinned_driver", "dataset", "tokenizer_assets"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(report(a.rollout, a.pinned_driver, a.dataset, a.tokenizer_assets), allow_nan=False))
