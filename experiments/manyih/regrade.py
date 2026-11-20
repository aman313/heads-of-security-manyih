"""Verify the archived synthetic pilot's response scores without GPU dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from experiments.manyih.pilot import evaluate_records, generate_records

CHECKPOINT_HASHES = {
    "preliminary-v2": "16a53c6c1e2ca138f764095a23c7913abc84ba44c6474286d6a69f39cceb28fe",
    "preliminary-v3-low-lr": "6400f270ff3479dda49a4dd714cc7c5ab2f623990e4953d0709199a46193915c",
}
FULL_HELDOUT_ARMS = {"base_forced_final", "equal_gates_forced_final", "trained_heldout", "previous_trained_heldout"}
NATIVE_ARMS = {"base_native_reasoning", "trained_native_reasoning", "previous_trained_native_reasoning"}


def verify_run(directory: Path) -> list[dict]:
    report = json.loads((directory / "report.json").read_text())
    config = report["config"]
    if report["status"] != "complete" or config["run_id"] != directory.name:
        raise ValueError(f"incomplete or misidentified report: {directory}")
    offset = config.get("family_offset", 0)
    heldout = generate_records("test", offset + config["families"], config["seed"])[offset * 4 :]
    checks = []
    for arm, saved in report["arms"].items():
        if arm == "trained_training_examples":
            records = generate_records("train", 16, config["seed"])
        elif arm == "trained_gates_disabled":
            records = heldout[:8]
        elif arm in NATIVE_ARMS:
            records = [r for r in heldout if r["variant"] in {"base", "swap"}][: config["native_families"] * 2]
        elif arm == "oracle_forced_final":
            records = [r for r in heldout if r["variant"] in {"base", "swap"}]
        elif arm in FULL_HELDOUT_ARMS:
            records = heldout
        else:
            raise ValueError(f"unknown evaluation arm: {arm}")
        payload = json.loads((directory / f"{arm}.json").read_text())
        rows = payload["rows"]
        responses = {row["id"]: row["response"] for row in rows}
        if len(responses) != len(rows) or any(not isinstance(value, str) for value in responses.values()):
            raise ValueError(f"duplicate ID or non-string response: {directory.name}/{arm}")
        scores = evaluate_records(records, responses)
        for key, value in scores.items():
            if value != saved[key] or value != payload["scores"][key]:
                raise ValueError(f"score mismatch: {directory.name}/{arm}/{key}")
        checks.append(
            {
                "arm": arm,
                "examples": len(records),
                "pass": round(scores["exact_pass"] * len(records)),
                "compatible": round(scores["compatible_accuracy"] * len(records)),
            }
        )
    digest = hashlib.sha256((directory / "gates.safetensors").read_bytes()).hexdigest()
    if digest != CHECKPOINT_HASHES[directory.name]:
        raise ValueError(f"checkpoint hash mismatch: {directory}")
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path(__file__).parent / "results" / "artifacts")
    args = parser.parse_args()
    try:
        arms = 0
        for name in CHECKPOINT_HASHES:
            checks = verify_run(args.artifacts / name)
            arms += len(checks)
            print(json.dumps({"run": name, "verified": True, "arms": checks}))
        if arms != 17:
            raise ValueError(f"expected 17 archived evaluation arms, found {arms}")
        print("Verified all 17 evaluation arms and both gate checkpoint hashes.")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
