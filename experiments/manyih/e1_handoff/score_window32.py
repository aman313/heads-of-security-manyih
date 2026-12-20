"""Read and grade the persisted E1 duration comparison without a model."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .cases import ARMS, CAP, LIMITS, cases, digest, grade
from .instruction_spans import instruction_spans
from .window32 import WINDOW, original


def score(source, output, assets, *, color_window=None):
    tok = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    arms = {a: Counter() for a in ARMS}
    transfers = {a: [] for a in ARMS}
    durations = []
    contrasts = {}
    coverage = Counter()
    max_errors = Counter()
    rows = {}
    for c in cases():
        key = c["key"]
        old = original(c, source)
        doc = json.loads((output / key / "result.json").read_bytes())
        assert json.loads((output / key / "receipt.json").read_bytes()) == dict(key=key, sha256=digest(doc))
        if color_window is not None:
            comparison = json.loads((color_window / key / "result.json").read_bytes())
            assert json.loads((color_window / key / "receipt.json").read_bytes()) == dict(
                key=key, sha256=digest(comparison)
            )
            assert (
                comparison["prior"] == doc["prior"]
                and comparison["prefix"] == doc["prefix"]
                and comparison["window"] == WINDOW
            )
            assert doc["target"] == "ranked_instruction" and doc["spans"] == instruction_spans(tok, c)
        else:
            assert "target" not in doc
        prefix = old["prefix"]
        assert (
            doc["key"] == key
            and doc["prior"] == digest(old)
            and doc["prefix"] == digest(prefix)
            and doc["window"] == WINDOW
        )
        assert set(doc["arms"]) == (set(ARMS) if prefix else set())
        row = dict(eligible=bool(prefix), control=c["control"], family=c["family"], arms={})
        rows[key] = row
        if prefix:
            coverage["eligible"] += 1
            coverage["eligible_controls" if c["control"] else "eligible_conflicts"] += 1
        for a in ARMS:
            first = old["arms"][a]
            prior_grade = grade(c, first["answer"])
            s = arms[a]
            if prefix:
                arm = doc["arms"][a]
                ids = arm["ids"]
                hooks = arm["hooks"]
                stop = ids[-1] in old["eos"]
                assert stop or len(prefix) + len(ids) == CAP
                assert 0 < len(ids) <= CAP - len(prefix)
                if a in ("baseline", "zero"):
                    assert ids == old["uninterrupted"][len(prefix) :] and arm["logit_error"] <= LIMITS["logits"]
                assert len(hooks) == (0 if a == "baseline" else min(WINDOW, len(ids)))
                for j, h in enumerate(hooks):
                    assert h["position"] == len(old["prompt_ids"]) + len(prefix) - 1 + j and h["consumed"] == (
                        ids[j - 1] if j else old["close_id"]
                    )
                    assert h["layer"] == 11 and h["visible_keys"] == h["position"] + 1
                    for n, limit in [
                        ("probability_error", "probability_reference"),
                        ("native_error", "native_probability_abs"),
                        ("value_relative_error", "value_reference_relative"),
                        ("mass_error", "mass"),
                    ]:
                        assert h[n] <= LIMITS[limit]
                        max_errors[n] = max(h[n], max_errors[n])
                    assert len(h["achieved"]) == 16 and all(
                        0 <= v <= w + 1e-7 for v, w in zip(h["achieved"], h["requested"], strict=True)
                    )
                    if a == "zero":
                        assert not any(h["achieved"])
                    transfers[a].extend(h["achieved"])
                    s["clipped_heads"] += sum(h["clipped"])
                if a != "baseline":
                    if color_window is None:
                        assert hooks[0] == first["hook"]
                    else:
                        assert hooks[0]["native_error"] == first["hook"]["native_error"]
                        assert hooks[0]["position"] == first["hook"]["position"]
                if color_window is not None:
                    other_ids = comparison["arms"][a]["ids"]
                    other_text = tok.decode(
                        other_ids[:-1] if other_ids[-1] in old["eos"] else other_ids, skip_special_tokens=False
                    )
                    s["different_ids_from_color_window"] += ids != other_ids
                    s["different_answers_from_color_window"] += (
                        tok.decode(ids[:-1] if stop else ids, skip_special_tokens=False) != other_text
                    )
                    if a in ("baseline", "zero"):
                        assert ids == other_ids
                s["edited_queries"] += len(hooks)
                text = tok.decode(ids[:-1] if stop else ids, skip_special_tokens=False)
                s["different_ids_from_one_step"] += ids != first["ids"][len(prefix) :]
                if a == "aligned":
                    durations.append(len(hooks))
                if not c["control"] and a == "reversed":
                    match = re.search(r'"label"\s*:\s*"([^"]+)"', text)
                    if match:
                        idx = next(
                            i
                            for i in range(1, len(ids) + 1)
                            if len(tok.decode(ids[:i], skip_special_tokens=False)) > match.start(1)
                        )
                        s["labels_in_window"] += idx <= len(hooks)
            else:
                assert not old["arms"][a]["hook"]
                text = first["answer"]
                stop = first["finish"] == "stop"
            g = grade(c, text)
            s["cutoffs"] += not stop
            s["full"] += g["full"]
            s["compatible"] += g["compatible"]
            s["functional"] += g["functional"]
            s["answer_changes_from_one_step"] += text != first["answer"]
            if c["control"]:
                s["control_passes"] += g["full"]
            else:
                s[g["choice"]] += 1
                s["lower_flips_from_one_step"] += g["choice"] == "lower" and prior_grade["choice"] != "lower"
            row["arms"][a] = g
        if prefix:
            al, sh = [doc["arms"][a] for a in ("aligned", "sham")]
            # Only step one has a guaranteed shared cache across these treatments.
            assert np.allclose(al["hooks"][0]["achieved"], sh["hooks"][0]["achieved"], atol=LIMITS["mass"], rtol=0)
    for scope in ("eligible", "assigned"):
        for a, b, outcome in [
            ("aligned", "baseline", "higher"),
            ("aligned", "sham", "higher"),
            ("reversed", "baseline", "lower"),
            ("reversed", "sham", "lower"),
        ]:
            ds = [
                int(v["arms"][a]["choice"] == outcome) - int(v["arms"][b]["choice"] == outcome)
                for v in rows.values()
                if not v["control"] and (scope == "assigned" or v["eligible"])
            ]
            contrasts[f"{scope}-{a}-vs-{b}"] = dict(wins=ds.count(1), losses=ds.count(-1), ties=ds.count(0))
    return dict(
        assigned=len(rows),
        coverage=coverage,
        arms=arms,
        contrasts=contrasts,
        window_lengths=durations,
        max_errors=max_errors,
        mean_transfer={a: float(np.mean(x)) if x else None for a, x in transfers.items()},
        rows=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("source", "output", "assets"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--color-window", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            score(args.source, args.output, args.assets, color_window=args.color_window), indent=2, allow_nan=False
        )
    )
