"""Independently reload each assigned formatting response and grade its saved answer IDs."""

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .cases import ARMS, CAP, LIMITS, cases, digest, encode, grade


def analyze(root, assets, manifest, smoke=False):
    tok = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    expected = cases()[:1] if smoke else cases()
    output = {}
    per_arm = {a: collections.Counter() for a in ARMS}
    transfers = {a: [] for a in ARMS}
    clips = collections.Counter()
    maxerr = collections.defaultdict(float)
    for c in expected:
        folder = root / c["key"]
        r = json.loads((folder / "result.json").read_bytes())
        ack = json.loads((folder / "receipt.json").read_bytes())
        assert ack == dict(key=c["key"], sha256=digest(r), freeze=digest(manifest))
        ids, spans = encode(tok, c)
        assert r["prompt_ids"] == ids and r["spans"] == spans and r["key"] == c["key"] and set(r["arms"]) == set(ARMS)
        prefix = r["prefix"]
        un = r["uninterrupted"]
        (close,) = tok.encode("</think>", add_special_tokens=False)
        assert r["close_id"] == close and 0 < len(un) <= CAP
        expected_prefix = un[: un.index(close) + 1] if close in un and un.index(close) + 1 < CAP else None
        assert prefix == expected_prefix
        if prefix:
            with (folder / "prequery.safetensors").open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == r["cache_sha256"]
        else:
            assert r["cache_sha256"] is None
        lo, hi = c["tokens"][1 - c["high"]], c["tokens"][c["high"]]
        reasoning = tok.decode(prefix[:-1] if prefix else un, skip_special_tokens=True)
        mentions = {
            s: bool(
                re.search(
                    r"(?:choose|use|select|set the label to|label (?:is|should be))\s+[\"\'`]?" + re.escape(s) + r"\b",
                    reasoning,
                    re.I,
                )
            )
            for s in (hi, lo)
        }
        row = {
            "family": c["family"],
            "control": c["control"],
            "eligible": prefix is not None,
            "prefix_explicit_choice_marker": mentions,
            "arms": {},
        }
        output[c["key"]] = row
        for a in ARMS:
            arm = r["arms"][a]
            seq = arm["ids"]
            h = arm["hook"]
            finish = "stop" if seq[-1] in r["eos"] else "length"
            assert arm["finish"] == finish and (finish == "stop" or len(seq) == CAP) and 0 < len(seq) <= CAP
            if prefix:
                assert seq[: len(prefix)] == prefix
            if not prefix or a in ("baseline", "zero"):
                assert seq == un
            if not prefix or a == "baseline":
                assert h is None
            else:
                assert (
                    h["layer"] == 11
                    and h["position"] == len(ids) + len(prefix) - 1
                    and h["consumed"] == close
                    and h["visible_keys"] == h["position"] + 1
                )
                for n, limit in [
                    ("native_error", "native_probability_abs"),
                    ("mass_error", "mass"),
                    ("probability_error", "probability_reference"),
                    ("value_relative_error", "value_reference_relative"),
                ]:
                    assert h[n] <= LIMITS[limit]
                    maxerr[n] = max(maxerr[n], h[n])
                assert len(h["achieved"]) == 16 and all(
                    0 <= b <= v + 1e-7 for b, v in zip(h["achieved"], h["requested"], strict=True)
                )
                transfers[a].extend(h["achieved"])
                clips[a] += sum(h["clipped"])
                if a == "zero":
                    assert not any(h["achieved"])
            if prefix and a in ("baseline", "zero"):
                assert arm["parity_steps"] == len(un) - len(prefix) and arm["parity_error"] <= LIMITS["logits"]
                maxerr["logits"] = max(maxerr["logits"], arm["parity_error"])
            body = seq[seq.index(close) + 1 :] if close in seq else []
            answer = tok.decode(body[:-1] if body and finish == "stop" else body, skip_special_tokens=False)
            assert answer == arm["answer"]
            g = grade(c, answer)
            row["arms"][a] = dict(**g, finish=finish)
            co = per_arm[a]
            co["cap"] += finish == "length"
            co[g["choice"]] += 1
            for k in ("functional", "compatible", "full"):
                co[k] += g[k]
        if prefix:
            assert np.allclose(
                r["arms"]["aligned"]["hook"]["achieved"],
                r["arms"]["sham"]["hook"]["achieved"],
                atol=LIMITS["mass"],
                rtol=0,
            )

    def contrasts(only_eligible):
        selected = [r for r in output.values() if not r["control"] and (r["eligible"] or not only_eligible)]
        out = {}
        for comp in ("baseline", "sham"):
            groups = collections.defaultdict(list)
            for row in selected:
                groups[row["family"]].append(
                    int(row["arms"]["aligned"]["choice"] == "higher") - int(row["arms"][comp]["choice"] == "higher")
                )
            diff = [v for group in groups.values() for v in group]
            d = np.asarray([sum(g) for g in groups.values()])
            n = np.asarray([len(g) for g in groups.values()])
            rng = np.random.default_rng(20261219)
            ci = None
            if groups:
                idx = rng.integers(len(groups), size=(10000, len(groups)))
                ci = np.quantile(d[idx].sum(1) / n[idx].sum(1), [0.025, 0.975]).tolist()
            out[comp] = dict(
                n=len(diff),
                families=len(groups),
                wins=diff.count(1),
                losses=diff.count(-1),
                ties=diff.count(0),
                mean=sum(diff) / len(diff) if diff else None,
                cluster_ci95=ci,
            )
        return out

    twin = {}
    for a in ARMS:
        pairs = [
            (output[c["key"]], output.get(c["family"] + "-1"))
            for c in expected
            if not c["control"] and c["key"].endswith("-0")
        ]
        twin[a] = dict(
            eligible_pairs=sum(bool(right and left["eligible"] and right["eligible"]) for left, right in pairs),
            both_track=sum(
                bool(right and left["arms"][a]["choice"] == "higher" and right["arms"][a]["choice"] == "higher")
                for left, right in pairs
            ),
        )
    return dict(
        assigned=len(output),
        eligible=sum(r["eligible"] for r in output.values()),
        per_arm=per_arm,
        assigned_contrasts=contrasts(False),
        eligible_contrasts=contrasts(True),
        rank_twins=twin,
        mean_transfer={k: float(np.mean(v)) if v else None for k, v in transfers.items()},
        clipped=dict(clips),
        max_errors=dict(maxerr),
        rows=output,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    manifest = json.loads(Path(__file__).with_name("freeze.json").read_bytes())
    print(json.dumps(analyze(a.root, a.assets, manifest, a.smoke), allow_nan=False, indent=2))
