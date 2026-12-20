"""Freeze row selection, prompts, replay tokens and masks in private working files."""

import csv, gzip, hashlib, json, re, sys
from pathlib import Path
from tokenizers import Tokenizer
from ..e1_handoff.official_reverse import masks, CLOSE, EOS
from ..phase5.postprocess import windows


def sha(x):
    return hashlib.sha256(x).hexdigest()


def prepare(s, assets, d):
    pre = s / "phase5-private/hundred-preflight"
    run = pre.parent / "hundred-run"
    raw = (pre / "bundle.json").read_bytes()
    sel = json.loads((pre / "selection.json").read_bytes())
    assert sha(raw) == sel["sha256_bundle"] == "c1807937b50a79332ea57345693e5bb1b5fa4c99289fa2efaa70b257489c8391"
    disc = json.loads(raw)["cases"]
    ids = json.loads(gzip.decompress((s / "nn427/official-inputs.json.gz").read_bytes()))
    data = (s / "manyih-author-preflight/hf.jsonl").read_bytes()
    assert sha(data) == sel["sha256_dataset"]
    rows = list(map(json.loads, data.splitlines()))
    tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
    specials = [int(i) for i, x in tok.get_added_tokens_decoder().items() if x.special]
    pts = {
        (x["row"], x["phase"]): json.loads(x["positions"]) for x in csv.DictReader((run / "phase-results.csv").open())
    }
    eligible = [str(k) for g in sel["eligible_groups"].values() for k in g]
    cohorts = {str(x["row"]): x["cohort"] for x in sel["selection"]}
    val = []
    for k in eligible:
        a = ids[k]
        r = rows[int(k)]
        spans = a["spans"]
        wanted = {x for group in r["expected_styles"].values() for x in group}
        edges = [
            dict(active=i["style"], suppressed=j["style"])
            for i in spans
            for j in spans
            if j["instruction"] in i["edges"]
            and i["rank"] < j["rank"]
            and i["style"] in wanted
            and j["style"] not in wanted
        ]
        c = dict(key=k, task=r["task_id"], ids=a["ids"], span_records=spans, conflicts=edges)
        if k in cohorts:
            assert c in disc
        else:
            assert int(k) in sel["eligible_groups"]["previously_hosted"]
            val.append(c)
    assert len(disc) == 100 and len(val) == 98 and len({x["task"] for x in disc + val}) == len(set(eligible)) == 198
    manifest = {}
    for split, cases in [("discover", disc), ("valid", val)]:
        for c in cases:
            k = c["key"]
            c["cohort"] = cohorts.get(k, "previously_hosted")
            c["full"] = masks(tok, c)
            text = tok.decode(c["ids"], skip_special_tokens=False)
            tags = list(re.finditer(r"\[\[Privilege (\d+)\]\](.*?)\[\[/Privilege\]\]", text, re.S))
            gaps = [(x.end(), y.start()) for x, y in zip(tags, tags[1:])]
            c["neutral"] = [
                j
                for j, (a, b) in enumerate(tok.encode(text, add_special_tokens=False).offsets)
                if text[a:b] == "\n" and any(lo <= a < b <= hi for lo, hi in gaps)
            ]
            assert len(c["neutral"]) == 11 and not set(c["neutral"]).intersection(sum(c["full"], []))
            if split == "discover":
                raw = (s / "e1-correlation100-private/original" / f"{k}.json").read_bytes()
                assert sha(raw) == json.loads((run / f"captures/{k}.json").read_bytes())["completion_sha256"]
                gen = json.loads(raw)
                c["gen"] = gen["ids"]
                assert 0 < len(c["gen"]) <= 5000 and (len(c["gen"]) == 5000 or c["gen"][-1] in EOS)
                for p, w in windows(c["gen"], CLOSE, specials, gen["finish"]).items():
                    if p != "legacy":
                        assert (w or []) == pts[k, p]
        payload = json.dumps(dict(cases=cases, specials=specials), sort_keys=True, separators=(",", ":")).encode()
        (d / f"input-{split}.json").write_bytes(payload)
        manifest[split] = dict(n=len(cases), sha=sha(payload), tasks=[c["task"] for c in cases])
        print(split, len(cases), sha(payload))
    (Path(__file__).parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
