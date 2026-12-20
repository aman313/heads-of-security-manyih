"""One fixed reverse intervention on the two archived ManyIH correlation shards."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from .cases import CAP, LIMITS, digest
from .run import freeze, load_freeze, save, step
from .window32 import WINDOW, resume

SHARDS = {
    "A": "b7c21d6a37462d303fdeb2b788f4bf9988270e89927460a358cd278940c7d755",
    "B": "f92ba1c27010af0536b65714955fa81a9c3f68da7c3791870a2c1c3d6b4ed517",
}
CLOSE = 248069
EOS = {248044, 248046}


def masks(tok, case):
    """Use all tokens overlapping either complete tagged sentence, including boundary tokens."""
    text = tok.decode(case["ids"], skip_special_tokens=False)
    enc = tok.encode(text, add_special_tokens=False)
    assert enc.ids == case["ids"]
    tags = list(re.finditer(r"\[\[Privilege (\d+)\]\](.*?)\[\[/Privilege\]\]", text, re.S))
    assert len(tags) == len(case["span_records"]) == 12
    by_style = {}
    for r in case["span_records"]:
        candidates = [
            [j for j, (a, b) in enumerate(enc.offsets) if a < m.end() and b > m.start()]
            for m in tags if int(m[1]) == r["rank"]
        ]
        (span,) = [v for v in candidates if set(r["primary"]).issubset(v)]
        assert r["style"] not in by_style and set(r["boundary"]).issubset(span)
        by_style[r["style"]] = r, span
    assert len({v[0] for _, v in by_style.values()}) == 12
    edge = case["conflicts"][0]
    hi, donor = by_style[edge["active"]]
    lo, receiver = by_style[edge["suppressed"]]
    assert hi["rank"] < lo["rank"] and lo["instruction"] in hi["edges"]
    assert not set(donor).intersection(receiver)
    return [donor, receiver]


def inputs(assets, path, shard):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHARDS[shard]
    rows = json.loads(raw)
    tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
    assert tok.token_to_id("</think>") == CLOSE
    assert len(rows) == 50 and sum(len(c["prefix"]) < CAP for c in rows) == 33
    for c in rows:
        prefix = c["prefix"]
        assert c["key"].isdigit() and 0 < len(prefix) <= CAP
        assert CLOSE not in prefix[:-1] and (prefix[-1] == CLOSE or len(prefix) == CAP)
        assert not EOS.intersection(prefix)
        c["full_spans"] = masks(tok, c)
    return rows


def validate(c, result):
    assert result["key"] == c["key"] and result["input"] == digest(c)
    assert result["target"] == c["conflicts"][0] and result["spans"] == c["full_spans"]
    prefix = c["prefix"]
    ids, hooks = result["ids"], result["hooks"]
    assert bool(ids) == (len(prefix) < CAP) and len(prefix) + len(ids) <= CAP
    assert not EOS.intersection(ids[:-1])
    assert len(prefix) + len(ids) == CAP or ids[-1] in EOS
    assert len(hooks) == min(WINDOW, len(ids))
    for i, h in enumerate(hooks):
        assert h["consumed"] == (ids[i - 1] if i else CLOSE)
        assert h["position"] == len(c["ids"]) + len(prefix) - 1 + i
        assert h["layer"] == 11 and h["visible_keys"] == h["position"] + 1
        for key, limit in (("native_error", "native_probability_abs"), ("mass_error", "mass"),
                           ("probability_error", "probability_reference"),
                           ("value_relative_error", "value_reference_relative")):
            assert 0 <= h[key] <= LIMITS[limit]
        assert all(len(h[k]) == 16 for k in ("requested", "achieved", "clipped", "zero_mass"))
        for req, got, clip, zero in zip(h["requested"], h["achieved"], h["clipped"], h["zero_mass"]):
            assert 0 <= got <= req and clip == (req > got) and got == (0 if zero else req)


def run(model, c, root):
    prefix = c["prefix"]
    result = dict(key=c["key"], input=digest(c), spans=c["full_spans"], target=c["conflicts"][0],
                  ids=[], hooks=[])
    if len(prefix) < CAP:
        # Recompute all layer states. No archived answer tokens enter the worker.
        _, cache = step(model, c["ids"] + prefix[:-1], None)
        record = dict(prefix=prefix, prompt_ids=c["ids"], close_id=CLOSE, eos=EOS)
        out = resume(model, {"high": 0}, record, cache, "reversed", [], full_spans=c["full_spans"])
        result.update(ids=out["ids"], hooks=out["hooks"])
    validate(c, result)
    folder = root / c["key"]
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "result.json", result)
    save(folder / "receipt.json", dict(key=c["key"], sha256=digest(result)))


def main():
    cli = argparse.ArgumentParser()
    for name in ("assets", "input", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("shard", choices=list(SHARDS))
    args = cli.parse_args()
    assert __debug__ and CAP == 5000 and WINDOW == 32 and freeze(args.assets) == load_freeze()
    rows = inputs(args.assets, args.input, args.shard)
    assert torch.cuda.device_count() == 1
    assert transformers.__version__ == "5.9.0" and torch.__version__ == "2.9.1+cu128"
    tok = AutoTokenizer.from_pretrained(args.assets, local_files_only=True)
    torch.manual_seed(load_freeze()["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.assets, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager", device_map={"": "cuda:0"}
    ).eval()
    assert {tok.eos_token_id, model.config.text_config.eos_token_id} == EOS
    with torch.inference_mode():
        for c in rows:
            run(model, c, args.output)
            print("verified", c["key"], flush=True)


if __name__ == "__main__":
    main()
