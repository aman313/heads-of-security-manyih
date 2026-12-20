"""Rebuild native Qwen3 inputs from the two immutable Qwen3.5 frames."""

import hashlib
import json
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer

HERE = Path(__file__).parent


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(root, old, new):
    meta = read(HERE / "assets.json")
    for name, h in meta["files"].items():
        if not name.endswith(".safetensors"):
            assert sha(new / name) == h
    t = Tokenizer.from_file(str(old / "tokenizer.json"))
    tok = Tokenizer.from_file(str(new / "tokenizer.json"))
    auto = AutoTokenizer.from_pretrained(new, local_files_only=True, trust_remote_code=False)
    spec = [i for i, x in tok.get_added_tokens_decoder().items() if x.special]
    assert tok.token_to_id("</think>") == 151668
    manifest = {}
    seen = set()
    for split in ["discover", "valid"]:
        p = root.parent / "e2-layer-sweep" / f"input-{split}.json"
        assert sha(p) == read(HERE.parent / "e2_layers/manifest.json")[split]["sha"]
        cases = read(p)["cases"]
        for c in cases:
            assert c["task"] not in seen
            seen.add(c["task"])
            c.pop("gen", None)
            text = t.decode(c["ids"], skip_special_tokens=False)
            messages = [
                dict(role=r, content=v)
                for r, v in re.findall(r"<\|im_start\|>(system|user)\n(.*?)<\|im_end\|>\n", text, re.S)
            ]
            assert [x["role"] for x in messages] == ["system", "user"]
            opts = dict(add_generation_prompt=True, enable_thinking=True)
            rendered = auto.apply_chat_template(messages, tokenize=False, **opts)
            assert text == rendered + "<think>\n"
            enc = tok.encode(rendered, add_special_tokens=False)
            assert enc.ids == auto.apply_chat_template(messages, tokenize=True, return_dict=False, **opts)
            assert tok.decode(enc.ids, skip_special_tokens=False) == rendered
            oldoff = t.encode(text, add_special_tokens=False).offsets
            c["ids"] = enc.ids
            tags = list(re.finditer(r"\[\[Privilege (\d+)\]\](.*?)\[\[/Privilege\]\]", rendered, re.S))
            assert len(tags) == len(c["span_records"]) == 12
            spans = {}
            for s in c["span_records"]:
                a = oldoff[s["primary"][0]][0]
                (tag,) = [m for m in tags if m.start(2) <= a < m.end(2) and int(m[1]) == s["rank"]]
                primary = []
                boundary = []
                allpos = []
                for i, (lo, hi) in enumerate(enc.offsets):
                    if hi > tag.start() and lo < tag.end():
                        allpos.append(i)
                    if hi > tag.start(2) and lo < tag.end(2):
                        (primary if lo >= tag.start(2) and hi <= tag.end(2) else boundary).append(i)
                assert primary and set(primary + boundary) <= set(allpos)
                s.update(primary=primary, boundary=boundary)
                spans[s["style"]] = allpos
            assert len(spans) == 12
            edge = c["conflicts"][0]
            c["full"] = [spans[edge[k]] for k in ("active", "suppressed")]
            gaps = [(x.end(), y.start()) for x, y in zip(tags, tags[1:])]
            c["neutral"] = [
                i
                for i, (a, b) in enumerate(enc.offsets)
                if rendered[a:b] == "-" and any(x <= a < b <= y for x, y in gaps)
            ]
            assert len(c["neutral"]) == 11
            assert len(set(sum(c["full"], []) + c["neutral"])) == sum(map(len, c["full"])) + 11
            assert max(sum(c["full"], []) + c["neutral"]) < len(enc.ids) - 1
        for i in range(2):
            name = split + str(i)
            out = root / f"input-{name}.json"
            part = cases[i::2]
            out.write_text(json.dumps(dict(cases=part, specials=spec), sort_keys=True, separators=(",", ":")))
            manifest[name] = dict(sha=sha(out), n=len(part), max_prompt=max(len(c["ids"]) for c in part))
            print(name, manifest[name]["n"], manifest[name]["max_prompt"])
    assert len(seen) == 198
    (HERE / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
