"""E3-J first screen. Fixed 26 previously higher-only ManyIH formatting tasks."""

import gzip
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from tokenizers import Tokenizer
from transformers import Qwen3_5ForConditionalGeneration

from ..e1_handoff.cases import CAP, digest
from ..e1_handoff.continuous import vector_edit, verify
from ..e1_handoff.official_reverse import EOS, masks
from ..e1_handoff.run import freeze, load_freeze, native, save

SHA = "58ec502ca86daeb01e094681a9df4b6183e2ef754ed505ed303819e21e314552"
LAYERS = tuple(range(3, 32, 4))


def read_input(source, assets):
    raw = (source / "input-joint.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    cases = json.loads(raw)["cases"]
    tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
    assert len(cases) == len({c["task"] for c in cases}) == 26
    for c in cases:
        assert c["full_spans"] == masks(tok, c) and "prefix" not in c
        assert tok.decode(c["ids"][-4:], skip_special_tokens=False) == "assistant\n<think>\n"
    return cases


def validate(c, r):
    assert r["input"] == digest(c) and r["key"] == c["key"] and r["arm"] == "joint"
    assert list(r["audits"]) == list(map(str, LAYERS))
    for rows in r["audits"].values():
        verify(c, dict(input=r["input"], key=r["key"], arm="continuous50", ids=r["ids"], audit=rows), "continuous50")


def finish(c, ids, records, root):
    r = dict(input=digest(c), key=c["key"], arm="joint", ids=ids, audits=records)
    validate(c, r)
    raw = gzip.compress(json.dumps(r, allow_nan=False, separators=(",", ":")).encode(), compresslevel=2)
    name = c["key"]
    with (root / (name + ".json.gz")).open("xb") as f:
        f.write(raw)
    print("verified", name, flush=True)
    return hashlib.sha256(raw).hexdigest()


def generate(model, cases, root, fraction=0.5):
    receipts = {}
    width = max(len(c["ids"]) for c in cases)
    device = model.device
    pads = [width - len(c["ids"]) for c in cases]
    batch = torch.tensor([[min(EOS)] * pad + c["ids"] for pad, c in zip(pads, cases)], device=device)
    tokens = batch[:, -1:]
    mask = torch.arange(width + CAP, device=device)[None, :] >= torch.tensor(pads, device=device)[:, None]
    targets = torch.zeros((len(cases), 2, width + CAP), dtype=torch.bool)
    for j, c in enumerate(cases):
        for t, span in enumerate(c["full_spans"]):
            targets[j, t, [pads[j] + k for k in span]] = True
    targets = targets.to(device)
    assert not (targets[:, 0] & targets[:, 1]).any() and not (targets & ~mask[:, None]).any()

    def forward(x, cache, length):
        pos = torch.arange(length - x.shape[1], length, device=device)[None, :]
        pos = (pos - torch.tensor(pads, device=device)[:, None]).clamp_min(0)
        return model(
            input_ids=x,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            attention_mask=mask[:, :length].long(),
            position_ids=pos,
        )

    cache = forward(batch[:, :-1], None, width - 1).past_key_values
    answers = [[] for _ in cases]
    audits = [{str(lay): [] for lay in LAYERS} for _ in cases]
    stock = native.eager_attention_forward

    def checked(module, q, k, v, attention_mask, scaling, **kwargs):
        y, probs = stock(module, q, k, v, attention_mask, scaling, **kwargs)
        assert module.layer_idx == LAYERS[len(visited)]
        visited.append(module.layer_idx)
        assert q.shape[:3] == (len(cases), 16, 1) and k.shape[2] == width + i
        out, weights, records = vector_edit(q, k, v, probs, y, scaling, targets, mask, fraction)
        for j, (record, token) in enumerate(zip(records, consumed)):
            rows = audits[j][str(module.layer_idx)]
            assert len(rows) == i
            rows.append([width + i - 1 - pads[j], token, *record])
        return out, weights

    with patch.object(native, "eager_attention_forward", checked):
        for i in range(CAP):
            assert cache.get_seq_length(11) == width + i - 1
            visited = []
            consumed = tokens[:, 0].tolist()
            out = forward(tokens, cache, width + i)
            assert tuple(visited) == LAYERS
            cache = out.past_key_values
            tokens = out.logits[:, -1].argmax(-1, keepdim=True)
            del out
            keep = []
            for j, t in enumerate(tokens[:, 0].tolist()):
                answers[j].append(t)
                if t in EOS or i + 1 == CAP:
                    receipts[cases[j]["key"]] = finish(cases[j], answers[j], audits[j], root)
                else:
                    keep.append(j)
            if not keep:
                return receipts
            if len(keep) != len(cases):
                index = torch.tensor(keep, device=device)
                cache.reorder_cache(index)
                tokens, mask, targets = tokens[index], mask[index], targets[index]
                cases, pads, answers, audits = [[arr[j] for j in keep] for arr in (cases, pads, answers, audits)]
            if i + 1 == 32 or (i + 1) % 250 == 0:
                print("step", i + 1, "remaining", len(cases), flush=True)


def main(assets, source, root):
    assert __debug__ and CAP == 5000 and freeze(assets) == load_freeze()
    assert torch.cuda.device_count() == 1 and transformers.__version__ == "5.9.0" and torch.__version__ == "2.9.1+cu128"
    cases = read_input(source, assets)
    torch.manual_seed(load_freeze()["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        assets, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager", device_map={"": "cuda:0"}
    ).eval()
    root.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        receipts = generate(model, cases, root)
    assert len(receipts) == len(cases)
    save(root / "complete.json", dict(hashes=receipts, assigned=len(cases), input_sha=SHA))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
