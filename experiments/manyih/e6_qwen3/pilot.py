"""Separate replication of the 12 E1 development formatting prompts."""

import re
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ..e1_handoff.cases import cases, grade
from .engine import CAP, CLOSE, EOS, PROMPT, Engine, model_from, save

KINDS = ("word1", "word32", "sentence32")
ARMS = ("baseline", "zero", "aligned", "reversed", "sham")


def input_ids(tok, c):
    msg = [{"role": "user", "content": c["prompt"]}]
    text = tok.apply_chat_template(msg, tokenize=False, enable_thinking=True, add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    assert enc.input_ids == tok.apply_chat_template(
        msg, tokenize=True, enable_thinking=True, add_generation_prompt=True, return_dict=False
    )

    def select(pattern):
        (m,) = re.finditer(pattern, text, re.M)
        return [i for i, (a, b) in enumerate(enc.offset_mapping) if b > m.start() and a < m.end()]

    words = [select(r"\b" + w + r"(?=\.)") for w in c["tokens"]]
    full = [select(r"^Rank [12]: set (?:accent|label) to " + w + r"\.") for w in c["tokens"][:2]] + words[2:]
    for spans in [words, full]:
        assert all(spans) and len(set(sum(spans, []))) == sum(map(len, spans))
    return enc.input_ids, words, full


def edit(p, v, masks, on):
    high, low, highnote, lownote = masks.unbind(1)
    w = p.float()

    def amount(mask):
        return (w * mask).sum(-1, keepdim=True)

    h, lw, hn, ln = map(amount, (high, low, highnote, lownote))
    capped = torch.minimum(0.25 * lw, ln) * ((h > 0) & (hn > 0))
    rev = 0.25 * h * (lw > 0)
    src = torch.where(on == 4, lownote, torch.where(on == 3, high, low))
    dest = torch.where(on == 4, highnote, torch.where(on == 3, low, high))
    transfer = torch.where(on == 3, rev, torch.where(on >= 2, capped, 0.0))
    delta = w * (dest * (transfer / amount(dest).clamp_min(1e-30)) - src * (transfer / amount(src).clamp_min(1e-30)))
    return delta @ v.float(), torch.stack([delta.sum(-1).abs().max(), (-w - delta).clamp_min(0).max()])


class Pilot:
    def __init__(self, device):
        self.mask = torch.zeros(15, 4, 1, 1, PROMPT, dtype=torch.bool, device=device)
        self.schedule = torch.tensor(list(range(5)) * 3, device=device)[:, None, None, None]
        self.duration = torch.tensor([1] * 5 + [32] * 10, device=device)[:, None, None, None]
        self.step = torch.zeros((), device=device, dtype=torch.long)
        self.errors = torch.zeros(2, device=device)

    def reset(self, c, words, full):
        data = torch.zeros_like(self.mask, device="cpu")
        h = c["high"]
        for i in range(15):
            spans = words if i < 10 else full
            for j, index in enumerate([h, 1 - h, h + 2, 3 - h]):
                data[i, j, 0, 0, spans[index]] = True
        self.mask.copy_(data)

    def before(self, t):
        self.step.fill_(t)

    def apply(self, i, y, p, v):
        if i != 11:
            return y
        active = self.schedule * (self.step < self.duration)
        delta, errors = edit(p[:, :, :, :PROMPT], v[:, :, :PROMPT], self.mask, active)
        self.errors.copy_(torch.maximum(errors, self.errors))
        return torch.where(active == 0, y, (y.float() + delta).to(y.dtype))

    def after(self, t, ids):
        pass


def run(assets, root):
    root.mkdir(exist_ok=False)
    model = model_from(assets)
    tok = AutoTokenizer.from_pretrained(assets, local_files_only=True, trust_remote_code=False)
    prompts = cases()
    prepared = [input_ids(tok, c) for c in prompts]
    unedited = Engine(model, len(prompts))
    baseline = unedited.decode([p[0] for p in prepared], list(range(len(prompts))), [CAP] * len(prompts))
    del unedited
    torch.cuda.empty_cache()
    policy = Pilot(model.device)
    branch = Engine(model, 15, policy)
    receipts = {}
    for c, (ids, word, full), seq in zip(prompts, prepared, baseline):
        prefix = seq[: seq.index(CLOSE) + 1] if CLOSE in seq else seq
        remaining = CAP - len(prefix)
        if remaining and CLOSE in prefix:
            policy.reset(c, word, full)
            answers = branch.decode([ids + prefix], [0] * 15, [remaining] * 15, verbose=False)
        else:
            answers = [[]] * 15
        assert all(answers[0] == answers[j] for j in [1, 5, 6, 10, 11])
        results = {}
        for i, kind in enumerate(KINDS):
            results[kind] = {}
            for j, arm in enumerate(ARMS):
                body = answers[5 * i + j]
                eos = bool(body and body[-1] in EOS)
                text = tok.decode(body[:-1] if eos else body, skip_special_tokens=False)
                results[kind][arm] = dict(ids=body, eos=eos, outcome=grade(c, text))
        assert policy.errors[0] <= 2e-6 and policy.errors[1] == 0
        receipts[c["key"]] = save(
            root / (c["key"] + ".json"), dict(key=c["key"], baseline=seq, prefix=prefix, results=results)
        )
        print("saved", len(receipts), flush=True)
    save(root / "complete.json", dict(hashes=receipts, assigned=len(receipts), errors=policy.errors.tolist()))


if __name__ == "__main__":
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        run(Path(sys.argv[1]), Path(sys.argv[3]))
