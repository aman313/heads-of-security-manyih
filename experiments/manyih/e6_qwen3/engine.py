"""Static KV decoding on the pinned Qwen3 model. Single-query grouped attention."""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from torch.nn.functional import scaled_dot_product_attention
from transformers import Qwen3ForCausalLM
from transformers.models.qwen3 import modeling_qwen3 as native

from ..phase5.postprocess import windows

HERE = Path(__file__).parent
EOS = {151643, 151645}
CLOSE = 151668
CAP = 5000
LAYERS = tuple(range(36))
PAD = 151643
LIMIT = 5632
PROMPT = 576


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, o):
    tmp = p.with_suffix(".tmp")
    assert not p.exists()
    tmp.write_text(json.dumps(o, separators=(",", ":"), allow_nan=False))
    tmp.rename(p)
    return sha(p)


def load(source, shard):
    p = source / f"input-{shard}.json"
    m = read(HERE / "inputs.json")[shard]
    assert sha(p) == m["sha"]
    obj = read(p)
    assert len(obj["cases"]) == m["n"] and m["max_prompt"] < PROMPT
    return obj["cases"], set(obj["specials"])


def model_from(assets):
    assert (
        __debug__
        and torch.cuda.device_count() == 1
        and transformers.__version__ == "5.9.0"
        and torch.__version__ == "2.9.1+cu128"
    )
    torch.manual_seed(20261220)
    torch.backends.cuda.matmul.allow_tf32 = False
    m = Qwen3ForCausalLM.from_pretrained(
        assets,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": "cuda:0"},
    ).eval()
    assert list(m.config.layer_types) == ["full_attention"] * 36
    assert (m.config.num_attention_heads, m.config.num_key_value_heads, m.config.head_dim) == (32, 8, 128)
    return m


def grouped(q, k, v, valid, scale):
    # Four adjacent query heads share each KV head. The last axis includes only the visible prefix.
    b, h, n, d = k.shape
    qs = q.reshape(b, h, 4, d)
    scores = (qs @ k.transpose(-1, -2)) * scale
    prob = scores.masked_fill(~valid[:, None, None], -torch.inf).softmax(dim=-1, dtype=torch.float32).to(q.dtype)
    return prob @ v, prob


def prefill_attention(q, k, v):
    return scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).transpose(1, 2).contiguous()


def replay(model, c, seq, special):
    # Query offsets follow E2. Position p consumes generated token p and predicts p+1.
    phases = {
        p: x
        for p, x in windows(seq, CLOSE, special, "stop" if seq[-1] in EOS else "length").items()
        if p != "legacy" and x
    }
    if not phases:
        return dict(windows={}, phase_order=[], density=[])
    n = len(c["ids"])
    x = torch.tensor([c["ids"] + seq[: max(max(t) for t in phases.values()) + 1]], device=model.device)
    selectors = torch.zeros(n, 14)
    for i, pos in enumerate([s["primary"] for s in c["span_records"]] + c["full"]):
        selectors[pos, i] = 1 / len(pos)
    selectors = selectors.to(model.device)
    ix = torch.tensor([n + p for a in phases.values() for p in a], device=model.device)
    visible = torch.arange(x.shape[1], device=model.device)[None, :] <= ix[:, None]
    lengths = [len(a) for a in phases.values()]
    result = {}

    def hook(module, q, k, v, attention_mask, scaling, **kw):
        selected = q[0].index_select(1, ix).reshape(8, 4, -1, 128)
        scores = (selected @ k[0, :, None].transpose(-1, -2)) * scaling
        probs = scores.masked_fill(~visible, -torch.inf).softmax(-1, dtype=torch.float32).to(q.dtype)
        density = probs.reshape(32, len(ix), -1)[:, :, :n].float() @ selectors
        result[module.layer_idx] = torch.stack([a.mean(1) for a in density.split(lengths, dim=1)])
        return prefill_attention(q, k, v), None

    with patch.object(native, "eager_attention_forward", hook):
        model(input_ids=x, use_cache=False, attention_mask={"full_attention": None}, logits_to_keep=1)
    assert tuple(result) == LAYERS
    z = torch.stack(list(result.values()))
    assert torch.isfinite(z).all()
    return dict(windows=phases, phase_order=list(phases), density=z.mean(2).tolist(), heads=z.tolist())


class Engine:
    def __init__(self, model, batch, edit=None, limit=LIMIT, buckets=(1408, 2816, 4224, 5632)):
        self.m = model
        self.b = batch
        self.edit = edit
        self.buckets = buckets
        d = model.device
        self.d = d
        self.kv = torch.zeros((36, 2, batch, 8, limit, 128), device=d, dtype=next(model.parameters()).dtype)
        self.pos = torch.zeros(1, dtype=torch.long, device=d)
        self.start = torch.zeros(batch, dtype=torch.long, device=d)
        self.grid = torch.arange(limit, device=d)
        self.tok = torch.zeros((batch, 1), dtype=torch.long, device=d)
        self.graphs = {}
        self.pool = None

    def prefill(self, prompts, assign):
        assert len(assign) == self.b
        width = max(map(len, prompts))
        # No padding in prefill. Duplicate the same unmodified prefix for matched arms.
        offsets = [width - len(p) for p in prompts]
        for i, p in enumerate(prompts):
            left = offsets[i]
            dst = [j for j, k in enumerate(assign) if k == i]
            assert dst == list(range(dst[0], dst[-1] + 1))

            def hook(module, q, k, v, attention_mask, **kw):
                data = self.kv[module.layer_idx, :, dst[0] : dst[-1] + 1, :, left : width - 1]
                data[0].copy_(k)
                data[1].copy_(v)
                return prefill_attention(q, k, v), None

            with patch.object(native, "eager_attention_forward", hook):
                self.m(
                    input_ids=torch.tensor([p[:-1]], device=self.d),
                    use_cache=False,
                    attention_mask={"full_attention": None},
                    logits_to_keep=1,
                )
        self.tok.copy_(torch.tensor([[prompts[i][-1]] for i in assign], device=self.d))
        self.start.copy_(torch.tensor([offsets[i] for i in assign], device=self.d))
        self.pos.fill_(width - 1)
        return width

    def step(self, width):
        pos = self.pos
        grid = self.grid[None, :width]
        valid = (grid >= self.start[:, None]) & (grid <= pos)

        def hook(module, q, k, v, attention_mask, scaling, **kw):
            i = module.layer_idx
            kk, vv = self.kv[i].unbind(0)
            kk.index_copy_(2, pos, k)
            vv.index_copy_(2, pos, v)
            y, p = grouped(q, kk[:, :, :width], vv[:, :, :width], valid, scaling)
            if self.edit is not None:
                y = self.edit.apply(i, y, p, vv)
            return y.reshape(self.b, 1, 32, 128), None

        with patch.object(native, "eager_attention_forward", hook):
            z = self.m(
                input_ids=self.tok,
                position_ids=(pos - self.start)[:, None],
                use_cache=False,
                attention_mask={"full_attention": None},
                logits_to_keep=1,
            )
        return z.logits[:, -1].argmax(-1)

    def predict(self, length):
        w = next(i for i in self.buckets if i >= length)
        if self.d.type == "cpu":
            return self.step(w)
        if w not in self.graphs:
            for _ in range(2):
                self.step(w)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool, stream=torch.cuda.current_stream()):
                result = self.step(w)
            self.graphs[w] = (g, result)
            self.pool = g.pool()
        g, result = self.graphs[w]
        g.replay()
        return result

    def decode(self, prompts, assign, limits, verbose=True):
        width = self.prefill(prompts, assign)
        assert width + max(limits) - 1 <= self.kv.shape[4]
        out = [[] for _ in assign]
        alive = [True] * self.b
        for t in range(max(limits)):
            if self.edit is not None:
                self.edit.before(t)
            ids = self.predict(width + t)
            if self.edit is not None:
                self.edit.after(t, ids)
            self.tok[:, 0].copy_(ids)
            self.pos.add_(1)
            for i, x in enumerate(ids.tolist()):
                if alive[i]:
                    out[i].append(x)
                    if x in EOS or t + 1 >= limits[i]:
                        alive[i] = False
            if not any(alive):
                break
            if verbose and (t == 0 or (t + 1) % 500 == 0):
                print("step", t + 1, "remaining", sum(alive), flush=True)
        return out


def baseline(model, cases, special, root, shard):
    b = len(cases)
    eng = Engine(model, b)
    seqs = eng.decode([c["ids"] for c in cases], list(range(b)), [CAP] * b)
    del eng
    torch.cuda.empty_cache()
    receipts = {}
    for i, (c, seq) in enumerate(zip(cases, seqs)):
        k = c["key"]
        obs = replay(model, c, seq, special)
        receipts[k] = save(root / (k + ".json"), dict(key=k, task=c["task"], gen=seq, attention=obs))
        if (i + 1) % 10 == 0:
            print("replayed", i + 1, flush=True)
    save(root / "complete.json", dict(hashes=receipts, assigned=b, split=shard))


def main(assets, source, root, shard):
    root.mkdir(parents=True, exist_ok=False)
    cases, special = load(source, shard)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        baseline(model_from(assets), cases, special, root, shard)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
