"""Offline E3 tests with tiny synthetic model and no pretrained weights."""

import gzip
import hashlib
import json
from unittest.mock import patch

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from ..e1_handoff import continuous
from . import joint as j


@torch.inference_mode()
def test_visits(tmp_path):
    torch.manual_seed(11)
    cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=80,
        num_hidden_layers=32,
        head_dim=16,
        num_attention_heads=16,
        num_key_value_heads=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 1, 2],
        },
    )
    cfg._attn_implementation = "eager"
    m = Qwen3_5ForCausalLM(cfg).eval()
    group = [dict(key=str(i), ids=list(range(1, 9 + i)), full_spans=[[1, 2], [3, 4]]) for i in range(2)]
    with patch.multiple(j, CAP=6, EOS={127}), patch.multiple(continuous, CAP=6, EOS={127}):
        receipts = j.generate(m, group, tmp_path)
        for c in group:
            raw = (tmp_path / (c["key"] + ".json.gz")).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == receipts[c["key"]]
            r = json.loads(gzip.decompress(raw))
            j.validate(c, r)
            assert len(r["audits"]) == 8
            for a in r["audits"].values():
                assert len(a) == len(r["ids"]) and all(z[4] == 0.5 * z[2] > 0 for z in a)


def test_transfer():
    torch.manual_seed(1)
    q = torch.randn(3, 16, 1, 8)
    k = torch.randn(3, 4, 8, 8)
    v = torch.randn_like(k)
    p = torch.rand(3, 16, 1, 8)
    p[:, :, :, 0] = 0
    p[1, :, :, 4:6] = 0
    p /= p.sum(-1, keepdim=True)
    masks = torch.zeros(3, 2, 8, dtype=torch.bool)
    masks[:, 0, 1:3] = True
    masks[:, 1, 4:6] = True
    valid = torch.ones(3, 8, dtype=torch.bool)
    valid[:, 0] = False
    values = v.repeat_interleave(4, 1)
    y = (p @ values).transpose(1, 2)
    for f in [0, 0.5]:
        out, w, a = j.vector_edit(q, k, v, p, y, 1.0, masks, valid, f)
        torch.testing.assert_close(w.sum(-1), p.sum(-1))
        torch.testing.assert_close(out, (w @ values).transpose(1, 2))
        assert torch.equal(out[1], y[1]) and a[1][4] == 16
        if not f:
            assert torch.equal(out, y)
        else:
            torch.testing.assert_close(w[0, :, :, 1:3], 0.5 * p[0, :, :, 1:3])
