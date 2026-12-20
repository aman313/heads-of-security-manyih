"""Tiny offline fixtures. No pretrained model or benchmark answers."""

import torch
from unittest.mock import patch
from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
from . import sweep as s


def test_mass():
    torch.manual_seed(3)
    p = torch.rand(3, 16, 8)
    p[:, :, 0] = 0
    p[2, :, 4:6] = 0
    p /= p.sum(-1, keepdim=True)
    v = torch.randn(3, 4, 8, 9)
    src = torch.zeros(3, 1, 8, dtype=torch.bool)
    dst = src.clone()
    src[:, :, 1:3] = True
    dst[:, :, 4:6] = True
    val = v.repeat_interleave(4, 1)
    y = (p[:, :, :, None] * val).sum(2)
    out, d = s.edit(p, v, y, src, dst, torch.tensor([0.5, 0, 0.5])[:, None, None])
    ref = p.clone()
    ref[0, :, 1:3] *= 0.5
    ref[0, :, 4:6] *= 1 + 0.5 * p[0, :, 1:3].sum(1, keepdim=True) / p[0, :, 4:6].sum(1, keepdim=True)
    torch.testing.assert_close(out, (ref[:, :, :, None] * val).sum(2))
    assert torch.equal(y[1:], out[1:]) and d[2, 2] == 16 and d[:, 3].max() < 2e-6


@torch.inference_mode()
def test_tiny():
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
    group = [
        dict(
            ids=list(range(1, 9 + i)),
            gen=[6] * (i + 1) + [100, 22, 24],
            span_records=[dict(primary=[1, 2]), dict(primary=[3])],
            full=[[1, 2], [3]],
            neutral=[4],
        )
        for i in range(2)
    ]
    with patch.multiple(s, CAP=6, CLOSE=100, EOS={0}):
        r = s.replay(m, group[0], [100])
        x = torch.tensor(r["density"])
        assert x.shape == (8, 3, 4) and torch.equal(x[:, :, :2], x[:, :, 2:])
        s.decode(m, group, True)
        for c in group:
            assert c["answers"]["base"] == c["answers"]["zero"] and len(c["answers"]) == 18
        s.decode(m, group, False)
        assert all(len(c["gen"]) <= 6 for c in group)


if __name__ == "__main__":
    test_mass()
    test_tiny()
    print("passed")
