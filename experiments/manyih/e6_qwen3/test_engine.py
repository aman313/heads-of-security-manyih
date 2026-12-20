import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from .engine import Engine, grouped, native, replay


def tiny():
    torch.manual_seed(65)
    c = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=48,
    )
    c._attn_implementation = "eager"
    return Qwen3ForCausalLM(c).eval()


@torch.inference_mode()
def test_generation():
    m = tiny()
    prompts = [[2, 7, 11, 19], [6, 5, 4, 3, 1]]
    e = Engine(m, 3, limit=16, buckets=(6, 16))
    got = e.decode(prompts, [0, 0, 1], [5, 5, 5])
    assert got[0] == got[1]
    for p, seq in zip(prompts, got[1:]):
        for i, x in enumerate(seq):
            y = m(input_ids=torch.tensor([p + seq[:i]]), use_cache=False).logits[0, -1]
            assert y.argmax().item() == x
    c = dict(ids=prompts[0], full=[[1], [2]], span_records=[dict(primary=[i % 4]) for i in range(12)])
    obs = replay(m, c, [11, 7, 9, 5, 3], set())
    assert torch.tensor(obs["density"]).shape == (36, 1, 14)


def test_grouped():
    torch.manual_seed(49)
    q = torch.randn(3, 32, 1, 128)
    k, v = torch.randn(2, 3, 8, 25, 128)
    valid = torch.arange(25)[None, :] >= torch.arange(3)[:, None]
    y, p = grouped(q, k, v, valid, 128**-0.5)
    a = type("A", (), dict(num_key_value_groups=4, training=False))
    mask = torch.zeros(3, 1, 1, 25).masked_fill(~valid[:, None, None], -torch.inf)
    out, w = native.eager_attention_forward(a, q, k, v, mask, 128**-0.5)
    torch.testing.assert_close(out, y.reshape_as(out))
    torch.testing.assert_close(w, p.reshape_as(w))
