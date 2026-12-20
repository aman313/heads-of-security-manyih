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


def test_delta_and_schedules():
    from .intervene import Transfer, change, plan

    span = torch.tensor([1, 1, 0, 0, 0], dtype=torch.bool)
    dst = torch.tensor([0, 0, 1, 1, 0], dtype=torch.bool)
    p = torch.tensor([0.1, 0.3, 0.1, 0.2, 0.3]).expand(3, 8, 4, 5).clone()
    p[2, 0, 0] = torch.tensor([0.1, 0.3, 0.0, 0.0, 0.6])
    f = torch.tensor([0.0, 0.5, 0.9])[:, None, None, None]
    delta, stats = change(p, torch.eye(5).expand(3, 8, 5, 5), span, dst, f)
    torch.testing.assert_close((p + delta).sum(-1), p.sum(-1))
    torch.testing.assert_close((p + delta)[2, 1, 1], torch.tensor([0.01, 0.03, 0.22, 0.44, 0.3]))
    assert stats[2, 2] == 1 and torch.equal(delta[0], torch.zeros_like(delta[0]))
    assert len(plan("pair", 17)) == 42
    assert len(plan("joint", 17)) == 8
    for kind in ("pair", "neutral", "single", "joint"):
        arms = plan(kind, 17)
        n = len(arms)
        edit = Transfer(arms, n, torch.device("cpu"))
        c = dict(key="x", full=[[1, 2], [3, 4]], neutral=[5])
        edit.reset([c], [[1] * 7], {"x": [0.36, 0.48]})
        for step in (0, 32):
            edit.before(step)
            for i in (11, 17, 25):
                y = torch.ones(n, 8, 4, 2)
                probs = torch.ones(n, 8, 4, 576) / 576
                v = torch.randn(n, 8, 576, 2)
                out = edit.apply(i, y, probs, v)
                assert torch.equal(y[:2], out[:2])
                for j, (_, layers, _, dur, dest) in enumerate(arms):
                    assert bool((out[j] != y[j]).any()) == (i in layers and step < dur and j >= 2)
                    if dest == "matched" and step == 0:
                        assert abs(edit.live[i, j, 1] - 0.01) < 1e-6
