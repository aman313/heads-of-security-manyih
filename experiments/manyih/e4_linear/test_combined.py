import json
from unittest.mock import patch

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from . import combined as j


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
    # Keep the random model from erasing the entire signal before the first read.
    for layer in j.modules(m).values():
        layer.A_log.fill_(-2)
    group = [dict(task=i, key=str(i), ids=list(range(1, 9 + i)), full=[[1, 2], [3, 4]]) for i in range(2)]
    with patch.object(j, "CLOSE", -1):
        j.generate(m, group, tmp_path, cap=6, eos={127})
    for c in group:
        r = json.loads((tmp_path / (c["key"] + ".json")).read_bytes())
        assert r["answers"]["B"] == r["answers"]["Z"]
        for arm in j.ARMS:
            for row in r["linear"][arm][0]:
                assert row[2] > 0 and (row[1] > 0) == (arm in ["R", "J"])
            for row in r["full"][arm][0]:
                assert row[0] > 0 and row[1] == (0.5 if arm in ["F", "J"] else 0) * row[0]
    # Force a phase change and remove an entire task at the first step.
    first, second = [json.loads((tmp_path / (c["key"] + ".json")).read_bytes())["answers"]["B"][0] for c in group]
    assert first != second
    tmp_path = tmp_path / "compaction"
    tmp_path.mkdir()
    with patch.object(j, "CLOSE", second):
        j.generate(m, group, tmp_path, cap=4, eos={first})
    assert json.loads((tmp_path / "0.json").read_bytes())["answers"]["B"] == [first]
    assert json.loads((tmp_path / "1.json").read_bytes())["linear"]["B"][1][0][-1] > 0


@torch.inference_mode()
def test_signed_transition():
    torch.manual_seed(5)
    q, k = torch.randn(2, 3, 7, 4, 8)
    v = torch.randn(3, 7, 4, 6)
    g = -torch.rand(3, 7, 4)
    beta = torch.rand_like(g)
    mask = torch.zeros(3, 2, 4, dtype=torch.bool)
    mask[:, 0, 0] = True
    mask[:, 1, 2] = True

    def run(values, n):
        return j.native.torch_recurrent_gated_delta_rule(
            q[:, :n], k[:, :n], values[:, :n], g[:, :n], beta[:, :n], None, True, use_qk_l2norm_in_kernel=True
        )

    y, s = run(v, 4)
    diff, _ = j.split_prefill(q[:, :4], k[:, :4], v[:, :4], g[:, :4], beta[:, :4], mask, y, s, True)
    signed = torch.zeros_like(v)
    signed[:, 0] = -v[:, 0]
    signed[:, 2] = v[:, 2]
    for i in range(4, 7):
        z = j.transition(diff, *(x[:, i : i + 1] for x in (q, k, g, beta)))
        ref, state = run(signed, i + 1)
        torch.testing.assert_close(z, ref[:, -1])
        torch.testing.assert_close(diff, state)


def test_matched_statistics():
    from .summarize import HIGH, LOW, contrast, exact, holm

    assert exact(0, 0) == exact(2, 2) == 1
    assert exact(4, 0) == exact(0, 4) == 0.125
    assert holm(dict(a=0.03, b=0.05)) == dict(a=0.06, b=0.06)
    rows = [
        dict(cohort="a", B=HIGH, R=HIGH, F=LOW, J=LOW),
        dict(cohort="a", B=LOW, R=HIGH, F=HIGH, J="missing"),
        dict(cohort="b", B=HIGH, R=HIGH, F=HIGH, J="missing"),
        dict(cohort="b", B=HIGH, R=HIGH, F=HIGH, J=LOW),
    ]
    for row in rows:
        row["Z"] = row["B"]
    result = contrast(rows)
    assert result["B"]["up"] == 2 and result["B"]["down"] == 1
    assert result["B"]["transitions"][HIGH] == {LOW: 2, "missing": 1}
    assert result["B"]["pp"] == 25 and result["interaction"]["pp"] == 50


def test_fp64_decomposition():
    """Compare masked transitions with independently reweighted writes and a one-time state edit."""
    rng = torch.Generator().manual_seed(73)
    dtype = torch.float64
    k = torch.nn.functional.normalize(torch.randn(24, 5, generator=rng, dtype=dtype), dim=-1)
    k[1] = k[0]
    q = torch.randn(24, 5, generator=rng, dtype=dtype)
    v = torch.randn(24, 8, generator=rng, dtype=dtype)
    v[4] = 0
    alpha = torch.rand(24, generator=rng, dtype=dtype)
    alpha[-2] = 1e-12
    beta = torch.rand(24, generator=rng, dtype=dtype)
    groups = [0, 1, 0, 2, 2, 1] + [2] * 18
    parts = torch.zeros(3, 8, 5, dtype=dtype)
    base = torch.zeros(8, 5, dtype=dtype)
    weighted = base.clone()
    gains = (0.5, 1.5, 1)

    def match(a, b):
        assert (a - b).norm() <= 1e-9 * max(1, b.norm())

    for t, group in enumerate(groups):

        def step(s, w):
            decayed = alpha[t] * s
            return decayed + beta[t] * torch.outer(w * v[t] - decayed @ k[t], k[t])

        base = step(base, 1)
        weighted = step(weighted, gains[group])
        parts = parts @ (alpha[t] * (torch.eye(5, dtype=dtype) - beta[t] * torch.outer(k[t], k[t])))
        parts[group] += beta[t] * torch.outer(v[t], k[t])
        match(parts.sum(0), base)
        edit = 0.5 * (parts[1] - parts[0])
        match(base @ q[t] + edit @ q[t], weighted @ q[t])
        if t == 6:
            once = base + edit
        if t > 6:
            once = step(once, 1)
        if t >= 6:
            match(once, weighted)
