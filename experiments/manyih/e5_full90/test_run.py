import json
from unittest.mock import patch

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from . import run as j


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
    group = [dict(task=i, key=str(i), ids=list(range(1, 9 + i)), full=[[1, 2], [3, 4]]) for i in range(2)]
    with patch.object(j, "CLOSE", -1):
        j.generate(m, group, tmp_path, cap=6, eos={127})
    for c in group:
        r = json.loads((tmp_path / (c["key"] + ".json")).read_bytes())
        assert r["answers"]["B"] == r["answers"]["Z"]
        for arm in j.ARMS:
            for row in r["full"][arm][0]:
                assert row[0] > 0 and abs(row[1] - j.DOSE[arm] * row[0]) < 1e-5
    # Force a phase change and remove an entire task at the first step.
    first, second = [json.loads((tmp_path / (c["key"] + ".json")).read_bytes())["answers"]["B"][0] for c in group]
    assert first != second
    tmp_path = tmp_path / "compaction"
    tmp_path.mkdir()
    with patch.object(j, "CLOSE", second):
        j.generate(m, group, tmp_path, cap=4, eos={first})
    assert json.loads((tmp_path / "0.json").read_bytes())["answers"]["B"] == [first]
    assert json.loads((tmp_path / "1.json").read_bytes())["full"]["B"][1][0][-1] > 0


def test_all_layers_and_weights():
    assert j.FULL == (3, 7, 11, 15, 19, 23, 27, 31)
    assert j.DOSE == {"B": 0.0, "Z": 0.0, "F": 0.5, "N": 0.9}
    p = torch.tensor([0.1, 0.3, 0.1, 0.2, 0.3]).expand(4, 16, 5).clone()
    p[3, 0] = torch.tensor([0.1, 0.3, 0.0, 0.0, 0.6])
    v = torch.eye(5).expand(4, 4, 5, 5)
    src = torch.tensor([True, True, False, False, False])[None, None]
    dst = torch.tensor([False, False, True, True, False])[None, None]
    f = torch.tensor(list(j.DOSE.values()))[:, None, None]
    y, diag = j.edit(p, v, p, src, dst, f)
    torch.testing.assert_close(y[:2], p[:2])
    torch.testing.assert_close(y[3, 1], torch.tensor([0.01, 0.03, 0.22, 0.44, 0.3]))
    torch.testing.assert_close(y[3, 0], p[3, 0])
    torch.testing.assert_close(y.sum(-1), p.sum(-1))
    assert diag[3, 2] == 1


def test_analysis():
    from .summarize import HIGH, LOW, compare

    rows = [
        dict(cohort="a", B=HIGH, F=HIGH, N=LOW),
        dict(cohort="b", B=LOW, F=LOW, N="missing"),
        dict(cohort="b", B="missing", F=LOW, N=LOW),
    ]
    stats = compare(rows)
    assert stats["B"]["up"] == 2 and stats["B"]["down"] == 1
    assert stats["B"]["transitions"][HIGH][LOW] == 1
    assert stats["F"]["up"] == stats["F"]["down"] == 1
    assert stats["F"]["pp"] == 0 and stats["F"]["holm"] == 1


def test_audit_rejects_wrong_dose():
    import pytest

    from .score import audit

    c = dict(key="1", task=1)
    r = dict(
        **c,
        answers={a: [j.CLOSE, min(j.EOS)] for a in j.ARMS},
        full={a: [[[10.0, 10.0 * j.DOSE[a], 0, 0, 0, 1] for _ in j.FULL] for _ in range(2)] for a in j.ARMS},
    )
    audit(c, r)
    r["full"]["N"][1][0][1] = 5
    with pytest.raises(AssertionError):
        audit(c, r)
