"""Small CPU tests for the dose, onset, padding and cache selection."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from . import timing as t


class TimingTests(unittest.TestCase):
    def test_dose(self):
        # Two nonzero spans, with a left-padded key and one untouched key.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            q = torch.randn(16, 1, 16)
            k, v = [torch.randn(4, 6, 16) for _ in range(2)]
            scores = (q @ k.repeat_interleave(4, 0).transpose(1, 2)) * 0.25
            scores[:, :, 0] = -torch.inf
            p = scores.softmax(-1)[:, 0]
            y = (p[:, None, :] @ v.repeat_interleave(4, 0))[:, 0]
            for dose in (0.25, 0.5):
                _, w, rec = t.edit(q, k, v, p, y, 0.25, [[0, 1], [2, 3]], 1, dose)
                self.assertTrue(torch.equal(w[:, 0], p[:, 0]))
                self.assertTrue(torch.equal(w[:, 5], p[:, 5]))
                self.assertFalse(any(rec["clipped"]))
                torch.testing.assert_close(w[:, 1:3], p[:, 1:3] * (1 - dose))
                torch.testing.assert_close(w[:, 3:5].sum(-1) - p[:, 3:5].sum(-1), p[:, 1:3].sum(-1) * dose)

    @torch.inference_mode()
    def test_padded_cache_selection(self):
        cfg = Qwen3_5TextConfig(
            vocab_size=100,
            hidden_size=128,
            intermediate_size=128,
            num_hidden_layers=12,
            num_attention_heads=16,
            num_key_value_heads=4,
            head_dim=16,
            linear_num_key_heads=4,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            attn_implementation="eager",
            pad_token_id=0,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 1000000.0,
                "mrope_section": [1, 1, 0],
                "partial_rotary_factor": 0.25,
            },
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            model = Qwen3_5ForCausalLM(cfg).eval()
        cs = [
            dict(
                ids=list(range(1, length)),
                prefix=[10, 22],
                key=str(length),
                conflicts=[{"active": "a", "suppressed": "b"}],
                full_spans=[[1, 2], [4, 5]],
            )
            for length in [14, 17, 18]
        ]
        original = model.forward

        def force_stop(*args, **kwargs):
            out = original(*args, **kwargs)
            if len(out.logits) == 3 and out.past_key_values.get_seq_length(11) == 21:
                out.logits[1, 0, 0] = 1000
            return out

        with tempfile.TemporaryDirectory() as d, patch.object(t, "CAP", 36), patch.object(t, "EOS", {0}):
            p = Path(d)
            with patch.object(model, "forward", force_stop):
                t.generate(model, cs, "early25", p / "early")
            t.generate(model, cs[0:1], "late50", p / "late")

            def load(x, c):
                return json.loads((p / x / c["key"] / "result.json").read_bytes())

            self.assertEqual(len(load("early", cs[1])["ids"]), 5)
            self.assertEqual(load("late", cs[0])["hooks"][0]["consumed"], 22)
            for c in [cs[0], cs[2]]:
                t.generate(model, [c], "early25", p / "single")
                x, y = load("early", c), load("single", c)
                self.assertEqual(x["ids"], y["ids"])
                self.assertEqual(len(x["hooks"]), 32)
                self.assertEqual(x["hooks"][0]["consumed"], c["ids"][-1])
                self.assertAlmostEqual(sum(x["hooks"][0]["donor"]), sum(y["hooks"][0]["donor"]), places=4)
