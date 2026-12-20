import unittest
from unittest.mock import patch

import torch

from .cases import ARMS, cases, grade
from .reference import arm_weights, eligible, transfer
from .run import continuation_step, dense_check


class Fixtures(unittest.TestCase):
    def test_delimiter_and_budget(self):
        self.assertFalse(eligible([], 7, 4))
        self.assertFalse(eligible([1, 2], 7, 4))
        self.assertTrue(eligible([1, 7], 7, 4))
        self.assertFalse(eligible([1, 7], 7, 2))
        self.assertFalse(eligible([7, 3], 7, 4))

    def test_mass_and_values(self):
        torch.manual_seed(3)
        v = torch.randn(4, 12, 16).repeat_interleave(4, 0)
        p = torch.rand(16, 12)
        p[:, 2] = 0
        p /= p.sum(-1, keepdim=True)
        copy = p.clone()
        spans = [[0, 1], [4, 5, 6], [7, 8], [9, 10, 11]]
        visible = torch.arange(12) != 2
        for arm in ARMS[1:]:
            w, rc = arm_weights(p, visible, spans, 0, arm)
            self.assertTrue(torch.allclose(w.sum(-1), p.sum(-1)))
            self.assertTrue((w[:, 2] == 0).all())
            y = torch.bmm(w[:, None], v).squeeze(1)
            dense_check(p, w, v, spans, 0, arm, y)
            self.assertTrue(torch.equal(copy, p))
        zero, rc = transfer(p, visible, [], [1])
        self.assertTrue(torch.equal(zero, p))
        self.assertTrue(rc["zero_mass"].all())
        zero, rc = transfer(p, visible, [0], [2])
        self.assertTrue(torch.equal(zero, p))
        self.assertTrue(rc["zero_mass"].all())

    def test_real_eager_call_and_scope(self):
        from . import run

        class Mod:
            layer_idx = 11
            num_key_value_groups = 4
            training = False

        class Cache:
            def get_seq_length(self, layer):
                return 6

        torch.manual_seed(9)
        q = torch.randn(1, 16, 1, 8).bfloat16()
        k = torch.randn(1, 4, 7, 8).bfloat16()
        v = torch.randn_like(k)
        mask = torch.zeros(1, 1, 1, 7)
        mask[..., 6] = -torch.inf
        record = []

        def invoke(model, ids, cache):
            record.append(ids)
            return run.native.eager_attention_forward(Mod(), q, k, v, mask, 0.25)[0], cache

        original = run.native.eager_attention_forward
        for arm in ARMS[1:]:
            with patch.object(run, "step", invoke):
                _, _, r = continuation_step(None, 7, Cache(), [[0], [1], [2], [3]], cases()[0], arm, 6)
            self.assertIs(original, run.native.eager_attention_forward)
            self.assertEqual(r["position"], 6)
            self.assertEqual(r["consumed"], 7)
        self.assertEqual(record, [[7]] * 4)

    def test_rank_swap_grades(self):
        import json

        cs = cases()
        self.assertEqual(len(cs), 12)
        for left, right in zip(cs[:10:2], cs[1:10:2]):
            answer = json.dumps(dict(result=left["value"], label=left["tokens"][left["high"]], checked=True))
            self.assertTrue(grade(left, answer)["full"])
            self.assertEqual(grade(right, answer)["choice"], "lower")
            self.assertEqual(grade(left, "")["choice"], "invalid")
            self.assertTrue(grade(left, " \n" + answer)["full"])
            self.assertFalse(grade(left, answer.replace("true", "false"))["compatible"])

    def test_saved_run_with_scripted_tokens(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        from . import run

        class TestCache:
            def __init__(self):
                self.length = 0

            def get_seq_length(self, layer):
                return self.length

        class Tokenizer:
            eos_token_id = 1

            def encode(self, s, **kwargs):
                return [7]

            def decode(self, ids, **kwargs):
                return "".join({8: " ", 9: "x"}[i] for i in ids)

        model = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(eos_token_id=1)))
        case = cases()[0]
        prompt = [7, 3, 4]
        spans = [[0], [1], [2], [3]]
        for sequence, cap, trigger in [([5, 7, 8, 9, 1], 9, True), ([5, 1], 9, False), ([5, 7], 2, False)]:
            seen = []

            def scripted(model, ids, cache):
                if cache is None:
                    cache = TestCache()
                cache.length += len(ids)
                logits = torch.zeros(10)
                logits[sequence[cache.length - len(prompt)]] = 1
                return logits, cache

            def intervene(model, t, cache, spans, case, arm, pos):
                self.assertEqual((t, cache.length, pos), (7, 4, 4))
                seen.append(arm)
                logits, cache = scripted(model, [t], cache)
                return logits, cache, {"position": pos}

            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(run, "CAP", cap),
                patch.object(run, "encode", return_value=(prompt, spans)),
                patch.object(run, "step", scripted),
                patch.object(run, "continuation_step", intervene),
                patch.object(run, "save_cache", return_value="fixture") as saver,
            ):
                result = run.run_case(model, Tokenizer(), case, Path(tmp))
            self.assertEqual(seen, [a for a in case["arms"] if a != "baseline"] if trigger else [])
            self.assertEqual(saver.call_count, int(trigger))
            for name, arm in result["arms"].items():
                self.assertEqual(arm["ids"], sequence)
                self.assertEqual(arm["answer"], " x" if trigger else "")
                self.assertEqual(arm["parity_steps"], 3 if trigger and name in ("baseline", "zero") else 0)
