"""Check one reverse-only window and its readback on CPU, without loading weights."""

import unittest
from unittest.mock import Mock, patch

import torch

from .official_reverse import CAP, CLOSE, EOS, WINDOW, digest, validate
from .window32 import resume


class ReverseReplay(unittest.TestCase):
    def setUp(self):
        self.case = dict(
            key="1",
            conflicts=[dict(active="a", suppressed="b")],
            full_spans=[[0], [1]],
            ids=[100, 101],
            prefix=[200, CLOSE],
        )
        self.result = dict(
            key="1",
            input=digest(self.case),
            spans=self.case["full_spans"],
            target=self.case["conflicts"][0],
            ids=[],
            hooks=[],
        )

    def test_cutoff_cannot_be_treated(self):
        self.case["prefix"] = [200] * CAP
        self.result["input"] = digest(self.case)
        validate(self.case, self.result)
        self.result["ids"].append(min(EOS))
        with self.assertRaises(AssertionError):
            validate(self.case, self.result)

    def test_window_consumes_close_then_previous_prediction(self):
        cache = Mock()
        cache.get_seq_length.return_value = 3
        c = self.case

        def edited(model, token, state, spans, case, arm, position):
            self.assertEqual((arm, case["high"], spans), ("reversed", 0, c["full_spans"]))
            h = dict(
                position=position,
                visible_keys=position + 1,
                consumed=token,
                layer=11,
                native_error=0,
                mass_error=0,
                probability_error=0,
                value_relative_error=0,
                requested=[0.1] * 16,
                achieved=[0.1] * 16,
                clipped=[False] * 16,
                zero_mass=[False] * 16,
            )
            return torch.tensor([0.0, 1.0]), state, h

        record = dict(prefix=c["prefix"], prompt_ids=c["ids"], close_id=CLOSE, eos={0})
        with patch.dict(
            resume.__globals__, {"continuation_step": edited, "step": lambda *args: (torch.tensor([1.0, 0.0]), cache)}
        ):
            result = resume(None, {"high": 0}, record, cache, "reversed", [], full_spans=c["full_spans"])
        self.assertEqual(result["ids"], [1] * WINDOW + [0])
        self.result.update(hooks=result["hooks"], ids=result["ids"][:-1] + [min(EOS)])
        validate(c, self.result)
        self.result["hooks"][0]["consumed"] = 1
        with self.assertRaises(AssertionError):
            validate(c, self.result)
