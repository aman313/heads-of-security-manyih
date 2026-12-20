"""Check continuous edits against the original per-task implementation."""

import unittest

import torch

from .continuous import DOSES, vector_edit
from .timing import edit


class ContinuousTest(unittest.TestCase):
    def test_vectorized_transfer(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            for dtype in [torch.float32, torch.bfloat16]:
                q = torch.randn(3, 16, 1, 64).to(dtype)
                k, v = [torch.randn(3, 4, 82, 64).to(dtype) for _ in range(2)]
                keys = k.repeat_interleave(4, 1)
                valid = torch.arange(82)[None, :] >= torch.tensor([0, 4, 6])[:, None]
                logits = (q @ keys.transpose(-1, -2)) * 0.125
                probs = logits.masked_fill(~valid[:, None, None, :], -torch.inf).float().softmax(-1).to(dtype)
                y = (probs @ v.repeat_interleave(4, 1)).transpose(1, 2)
                targets = torch.zeros(3, 2, 100, dtype=torch.bool)
                spans = [[2, 3, 4], [6, 7, 8, 9]]
                for j, pad in enumerate([0, 4, 6]):
                    for s, cols in enumerate(spans):
                        targets[j, s, [i + pad for i in cols]] = True
                for fraction in DOSES.values():
                    out, w, diagnostics = vector_edit(q, k, v, probs, y, 0.125, targets, valid, fraction)
                    for j, pad in enumerate([0, 4, 6]):
                        expected, moved, rec = edit(
                            q[j], k[j], v[j], probs[j, :, 0], y[j, 0], 0.125, spans, pad, fraction
                        )
                        torch.testing.assert_close(out[j, 0], expected)
                        torch.testing.assert_close(w[j, :, 0], moved)
                        self.assertAlmostEqual(diagnostics[j][2], sum(rec["achieved"]), places=6)
                        self.assertEqual(diagnostics[j][-2:], [0.0, 0.0])
                        self.assertAlmostEqual(diagnostics[j][2], fraction * sum(rec["donor"]), places=6)
