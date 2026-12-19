"""Exercise the real export path with CPU tensors and a permuted paged-cache fixture."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .capture import Capture
from .postprocess import load_tensor


class CaptureTests(unittest.TestCase):
    def test_prefill_decode_replay_and_reload(self):
        p, g, h, kv, dim = 4, 5, 4, 2, 8
        rng = torch.Generator().manual_seed(20261219)
        q = torch.randn(p + g, h, dim, generator=rng).to(torch.bfloat16)
        k = torch.randn(p + g, kv, dim, generator=rng).to(torch.bfloat16)
        pages = torch.tensor([[3, 0, 4, 1, 2]])
        cache = torch.zeros(5, 2, kv, dim, dtype=torch.bfloat16)
        for j, value in enumerate(k):
            cache[pages[0, j // 2], j % 2] = value
        logz = []
        probs = []
        for j in range(p + g):
            scores = (
                torch.einsum("hd,khd->hk", q[j].float(), k[: j + 1].repeat_interleave(2, dim=1).float()) * dim**-0.5
            )
            logz.append(torch.logsumexp(scores, dim=1))
            probs.append(torch.softmax(scores, dim=1)[:, 0])
        lse = torch.stack(logz)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            writer = Capture(folder, p, chunk_size=2)
            for step in range(g + 1):
                used = p + step
                size = used if step in (0, g) else 1
                reader = SimpleNamespace(
                    _request=lambda: (0, 0, size),
                    used=[used],
                    scale=dim**-0.5,
                    block_table=pages,
                    cache=cache,
                    causal=True,
                    q=q[used - size : used],
                    exported=lse[used - size : used].T.contiguous(),
                )
                writer.inspect(reader, probs[used - 1], replay=step == g)
            receipt = json.loads((folder / "capture-receipt.json").read_bytes())
            chunks = receipt["chunks"]
            for name, tensor in [("q", q[p:]), ("k", k), ("lse", lse[p:]), ("probe", torch.stack(probs[p:]))]:
                oracle = tensor.contiguous()
                if oracle.dtype == torch.bfloat16:
                    oracle = oracle.view(torch.uint16)
                expected = oracle.numpy()
                actual = load_tensor(folder, chunks[name], expected.shape, expected.dtype)
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(
                receipt["terminal_replay_overlap"], dict(q_relative_l2=0.0, k_relative_l2=0.0, lse_max_abs=0.0)
            )
