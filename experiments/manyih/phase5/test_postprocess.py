import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .postprocess import evaluate, windows
from .storage import commit_manifest, write_chunk


def bf16(x):
    return (x.astype("<f4").view("<u4") >> 16).astype("<u2")


class PhaseTests(unittest.TestCase):
    def test_short_boundaries(self):
        w = windows([10, 11, 99, 20, 98], 99, {98, 99}, "stop")
        self.assertEqual(w, dict(first_reasoning=[0, 1], last_reasoning=[0, 1], first_answer=[3], legacy=[0, 1, 2, 3]))
        self.assertIsNone(windows([10] * 5000, 99, {99}, "length")["last_reasoning"])
        self.assertIsNone(windows([10] * 5000, 99, {99}, "length")["first_answer"])
        self.assertEqual(windows([10] * 34 + [99, 20], 99, {99}, "length")["last_reasoning"], list(range(2, 34)))
        self.assertIsNone(windows([10, 99, 98], 99, {99, 98}, "stop")["first_answer"])

    def test_actual_cli_against_dense_attention_and_corrupt_chunk(self):
        rng = np.random.default_rng(105)
        p, g, h, kv, dim = 4, 6, 4, 2, 8
        q = bf16(rng.normal(size=(g, h, dim)))
        k = bf16(rng.normal(size=(p + g, kv, dim)))
        # Independent scalar-loop oracle, using the full visible key set per row.
        qf = (q.astype("<u4") << 16).view("<f4").astype(float)
        kf = (k.astype("<u4") << 16).view("<f4").astype(float)
        lse = np.zeros((g, h), dtype="<f4")
        probs = np.zeros((g, h, p + g))
        for j in range(g):
            for head in range(h):
                scores = [qf[j, head].dot(kf[i, head // 2]) / np.sqrt(dim) for i in range(p + j + 1)]
                logz = np.logaddexp.reduce(scores)
                lse[j, head] = logz
                probs[j, head, : len(scores)] = np.exp(scores - logz)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            chunks = {}
            for name, arr in (("q", q), ("k", k), ("lse", lse), ("probe", probs[:, :, 0].astype("<f4"))):
                chunks[name] = [write_chunk(folder, name, i, arr[i : i + 3]) for i in range(0, len(arr), 3)]
            m = dict(
                schema=1,
                status="complete",
                probe_key_position=0,
                layer=11,
                key="fixture",
                q_heads=h,
                kv_heads=kv,
                head_dim=dim,
                scale=dim**-0.5,
                mask="dense_causal_unpadded",
                q_position_start=p,
                k_position_start=0,
                head_to_kv=[0, 0, 1, 1],
                chunks=chunks,
                prompt_ids=[6, 7, 8, 9],
                generated_ids=[10, 11, 99, 12, 13, 98],
                close_id=99,
                special_ids=[98, 99],
                finish="stop",
                spans={"A": [0, 2], "B": [3]},
                conflicts=[{"active": "A", "suppressed": "B", "observed_choice": "active_only"}],
            )
            commit_manifest(folder, m, lambda: None)
            output = json.loads(
                subprocess.check_output([sys.executable, "-m", "experiments.manyih.phase5.postprocess", str(folder)])
            )
            for phase, pos in {
                "first_reasoning": [0, 1],
                "last_reasoning": [0, 1],
                "first_answer": [3, 4],
                "legacy": [0, 1, 2, 3, 4],
            }.items():
                result = output["windows"][phase]["contrasts"][0]
                oracle = probs[pos][:, :, [0, 2]].mean(axis=(0, 2)) - probs[pos][:, :, 3].mean(axis=0)
                np.testing.assert_allclose(result["difference"], oracle, atol=1e-6)
            parity = json.loads(
                subprocess.check_output([sys.executable, "-m", "experiments.manyih.phase5.validate", str(folder)])
            )
            self.assertLess(parity["max_native_probe_abs_error"], 1e-6)
            self.assertLess(parity["max_dense_lse_abs_error"], 1e-6)
            with (folder / chunks["k"][0]["file"]).open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                evaluate(folder)
