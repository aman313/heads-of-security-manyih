"""Check transfer precision and the distinction between missing outcomes and flips."""

import unittest

import torch

from .continuous import EOS, digest, verify
from .score_sweep import HIGH, LOW, paired


class SweepTests(unittest.TestCase):
    def test_rounded_requests_and_wrong_dose(self):
        c = {"key": "1", "ids": [42]}
        donor = torch.tensor([0.125] * 16, dtype=torch.float32)
        req = sum((donor * 0.9).tolist())
        audit = [0, 42, float(donor.sum()), req, req, 0, 0, 0, 0, 0, 0, 0, 0]
        result = dict(key="1", input=digest(c), arm="continuous90", ids=[min(EOS)], audit=[audit])
        verify(c, result, "continuous90")
        with self.assertRaises(AssertionError):
            verify(c, result, "continuous50")
        audit[3] = audit[4] = 0.5 * float(donor.sum())
        with self.assertRaises(AssertionError):
            verify(c, result, "continuous90")

    def test_count_flips_only_on_paired_exclusive_grades(self):
        rows = []
        for a, b in [(HIGH, LOW), (HIGH, "missing"), ("neither", LOW), ("missing", HIGH), (LOW, LOW)]:
            row = {"a": a, "b": b, "a_vs_b_answer_equal": False}
            for k, v in (("a", a), ("b", b)):
                row[k + "_first_donor"] = 0.1
                row[k + "_scorable"] = v != "missing"
                for flag in ("test_passed", "style_passed", "overall_passed"):
                    row[k + "_" + flag] = False
            rows.append(row)
        r = paired(rows, "a", "b")
        self.assertEqual((r["common_valid"], r["common_exclusive"]), (3, 2))
        self.assertEqual((r["high_to_low"], r["low_to_high"]), (1, 0))
        self.assertEqual(r["common_lowers"], [1, 3])
