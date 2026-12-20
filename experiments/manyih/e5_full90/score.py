"""Validate output manifests, verify dose and coverage, and use the isolated E4 grader."""

import math
import sys
from pathlib import Path

from ..e4_linear.score_combined import grade_cases, validate
from .run import ARMS, CAP, CLOSE, DOSE, EOS, FULL


def audit(c, r, _first_half=False):
    assert (c["key"], c["task"]) == (r["key"], r["task"])
    assert set(r["answers"]) == set(r["full"]) == set(ARMS)
    assert r["answers"]["B"] == r["answers"]["Z"] and r["full"]["B"] == r["full"]["Z"]
    for a, seq in r["answers"].items():
        assert 0 < len(seq) <= CAP and not EOS.intersection(seq[:-1]) and (len(seq) == CAP or seq[-1] in EOS)
        boundary = seq.index(CLOSE) + 1 if CLOSE in seq else len(seq)
        for rows, count in zip(r["full"][a], (boundary, len(seq) - boundary), strict=True):
            assert len(rows) == len(FULL)
            for row in rows:
                assert all(math.isfinite(x) and x >= 0 for x in row)
                donor, moved, skip, err, neg, steps = row
                assert steps == count and neg == 0 and err <= 2e-6 and skip <= 16 * steps
                assert moved <= (DOSE[a] + 1e-6) * donor
                if not DOSE[a]:
                    assert moved == 0
                if not skip:
                    assert math.isclose(moved, DOSE[a] * donor, rel_tol=1e-6, abs_tol=1e-10)


def main(root, assets, driver, static):
    assert __debug__
    grade_cases(root, assets, driver, static, validate(root, assets, audit), "e5")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
