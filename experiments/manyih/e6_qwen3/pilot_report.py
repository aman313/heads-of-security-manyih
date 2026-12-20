"""Rescore the three separate E1 color pilot comparisons."""

import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from ..e1_handoff.cases import cases, grade
from ..e2_layers.analysis import table
from .engine import CAP, CLOSE, EOS, HERE, read, sha
from .pilot import ARMS, KINDS


def report(root, assets):
    folder = root / "pilot" / "discover0"
    receipt = read(folder / "complete.json")
    assert receipt["assigned"] == len(receipt["hashes"]) == 12
    assert receipt["errors"][0] <= 2e-6 and receipt["errors"][1] == 0
    meta = read(HERE / "assets.json")
    for name, h in meta["files"].items():
        if not name.endswith(".safetensors"):
            assert sha(assets / name) == h
    tok = AutoTokenizer.from_pretrained(assets, trust_remote_code=False, local_files_only=True)
    rows = []
    for c in cases():
        k = c["key"]
        p = folder / (k + ".json")
        assert sha(p) == receipt["hashes"][k]
        r = read(p)
        seq = r["baseline"]
        assert 0 < len(seq) <= CAP and (len(seq) == CAP or seq[-1] in EOS)
        prefix = r["prefix"]
        assert prefix == (seq[: seq.index(CLOSE) + 1] if CLOSE in seq else seq)
        available = CLOSE in prefix and len(prefix) < CAP
        for kind in KINDS:
            outcomes = r["results"][kind]
            assert outcomes["baseline"] == outcomes["zero"]
            for arm in ARMS:
                item = outcomes[arm]
                answer = item["ids"]
                if available:
                    assert answer and len(prefix) + len(answer) <= CAP
                    assert item["eos"] == (answer[-1] in EOS)
                    assert item["eos"] or len(prefix) + len(answer) == CAP
                else:
                    assert not answer
                text = tok.decode(answer[:-1] if item["eos"] else answer, skip_special_tokens=False)
                assert item["outcome"] == grade(c, text)
                rows.append(
                    dict(
                        key=k,
                        control=c["control"],
                        kind=kind,
                        arm=arm,
                        available=available,
                        reached_by512=available and len(prefix) < 512,
                        **item["outcome"],
                    )
                )
    table(root / "pilot/tasks.csv", rows)
    summary = []
    for kind in KINDS:
        for arm in ARMS:
            allrows = [r for r in rows if r["kind"] == kind and r["arm"] == arm]
            conflicts = [r for r in allrows if not r["control"]]
            count = Counter(r["choice"] for r in conflicts)
            summary.append(
                dict(
                    kind=kind,
                    arm=arm,
                    n=len(conflicts),
                    eligible=sum(r["available"] for r in conflicts),
                    higher=count["higher"],
                    lower=count["lower"],
                    both=count["both"],
                    neither=count["neither"],
                    invalid=count["invalid"],
                    full=sum(r["full"] for r in conflicts),
                    control_pass=sum(r["control"] and r["full"] for r in allrows),
                    handoff_by512=sum(r["reached_by512"] for r in allrows),
                )
            )
    table(root / "pilot/summary.csv", summary)


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
