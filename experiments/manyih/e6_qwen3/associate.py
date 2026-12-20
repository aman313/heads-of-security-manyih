"""Three E2 scopes and phases, all 36 layers and per-head point estimates."""

import sys
from pathlib import Path

import numpy as np

from ..e2_layers.analysis import HIGH, LOW, MODES, PHASES, interval, pearson, table, weights
from .engine import CLOSE, EOS, LAYERS, load, read, save, sha, windows
from .grade import collect


def analyse(root, stage, split, corrected=False):
    if split == "valid":
        assert (root / "nomination.json").is_file()
    data = collect(root, stage, split)
    scores = read(root / stage / "grade/scores.json")
    assert set(data) == scores.keys()
    _, special = load(root, split + "0")
    cases = [c for c, r in data.values()]
    aligned = collect(root, "fixedD" if split == "discover" else "fixedV", split) if corrected else {}
    w = weights(cases)
    matches = []
    usable = 0
    for i, (k, (c, r)) in enumerate(data.items()):
        obs = r["attention"]
        seq = r["gen"]
        win = windows(seq, CLOSE, special, "stop" if seq[-1] in EOS else "length")
        assert obs["windows"] == {key: v for key, v in win.items() if key != "legacy" and v}
        score = scores[k]["B"]
        usable += score["usable"]
        if set(obs["phase_order"]) != set(PHASES):
            continue
        a = np.array(obs["heads"])[:, [obs["phase_order"].index(p) for p in PHASES]].transpose(1, 0, 2, 3)
        assert a.shape == (3, 36, 32, 14) and np.isfinite(a).all()
        assert np.allclose(a.mean(axis=2), np.array(obs["density"]).transpose(1, 0, 2), atol=1e-7)
        if corrected:
            assert seq[:2] == [151667, 198] and min(win["last_reasoning"]) > 34
            a[0] = np.array(aligned[k][1]["early"])
        idx = {s["style"]: j for j, s in enumerate(c["span_records"])}
        for e, (hi, lo, y) in enumerate(score["choices"]):
            assert c["conflicts"][e] == dict(active=hi, suppressed=lo)
            if y in [HIGH, LOW]:
                matches.append((i, e, int(y == HIGH), a[..., idx[hi]] - a[..., idx[lo]], a[..., -2] - a[..., -1]))
    rows = []
    heads = []
    for mode in MODES:
        m = np.zeros((len(cases), 2 + 9 * 36))
        hx = []
        hy = []
        for i, e, y, primary, full in matches:
            if mode != "all" and e:
                continue
            h = full if mode == "target_full" else primary
            x = h.mean(-1).ravel()
            m[i] += np.r_[1, y, x, x * x, x * y]
            hx.append(h)
            hy.append(y)
        assert len(set(hy)) == 2
        a = np.array(hx)
        a -= a.mean(0)
        b = np.array(hy) - np.mean(hy)
        with np.errstate(invalid="ignore", divide="ignore"):
            hr = np.einsum("i,ijkl->jkl", b, a) / (np.linalg.norm(b) * np.linalg.norm(a, axis=0))
        r = pearson(m.sum(0)).reshape(3, 36)
        draws = pearson(w @ m).reshape(-1, 3, 36)
        if mode == "all":
            if split == "discover":
                nomination = dict(
                    layer=int(np.nanargmax(r[1])),
                    criterion="maximum signed late r across all exclusive conflicts",
                    graded_sha=sha(root / stage / "grade/scores.json"),
                )
                path = root / "nomination.json"
                if path.exists():
                    assert read(path) == nomination
                else:
                    save(path, nomination)
            selected = read(root / "nomination.json")["layer"]
        for j, phase in enumerate(PHASES):
            ok = np.isfinite(draws[:, j]).all(1)
            winner = np.argmax(draws[ok, j], axis=1)
            for layer in LAYERS:
                delta = interval(draws[:, j, layer] - draws[:, j, 11])
                rows.append(
                    dict(
                        split=split,
                        scope=mode,
                        phase=phase,
                        layer=layer,
                        tasks=int((m[:, 0] > 0).sum()),
                        exclusive=len(hy),
                        higher=sum(hy),
                        lower=len(hy) - sum(hy),
                        r=r[j, layer],
                        **interval(draws[:, j, layer]),
                        top_share=float((winner == layer).mean()),
                        delta11=r[j, layer] - r[j, 11],
                        delta_lo=delta["lo"],
                        delta_hi=delta["hi"],
                    )
                )
                for head in range(32):
                    heads.append(
                        dict(split=split, scope=mode, phase=phase, layer=layer, head=head, r=hr[j, layer, head])
                    )
        print(
            split,
            mode,
            "n",
            len(hy),
            "late winner",
            int(np.nanargmax(r[1])),
            "selected",
            selected,
            np.round(r[:, selected], 3),
            "L11",
            np.round(r[:, 11], 3),
        )
    name = "aligned-" if corrected else ""
    table(root / stage / (name + "correlations.csv"), rows)
    table(root / stage / (name + "heads.csv"), heads)
    print("usable", usable, "of", len(cases))


if __name__ == "__main__":
    analyse(Path(sys.argv[1]), *sys.argv[2:])
