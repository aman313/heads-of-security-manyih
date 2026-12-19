"""Compare reloaded state with native probes and sampled full-causal CPU denominators."""

import argparse
import json
from pathlib import Path

import numpy as np

from .postprocess import evaluate, f32, load_tensor


def validate(folder):
    m = json.loads((folder / "manifest.json").read_bytes())
    metrics = evaluate(folder)
    p, g = len(m["prompt_ids"]), len(m["generated_ids"])
    h, kv, d = m["q_heads"], m["kv_heads"], m["head_dim"]
    chunks = m["chunks"]
    q = load_tensor(folder, chunks["q"], (g, h, d), np.dtype("<u2"))
    k = load_tensor(folder, chunks["k"], (p + g, kv, d), np.dtype("<u2"))
    lse = load_tensor(folder, chunks["lse"], (g, h), np.dtype("<f4"))
    probe = load_tensor(folder, chunks["probe"], (g, h), np.dtype("<f4"))
    pos = m["probe_key_position"]
    if not 0 <= pos < p:
        raise ValueError("Probe key must be in prompt")
    mapping = m["head_to_kv"]
    max_probe = 0.0
    for i in range(0, g, 128):
        scores = np.einsum("qhd,hd->qh", f32(q[i : i + 128]), f32(k[pos])[mapping]) * m["scale"]
        max_probe = max(max_probe, float(np.max(np.abs(np.exp(scores - lse[i : i + 128]) - probe[i : i + 128]))))
    # Use independent float64 dot products and every visible key for a small fixed set of
    # query positions. This includes the first, last and an interior position even on a cap.
    max_z = 0.0
    checks = sorted({0, min(g - 1, 31), g // 2, g - 1})
    for j in checks:
        keys = f32(k[: p + j + 1]).astype(np.float64)
        query = f32(q[j]).astype(np.float64)
        for head, kv_head in enumerate(mapping):
            scores = np.einsum("kd,d->k", keys[:, kv_head], query[head]) * m["scale"]
            max_z = max(max_z, abs(float(np.logaddexp.reduce(scores)) - lse[j, head]))
    if not np.isfinite([max_z, max_probe]).all() or max_z > 0.025 or max_probe > 2e-4:
        raise ValueError(f"Runtime reconstruction failed: LSE {max_z}, probe {max_probe}")
    legacy_errors = []
    if m.get("legacy_native"):
        for pair in metrics["windows"]["legacy"]["contrasts"]:
            for side in ("active", "suppressed"):
                expected = m["legacy_native"][pair[side]]
                legacy_errors.append(np.max(np.abs(np.asarray(expected) - pair[side + "_density"])))
        if legacy_errors and max(legacy_errors) > 2e-4:
            raise ValueError("Legacy 32-query span parity failed")
    overlap = m.get("terminal_replay_overlap")
    replay_pass = bool(
        overlap
        and np.isfinite(list(overlap.values())).all()
        and max(overlap["k_relative_l2"], overlap["q_relative_l2"]) <= 0.02
        and overlap["lse_max_abs"] <= 0.10
    )
    return {
        "replay_overlap_pass": replay_pass if overlap else None,
        "runtime_parity_pass": bool(m.get("replay_generated_query_count", 0) == 0 or replay_pass),
        "max_legacy_span_abs_error": float(max(legacy_errors)) if legacy_errors else None,
        "key": m["key"],
        "max_native_probe_abs_error": max_probe,
        "max_dense_lse_abs_error": float(max_z),
        "dense_query_indices": checks,
        "metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", type=Path)
    print(json.dumps(validate(parser.parse_args().rollout), allow_nan=False))
