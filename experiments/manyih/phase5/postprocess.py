"""Validate an archived layer-11 capture and compute per-head phase metrics on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def windows(generated_ids, close_id, specials, finish):
    if finish not in {"stop", "length"} or generated_ids.count(close_id) > 1:
        raise ValueError("Unsupported finish or ambiguous thinking boundary")
    close = generated_ids.index(close_id) if close_id in generated_ids else None
    content = [j for j, tok in enumerate(generated_ids) if tok not in specials]
    reasoning = [j for j in content if close is None or j < close]
    answer = [j for j in content if close is not None and j > close]
    return {
        "first_reasoning": reasoning[:32],
        "last_reasoning": reasoning[-32:] if close is not None else None,
        "first_answer": answer[:32] or None,
        "legacy": list(range(min(32, max(0, len(generated_ids) - 1)))),
    }


def load_tensor(folder, parts, shape, dtype):
    array = np.empty(shape, dtype=dtype)
    offset = 0
    for part in parts:
        path = folder / part["file"]
        if path.resolve().parent != folder.resolve() or part["start"] != offset:
            raise ValueError("Invalid tensor path or noncontiguous rows")
        if hashlib.sha256(path.read_bytes()).hexdigest() != part["sha256"]:
            raise ValueError("Chunk checksum mismatch")
        block = np.load(path, mmap_mode="r", allow_pickle=False)
        stop = offset + len(block)
        if block.dtype != dtype or block.shape[1:] != shape[1:] or stop != part["stop"] or stop > shape[0]:
            raise ValueError("Wrong capture shape, extent or dtype")
        array[offset:stop] = block
        offset = stop
    if offset != shape[0]:
        raise ValueError("Incomplete capture")
    return array


def f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def evaluate(folder):
    m = json.loads((folder / "manifest.json").read_bytes())
    if m["schema"] != 1 or m["status"] != "complete" or m["layer"] != 11:
        raise ValueError("Expected one complete layer-11 capture")
    ids = m["generated_ids"]
    p, g = len(m["prompt_ids"]), len(ids)
    h, kv, dim = m["q_heads"], m["kv_heads"], m["head_dim"]
    mapping = np.array(m["head_to_kv"])
    if not (0 < g <= 5000 and p and h % kv == 0 and np.array_equal(mapping, np.arange(h) // (h // kv))):
        raise ValueError("Invalid lengths or GQA mapping")
    if m["mask"] != "dense_causal_unpadded" or m["q_position_start"] != p or m["k_position_start"] != 0:
        raise ValueError("Unexpected query/key alignment")
    scale = float(m["scale"])
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError("Invalid attention scaling")
    parts = m["chunks"]
    q = load_tensor(folder, parts["q"], (g, h, dim), np.dtype("<u2"))
    k = load_tensor(folder, parts["k"], (p + g, kv, dim), np.dtype("<u2"))
    lse = load_tensor(folder, parts["lse"], (g, h), np.dtype("<f4"))
    if not np.isfinite(lse).all():
        raise ValueError("Nonfinite softmax denominator")
    positions = windows(ids, m["close_id"], set(m["special_ids"]), m["finish"])
    output = {"key": m["key"], "finish": m["finish"], "generated_tokens": g, "windows": {}}
    spans = {name: np.asarray(indices, dtype=int) for name, indices in m["spans"].items()}
    for indices in spans.values():
        if (
            indices.ndim != 1
            or indices.size == 0
            or indices.min() < 0
            or indices.max() >= p
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Invalid prompt span")
    for phase, pos in positions.items():
        item = {"available": bool(pos), "query_indices": pos, "count": len(pos) if pos else 0, "contrasts": []}
        output["windows"][phase] = item
        if not pos:
            continue
        means = {}
        for name, columns in spans.items():
            # The window is at most 32 rows; keys are only the selected span.
            dot = np.einsum("qhd,khd->qhk", f32(q[pos]), f32(k[columns])[:, mapping, :], optimize=False)
            probs = np.exp(dot * scale - lse[pos, :, None])
            if not np.isfinite(probs).all() or np.max(probs) > 1.001:
                raise ValueError("Invalid reconstructed probability")
            means[name] = probs.mean(axis=(0, 2), dtype=np.float64)
        for edge in m["conflicts"]:
            hi, lo = edge["active"], edge["suppressed"]
            item["contrasts"].append(
                {
                    **edge,
                    "active_density": means[hi].tolist(),
                    "suppressed_density": means[lo].tolist(),
                    "difference": (means[hi] - means[lo]).tolist(),
                }
            )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.rollout), allow_nan=False))


if __name__ == "__main__":
    main()
