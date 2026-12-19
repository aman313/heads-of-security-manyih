"""Copy post-RoPE Q/K and kernel LSE from a pinned NNceptor Paged reader."""

import json
from pathlib import Path

import numpy as np
import torch

from .storage import write_chunk


def host_bf16(x):
    if x.dtype != torch.bfloat16:
        raise ValueError("Capture requires native BF16 query and key tensors")
    return x.detach().contiguous().view(torch.uint16).cpu().numpy().copy()


def logical_keys(reader, request, first, stop):
    page = reader.cache.shape[1]
    positions = torch.arange(first, stop, device=reader.cache.device)
    pages = reader.block_table[request].index_select(0, positions // page).long()
    return host_bf16(reader.cache[pages, positions % page])


class Capture:
    def __init__(self, folder, prompt_length, chunk_size=128):
        self.folder = Path(folder)
        self.p = prompt_length
        self.chunk_size = chunk_size
        self.parts = {key: [] for key in ("q", "k", "lse", "probe")}
        self.buffer = []
        self.n = 0
        self.previous = None
        self.scale = None
        self.legacy_native = {}

    def append(self, q, k, lse, probe):
        self.buffer.append((q, k, lse, probe))
        self.previous = (q, k, lse)
        self.n += 1
        if len(self.buffer) >= self.chunk_size:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        start = self.n - len(self.buffer)
        for name, values in zip(self.parts, zip(*self.buffer)):
            pos = start + self.p if name == "k" else start
            self.parts[name].append(write_chunk(self.folder, name, pos, np.stack(values)))
        self.buffer.clear()

    def inspect(self, reader, online_probe, replay=False):
        idx, start, size = reader._request()
        keys = reader.used[idx]
        if len(reader.used) != 1 or not reader.causal or reader.exported.dtype != torch.float32:
            raise ValueError("Expected one unpadded causal request and FP32 kernel LSE")
        if self.scale is not None and self.scale != reader.scale:
            raise ValueError("Attention scale changed")
        self.scale = float(reader.scale)
        if not replay and self.n == 0 and not self.parts["k"]:
            if size != keys or keys != self.p:
                raise ValueError("Missing complete prompt prefill")
            for i in range(0, self.p, self.chunk_size):
                block = logical_keys(reader, idx, i, min(i + self.chunk_size, self.p))
                self.parts["k"].append(write_chunk(self.folder, "k", i, block))
            return
        if keys != self.p + self.n + 1 or (size != keys if replay else size != 1):
            raise ValueError("Missing, repeated or out-of-order generated query")
        last = start + size - 1
        errors = None
        if replay and self.previous is not None:
            # Compare the same logical position under live decode and full-prefix replay.
            q0, k0, l0 = self.previous
            rq = host_bf16(reader.q[last - 1])
            rk = logical_keys(reader, idx, keys - 2, keys - 1)[0]

            def relative(a, b):
                af = (a.astype(np.uint32) << 16).view(np.float32)
                bf = (b.astype(np.uint32) << 16).view(np.float32)
                return float(np.linalg.norm(af - bf) / max(np.linalg.norm(af), 1e-12))

            errors = {
                "q_relative_l2": relative(q0, rq),
                "k_relative_l2": relative(k0, rk),
                "lse_max_abs": float(np.max(np.abs(l0 - reader.exported[:, last - 1].detach().cpu().numpy()))),
            }
            if (
                not all(np.isfinite(list(errors.values())))
                or max(errors["q_relative_l2"], errors["k_relative_l2"]) > 0.02
                or errors["lse_max_abs"] > 0.10
            ):
                raise ValueError(f"Terminal replay overlap failed: {errors}")
        probe = online_probe.detach().float().reshape(-1).cpu().numpy().copy()
        if probe.size != reader.q.shape[1]:
            raise ValueError("Online probe must contain one probability per head")
        self.append(
            host_bf16(reader.q[last]),
            logical_keys(reader, idx, keys - 1, keys)[0],
            reader.exported[:, last].detach().cpu().numpy().copy(),
            probe,
        )
        if replay:
            self.flush()
            # Engine worker and parent process share a private volume mount.
            receipt = {
                "chunks": self.parts,
                "generated_rows": self.n,
                "scale": self.scale,
                "terminal_replay_overlap": errors,
                "legacy_native": {
                    name: np.mean(values, axis=0).tolist() for name, values in self.legacy_native.items()
                },
                "probe_key_position": 0,
            }
            f = self.folder / "capture-receipt.tmp"
            f.write_text(json.dumps(receipt, allow_nan=False))
            f.rename(self.folder / "capture-receipt.json")


_CURRENT = None


def observe(reader, online_probe, control):
    global _CURRENT
    config = json.loads(Path(control).read_bytes())
    path = Path(config["folder"])
    if _CURRENT is None or _CURRENT.folder != path:
        if config["replay"]:
            raise RuntimeError("Replay requires the same live engine worker")
        _CURRENT = Capture(path, config["prompt_length"])
    if not config["replay"] and _CURRENT.parts["k"] and _CURRENT.n < 32:
        for name, columns in config["span_columns"].items():
            idx, start, size, keys, heads, rows, cols = reader._axes({"query": -1, "key": columns})
            scores = reader._scores(idx, start, size, keys, heads, rows, cols)
            native = torch.exp(scores - reader._lse(start, heads, rows).unsqueeze(-1)).mean(dim=-1)
            _CURRENT.legacy_native.setdefault(name, []).append(native.reshape(-1).detach().cpu().numpy())
    _CURRENT.inspect(reader, online_probe, replay=config["replay"])
