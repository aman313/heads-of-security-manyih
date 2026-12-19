"""Copy post-RoPE Q/K and kernel LSE from a pinned NNceptor Paged reader."""

import hashlib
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
        if replay:
            return self.finish_replay(reader, online_probe, idx, start, size, keys)
        if keys != self.p + self.n + 1 or size != 1:
            raise ValueError(f"Live query position mismatch: keys={keys}, size={size}, observed={self.n}, P={self.p}")
        self.append_row(reader, idx, start + size - 1, keys - 1, online_probe)

    def append_row(self, reader, idx, physical, logical, probe):
        self.append(
            host_bf16(reader.q[physical]),
            logical_keys(reader, idx, logical, logical + 1)[0],
            reader.exported[:, physical].detach().cpu().numpy().copy(),
            probe.detach().float().reshape(-1).cpu().numpy().copy(),
        )

    def restore(self):
        # Only use the already-durable prefix of the exact saved token stream.
        for name in self.parts:
            end = 0
            for f in sorted(self.folder.glob(name + "-*.npy")):
                first = int(f.stem.split("-")[-1])
                a = np.load(f, mmap_mode="r", allow_pickle=False)
                if first != end:
                    raise ValueError("Gap in retained chunks")
                end += len(a)
                self.parts[name].append(
                    dict(file=f.name, start=first, stop=end, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
                )

        def last(name):
            return np.load(self.folder / self.parts[name][-1]["file"], allow_pickle=False)[-1]

        self.n = self.parts["q"][-1]["stop"]
        if self.parts["k"][-1]["stop"] != self.p + self.n or any(
            self.parts[t][-1]["stop"] != self.n for t in ("probe", "lse")
        ):
            raise ValueError("Retained tensors do not cover the same prefix")
        self.previous = last("q"), last("k"), last("lse")

    def trim_unemitted(self, g):
        # Synchronous output reconciliation can find an engine look-ahead query after
        # a natural stop. Keep only coordinates corresponding to returned token IDs.
        for name, parts in self.parts.items():
            stop = g + self.p if name == "k" else g
            kept = []
            for part in parts:
                if part["stop"] <= stop:
                    kept.append(part)
                elif part["start"] < stop:
                    a = np.load(self.folder / part["file"], allow_pickle=False)
                    kept.append(write_chunk(self.folder, "kept-" + name, part["start"], a[: stop - part["start"]]))
            self.parts[name] = kept
        self.n = g
        self.previous = tuple(
            np.load(self.folder / self.parts[name][-1]["file"], allow_pickle=False)[-1] for name in ("q", "k", "lse")
        )

    def finish_replay(self, reader, online_probe, idx, start, size, keys):
        saved = json.loads((self.folder / "completion.json").read_bytes())
        g = len(saved["ids"])
        self.flush()
        extra = max(0, self.n - g)
        if extra:
            self.trim_unemitted(g)
        live_count = self.n
        info = dict(
            prompt=self.p, generated=g, live_count=live_count, replay_visible_keys=keys, replay_query_count=size
        )
        (self.folder / "replay-layout.json").write_text(json.dumps(info))
        first = keys - size
        if keys != self.p + g or self.n > g or first > self.p + self.n - 1:
            raise ValueError(f"Replay cannot align to saved IDs and retained rows: {info}")
        errors = None
        if self.previous is not None:
            logical = self.p + self.n - 1
            row = start + logical - first
            q0, k0, l0 = self.previous

            def relative(a, b):
                af = (a.astype(np.uint32) << 16).view(np.float32)
                bf = (b.astype(np.uint32) << 16).view(np.float32)
                return float(np.linalg.norm(af - bf) / max(np.linalg.norm(af), 1e-12))

            errors = dict(
                q_relative_l2=relative(q0, host_bf16(reader.q[row])),
                k_relative_l2=relative(k0, logical_keys(reader, idx, logical, logical + 1)[0]),
                lse_max_abs=float(np.max(np.abs(l0 - reader.exported[:, row].detach().cpu().numpy()))),
            )
        # A replay is a separate computational path. Preserve evidence before
        # classifying parity; a failed overlap must never be promoted to exact live data.
        for j in range(self.n, g):
            logical = self.p + j
            physical = start + logical - first
            if logical == keys - 1:
                probe = online_probe
            else:
                _, _, _, _, heads, rows, cols = reader._axes({"query": logical - first, "key": 0})
                probe = torch.exp(
                    reader._scores(idx, start, size, keys, heads, rows, cols)
                    - reader._lse(start, heads, rows).unsqueeze(-1)
                )
            self.append_row(reader, idx, physical, logical, probe)
        self.flush()
        receipt = dict(
            chunks=self.parts,
            generated_rows=self.n,
            discarded_unemitted_queries=extra,
            scale=self.scale,
            live_generated_query_count=live_count,
            replay_generated_query_count=g - live_count,
            terminal_replay_overlap=errors,
            probe_key_position=0,
            legacy_native={name: np.mean(values, axis=0).tolist() for name, values in self.legacy_native.items()},
        )
        f = self.folder / "capture-receipt.tmp"
        f.write_text(json.dumps(receipt, allow_nan=False))
        f.rename(self.folder / "capture-receipt.json")


_CURRENT = None


def observe(reader, online_probe, control):
    global _CURRENT
    config = json.loads(Path(control).read_bytes())
    path = Path(config["folder"])
    if _CURRENT is None or _CURRENT.folder != path:
        _CURRENT = Capture(path, config["prompt_length"])
        if config["replay"]:
            _CURRENT.restore()
    if not config["replay"] and _CURRENT.parts["k"] and _CURRENT.n < 32:
        for name, columns in config["span_columns"].items():
            idx, start, size, keys, heads, rows, cols = reader._axes({"query": -1, "key": columns})
            scores = reader._scores(idx, start, size, keys, heads, rows, cols)
            native = torch.exp(scores - reader._lse(start, heads, rows).unsqueeze(-1)).mean(dim=-1)
            _CURRENT.legacy_native.setdefault(name, []).append(native.reshape(-1).detach().cpu().numpy())
    _CURRENT.inspect(reader, online_probe, replay=config["replay"])
