"""Bounded NumPy chunks with explicit coordinates and a commit-last manifest."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np


def write_chunk(folder, name, start, array):
    dest = folder / f"{name}-{start:06d}.npy"
    with dest.with_suffix(".tmp").open("xb") as f:
        np.save(f, array, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    if dest.exists():
        raise FileExistsError(dest)
    dest.with_suffix(".tmp").rename(dest)
    return {
        "file": dest.name,
        "start": start,
        "stop": start + len(array),
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }


def commit_manifest(folder, manifest, persist):
    # Flush the mounted filesystem before the final marker. The controller must also
    # verify persisted checksums through the independent provider volume reader.
    persist()
    tmp = Path(folder) / "manifest.tmp"
    final = Path(folder) / "manifest.json"
    if final.exists():
        raise FileExistsError(final)
    with tmp.open("x") as f:
        json.dump(manifest, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(final)
    persist()
