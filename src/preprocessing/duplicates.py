"""Exact and near-duplicate detection (MD5 and 16x16 difference hash)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


def md5_file(path: str | Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def dhash_bits(arr: np.ndarray, size: int = 16) -> np.ndarray:
    """256-bit difference hash of an image array, as a uint8 0/1 vector."""
    g = Image.fromarray(arr).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten().astype(np.uint8)


def near_duplicate_pairs(keys: list, bits: np.ndarray, max_hamming: int = 6) -> list[tuple]:
    """All (key_i, key_j, distance) with Hamming distance <= max_hamming."""
    out = []
    for i in range(len(keys)):
        d = (bits[i + 1:] != bits[i]).sum(1)
        for j in np.nonzero(d <= max_hamming)[0]:
            out.append((keys[i], keys[i + 1 + j], int(d[j])))
    return out
