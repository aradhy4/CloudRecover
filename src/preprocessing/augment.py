"""Paired geometric augmentation of real images (training split only).

Only flips and 90-degree rotations: they keep pixel values unchanged and are applied
identically to every array of a sample (cloudy, clear, mask, SAR ...).
No synthetic clouds or overlays are ever produced.
"""
from __future__ import annotations

import numpy as np


def sample_transform(rng: np.random.Generator) -> tuple[bool, bool, int]:
    return bool(rng.random() < 0.5), bool(rng.random() < 0.5), int(rng.integers(0, 4))


def apply_transform(arr: np.ndarray, t: tuple[bool, bool, int]) -> np.ndarray:
    """arr is HxW or HxWxC."""
    hflip, vflip, k = t
    if hflip:
        arr = arr[:, ::-1]
    if vflip:
        arr = arr[::-1]
    if k:
        arr = np.rot90(arr, k, axes=(0, 1))
    return np.ascontiguousarray(arr)


def paired_augment(arrays: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    t = sample_transform(rng)
    return [apply_transform(a, t) if a is not None else None for a in arrays]
