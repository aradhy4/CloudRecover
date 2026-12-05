"""Patch extraction: deterministic tiles for evaluation, random crops for training."""
from __future__ import annotations

import numpy as np


def tile_origins(h: int, w: int, size: int, stride: int | None = None) -> list[tuple[int, int]]:
    """Top-left corners of a regular grid of size x size tiles covering the image.

    The last row/column is shifted back so it ends exactly at the border (no padding).
    """
    stride = stride or size
    if h < size or w < size:
        raise ValueError(f"image {h}x{w} smaller than patch {size}")
    ys = list(range(0, h - size + 1, stride))
    xs = list(range(0, w - size + 1, stride))
    if ys[-1] != h - size:
        ys.append(h - size)
    if xs[-1] != w - size:
        xs.append(w - size)
    return [(y, x) for y in ys for x in xs]


def random_origin(h: int, w: int, size: int, rng: np.random.Generator) -> tuple[int, int]:
    return int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))
