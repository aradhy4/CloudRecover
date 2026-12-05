"""RICE-I / RICE-II file discovery and loading.

Layout (verified in Phase 1):
  RICE1/cloud/<id>.png, RICE1/label/<id>.png                (512x512 RGB uint8, no masks)
  RICE2/cloud/<id>.png, RICE2/label/<id>.png, RICE2/mask/<id>.png
RICE-II masks are colour coded: black = clear, white = thick cloud,
blue-only or yellow (R+G) = thin / semi-transparent cloud.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

COVERAGE_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001]
COVERAGE_LABELS = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]

# mask class codes
CLEAR, THIN, THICK = 0, 1, 2


def _ids(folder: Path) -> dict[int, Path]:
    return {int(p.stem): p for p in folder.glob("*.png") if p.stem.isdigit()}


def scan_rice(root: str | Path, name: str) -> pd.DataFrame:
    """One row per sample id present in cloud/ and label/ (and mask/ if that folder exists)."""
    root = Path(root)
    cloud, label = _ids(root / "cloud"), _ids(root / "label")
    has_mask_dir = (root / "mask").is_dir()
    mask = _ids(root / "mask") if has_mask_dir else {}
    ids = sorted(set(cloud) | set(label) | set(mask))
    rows = []
    for i in ids:
        rows.append({
            "dataset": name, "sample_id": i, "uid": f"{name}_{i}",
            "cloudy_path": str(cloud[i]) if i in cloud else None,
            "clear_path": str(label[i]) if i in label else None,
            "mask_path": str(mask[i]) if i in mask else None,
            "has_mask": i in mask,
            "missing": (i not in cloud) or (i not in label) or (has_mask_dir and i not in mask),
        })
    return pd.DataFrame(rows)


def load_rgb_uint8(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def to_float(arr_u8: np.ndarray) -> np.ndarray:
    """uint8 [0,255] -> float32 [0,1]. The only intensity normalisation used for RICE."""
    return arr_u8.astype(np.float32) / 255.0


def mask_classes(mask_u8: np.ndarray) -> np.ndarray:
    """Colour-coded RICE-II mask -> uint8 class map (CLEAR / THIN / THICK)."""
    b = mask_u8 > 127
    if b.ndim == 2:
        b = np.repeat(b[..., None], 3, -1)
    out = np.zeros(b.shape[:2], np.uint8)
    out[b.any(-1)] = THIN
    out[b.all(-1)] = THICK
    return out


def load_mask(path: str | Path) -> np.ndarray:
    """Binary cloud mask (thin or thick cloud = 1), float32 HxW."""
    return (mask_classes(load_rgb_uint8(path)) > 0).astype(np.float32)


def coverage_bin(frac: float) -> str:
    return COVERAGE_LABELS[int(np.digitize(frac, COVERAGE_BINS[1:-1]))]
