"""Validation checks for paired imagery: readability, pairing, dimensions, channels, NaN/Inf, alignment."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from PIL import Image


def check_readable(path: str) -> str:
    """Empty string if the file opens and decodes fully, otherwise the error message."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
        return ""
    except Exception as e:  # noqa: BLE001
        return repr(e)


def estimate_shift(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> tuple[float, float, float]:
    """Sub-pixel translation between two RGB images by phase correlation on gradient magnitude.

    Gradients make the estimate robust to the brightness change caused by cloud.
    `valid` (HxW bool) restricts the comparison to cloud-free pixels when a mask exists.
    Returns (dx, dy, response).
    """
    def grad(x):
        g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        m = np.sqrt(gx ** 2 + gy ** 2)
        if valid is not None:
            m = m * valid
        return m

    win = cv2.createHanningWindow(a.shape[1::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(grad(a), grad(b), win)
    return float(dx), float(dy), float(resp)


def texture(rgb: np.ndarray) -> float:
    """Standard deviation of the Laplacian of the grey image: low values = featureless scenes."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(cv2.Laplacian(g, cv2.CV_32F).std())


def alignment_status(shift_px: float, response: float, tex: float, shift_tol: float = 1.0,
                     min_response: float = 0.1, min_texture: float = 3.0) -> str:
    """aligned | unverifiable (too little texture / weak correlation peak) | suspect."""
    if not np.isfinite(shift_px):
        return "unverifiable"
    if shift_px <= shift_tol:
        return "aligned"
    if response < min_response or tex < min_texture:
        return "unverifiable"
    return "suspect"


def validate_pairs(df: pd.DataFrame, load_fn, mask_fn) -> pd.DataFrame:
    """Adds readability, dimension, channel, finiteness and alignment columns to a manifest."""
    recs = []
    for r in df.itertuples():
        rec = {"uid": r.uid, "error": "", "dims_match": None, "channels_ok": None, "finite": None,
               "shift_dx": np.nan, "shift_dy": np.nan, "shift_resp": np.nan,
               "cloud_fraction": np.nan, "thin_fraction": np.nan, "thick_fraction": np.nan}
        paths = [p for p in (r.cloudy_path, r.clear_path, r.mask_path) if p]
        errs = [e for e in (check_readable(p) for p in paths) if e]
        if r.missing or errs:
            rec["error"] = "missing file" if r.missing else "; ".join(errs)
            recs.append(rec)
            continue
        c, l = load_fn(r.cloudy_path), load_fn(r.clear_path)
        m = load_fn(r.mask_path) if r.mask_path else None
        rec["dims_match"] = c.shape[:2] == l.shape[:2] and (m is None or m.shape[:2] == c.shape[:2])
        rec["channels_ok"] = c.ndim == 3 and c.shape[2] == 3 and l.ndim == 3 and l.shape[2] == 3
        rec["finite"] = bool(np.isfinite(c).all() and np.isfinite(l).all())
        rec["height"], rec["width"] = c.shape[:2]
        valid = None
        if m is not None:
            cls = mask_fn(m)
            rec["cloud_fraction"] = float((cls > 0).mean())
            rec["thin_fraction"] = float((cls == 1).mean())
            rec["thick_fraction"] = float((cls == 2).mean())
            clear = cls == 0
            valid = clear.astype(np.float32) if clear.mean() > 0.05 else None
        if rec["dims_match"]:
            rec["shift_dx"], rec["shift_dy"], rec["shift_resp"] = estimate_shift(c, l, valid)
        rec["texture"] = texture(l)
        recs.append(rec)
    return df.merge(pd.DataFrame(recs), on="uid")
