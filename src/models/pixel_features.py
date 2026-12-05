"""Hand-crafted per-pixel features for the classical ML baselines (Random Forest, XGBoost).

All features are computed from the cloudy RGB input tile only (float32 HWC in [0, 1]), so the
baselines are deployable: no ground-truth mask or clear image is needed at prediction time.

Groups
  spectral   : R, G, B, luma, max, min, saturation
  haze prior : dark channel (min over RGB, then 15x15 min filter; He et al., 2009)
  context    : local mean / std of luma in 7, 15, 31 px windows; local mean RGB in a 31 px window
  edges      : Sobel gradient magnitude, |Laplacian| of luma
  position   : normalised x, y within the tile
  tile-level : tile mean R, G, B, tile luma std, tile 5th-percentile dark channel
Target: residual (clear - cloudy), so a model that predicts zero reproduces the input.
"""
from __future__ import annotations

import cv2
import numpy as np

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
WINDOWS = (7, 15, 31)

FEATURE_NAMES = (["r", "g", "b", "luma", "max", "min", "saturation", "dark_channel"]
                 + [f"luma_mean_{w}" for w in WINDOWS] + [f"luma_std_{w}" for w in WINDOWS]
                 + ["r_mean_31", "g_mean_31", "b_mean_31", "grad_mag", "abs_laplacian", "x", "y",
                    "tile_r", "tile_g", "tile_b", "tile_luma_std", "tile_dark_p5"])


def pixel_features(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) float in [0, 1] -> (H*W, F) float32, columns in FEATURE_NAMES order."""
    x = np.ascontiguousarray(rgb, dtype=np.float32)
    h, w, _ = x.shape
    luma = x @ LUMA
    mx, mn = x.max(2), x.min(2)
    sat = (mx - mn) / (mx + 1e-6)
    dark = cv2.erode(mn, np.ones((15, 15), np.uint8), borderType=cv2.BORDER_REFLECT)
    feats = [x[..., 0], x[..., 1], x[..., 2], luma, mx, mn, sat, dark]
    stds = []
    for k in WINDOWS:
        m = cv2.blur(luma, (k, k), borderType=cv2.BORDER_REFLECT)
        m2 = cv2.blur(luma * luma, (k, k), borderType=cv2.BORDER_REFLECT)
        feats.append(m)
        stds.append(np.sqrt(np.maximum(m2 - m * m, 0)))
    feats += stds
    rgb_mean = cv2.blur(x, (31, 31), borderType=cv2.BORDER_REFLECT)
    feats += [rgb_mean[..., 0], rgb_mean[..., 1], rgb_mean[..., 2]]
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    feats += [np.sqrt(gx * gx + gy * gy), np.abs(cv2.Laplacian(luma, cv2.CV_32F))]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    feats += [xx / max(w - 1, 1), yy / max(h - 1, 1)]
    tile = [x[..., 0].mean(), x[..., 1].mean(), x[..., 2].mean(), luma.std(), np.percentile(dark, 5)]
    feats += [np.full((h, w), v, np.float32) for v in tile]
    out = np.stack(feats, axis=-1).reshape(h * w, len(feats))
    assert out.shape[1] == len(FEATURE_NAMES)
    return out.astype(np.float32, copy=False)


def sample_pixels(h: int, w: int, n: int, rng: np.random.Generator, mask: np.ndarray | None = None) -> np.ndarray:
    """Flat pixel indices. With a real cloud mask, half are drawn from cloud and half from clear pixels
    (where both exist), so the rarer class is not swamped; otherwise uniform."""
    n = min(n, h * w)
    if mask is None:
        return rng.choice(h * w, size=n, replace=False)
    m = np.asarray(mask).reshape(-1) > 0.5
    cloud, clear = np.flatnonzero(m), np.flatnonzero(~m)
    if len(cloud) == 0 or len(clear) == 0:
        return rng.choice(h * w, size=n, replace=False)
    nc = min(n // 2, len(cloud))
    nk = min(n - nc, len(clear))
    return np.concatenate([rng.choice(cloud, nc, replace=False), rng.choice(clear, nk, replace=False)])
