"""Reconstruction metrics for whole image, cloud pixels and clear pixels.

Images are float arrays in [0, 1] with shape (C, H, W) or (H, W, C) (set channel_axis).
The cloud / clear regions need a real mask (RICE-II); without one, only whole-image metrics exist
and region entries are NaN (never estimated).

Per image : MAE, MSE, RMSE, PSNR (data_range 1), SSIM (mean of the SSIM map over the region, 5 px border excluded as in skimage), R^2.
Dataset   : mean of the per-image values, plus pooled MAE / RMSE / R^2 from accumulated sums
            (pooled R^2 is stable where a flat image makes per-image R^2 meaningless).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

REGIONS = ("whole", "cloud", "clear")
METRICS = ("mae", "mse", "rmse", "psnr", "ssim", "r2")
SSIM_PAD = 5   # (11 - 1) // 2 for the Gaussian window with sigma 1.5


def _chw(x: np.ndarray, channel_axis: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        return x[None]
    return np.moveaxis(x, channel_axis, 0)


def psnr_from_mse(mse: float, data_range: float = 1.0) -> float:
    return float("inf") if mse <= 0 else float(10 * np.log10(data_range ** 2 / mse))


def ssim_map(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> np.ndarray:
    """(H, W) SSIM map averaged over channels; inputs (C, H, W)."""
    maps = [structural_similarity(t, p, data_range=data_range, full=True, gaussian_weights=True,
                                  sigma=1.5, use_sample_covariance=False)[1]
            for p, t in zip(pred, target)]
    return np.mean(maps, axis=0)


def image_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None,
                  channel_axis: int = 0, data_range: float = 1.0) -> dict:
    """Metrics for one image. mask: (H, W) with 1 = cloud, or None."""
    p, t = _chw(pred, channel_axis), _chw(target, channel_axis)
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {t.shape}")
    err = p - t
    smap = ssim_map(p, t, data_range)
    interior = np.zeros(p.shape[1:], bool)            # skimage convention: ignore the 5 px border
    interior[SSIM_PAD:-SSIM_PAD, SSIM_PAD:-SSIM_PAD] = True
    regions = {"whole": np.ones(p.shape[1:], bool)}
    if mask is not None:
        m = np.asarray(mask).reshape(p.shape[1:]) > 0.5
        regions["cloud"], regions["clear"] = m, ~m
    out, sums = {}, {}
    for name in REGIONS:
        sel = regions.get(name)
        if sel is None or not sel.any():
            for k in METRICS:
                out[f"{name}_{k}"] = np.nan
            out[f"{name}_n"] = 0
            sums[name] = None
            continue
        e, tt = err[:, sel], t[:, sel]
        mse = float((e ** 2).mean())
        ss_tot = float(((tt - tt.mean(axis=1, keepdims=True)) ** 2).sum())
        ss_res = float((e ** 2).sum())
        out.update({f"{name}_mae": float(np.abs(e).mean()), f"{name}_mse": mse, f"{name}_rmse": float(np.sqrt(mse)),
                    f"{name}_psnr": psnr_from_mse(mse, data_range), f"{name}_ssim": float(smap[sel & interior].mean()) if (sel & interior).any() else np.nan,
                    f"{name}_r2": (1 - ss_res / ss_tot) if ss_tot > 0 else np.nan, f"{name}_n": int(sel.sum())})
        sums[name] = {"abs": float(np.abs(e).sum()), "sq": ss_res, "n": e.size,
                      "t": tt.sum(axis=1), "t2": (tt ** 2).sum(axis=1), "npc": tt.shape[1]}
    out["_sums"] = sums
    return out


class MetricAccumulator:
    """Collect per-image metrics and pooled sums; summarise per group (e.g. dataset, coverage bin)."""

    def __init__(self):
        self.rows: list[dict] = []

    def add(self, pred, target, mask=None, channel_axis: int = 0, **meta) -> dict:
        m = image_metrics(pred, target, mask, channel_axis)
        self.rows.append({**meta, **m})
        return {k: v for k, v in m.items() if k != "_sums"}

    def per_image(self) -> pd.DataFrame:
        return pd.DataFrame([{k: v for k, v in r.items() if k != "_sums"} for r in self.rows])

    @staticmethod
    def _pooled(rows: list[dict], region: str) -> dict:
        s = [r["_sums"][region] for r in rows if r["_sums"].get(region)]
        if not s:
            return {"pooled_mae": np.nan, "pooled_rmse": np.nan, "pooled_r2": np.nan}
        n = sum(x["n"] for x in s)
        sq = sum(x["sq"] for x in s)
        npc = sum(x["npc"] for x in s)
        t = sum(x["t"] for x in s)
        t2 = sum(x["t2"] for x in s)
        ss_tot = float((t2 - t ** 2 / npc).sum())   # per-channel total variance over all pixels
        return {"pooled_mae": sum(x["abs"] for x in s) / n, "pooled_rmse": float(np.sqrt(sq / n)),
                "pooled_r2": 1 - sq / ss_tot if ss_tot > 0 else np.nan}

    def summary(self, by: str | list[str] | None = None) -> pd.DataFrame:
        by = [by] if isinstance(by, str) else (by or [])
        groups: dict[tuple, list[dict]] = {}
        for r in self.rows:
            groups.setdefault(tuple(r.get(b) for b in by), []).append(r)
        out = []
        for key, rows in groups.items():
            for region in REGIONS:
                vals = pd.DataFrame([{k: r[f"{region}_{k}"] for k in METRICS} for r in rows])
                if vals.isna().all().all():
                    continue
                rec = dict(zip(by, key))
                rec.update(region=region, images=int(vals.mae.notna().sum()))
                psnr = vals.psnr.replace(np.inf, np.nan)
                rec.update({k: float(vals[k].mean()) for k in METRICS if k != "psnr"})
                rec["psnr"] = float(psnr.mean())
                rec.update({f"{k}_std": float(vals[k].std()) for k in ("mae", "ssim")})
                rec["psnr_std"] = float(psnr.std())
                rec.update(self._pooled(rows, region))
                out.append(rec)
        return pd.DataFrame(out)
