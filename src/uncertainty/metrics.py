"""Quality of pixel-wise uncertainty: does a larger sigma mean a larger error?

Inputs are flat arrays over (sub-sampled) test pixels:
  err   : |prediction - target| (per pixel, mean over channels)  -> ranking metrics
  sigma : predicted std (per pixel, mean over channels)
  resid : prediction - target per channel element, with sig per channel element -> interval coverage

Metrics
  Spearman / Pearson correlation between sigma and err.
  Sparsification (Ilg et al., 2018): remove the fraction f of pixels with the highest uncertainty and
    report the mean error of the rest; the oracle removes by true error. AUSE = area between the two
    curves (0 = perfect ranking). Curves are normalised by the full-set error.
  Risk-coverage: mean error of the most confident fraction c of pixels (c = 1 - f).
  Calibration: a single scale s > 0 is fitted on VALIDATION so that s*sigma matches the observed RMSE
    (sigma is MC-Dropout spread, which is not a calibrated std). Interval coverage of
    mu +/- z * s * sigma is then reported on test for nominal 50/80/90/95 %.
  Reliability diagram: pixels binned by sigma quantiles; RMSE per bin vs mean (scaled) sigma.
  Error model for reliability maps: isotonic regression sigma -> expected |error| fitted on validation.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import ndtri

FRACTIONS = np.linspace(0, 0.99, 100)
NOMINAL = (0.5, 0.8, 0.9, 0.95)


def correlations(err: np.ndarray, sigma: np.ndarray) -> dict:
    return {"spearman": float(stats.spearmanr(sigma, err).statistic), "pearson": float(stats.pearsonr(sigma, err).statistic)}


def sparsification(err: np.ndarray, sigma: np.ndarray, fractions: np.ndarray = FRACTIONS) -> dict:
    n = len(err)
    base = float(err.mean())
    by_unc = err[np.argsort(-sigma, kind="stable")]
    by_err = np.sort(err)[::-1]
    cs_u = np.cumsum(by_unc[::-1])[::-1]          # cs_u[k] = sum of errors after removing the k most uncertain
    cs_o = np.cumsum(by_err[::-1])[::-1]
    curve_u, curve_o = [], []
    for f in fractions:
        k = int(np.floor(f * n))
        k = min(k, n - 1)
        curve_u.append(cs_u[k] / (n - k)); curve_o.append(cs_o[k] / (n - k))
    curve_u, curve_o = np.array(curve_u) / base, np.array(curve_o) / base
    rand = np.ones_like(curve_u)
    return {"fractions": fractions, "uncertainty": curve_u, "oracle": curve_o,
            "ause": float(np.trapezoid(curve_u - curve_o, fractions)),
            "aurg": float(np.trapezoid(rand - curve_u, fractions)),   # area under random gain (> 0 = better than random)
            "mean_error": base}


def risk_coverage(err: np.ndarray, sigma: np.ndarray, coverages=(0.5, 0.7, 0.8, 0.9, 1.0)) -> dict:
    order = np.argsort(sigma, kind="stable")
    e = err[order]
    return {f"{c:.2f}": float(e[: max(1, int(round(c * len(e))))].mean()) for c in coverages}


def fit_scale(resid: np.ndarray, sig: np.ndarray, eps: float = 1e-6) -> float:
    """s minimising the Gaussian NLL of resid ~ N(0, (s*sig)^2): s^2 = mean(resid^2 / sig^2)."""
    sg = np.maximum(sig, eps)
    return float(np.sqrt(np.mean((resid / sg) ** 2)))


def interval_coverage(resid: np.ndarray, sig: np.ndarray, scale: float = 1.0, nominal=NOMINAL, eps: float = 1e-6) -> dict:
    sg = np.maximum(sig * scale, eps)
    z = np.abs(resid) / sg
    return {f"{p:.2f}": float((z <= ndtri(0.5 + p / 2)).mean()) for p in nominal}


def reliability_bins(resid: np.ndarray, sig: np.ndarray, scale: float = 1.0, n_bins: int = 10) -> dict:
    s = sig * scale
    edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(edges) - 2)
    pred, obs, cnt = [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            pred.append(float(s[m].mean())); obs.append(float(np.sqrt((resid[m] ** 2).mean()))); cnt.append(int(m.sum()))
    pred, obs, cnt = np.array(pred), np.array(obs), np.array(cnt)
    ece = float(np.sum(cnt * np.abs(pred - obs)) / cnt.sum())     # expected calibration error in std units
    return {"pred_sigma": pred, "obs_rmse": obs, "count": cnt, "uce": ece}


class ErrorModel:
    """Monotone map sigma -> expected |error| (isotonic regression), fitted on validation pixels."""

    def __init__(self):
        from sklearn.isotonic import IsotonicRegression
        self.iso = IsotonicRegression(increasing=True, out_of_bounds="clip")

    def fit(self, sigma: np.ndarray, err: np.ndarray) -> "ErrorModel":
        self.iso.fit(sigma, err)
        return self

    def predict(self, sigma: np.ndarray) -> np.ndarray:
        return self.iso.predict(np.asarray(sigma).ravel()).reshape(np.shape(sigma))

    def state(self) -> dict:
        return {"x": self.iso.X_thresholds_.tolist(), "y": self.iso.y_thresholds_.tolist()}

    @staticmethod
    def from_state(st: dict) -> "ErrorModel":
        m = ErrorModel()
        m.iso.fit(np.array(st["x"]), np.array(st["y"]))
        return m


RELIABILITY = ("high", "medium", "low")


def reliability_classes(expected_err: np.ndarray, t_high: float, t_low: float) -> np.ndarray:
    """0 = high (expected error <= t_high), 1 = medium, 2 = low (> t_low)."""
    return np.where(expected_err <= t_high, 0, np.where(expected_err <= t_low, 1, 2)).astype(np.uint8)
