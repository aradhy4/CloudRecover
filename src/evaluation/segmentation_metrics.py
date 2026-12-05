"""Pixel-level cloud segmentation metrics, exact at 1/1000 probability resolution.

Probabilities are binned into N_BINS histograms per true class over the whole test set, so ROC / PR
curves and AUCs cover every test pixel (tens of millions) without storing them. Threshold metrics
(accuracy, precision, recall, F1 = Dice, IoU, confusion matrix) are pooled over all pixels; per-image
IoU / Dice are kept separately.
"""
from __future__ import annotations

import numpy as np

N_BINS = 1000


class SegAccumulator:
    def __init__(self, n_bins: int = N_BINS):
        self.n_bins = n_bins
        self.pos = np.zeros(n_bins, np.int64)   # histogram of probabilities for cloud pixels
        self.neg = np.zeros(n_bins, np.int64)   # ... for clear pixels

    def add(self, prob: np.ndarray, target: np.ndarray) -> None:
        b = np.clip((np.asarray(prob).ravel() * self.n_bins).astype(np.int64), 0, self.n_bins - 1)
        t = np.asarray(target).ravel() > 0.5
        self.pos += np.bincount(b[t], minlength=self.n_bins)
        self.neg += np.bincount(b[~t], minlength=self.n_bins)

    def confusion(self, thr: float = 0.5) -> dict:
        k = int(round(thr * self.n_bins))            # predicted cloud <=> bin >= k  <=> prob >= thr
        tp, fn = int(self.pos[k:].sum()), int(self.pos[:k].sum())
        fp, tn = int(self.neg[k:].sum()), int(self.neg[:k].sum())
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}

    def threshold_metrics(self, thr: float = 0.5) -> dict:
        c = self.confusion(thr)
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        n = tp + fp + fn + tn
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
        return {"threshold": thr, "accuracy": (tp + tn) / n, "precision": prec, "recall": rec,
                "f1": f1, "dice": f1, "iou": tp / (tp + fp + fn) if (tp + fp + fn) else np.nan,
                "specificity": tn / (tn + fp) if tn + fp else np.nan, **c}

    def roc(self) -> tuple[np.ndarray, np.ndarray]:
        """FPR, TPR for thresholds at every bin edge (descending)."""
        tp = np.concatenate([[0], np.cumsum(self.pos[::-1])])
        fp = np.concatenate([[0], np.cumsum(self.neg[::-1])])
        return fp / max(self.neg.sum(), 1), tp / max(self.pos.sum(), 1)

    def roc_auc(self) -> float:
        fpr, tpr = self.roc()
        return float(np.trapezoid(tpr, fpr))

    def pr(self) -> tuple[np.ndarray, np.ndarray]:
        """Recall, precision at every bin edge (descending thresholds), excluding the empty prediction."""
        tp = np.cumsum(self.pos[::-1]).astype(float)
        fp = np.cumsum(self.neg[::-1]).astype(float)
        keep = (tp + fp) > 0
        return tp[keep] / max(self.pos.sum(), 1), tp[keep] / (tp + fp)[keep]

    def average_precision(self) -> float:
        rec, prec = self.pr()
        r = np.concatenate([[0], rec])
        return float(np.sum((r[1:] - r[:-1]) * prec))

    def best_threshold(self, metric: str = "f1") -> float:
        grid = np.arange(1, self.n_bins) / self.n_bins
        vals = [self.threshold_metrics(t)[metric] for t in grid]
        return float(grid[int(np.nanargmax(vals))])


def image_iou_dice(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Per-image IoU / Dice of binary maps; NaN when both are empty (nothing to segment)."""
    p, t = np.asarray(pred) > 0.5, np.asarray(target) > 0.5
    inter, union, s = (p & t).sum(), (p | t).sum(), p.sum() + t.sum()
    if union == 0:
        return np.nan, np.nan
    return float(inter / union), float(2 * inter / s)
