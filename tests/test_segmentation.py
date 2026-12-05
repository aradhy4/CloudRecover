"""Segmentation metrics against scikit-learn on the same data."""
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, jaccard_score,
                             precision_score, recall_score, roc_auc_score)

from src.evaluation.segmentation_metrics import SegAccumulator, image_iou_dice


def _data(seed=0, n=20000):
    r = np.random.default_rng(seed)
    t = r.random(n) < 0.3
    p = np.clip(np.where(t, 0.65, 0.35) + r.normal(0, 0.2, n), 0, 0.9999)
    return np.round(p, 3) + 0.0004, t          # centre values inside 1/1000 bins -> exact comparison


def test_threshold_metrics_match_sklearn():
    p, t = _data()
    acc = SegAccumulator()
    acc.add(p[:7000], t[:7000]); acc.add(p[7000:], t[7000:])
    m = acc.threshold_metrics(0.5)
    yhat = p >= 0.5
    assert np.isclose(m["precision"], precision_score(t, yhat))
    assert np.isclose(m["recall"], recall_score(t, yhat))
    assert np.isclose(m["f1"], f1_score(t, yhat)) and m["dice"] == m["f1"]
    assert np.isclose(m["iou"], jaccard_score(t, yhat))
    tn, fp, fn, tp = confusion_matrix(t, yhat).ravel()
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (tp, fp, fn, tn)


def test_auc_and_ap_match_sklearn():
    p, t = _data(1)
    acc = SegAccumulator(); acc.add(p, t)
    assert abs(acc.roc_auc() - roc_auc_score(t, p)) < 2e-3
    assert abs(acc.average_precision() - average_precision_score(t, p)) < 5e-3
    fpr, tpr = acc.roc()
    assert fpr[0] == 0 and tpr[0] == 0 and np.isclose(fpr[-1], 1) and np.isclose(tpr[-1], 1)


def test_best_threshold_and_image_iou():
    p, t = _data(2)
    acc = SegAccumulator(); acc.add(p, t)
    b = acc.best_threshold("f1")
    assert acc.threshold_metrics(b)["f1"] >= acc.threshold_metrics(0.5)["f1"]
    a = np.zeros((4, 4)); a[:2] = 1
    b2 = np.zeros((4, 4)); b2[:1] = 1
    assert image_iou_dice(b2, a) == (0.5, 2 * 4 / 12)
    assert np.isnan(image_iou_dice(np.zeros((2, 2)), np.zeros((2, 2)))[0])
