"""Phase 4 tests: EDA helper statistics and saved-summary consistency."""
import json

import numpy as np
import pytest

from src.visualization.eda import hist_stats, luma
from tests.conftest import ROOT


def test_hist_stats_matches_numpy():
    rng = np.random.default_rng(0)
    v = rng.integers(0, 256, 10000)
    s = hist_stats(np.bincount(v, minlength=256))
    assert s["mean"] == pytest.approx(v.mean())
    assert s["std"] == pytest.approx(v.std())
    assert s["median"] == int(np.median(v)) or abs(s["median"] - np.median(v)) <= 1


def test_luma_weights():
    px = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], np.uint8)
    assert luma(px).ravel().tolist() == pytest.approx([0.299 * 255, 0.587 * 255, 0.114 * 255], rel=1e-5)


def test_saved_summary_consistent_with_manifest():
    p = ROOT / "results" / "eda" / "eda_summary.json"
    if not p.exists():
        pytest.skip("run scripts/run_eda.py first")
    s = json.loads(p.read_text())
    assert s["n_images"] == {"RICE1": 500, "RICE2": 736}
    assert sum(s["cloud"]["severity_groups"].values()) == 736
    assert 0 <= s["cloud"]["coverage_mean"] <= 1
