"""MC Dropout mechanics and uncertainty metrics (random tensors only exercise the code paths)."""
import numpy as np
import torch

from src.models.unet import UNet
from src.uncertainty.mc_dropout import enable_mc_dropout, mc_predict
from src.uncertainty.metrics import (ErrorModel, correlations, fit_scale, interval_coverage, reliability_bins,
                                     reliability_classes, risk_coverage, sparsification)


def _net():
    torch.manual_seed(0)
    m = UNet(base=8, dropout=0.3)
    torch.nn.init.normal_(m.head.weight, std=0.05)
    return m


def test_mc_dropout_bn_frozen_and_dropout_active():
    m = _net()
    n = enable_mc_dropout(m)
    assert n == 5
    assert all(not l.training for l in m.modules() if isinstance(l, torch.nn.BatchNorm2d))
    assert all(l.training for l in m.modules() if isinstance(l, torch.nn.Dropout2d))


def test_mc_predict_shapes_determinism_and_spread():
    m = _net()
    x = torch.rand(3, 40, 40)                     # not a multiple of 16: padded and cropped back
    mean, std, s = mc_predict(m, x, passes=6, seed=1, return_samples=True)
    assert mean.shape == (3, 40, 40) and std.shape == (3, 40, 40) and s.shape == (6, 3, 40, 40)
    assert torch.allclose(mean, s.mean(0), atol=1e-6)
    assert torch.allclose(std, s.std(0, unbiased=False), atol=1e-5)
    assert float(std.mean()) > 0
    m2, s2 = mc_predict(m, x, passes=6, seed=1)
    assert torch.equal(mean, m2) and torch.equal(std, s2)
    assert not m.training and all(not l.training for l in m.modules())   # left in eval mode


def test_sparsification_perfect_and_random():
    r = np.random.default_rng(0)
    err = r.random(5000)
    perfect = sparsification(err, err)
    assert abs(perfect["ause"]) < 1e-9 and perfect["aurg"] > 0
    rnd = sparsification(err, r.random(5000))
    assert rnd["ause"] > 0.1 and abs(rnd["aurg"]) < 0.05
    assert np.isclose(perfect["uncertainty"][0], 1.0)
    c = correlations(err, err + 0.01 * r.random(5000))
    assert c["spearman"] > 0.99
    rc = risk_coverage(err, err)
    assert rc["0.50"] < rc["1.00"]


def test_calibration_and_coverage():
    r = np.random.default_rng(1)
    sig = r.uniform(0.01, 0.1, 200000)
    resid = r.normal(0, 2.0 * sig)                # true std is 2x the predicted one
    s = fit_scale(resid, sig)
    assert abs(s - 2.0) < 0.02
    cov_raw = interval_coverage(resid, sig, 1.0)
    cov_cal = interval_coverage(resid, sig, s)
    assert cov_raw["0.90"] < 0.7 and abs(cov_cal["0.90"] - 0.90) < 0.01
    rb = reliability_bins(resid, sig, s)
    assert rb["uce"] < 0.003 and len(rb["pred_sigma"]) == 10


def test_error_model_and_classes():
    sig = np.linspace(0, 1, 100)
    err = 0.1 * sig
    em = ErrorModel().fit(sig, err)
    assert np.allclose(em.predict(np.array([0.5])), 0.05, atol=1e-3)
    em2 = ErrorModel.from_state(em.state())
    assert np.allclose(em2.predict(sig), em.predict(sig))
    cls = reliability_classes(np.array([0.01, 0.05, 0.2]), 0.03, 0.1)
    assert cls.tolist() == [0, 1, 2]
