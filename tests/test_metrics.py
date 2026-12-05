"""Metric correctness against independent formulas."""
import numpy as np
import pytest
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.evaluation.metrics import MetricAccumulator, image_metrics, psnr_from_mse


def _pair(seed=0):
    r = np.random.default_rng(seed)
    t = r.random((3, 64, 64))
    p = np.clip(t + r.normal(0, 0.05, t.shape), 0, 1)
    return p, t


def test_whole_image_against_skimage():
    p, t = _pair()
    m = image_metrics(p, t)
    assert np.isclose(m["whole_mae"], np.abs(p - t).mean())
    assert np.isclose(m["whole_rmse"], np.sqrt(((p - t) ** 2).mean()))
    assert np.isclose(m["whole_psnr"], peak_signal_noise_ratio(t, p, data_range=1))
    ref = structural_similarity(t, p, data_range=1, channel_axis=0, gaussian_weights=True, sigma=1.5,
                                use_sample_covariance=False)
    assert np.isclose(m["whole_ssim"], ref, atol=1e-6)
    ss_tot = sum(((t[c] - t[c].mean()) ** 2).sum() for c in range(3))
    assert np.isclose(m["whole_r2"], 1 - ((p - t) ** 2).sum() / ss_tot)
    assert np.isnan(m["cloud_mae"]) and m["cloud_n"] == 0


def test_regions_partition_and_identity():
    p, t = _pair(1)
    mask = np.zeros((64, 64)); mask[:, :20] = 1
    m = image_metrics(p, t, mask)
    n_c, n_k = m["cloud_n"], m["clear_n"]
    assert n_c + n_k == 64 * 64
    assert np.isclose((m["cloud_mse"] * n_c + m["clear_mse"] * n_k) / (n_c + n_k), m["whole_mse"])
    assert np.isclose(m["cloud_mae"], np.abs(p - t)[:, :, :20].mean())
    perfect = image_metrics(t, t, mask)
    assert perfect["whole_mae"] == 0 and perfect["whole_psnr"] == float("inf")
    assert np.isclose(perfect["whole_ssim"], 1) and np.isclose(perfect["whole_r2"], 1)


def test_channel_last_and_mismatch():
    p, t = _pair(2)
    a = image_metrics(p, t)["whole_mae"]
    b = image_metrics(np.moveaxis(p, 0, -1), np.moveaxis(t, 0, -1), channel_axis=-1)["whole_mae"]
    assert np.isclose(a, b)
    with pytest.raises(ValueError):
        image_metrics(p, t[:, :32])


def test_accumulator_pooled_and_groups():
    acc = MetricAccumulator()
    for s in range(4):
        p, t = _pair(s)
        acc.add(p, t, None, uid=s, dataset="A" if s < 2 else "B")
    s = acc.summary("dataset")
    assert set(s.dataset) == {"A", "B"} and set(s.region) == {"whole"}
    allp = np.stack([_pair(i)[0] for i in range(4)]); allt = np.stack([_pair(i)[1] for i in range(4)])
    tot = acc.summary()
    assert np.isclose(tot.pooled_mae[0], np.abs(allp - allt).mean())
    tt = np.moveaxis(allt, 1, 0).reshape(3, -1)
    r2 = 1 - ((allp - allt) ** 2).sum() / ((tt - tt.mean(1, keepdims=True)) ** 2).sum()
    assert np.isclose(tot.pooled_r2[0], r2)
    assert len(acc.per_image()) == 4
    assert np.isclose(psnr_from_mse(0.01), 20.0)
