"""Per-pixel feature extraction and sampling for the classical baselines."""
import numpy as np

from src.models.pixel_features import FEATURE_NAMES, pixel_features, sample_pixels


def test_feature_shape_and_values():
    r = np.random.default_rng(0)
    x = r.random((64, 48, 3)).astype(np.float32)
    F = pixel_features(x)
    assert F.shape == (64 * 48, len(FEATURE_NAMES)) and F.dtype == np.float32
    assert np.isfinite(F).all()
    names = list(FEATURE_NAMES)
    # first columns are the raw channels in row-major pixel order
    assert np.allclose(F[:, :3], x.reshape(-1, 3))
    assert np.allclose(F[:, names.index("min")], x.min(2).ravel())
    # dark channel <= min channel; coordinates span [0, 1]
    assert (F[:, names.index("dark_channel")] <= F[:, names.index("min")] + 1e-6).all()
    assert F[:, names.index("x")].min() == 0 and F[:, names.index("x")].max() == 1
    # tile-level features are constant
    assert np.ptp(F[:, names.index("tile_r")]) == 0


def test_constant_image_has_no_texture():
    F = pixel_features(np.full((32, 32, 3), 0.4, np.float32))
    names = list(FEATURE_NAMES)
    for k in ("luma_std_7", "luma_std_31", "grad_mag", "abs_laplacian", "saturation"):
        assert np.allclose(F[:, names.index(k)], 0, atol=1e-5), k


def test_balanced_sampling():
    rng = np.random.default_rng(0)
    mask = np.zeros((40, 40)); mask[:5] = 1          # 12.5% cloud
    idx = sample_pixels(40, 40, 200, rng, mask)
    assert len(idx) == len(set(idx)) == 200
    assert mask.ravel()[idx].mean() == 0.5
    full = sample_pixels(40, 40, 10_000, rng, None)   # capped at the pixel count
    assert len(full) == 1600
    allcloud = sample_pixels(10, 10, 50, rng, np.ones((10, 10)))
    assert len(allcloud) == 50
