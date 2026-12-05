"""SEN12MS-CR (optical part): scanning, decoding, scaling, dataset, split leakage."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.sen12mscr import RGB, ndvi, read_s2, rgb_uint8, scan_sen12mscr, to_reflectance
from src.utils.config import resolve_path

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def archive(cfg):
    p = resolve_path(cfg["paths"].get("sen12mscr_zip"))
    if p is None or not p.exists():
        pytest.skip("SEN12MS-CR archive not available")
    return p


@pytest.fixture(scope="module")
def s12_manifest():
    p = ROOT / "data" / "manifests" / "sen12mscr_manifest.csv"
    if not p.exists():
        pytest.skip("run scripts/prepare_sen12mscr.py first")
    return pd.read_csv(p)


def test_scan_pairs_complete(archive):
    df, info = scan_sen12mscr(archive)
    assert len(df) == 7868 and not df.missing.any()
    assert df.uid.is_unique
    assert set(df.season) == {"spring", "summer", "fall", "winter"}
    assert info["ignored_prefixes"] == ["spring_cloudy/summer"]
    # cloudy and clear members name the same patch
    r = df.iloc[0]
    assert r.cloudy_path.replace("_cloudy", "") == r.clear_path


def test_decode_and_scale(archive):
    df, _ = scan_sen12mscr(archive)
    r = df.iloc[0]
    full = read_s2(archive, r.clear_path)
    assert full.shape == (13, 256, 256) and full.dtype == np.uint16
    rgb = read_s2(archive, r.clear_path, RGB)
    assert np.array_equal(rgb, full[list(RGB)])
    refl = to_reflectance(full)
    assert refl.dtype == np.float32 and refl.min() >= 0 and refl.max() <= 1
    assert np.isclose(to_reflectance(np.array([20000], np.uint16))[0], 1.0)
    nd = ndvi(refl)
    assert nd.shape == (256, 256) and np.all(np.abs(nd) <= 1 + 1e-5)
    assert rgb_uint8(refl[list(RGB)]).shape == (256, 256, 3)


def test_ndvi_values():
    refl = np.zeros((13, 1, 2), np.float32)
    refl[3] = [[0.1, 0.3]]   # red
    refl[7] = [[0.5, 0.3]]   # nir
    assert np.allclose(ndvi(refl)[0], [0.4 / 0.6, 0.0], atol=1e-5)


def test_split_no_leakage(s12_manifest):
    from src.preprocessing.splitting import assert_no_leakage
    m = s12_manifest[~s12_manifest.excluded]
    assert_no_leakage(m)
    # a scene never spans splits
    assert (m.groupby("scene_id").split.nunique() == 1).all()
    frac = m.split.value_counts(normalize=True)
    for sp, t in (("train", .7), ("val", .15), ("test", .15)):
        assert abs(frac[sp] - t) <= 0.03
    assert set(m.season[m.split == "test"]) == {"spring", "summer", "fall", "winter"}


def test_dataset(s12_manifest, archive):
    import torch
    from src.data.datasets import SEN12MSCRDataset
    tr = SEN12MSCRDataset(s12_manifest, "train", bands="rgbn", max_samples=3)
    b = tr[0]
    assert b["cloudy"].shape == (4, 256, 256) and b["clear"].shape == (4, 256, 256)
    assert b["has_mask"].item() == 0 and b["mask"].sum() == 0
    assert 0 <= b["cloudy"].min() and b["cloudy"].max() <= 1
    te = SEN12MSCRDataset(s12_manifest, "test", bands="rgb", patch_size=128, max_samples=2)
    assert len(te) == 8
    x1, x2 = te[1], te[1]
    assert torch.equal(x1["cloudy"], x2["cloudy"])
    with pytest.raises(ValueError):
        SEN12MSCRDataset(s12_manifest, "val", augment=True, max_samples=1)
