"""Phase 3 tests: loading, pairing, masks, patches, augmentation, grouping, splitting, leakage."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.data.datasets import RICEPairDataset
from src.data.rice import CLEAR, THICK, THIN, coverage_bin, load_mask, load_rgb_uint8, mask_classes, scan_rice
from src.preprocessing.augment import apply_transform, paired_augment
from src.preprocessing.cleaning import alignment_status
from src.preprocessing.grouping import border_continuity, chain_groups, merge_groups
from src.preprocessing.patches import tile_origins
from src.preprocessing.splitting import assert_no_leakage, group_split


# ---------- loading and pairing ----------
def test_scan_pairs_complete(rice_roots):
    r1, r2 = rice_roots
    d1, d2 = scan_rice(r1, "RICE1"), scan_rice(r2, "RICE2")
    assert len(d1) == 500 and len(d2) == 736
    assert not d1.missing.any() and not d2.missing.any()
    assert not d1.has_mask.any() and d2.has_mask.all()


def test_load_rgb_and_mask(rice_roots):
    _, r2 = rice_roots
    c = load_rgb_uint8(r2 / "cloud" / "0.png")
    assert c.shape == (512, 512, 3) and c.dtype == np.uint8
    cls = mask_classes(load_rgb_uint8(r2 / "mask" / "0.png"))
    assert set(np.unique(cls)) <= {CLEAR, THIN, THICK}
    m = load_mask(r2 / "mask" / "0.png")
    assert set(np.unique(m)) <= {0.0, 1.0}
    assert m.mean() == pytest.approx((cls > 0).mean())


def test_mask_colour_decoding():
    m = np.zeros((1, 4, 3), np.uint8)
    m[0, 1] = (255, 255, 255)  # white  -> thick
    m[0, 2] = (0, 0, 255)      # blue   -> thin
    m[0, 3] = (255, 255, 0)    # yellow -> thin
    assert mask_classes(m).tolist() == [[CLEAR, THICK, THIN, THIN]]


def test_coverage_bins():
    assert coverage_bin(0.0) == "0-20%"
    assert coverage_bin(0.2) == "20-40%"
    assert coverage_bin(0.999) == "80-100%"
    assert coverage_bin(1.0) == "80-100%"


# ---------- patches and augmentation ----------
def test_tile_origins():
    assert tile_origins(512, 512, 256) == [(0, 0), (0, 256), (256, 0), (256, 256)]
    o = tile_origins(300, 256, 256)
    assert o == [(0, 0), (44, 0)]
    with pytest.raises(ValueError):
        tile_origins(100, 100, 256)


def test_transforms_are_invertible_and_paired(rice_roots):
    _, r2 = rice_roots
    a = load_rgb_uint8(r2 / "cloud" / "5.png")[:64, :96]
    assert np.array_equal(apply_transform(apply_transform(a, (True, True, 0)), (True, True, 0)), a)
    x = a
    for _ in range(4):
        x = apply_transform(x, (False, False, 1))
    assert np.array_equal(x, a)
    rng = np.random.default_rng(0)
    m = a[..., 0]
    for _ in range(20):  # same transform applied to image and its mask channel
        img, msk = paired_augment([a, m], rng)
        assert np.array_equal(img[..., 0], msk)


# ---------- grouping and splitting ----------
def test_border_continuity_detects_neighbours(rice_roots):
    r1, _ = rice_roots
    a, b = load_rgb_uint8(r1 / "label" / "0.png"), load_rgb_uint8(r1 / "label" / "1.png")
    assert border_continuity(a, a[:, ::-1]) == 0.0  # mirrored tile shares its border exactly
    assert border_continuity(a, b) >= 0.0


def test_chain_and_merge_groups():
    g = chain_groups(np.array([1.0, 50.0, 2.0, 3.0]), threshold=15)
    assert g.tolist() == [0, 0, 1, 1, 1]
    merged = merge_groups({"a": 0, "b": 1, "c": 2}, [("a", "c")])
    assert merged["a"] == merged["c"] != merged["b"]


def _toy_frame(n_groups=20, seed=0):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(3, 30, n_groups)
    return pd.DataFrame({"uid": [f"s{i}" for i in range(sizes.sum())],
                         "group": np.repeat([f"g{i}" for i in range(n_groups)], sizes),
                         "cf": rng.random(sizes.sum())})


def test_group_split_no_leakage_and_reproducible():
    df = _toy_frame()
    a = group_split(df, "group", seed=1, strat_col="cf", n_trials=2000)
    b = group_split(df, "group", seed=1, strat_col="cf", n_trials=2000)
    assert a.equals(b)
    df["split"] = a
    assert_no_leakage(df)
    frac = df.split.value_counts(normalize=True)
    assert set(frac.index) == {"train", "val", "test"}
    assert abs(frac["train"] - 0.7) < 0.1


def test_leakage_check_raises():
    df = pd.DataFrame({"uid": ["a", "b"], "group": ["g", "g"], "split": ["train", "test"]})
    with pytest.raises(AssertionError):
        assert_no_leakage(df)


def test_alignment_status():
    assert alignment_status(0.3, 0.9, 10) == "aligned"
    assert alignment_status(80, 0.02, 10) == "unverifiable"
    assert alignment_status(80, 0.5, 0.4) == "unverifiable"
    assert alignment_status(5, 0.5, 10) == "suspect"


# ---------- saved manifest ----------
def test_manifest_has_no_leakage(manifest):
    m = manifest[~manifest.excluded]
    assert_no_leakage(m)
    assert m.uid.is_unique
    assert set(m.split) == {"train", "val", "test"}
    for name in ("RICE1", "RICE2"):
        f = m[m.dataset == name].split.value_counts(normalize=True)
        assert abs(f["train"] - 0.70) < 0.03 and abs(f["test"] - 0.15) < 0.03
    # near-duplicate pairs never straddle splits
    import pathlib
    nd = pd.read_csv(pathlib.Path(__file__).resolve().parents[1] / "data" / "manifests" / "rice_near_duplicates.csv")
    sp = m.set_index("uid").split
    assert (nd.uid_a.map(sp) == nd.uid_b.map(sp)).all()


# ---------- torch dataset ----------
def test_dataset_train_and_eval(manifest):
    tr = RICEPairDataset(manifest, "train", patch_size=256, max_samples=8, cache=False)
    b = tr[0]
    assert b["cloudy"].shape == (3, 256, 256) and b["clear"].shape == (3, 256, 256)
    assert 0.0 <= b["cloudy"].min() and b["cloudy"].max() <= 1.0
    te = RICEPairDataset(manifest, "test", patch_size=256, datasets=["RICE2"], max_samples=3, cache=False)
    assert len(te) == 12  # 4 tiles per 512x512 image
    x1, x2 = te[5], te[5]
    assert torch.equal(x1["cloudy"], x2["cloudy"])  # deterministic
    assert x1["has_mask"] == 1 and set(x1["mask"].unique().tolist()) <= {0.0, 1.0}
    r1 = RICEPairDataset(manifest, "val", datasets=["RICE1"], max_samples=1, cache=False)[0]
    assert r1["has_mask"] == 0 and r1["mask"].sum() == 0


def test_dataset_crops_are_paired(manifest):
    ds = RICEPairDataset(manifest, "train", augment=False, datasets=["RICE2"], max_samples=2, cache=False)
    b = ds[0]
    y, x = b["origin"].tolist()
    r = ds.df.iloc[0]
    ref = load_rgb_uint8(r.clear_path)[y:y + 256, x:x + 256].astype(np.float32) / 255
    assert np.allclose(b["clear"].permute(1, 2, 0).numpy(), ref)
    cl = load_rgb_uint8(r.cloudy_path)[y:y + 256, x:x + 256].astype(np.float32) / 255
    assert np.allclose(b["cloudy"].permute(1, 2, 0).numpy(), cl)


def test_augmentation_refused_outside_train(manifest):
    with pytest.raises(ValueError):
        RICEPairDataset(manifest, "test", augment=True, max_samples=1)


def test_splits_only_contain_their_split(manifest):
    for sp in ("train", "val", "test"):
        ds = RICEPairDataset(manifest, sp, cache=False)
        assert (ds.df.split == sp).all()
