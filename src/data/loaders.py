"""One entry point for manifests and datasets of all three sources (RICE1, RICE2, SEN12MSCR)."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from src.utils.config import PROJECT_ROOT

DATASETS = ("RICE1", "RICE2", "SEN12MSCR")


@lru_cache(maxsize=None)
def _rice_manifest() -> pd.DataFrame:
    p = PROJECT_ROOT / "data" / "manifests" / "rice_manifest.csv"
    df = pd.read_csv(p)
    for c in ("cloudy_path", "clear_path", "mask_path"):
        df[c] = df[c].map(lambda x: str(PROJECT_ROOT / x) if isinstance(x, str) else x)
    return df


@lru_cache(maxsize=None)
def _s12_manifest() -> pd.DataFrame:
    df = pd.read_csv(PROJECT_ROOT / "data" / "manifests" / "sen12mscr_manifest.csv")
    df["excluded"] = df.excluded.astype(bool)
    return df


def load_manifest(name: str) -> pd.DataFrame:
    if name in ("RICE1", "RICE2"):
        m = _rice_manifest()
        return m[m.dataset == name].copy()
    if name == "SEN12MSCR":
        return _s12_manifest().copy()
    raise KeyError(name)


def fold_manifest(name: str, fold: int, n_folds: int = 3, holdout: bool = False) -> pd.DataFrame:
    """Manifest whose TRAINING split keeps only scene groups outside `fold` (holdout=False) or only the
    groups of `fold` (holdout=True, relabelled as split 'oof'). Validation/test rows are unchanged."""
    from src.preprocessing.splitting import group_folds
    m = load_manifest(name)
    tr = m[(m.split == "train") & ~m.excluded]
    folds = group_folds(tr, "group", n_folds)
    in_fold = m.group.map(folds).eq(fold) & (m.split == "train")
    if holdout:
        m = m[in_fold].copy()
        m["split"] = "oof"
        return m
    return m[~in_fold].copy()


def make_dataset(name: str, split: str, fold: int | None = None, n_folds: int = 3, **kw):
    """RICE: RICEPairDataset (uint8 RGB / 255). SEN12MSCR: SEN12MSCRDataset (reflectance; bands kw).
    fold: train on the training groups outside this fold (K-fold out-of-fold predictions)."""
    from src.data.datasets import RICEPairDataset, SEN12MSCRDataset
    man = load_manifest(name) if fold is None else fold_manifest(name, fold, n_folds)
    if name in ("RICE1", "RICE2"):
        kw.pop("bands", None)
        return RICEPairDataset(man, split, datasets=[name], **kw)
    if name == "SEN12MSCR":
        return SEN12MSCRDataset(man, split, **kw)
    raise KeyError(name)
