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


def make_dataset(name: str, split: str, **kw):
    """RICE: RICEPairDataset (uint8 RGB / 255). SEN12MSCR: SEN12MSCRDataset (reflectance; bands kw)."""
    from src.data.datasets import RICEPairDataset, SEN12MSCRDataset
    if name in ("RICE1", "RICE2"):
        kw.pop("bands", None)
        return RICEPairDataset(load_manifest(name), split, datasets=[name], **kw)
    if name == "SEN12MSCR":
        return SEN12MSCRDataset(load_manifest(name), split, **kw)
    raise KeyError(name)
