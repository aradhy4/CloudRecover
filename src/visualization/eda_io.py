"""Save / load EDA statistics so notebooks and the GUI reuse the exact computed values."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def save_eda(res: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    res["per_image"].to_csv(out / "per_image_stats.csv", index=False)
    arrays = {}
    for (d, r), h in res["hist"].items():
        arrays[f"hist__{d}__{r}"] = h
    for (d, r), c in res["corr"].items():
        arrays[f"corr__{d}__{r}"] = c
    for k, h in res["region_hist"].items():
        arrays[f"region__{k}"] = h
    for k, h in res["diff_hist"].items():
        arrays[f"diff__{k}"] = h
    if res["mask_mean"] is not None:
        arrays["mask_mean"] = res["mask_mean"].astype(np.float32)
    np.savez_compressed(out / "eda_arrays.npz", **arrays)


def load_eda(out: Path) -> dict:
    df = pd.read_csv(out / "per_image_stats.csv")
    z = np.load(out / "eda_arrays.npz")
    res = {"per_image": df, "hist": {}, "corr": {}, "region_hist": {}, "diff_hist": {}, "mask_mean": None}
    for k in z.files:
        parts = k.split("__")
        if parts[0] == "hist":
            res["hist"][(parts[1], parts[2])] = z[k]
        elif parts[0] == "corr":
            res["corr"][(parts[1], parts[2])] = z[k]
        elif parts[0] == "region":
            res["region_hist"][parts[1]] = z[k]
        elif parts[0] == "diff":
            res["diff_hist"][parts[1]] = z[k]
        elif k == "mask_mean":
            res["mask_mean"] = z[k]
    if "cloud_fraction" in df:
        from src.data.rice import COVERAGE_LABELS
        df["coverage_bin"] = pd.Categorical(df.coverage_bin, categories=COVERAGE_LABELS, ordered=True)
    return res
