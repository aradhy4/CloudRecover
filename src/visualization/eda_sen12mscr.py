"""EDA plots for SEN12MS-CR (optical part) from the statistics written by scripts/prepare_sen12mscr.py."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.sen12mscr import NIR, RGB, ndvi, read_s2, to_reflectance
from src.visualization.style import CLEAR, CLOUDY, DIV, SEQ, SERIES

SEASONS = ["spring", "summer", "fall", "winter"]
SPLITS = ["train", "val", "test"]


def _hist_q(h: np.ndarray, edges: np.ndarray, q: float) -> float:
    c = np.cumsum(h) / max(h.sum(), 1)
    return float(edges[min(np.searchsorted(c, q), len(edges) - 1)])


def band_table(arr: dict) -> pd.DataFrame:
    """Per-band median / p1 / p99 DN from the histograms, and mean reflectance cloudy vs clear."""
    h, e, bands = arr["hist"], arr["hist_edges"], [str(b) for b in arr["bands"]]
    rows = []
    for b, name in enumerate(bands):
        rows.append({"band": name,
                     "clear_p1": _hist_q(h[1, b], e, .01), "clear_median": _hist_q(h[1, b], e, .5),
                     "clear_p99": _hist_q(h[1, b], e, .99),
                     "cloudy_p1": _hist_q(h[0, b], e, .01), "cloudy_median": _hist_q(h[0, b], e, .5),
                     "cloudy_p99": _hist_q(h[0, b], e, .99),
                     "clear_mean_refl": float(arr["clear_band_mean"][:, b].mean()),
                     "cloudy_mean_refl": float(arr["cloudy_band_mean"][:, b].mean()),
                     "share_above_10000_cloudy": float(h[0, b, 100:].sum() / h[0, b].sum())})
    return pd.DataFrame(rows)


def plot_band_histograms(arr: dict):
    h, e, bands = arr["hist"], arr["hist_edges"], [str(b) for b in arr["bands"]]
    centers = (e[:-1] + e[1:]) / 2
    fig, axes = plt.subplots(3, 5, figsize=(15, 7.5), sharex=True)
    for b, ax in enumerate(axes.flat[:13]):
        for k, (lab, col) in enumerate((("cloudy", CLOUDY), ("clear", CLEAR))):
            ax.plot(centers, h[k, b] / h[k, b].sum(), color=col, label=lab, lw=1.6)
        ax.set_title(bands[b]); ax.set_xlim(0, 12000)
        ax.axvline(10000, color="#999999", lw=0.8, ls="--")
    for ax in axes.flat[13:]:
        ax.axis("off")
    axes.flat[0].legend()
    fig.supxlabel("DN (reflectance x 10000); dashed = clipping point 10000")
    fig.supylabel("share of pixels")
    fig.suptitle("SEN12MS-CR: per-band distribution, cloudy vs clear (all 7,868 pairs)", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_band_means(arr: dict):
    t = band_table(arr)
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(x - 0.2, t.cloudy_mean_refl, 0.38, color=CLOUDY, label="cloudy")
    ax.bar(x + 0.2, t.clear_mean_refl, 0.38, color=CLEAR, label="clear")
    ax.set_xticks(x, t.band); ax.set_ylabel("mean reflectance"); ax.legend()
    ax.set_title("Mean reflectance per band: clouds brighten every band; B10 (cirrus) stays low")
    return fig


def plot_difficulty(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for s, col in zip(SEASONS, SERIES):
        v = df.mae_cloudy_vs_clear[df.season == s]
        axes[0].hist(v, bins=40, range=(0, 0.5), histtype="step", lw=1.8, color=col, label=f"{s} (median {v.median():.3f})")
    axes[0].set_xlabel("MAE cloudy vs clear (reflectance, RGB)"); axes[0].set_ylabel("pairs"); axes[0].legend()
    axes[0].set_title("Identity error by season")
    axes[1].hist(df.change_fraction, bins=40, range=(0, 1), color=CLOUDY)
    axes[1].set_xlabel("share of pixels with |Δ RGB| > 0.05 (proxy, not a mask)"); axes[1].set_ylabel("pairs")
    axes[1].set_title("Changed-pixel proxy")
    for s, col in zip(SEASONS, SERIES):
        v = df.clear_ndvi_mean[df.season == s]
        axes[2].hist(v, bins=40, range=(-0.5, 1), histtype="step", lw=1.8, color=col, label=s)
    axes[2].set_xlabel("mean NDVI of clear reference"); axes[2].set_ylabel("pairs"); axes[2].legend()
    axes[2].set_title("Vegetation (NDVI) by season")
    fig.tight_layout()
    return fig


def plot_split_composition(df: pd.DataFrame):
    m = df[~df.excluded]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    ct = pd.crosstab(m.split, m.season).reindex(index=SPLITS, columns=SEASONS)
    share = ct.div(ct.sum(1), axis=0)
    left = np.zeros(3)
    for s, col in zip(SEASONS, SERIES):
        axes[0].barh(SPLITS, share[s], left=left, color=col, label=s, edgecolor="white", linewidth=2)
        left += share[s].to_numpy()
    axes[0].invert_yaxis(); axes[0].set_xlabel("share of pairs"); axes[0].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axes[0].set_title("Season mix per split", pad=24)
    for sp, col in zip(SPLITS, SERIES):
        v = np.sort(m.mae_cloudy_vs_clear[m.split == sp])
        axes[1].plot(v, np.linspace(0, 1, len(v)), color=col, label=f"{sp} (n={len(v)})")
    axes[1].set_xlabel("MAE cloudy vs clear"); axes[1].set_ylabel("ECDF"); axes[1].legend()
    axes[1].set_title("Difficulty per split")
    fig.tight_layout()
    return fig


def plot_representative(df: pd.DataFrame, n: int = 5):
    """Pairs at evenly spaced quantiles of cloudy-vs-clear MAE: cloudy RGB, clear RGB, clear false colour, NDVI."""
    m = df[~df.excluded].sort_values("mae_cloudy_vs_clear").reset_index(drop=True)
    pick = m.iloc[np.linspace(0, len(m) - 1, n).round().astype(int)]
    fig, axes = plt.subplots(4, n, figsize=(2.7 * n, 11))
    for j, r in enumerate(pick.itertuples()):
        c = to_reflectance(read_s2(r.archive, r.cloudy_path))
        l = to_reflectance(read_s2(r.archive, r.clear_path))
        rgb = lambda a: np.clip(np.transpose(a[list(RGB)], (1, 2, 0)) / 0.3, 0, 1)  # noqa: E731
        fc = np.clip(np.transpose(l[[NIR, RGB[0], RGB[1]]], (1, 2, 0)) / 0.4, 0, 1)
        axes[0, j].imshow(rgb(c)); axes[0, j].set_title(f"{r.uid}\nMAE {r.mae_cloudy_vs_clear:.3f}", fontsize=8)
        axes[1, j].imshow(rgb(l)); axes[2, j].imshow(fc)
        axes[3, j].imshow(ndvi(l), cmap=DIV.reversed(), vmin=-1, vmax=1)
    for a in axes.flat:
        a.axis("off")
    for i, lab in enumerate(["cloudy RGB", "clear RGB", "clear NIR-R-G", "clear NDVI"]):
        axes[i, 0].text(-0.08, 0.5, lab, transform=axes[i, 0].transAxes, rotation=90, va="center", ha="right")
    fig.suptitle("SEN12MS-CR: pairs at 0/25/50/75/100th percentile of cloudy-vs-clear MAE (RGB stretch 0-0.3)",
                 fontsize=10)
    fig.tight_layout()
    return fig


def plot_band_correlation(arr: dict):
    bands = [str(b) for b in arr["bands"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, title in ((axes[0], "clear_band_mean", "clear"), (axes[1], "cloudy_band_mean", "cloudy")):
        c = np.corrcoef(arr[key].T)
        im = ax.imshow(c, cmap=SEQ, vmin=0, vmax=1)
        ax.set_xticks(range(13), bands, rotation=90); ax.set_yticks(range(13), bands); ax.grid(False)
        ax.set_title(f"Band correlation across pairs ({title}, patch means)")
    fig.colorbar(im, ax=axes, shrink=0.8)
    return fig
