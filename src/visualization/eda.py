"""EDA computations (one pass over the manifest) and plotting functions.

compute_eda() returns per-image statistics and pooled arrays; plot_* functions draw from them,
so the script (scripts/run_eda.py) and the notebooks show identical numbers.
All values are on the uint8 grey-level scale [0, 255] unless stated otherwise.
"""
from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.rice import COVERAGE_LABELS, load_rgb_uint8, mask_classes
from src.visualization.style import CLEAR, CLOUDY, DIV, SEQ, THIRD

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
ROLES = ("cloudy", "clear")


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.float32) @ LUMA


def compute_eda(manifest: pd.DataFrame, px_per_image: int = 2000, seed: int = 0,
                boundary_px: int = 8) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    hist = {(d, r): np.zeros((3, 256), np.int64) for d in manifest.dataset.unique() for r in ROLES}
    samples = {(d, r): [] for d in manifest.dataset.unique() for r in ROLES}
    region_hist = {k: np.zeros(256, np.int64) for k in
                   ("cloudy_in_cloud", "cloudy_in_clear", "clear_in_cloud", "clear_in_clear")}
    diff_hist = {k: np.zeros(256, np.int64) for k in ("clear_region", "cloud_interior", "cloud_boundary", "thin", "thick")}
    mask_sum, n_mask = None, 0
    for r in manifest[~manifest.excluded].itertuples():
        imgs = {"cloudy": load_rgb_uint8(r.cloudy_path), "clear": load_rgb_uint8(r.clear_path)}
        rec = {"uid": r.uid, "dataset": r.dataset, "split": r.split, "group": r.group}
        idx = rng.integers(0, imgs["cloudy"].shape[0] * imgs["cloudy"].shape[1], px_per_image)
        for role, im in imgs.items():
            f = im.reshape(-1, 3)
            for c, ch in enumerate("RGB"):
                hist[(r.dataset, role)][c] += np.bincount(f[:, c], minlength=256)
                rec[f"{role}_mean_{ch}"] = float(f[:, c].mean())
                rec[f"{role}_std_{ch}"] = float(f[:, c].std())
            y = luma(im)
            rec[f"{role}_brightness"] = float(y.mean())
            rec[f"{role}_contrast_rms"] = float(y.std())
            rec[f"{role}_saturated_frac"] = float(((im == 0) | (im == 255)).any(-1).mean())
            samples[(r.dataset, role)].append(f[idx])
        yc, yl = luma(imgs["cloudy"]), luma(imgs["clear"])
        d = np.abs(yc - yl)
        rec["mae_cloudy_vs_clear"] = float(np.abs(imgs["cloudy"].astype(np.float32) - imgs["clear"]).mean())
        rec["brightness_diff"] = rec["cloudy_brightness"] - rec["clear_brightness"]
        if r.has_mask:
            cls = mask_classes(load_rgb_uint8(r.mask_path))
            cloud = cls > 0
            rec["cloud_fraction"] = float(cloud.mean())
            rec["thin_fraction"] = float((cls == 1).mean())
            rec["thick_fraction"] = float((cls == 2).mean())
            for name, m in (("cloud", cloud), ("clear", ~cloud)):
                rec[f"luma_diff_in_{name}"] = float(d[m].mean()) if m.any() else np.nan
                region_hist[f"cloudy_in_{name}"] += np.bincount(yc[m].astype(np.uint8), minlength=256)
                region_hist[f"clear_in_{name}"] += np.bincount(yl[m].astype(np.uint8), minlength=256)
            dist = cv2.distanceTransform(cloud.astype(np.uint8), cv2.DIST_L2, 3)
            regions = {"clear_region": ~cloud, "cloud_boundary": cloud & (dist <= boundary_px),
                       "cloud_interior": cloud & (dist > boundary_px), "thin": cls == 1, "thick": cls == 2}
            for k, m in regions.items():
                diff_hist[k] += np.bincount(np.clip(d[m], 0, 255).astype(np.uint8), minlength=256)
            mask_sum = cloud.astype(np.float64) if mask_sum is None else mask_sum + cloud
            n_mask += 1
        rows.append(rec)
    df = pd.DataFrame(rows)
    if "cloud_fraction" in df:
        df["coverage_bin"] = pd.cut(df.cloud_fraction, [0, .2, .4, .6, .8, 1.0000001], right=False,
                                    labels=COVERAGE_LABELS)
    corr = {k: np.corrcoef(np.concatenate(v).T.astype(np.float64)) for k, v in samples.items() if v}
    return {"per_image": df, "hist": hist, "corr": corr, "region_hist": region_hist, "diff_hist": diff_hist,
            "mask_mean": mask_sum / max(n_mask, 1) if mask_sum is not None else None}


# ---------------------------------------------------------------- helpers
def hist_stats(h: np.ndarray) -> dict:
    v = np.arange(len(h))
    n = h.sum()
    mean = (h * v).sum() / n
    cdf = np.cumsum(h) / n
    return {"n": int(n), "mean": float(mean), "std": float(np.sqrt((h * (v - mean) ** 2).sum() / n)),
            "median": int(np.searchsorted(cdf, 0.5)), "p05": int(np.searchsorted(cdf, 0.05)),
            "p95": int(np.searchsorted(cdf, 0.95))}


def _legend(ax, **kw):
    ax.legend(loc=kw.pop("loc", "best"), **kw)


# ---------------------------------------------------------------- plots
def plot_dataset_overview(summary: dict):
    """Image counts per dataset and role (from the inspection summary)."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    names, roles = [], ["cloud", "label", "mask"]
    data = {r: [] for r in roles}
    for d in summary["datasets"]:
        if "counts" not in d:
            continue
        names.append(d["dataset"])
        for r in roles:
            data[r].append(d["counts"].get(r, 0))
    x = np.arange(len(names))
    w = 0.26
    labels = {"cloud": "cloudy", "label": "clear reference", "mask": "cloud mask"}
    for k, (r, col) in enumerate(zip(roles, (CLOUDY, CLEAR, THIRD))):
        b = ax.bar(x + (k - 1) * w, data[r], w - 0.02, color=col, label=labels[r])
        ax.bar_label(b, fontsize=8, padding=2)
    ax.set_xticks(x, names)
    ax.set_ylabel("images")
    ax.set_title("Images per dataset (SEN12MS-CR pending)")
    _legend(ax, ncols=3, loc="upper left")
    ax.set_ylim(0, max(max(v) for v in data.values()) * 1.2)
    return fig


def plot_rgb_histograms(hist: dict, dataset: str):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for c, (ax, ch) in enumerate(zip(axes, ("Red", "Green", "Blue"))):
        for role, col in (("cloudy", CLOUDY), ("clear", CLEAR)):
            h = hist[(dataset, role)][c]
            ax.plot(np.arange(256), h / h.sum() * 100, color=col, label=role)
        ax.set_title(f"{dataset} · {ch} channel")
        ax.set_xlabel("grey level")
    axes[0].set_ylabel("% of pixels")
    _legend(axes[0])
    fig.tight_layout()
    return fig


def plot_brightness_contrast(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    for ax, metric, title in ((axes[0], "brightness", "Per-image brightness (mean luma)"),
                              (axes[1], "contrast_rms", "Per-image RMS contrast (luma std)")):
        pos, ticks, lab = 0, [], []
        for ds in sorted(df.dataset.unique()):
            sub = df[df.dataset == ds]
            for role, col in (("cloudy", CLOUDY), ("clear", CLEAR)):
                bp = ax.boxplot(sub[f"{role}_{metric}"], positions=[pos], widths=0.6, patch_artist=True,
                                medianprops={"color": "#191919"}, flierprops={"markersize": 2})
                bp["boxes"][0].set(facecolor=col, alpha=0.85, edgecolor=col)
                ticks.append(pos)
                lab.append(f"{ds}\n{role}")
                pos += 1
            pos += 0.6
        ax.set_xticks(ticks, lab)
        ax.set_title(title)
        ax.set_ylabel("grey level")
    fig.tight_layout()
    return fig


def plot_mean_std_scatter(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, ds in zip(axes, sorted(df.dataset.unique())):
        sub = df[df.dataset == ds]
        for role, col in (("cloudy", CLOUDY), ("clear", CLEAR)):
            ax.scatter(sub[f"{role}_brightness"], sub[f"{role}_contrast_rms"], s=9, color=col, alpha=0.6,
                       edgecolors="white", linewidths=0.3, label=role)
        ax.set_title(f"{ds}: brightness vs contrast")
        ax.set_xlabel("mean luma")
    axes[0].set_ylabel("RMS contrast")
    _legend(axes[0])
    fig.tight_layout()
    return fig


def plot_correlations(corr: dict):
    keys = sorted(corr)
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.2))
    for ax, k in zip(np.atleast_1d(axes), keys):
        im = ax.imshow(corr[k], cmap=DIV, vmin=-1, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{corr[k][i, j]:.2f}", ha="center", va="center", fontsize=9)
        ax.set_xticks(range(3), list("RGB"))
        ax.set_yticks(range(3), list("RGB"))
        ax.grid(False)
        ax.set_title(f"{k[0]} · {k[1]}", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Pearson r")
    return fig


def plot_cloudy_vs_clear_difference(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    for ds, col in zip(sorted(df.dataset.unique()), (CLOUDY, CLEAR)):
        sub = df[df.dataset == ds]
        axes[0].hist(sub.brightness_diff, bins=40, color=col, alpha=0.65, label=ds)
        axes[1].hist(sub.mae_cloudy_vs_clear, bins=40, color=col, alpha=0.65, label=ds)
    axes[0].axvline(0, color="#666666", lw=1, ls="--")
    axes[0].set_title("Brightness difference (cloudy − clear)")
    axes[1].set_title("Mean absolute difference cloudy vs clear")
    for a in axes:
        a.set_xlabel("grey levels")
        a.set_ylabel("images")
        _legend(a)
    fig.tight_layout()
    return fig


def plot_split_distributions(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    for ax, ds in zip(axes, sorted(df.dataset.unique())):
        sub = df[df.dataset == ds]
        for sp, col in zip(("train", "val", "test"), (CLOUDY, CLEAR, THIRD)):
            v = np.sort(sub[sub.split == sp].clear_brightness)
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, label=f"{sp} (n={len(v)})")
        ax.set_title(f"{ds}: clear-reference brightness by split (ECDF)")
        ax.set_xlabel("mean luma")
        ax.set_ylabel("cumulative fraction")
        _legend(ax, loc="lower right")
    fig.tight_layout()
    return fig


def plot_representative(manifest: pd.DataFrame, df: pd.DataFrame, dataset: str, n: int = 5):
    """Images at evenly spaced quantiles of cloudy-vs-clear difference (not hand-picked)."""
    sub = df[df.dataset == dataset].sort_values("mae_cloudy_vs_clear").reset_index(drop=True)
    pick = sub.iloc[np.linspace(0, len(sub) - 1, n).round().astype(int)]
    m = manifest.set_index("uid")
    has_mask = bool(m.loc[pick.uid.iloc[0]].has_mask)
    rows = 3 if has_mask else 2
    fig, axes = plt.subplots(rows, n, figsize=(2.6 * n, 2.7 * rows))
    for j, r in enumerate(pick.itertuples()):
        mr = m.loc[r.uid]
        axes[0, j].imshow(load_rgb_uint8(mr.cloudy_path))
        axes[0, j].set_title(f"{r.uid}\nMAE {r.mae_cloudy_vs_clear:.1f}", fontsize=8)
        axes[1, j].imshow(load_rgb_uint8(mr.clear_path))
        if has_mask:
            axes[2, j].imshow(mask_classes(load_rgb_uint8(mr.mask_path)), cmap=SEQ, vmin=0, vmax=2)
    for a in axes.flat:
        a.axis("off")
    axes[0, 0].text(-0.08, 0.5, "cloudy", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right")
    axes[1, 0].text(-0.08, 0.5, "clear", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right")
    if has_mask:
        axes[2, 0].text(-0.08, 0.5, "mask (thin / thick)", transform=axes[2, 0].transAxes, rotation=90,
                        va="center", ha="right")
    fig.suptitle(f"{dataset}: samples at 0/25/50/75/100th percentile of cloudy-vs-clear MAE", fontsize=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- cloud EDA (RICE-II masks)
def plot_coverage_histogram(df: pd.DataFrame):
    sub = df.dropna(subset=["cloud_fraction"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    axes[0].hist(sub.cloud_fraction * 100, bins=50, color=CLOUDY)
    for e in (20, 40, 60, 80):
        axes[0].axvline(e, color="#999999", lw=0.8, ls="--")
    axes[0].set_xlabel("cloud coverage (% of pixels, from mask)")
    axes[0].set_ylabel("images")
    axes[0].set_title("RICE-II cloud coverage")
    counts = sub.coverage_bin.value_counts().reindex(COVERAGE_LABELS)
    b = axes[1].bar(COVERAGE_LABELS, counts.values, color=CLOUDY, width=0.6)
    axes[1].bar_label(b, fontsize=8, padding=2)
    axes[1].set_title("Coverage severity groups")
    axes[1].set_ylabel("images")
    axes[1].set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()
    return fig


def plot_thin_thick(df: pd.DataFrame):
    sub = df.dropna(subset=["cloud_fraction"]).sort_values("cloud_fraction")
    fig, ax = plt.subplots(figsize=(11, 3.4))
    x = np.arange(len(sub))
    ax.bar(x, sub.thick_fraction * 100, width=1.0, color=CLOUDY, label="thick (white)")
    ax.bar(x, sub.thin_fraction * 100, bottom=sub.thick_fraction * 100, width=1.0, color=CLEAR,
           label="thin (blue / yellow)")
    ax.set_xlim(-1, len(sub))
    ax.set_xlabel("RICE-II images sorted by total coverage")
    ax.set_ylabel("% of pixels")
    ax.set_title("Thin vs thick cloud composition per image")
    _legend(ax, loc="upper left")
    return fig


def plot_region_intensity(region_hist: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
    for ax, region in zip(axes, ("cloud", "clear")):
        for role, col in (("cloudy", CLOUDY), ("clear", CLEAR)):
            h = region_hist[f"{role}_in_{region}"]
            ax.plot(np.arange(256), h / h.sum() * 100, color=col, label=f"{role} image")
        ax.set_title(f"Luma inside {'cloud' if region == 'cloud' else 'cloud-free'} mask pixels")
        ax.set_xlabel("luma (grey level)")
    axes[0].set_ylabel("% of pixels")
    _legend(axes[0])
    fig.tight_layout()
    return fig


def plot_difference_by_region(diff_hist: dict, boundary_px: int = 8):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    spec = (("clear_region", "cloud-free pixels", "#666666"),
            ("cloud_boundary", f"cloud pixels ≤{boundary_px}px from mask edge", CLEAR),
            ("cloud_interior", f"cloud pixels >{boundary_px}px inside", CLOUDY))
    for k, lab, col in spec:
        h = diff_hist[k]
        ax.plot(np.arange(256), np.cumsum(h) / h.sum(), color=col, label=lab)
    ax.set_xlim(0, 120)
    ax.set_xlabel("|luma cloudy − luma clear| (grey levels)")
    ax.set_ylabel("cumulative fraction of pixels")
    ax.set_title("Cloudy-vs-clear difference by mask region")
    _legend(ax, loc="lower right")
    return fig


def plot_coverage_vs_thickness(df: pd.DataFrame):
    sub = df.dropna(subset=["cloud_fraction", "luma_diff_in_cloud"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    sc = ax.scatter(sub.cloud_fraction * 100, sub.luma_diff_in_cloud, c=sub.thick_fraction / sub.cloud_fraction.clip(1e-6),
                    cmap=SEQ, s=12, edgecolors="#999999", linewidths=0.3, vmin=0, vmax=1)
    fig.colorbar(sc, label="thick share of cloud pixels")
    ax.set_xlabel("cloud coverage (%)")
    ax.set_ylabel("mean |cloudy − clear| luma in cloud pixels")
    ax.set_title("Coverage is not optical thickness")
    return fig


def plot_mask_heatmap(mask_mean: np.ndarray):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(mask_mean * 100, cmap=SEQ, vmin=0)
    ax.grid(False)
    ax.set_title("Spatial cloud frequency (RICE-II)")
    ax.set_xlabel(f"range {mask_mean.min() * 100:.1f}–{mask_mean.max() * 100:.1f}% (colour scale starts at 0)", fontsize=8.5)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, label="% of images with cloud at pixel")
    return fig


def plot_difficulty_by_coverage(df: pd.DataFrame):
    sub = df.dropna(subset=["cloud_fraction"])
    g = sub.groupby("coverage_bin", observed=False).agg(n=("uid", "size"), mae=("mae_cloudy_vs_clear", "mean"),
                                                        clear_reg=("luma_diff_in_clear", "mean"))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(g))
    b = ax.bar(x, g.mae, 0.6, color=CLOUDY, label="whole image")
    ax.bar_label(b, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(x, [f"{i}\n(n={n})" for i, n in zip(g.index, g.n)])
    ax.set_ylabel("MAE cloudy vs clear (grey levels)")
    ax.set_title("Input-to-reference error by coverage group (identity baseline)")
    return fig
