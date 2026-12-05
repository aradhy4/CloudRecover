"""Phase 4: exploratory data analysis for RICE-I / RICE-II (SEN12MS-CR / SAR added when available).

Outputs: results/eda/*.png, results/eda/per_image_stats.csv, results/eda/eda_arrays.npz,
results/eda/eda_summary.json. docs/eda_observations.md is written by scripts/write_eda_observations.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import PROJECT_ROOT  # noqa: E402
from src.visualization import eda, style  # noqa: E402
from src.visualization.eda_io import load_eda, save_eda  # noqa: E402

OUT = PROJECT_ROOT / "results" / "eda"


def load_manifest() -> pd.DataFrame:
    m = pd.read_csv(PROJECT_ROOT / "data" / "manifests" / "rice_manifest.csv")
    for c in ("cloudy_path", "clear_path", "mask_path"):
        m[c] = m[c].map(lambda x: str(PROJECT_ROOT / x) if isinstance(x, str) else x)
    return m


def summarise(res: dict) -> dict:
    df = res["per_image"]
    s: dict = {"n_images": df.groupby("dataset").size().to_dict()}
    for (d, r), h in res["hist"].items():
        s.setdefault("pixel_stats", {}).setdefault(d, {})[r] = {ch: eda.hist_stats(h[c]) for c, ch in enumerate("RGB")}
    s["correlation"] = {f"{d}/{r}": {"RG": round(c[0, 1], 3), "RB": round(c[0, 2], 3), "GB": round(c[1, 2], 3)}
                        for (d, r), c in res["corr"].items()}
    per = {}
    for d, sub in df.groupby("dataset"):
        p = {}
        for col in ("cloudy_brightness", "clear_brightness", "cloudy_contrast_rms", "clear_contrast_rms",
                    "brightness_diff", "mae_cloudy_vs_clear", "cloudy_saturated_frac", "clear_saturated_frac"):
            p[col] = {"mean": float(sub[col].mean()), "median": float(sub[col].median()), "std": float(sub[col].std())}
        p["frac_cloudy_brighter"] = float((sub.brightness_diff > 0).mean())
        p["frac_cloudy_lower_contrast"] = float((sub.cloudy_contrast_rms < sub.clear_contrast_rms).mean())
        w = stats.wilcoxon(sub.cloudy_contrast_rms, sub.clear_contrast_rms)
        p["contrast_wilcoxon_p"] = float(w.pvalue)
        # train/test shift in clear-reference brightness (two-sample KS)
        ks = stats.ks_2samp(sub[sub.split == "train"].clear_brightness, sub[sub.split == "test"].clear_brightness)
        p["ks_train_vs_test_clear_brightness"] = {"stat": float(ks.statistic), "p": float(ks.pvalue)}
        per[d] = p
    s["per_dataset"] = per
    r2 = df.dropna(subset=["cloud_fraction"])
    if len(r2):
        cov = r2.cloud_fraction
        s["cloud"] = {
            "n_masks": int(len(r2)), "coverage_mean": float(cov.mean()), "coverage_median": float(cov.median()),
            "coverage_std": float(cov.std()), "zero_cloud_images": int((cov == 0).sum()),
            "full_cloud_images_ge_99pct": int((cov >= 0.99).sum()),
            "thin_share_of_cloud_pixels": float(r2.thin_fraction.sum() / r2.cloud_fraction.sum()),
            "severity_groups": r2.coverage_bin.value_counts().reindex(eda.COVERAGE_LABELS).astype(int).to_dict(),
            "cloud_pixel_fraction_total": float(cov.mean()),
            "mae_by_group": r2.groupby("coverage_bin", observed=False).mae_cloudy_vs_clear.mean().round(2).to_dict(),
            "luma_diff_in_cloud_mean": float(r2.luma_diff_in_cloud.mean()),
            "luma_diff_in_clear_mean": float(r2.luma_diff_in_clear.mean()),
            "spearman_coverage_vs_diff_in_cloud": dict(zip(("rho", "p"), map(float, stats.spearmanr(
                r2.cloud_fraction, r2.luma_diff_in_cloud, nan_policy="omit")))),
            "region_luma": {k: eda.hist_stats(h) for k, h in res["region_hist"].items()},
            "diff_by_region": {k: {**eda.hist_stats(h), "frac_below_5": float(h[:5].sum() / h.sum()),
                                   "frac_below_10": float(h[:10].sum() / h.sum())} for k, h in res["diff_hist"].items()},
        }
        mm = res["mask_mean"]
        if mm is not None:
            h = mm.shape[0] // 4
            s["cloud"]["spatial"] = {"center_mean": float(mm[h:-h, h:-h].mean()),
                                     "border_mean": float(np.concatenate([mm[:h].ravel(), mm[-h:].ravel()]).mean()),
                                     "min": float(mm.min()), "max": float(mm.max())}
    return s


def make_plots(res: dict, manifest: pd.DataFrame, summary_insp: dict) -> list[str]:
    style.apply()
    df = res["per_image"]
    figs = {
        "01_dataset_overview": lambda: eda.plot_dataset_overview(summary_insp),
        "02_rgb_hist_RICE1": lambda: eda.plot_rgb_histograms(res["hist"], "RICE1"),
        "03_rgb_hist_RICE2": lambda: eda.plot_rgb_histograms(res["hist"], "RICE2"),
        "04_brightness_contrast": lambda: eda.plot_brightness_contrast(df),
        "05_mean_vs_contrast": lambda: eda.plot_mean_std_scatter(df),
        "06_rgb_correlation": lambda: eda.plot_correlations(res["corr"]),
        "07_cloudy_vs_clear_difference": lambda: eda.plot_cloudy_vs_clear_difference(df),
        "08_split_distributions": lambda: eda.plot_split_distributions(df),
        "09_representative_RICE1": lambda: eda.plot_representative(manifest, df, "RICE1"),
        "10_representative_RICE2": lambda: eda.plot_representative(manifest, df, "RICE2"),
        "11_cloud_coverage": lambda: eda.plot_coverage_histogram(df),
        "12_thin_vs_thick": lambda: eda.plot_thin_thick(df),
        "13_region_intensity": lambda: eda.plot_region_intensity(res["region_hist"]),
        "14_difference_by_region": lambda: eda.plot_difference_by_region(res["diff_hist"]),
        "15_coverage_vs_thickness": lambda: eda.plot_coverage_vs_thickness(df),
        "16_spatial_cloud_frequency": lambda: eda.plot_mask_heatmap(res["mask_mean"]),
        "17_identity_error_by_coverage": lambda: eda.plot_difficulty_by_coverage(df),
    }
    for name, fn in figs.items():
        fig = fn()
        fig.savefig(OUT / f"{name}.png")
        plt.close(fig)
    return list(figs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="reuse saved statistics, only redraw plots")
    args = ap.parse_args()
    manifest = load_manifest()
    if args.reuse and (OUT / "eda_arrays.npz").exists():
        res = load_eda(OUT)
    else:
        res = eda.compute_eda(manifest)
        save_eda(res, OUT)
        res = load_eda(OUT)
    insp = json.loads((PROJECT_ROOT / "results" / "metrics" / "inspection_summary.json").read_text())
    names = make_plots(res, manifest, insp)
    summary = summarise(res)
    summary["sar"] = "pending: SEN12MS-CR not yet available"
    (OUT / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"{len(names)} plots written to {OUT}")
    print(json.dumps({k: v for k, v in summary.items() if k != "pixel_stats"}, indent=1, default=str))


if __name__ == "__main__":
    main()
