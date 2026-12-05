"""Phase 5 report: plots + markdown from results/metrics/ml_baselines/<profile>/ (no recomputation of models)."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loaders import load_manifest  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402
from src.visualization import style  # noqa: E402

MODELS = ["identity", "random_forest", "xgboost"]
LABEL = {"identity": "identity (input)", "random_forest": "Random Forest", "xgboost": "XGBoost"}
COLORS = dict(zip(MODELS, style.SERIES))
DATASETS = ["RICE1", "RICE2", "SEN12MSCR"]
COVER = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]


def bars(ax, table: pd.DataFrame, metric: str, title: str):
    x = np.arange(len(DATASETS))
    w = 0.26
    for k, m in enumerate(MODELS):
        v = [table.query("dataset == @d and model == @m")[metric].squeeze() if len(table.query("dataset == @d and model == @m")) else np.nan
             for d in DATASETS]
        ax.bar(x + (k - 1) * w, v, w * 0.92, color=COLORS[m], label=LABEL[m])
        for xi, vi in zip(x + (k - 1) * w, v):
            if np.isfinite(vi):
                ax.text(xi, vi, f"{vi:.3f}" if metric != "psnr" else f"{vi:.1f}", ha="center", va="bottom", fontsize=7, color=style.TEXT2)
    ax.set_xticks(x, DATASETS); ax.set_title(title)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="standard")
    args = ap.parse_args()
    style.apply()
    src = PROJECT_ROOT / "results" / "metrics" / "ml_baselines" / args.profile
    out = PROJECT_ROOT / "results" / "plots" / "ml_baselines" / args.profile
    out.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(src / "summary.csv")
    tiles = pd.read_csv(src / "per_tile.csv")
    costs = pd.read_csv(src / "costs.csv")
    imp = pd.read_csv(src / "feature_importance.csv", index_col=0)
    sel = json.loads((src / "selection.json").read_text())

    whole = summ[summ.region == "whole"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    bars(axes[0], whole, "mae", "MAE (lower is better)")
    bars(axes[1], whole, "psnr", "PSNR dB (higher is better)")
    bars(axes[2], whole, "ssim", "SSIM (higher is better)")
    axes[0].legend(loc="upper left")
    fig.suptitle(f"Classical baselines on test tiles, whole image ({args.profile})", fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "01_whole_image_metrics.png"); plt.close(fig)

    r2 = summ[(summ.dataset == "RICE2") & (summ.region != "whole")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, metric in zip(axes, ("mae", "psnr")):
        x = np.arange(2)
        for k, m in enumerate(MODELS):
            v = [r2.query("region == @r and model == @m")[metric].squeeze() for r in ("cloud", "clear")]
            ax.bar(x + (k - 1) * 0.26, v, 0.24, color=COLORS[m], label=LABEL[m])
        ax.set_xticks(x, ["cloud pixels", "clear pixels"]); ax.set_title(f"RICE-II {metric.upper()} by mask region")
    axes[0].legend()
    fig.tight_layout(); fig.savefig(out / "02_rice2_regions.png"); plt.close(fig)

    m2 = load_manifest("RICE2").set_index("uid")
    t2 = tiles[tiles.dataset == "RICE2"].copy()
    t2["coverage_bin"] = t2.uid.map(m2.coverage_bin)
    g = t2.groupby(["coverage_bin", "model"]).whole_mae.mean().unstack().reindex(COVER)
    n = t2[t2.model == "identity"].groupby("coverage_bin").size().reindex(COVER)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for m in MODELS:
        ax.plot(range(len(COVER)), g[m], marker="o", color=COLORS[m], label=LABEL[m])
    ax.set_xticks(range(len(COVER)), [f"{c}\n(n={int(k) if np.isfinite(k) else 0} tiles)" for c, k in zip(COVER, n)])
    ax.set_xlabel("cloud coverage of the source image (real RICE-II masks)"); ax.set_ylabel("MAE"); ax.legend()
    ax.set_title("RICE-II whole-tile MAE by coverage group")
    fig.tight_layout(); fig.savefig(out / "03_rice2_by_coverage.png"); plt.close(fig)

    top = imp.mean(axis=1).sort_values(ascending=False).index[:15]
    fig, axes = plt.subplots(1, len(imp.columns), figsize=(3.1 * len(imp.columns), 4.6), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), imp.columns):
        ax.barh(range(len(top)), imp.loc[top, c], color=style.SERIES[0])
        ax.set_title(c.replace("/", "\n"), fontsize=9)
    np.atleast_1d(axes)[0].set_yticks(range(len(top)), top); np.atleast_1d(axes)[0].invert_yaxis()
    fig.suptitle("Feature importance (15 most important on average)", fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "04_feature_importance.png"); plt.close(fig)

    # markdown
    cols = ["dataset", "model", "region", "images", "mae", "rmse", "psnr", "ssim", "pooled_r2"]
    tab = summ[cols].rename(columns={"images": "tiles"}).copy()
    tab = tab.sort_values(["dataset", "region", "model"], key=lambda s: s.map(
        {**{d: i for i, d in enumerate(DATASETS)}, **{"whole": 0, "cloud": 1, "clear": 2}, **{m: i for i, m in enumerate(MODELS)}}).fillna(9))
    L = [f"# Phase 5 Results: Classical ML Baselines ({args.profile} run)", "",
         "Generated by `scripts/report_ml_baselines.py` from `results/metrics/ml_baselines/" + args.profile + "/`. "
         "Every number is measured on the held-out test split; nothing is estimated or copied.", "",
         "## Setup", "",
         "- Per-pixel regression of the residual (clear - cloudy) from 26 features of the cloudy tile only "
         "(spectral, dark channel, local mean/std at 7/15/31 px, edges, position, tile statistics). See `src/models/pixel_features.py`.",
         "- One model per dataset. Training pixels come from random 256 px crops of training images; RICE-II sampling "
         "is balanced cloud/clear using the real masks. Hyper-parameters are chosen on validation pixels; test is used only at the end.",
         "- Evaluation on the same 256 px test tiles the neural models will use (RICE: 4 tiles per 512 px image; SEN12MS-CR: the patch). "
         "Metrics are the mean over tiles. R² is reported pooled over all test pixels only: per-tile R² is unstable on flat tiles (ocean, desert) whose tiny target variance gives values below -1000. RICE values are in [0, 1] (uint8 / 255); "
         "SEN12MS-CR values are reflectance in [0, 1] (RGB bands B4, B3, B2).",
         "- Cloud / clear rows exist only for RICE-II, the only dataset with real masks.", "",
         "## Test metrics", "", tab.round(4).to_markdown(index=False), "",
         "## Hyper-parameter selection (validation pixel MAE)", ""]
    for k, v in sel.items():
        L.append(f"- {k}: " + "; ".join(f"{p} → {s:.4f}" for p, s in zip(v["grid"], v["val_mae"])) + f". Selected {v['selected']}.")
    L += ["", "## Cost", "", costs.round(3).to_markdown(index=False), "",
          "## Figures", ""] + [f"- `results/plots/ml_baselines/{args.profile}/{p.name}`" for p in sorted(out.glob("*.png"))]
    (PROJECT_ROOT / "docs" / f"results_ml_baselines_{args.profile}.md").write_text("\n".join(L), encoding="utf-8")
    print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
