"""Compare every evaluated reconstruction model on the same test tiles.

Reads results/metrics/ml_baselines/<profile>/summary.csv and results/metrics/recon/<profile>/*/summary.csv
(+ costs), writes results/metrics/comparison_<profile>.csv, plots in results/plots/comparison/<profile>/
and docs/results_<profile>.md. Only models whose result files exist are shown; nothing is filled in.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import PROJECT_ROOT  # noqa: E402
from src.visualization import style  # noqa: E402

DATASETS = ["RICE1", "RICE2", "SEN12MSCR"]
ORDER = ["identity", "random_forest", "xgboost", "autoencoder", "unet", "unet_in4_out4", "unet_in13_out4"]
LABEL = {"identity": "Identity (input)", "random_forest": "Random Forest", "xgboost": "XGBoost",
         "autoencoder": "Conv. autoencoder", "unet": "U-Net", "unet_in4_out4": "U-Net, RGB+NIR in/out",
         "unet_in13_out4": "U-Net, 13-band in (Phase 8)"}


def parse_run(dirname: str) -> tuple[str, str]:
    """'unet_SEN12MSCR_in13_out4' -> ('unet_in13_out4', 'SEN12MSCR'); 'unet_RICE2' -> ('unet', 'RICE2')."""
    arch, rest = dirname.split("_", 1)
    if "_in" in rest:
        ds, suffix = rest.split("_in", 1)
        return f"{arch}_in{suffix}", ds
    return arch, rest


def load(profile: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    res = PROJECT_ROOT / "results" / "metrics"
    frames, costs = [], []
    ml = res / "ml_baselines" / profile
    if (ml / "summary.csv").exists():
        frames.append(pd.read_csv(ml / "summary.csv"))
        c = pd.read_csv(ml / "costs.csv")
        costs += [{"dataset": r.dataset, "model": r.model, "parameters": f"{int(r.nodes):,} tree nodes",
                   "train_time_s": r.train_time_s, "inference_ms_per_tile": r.inference_ms_per_tile,
                   "checkpoint_mb": r.checkpoint_mb, "device": "CPU (RF) / GPU-trained (XGB)"} for r in c.itertuples()]
    for d in sorted((res / "recon" / profile).glob("*_*")):
        if not (d / "summary.csv").exists():
            continue
        s = pd.read_csv(d / "summary.csv")
        arch, ds_name = parse_run(d.name)
        s["model"] = s.model.where(s.model == "identity", arch)
        frames.append(s[s.model != "identity"] if frames else s)
        c = json.loads((d / "costs.json").read_text())
        costs.append({"dataset": ds_name, "model": arch, "parameters": f"{c['parameters']:,}",
                      "train_time_s": c["train_time_s"], "inference_ms_per_tile": c["inference_ms_per_tile"],
                      "checkpoint_mb": c["weights_mb"], "device": c["gpu"], "epochs": c["epochs_run"],
                      "best_epoch": c["best_epoch"]})
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["dataset", "model", "region"])
    df["order"] = df.model.map({m: i for i, m in enumerate(ORDER)})
    return df.sort_values(["dataset", "region", "order"]), pd.DataFrame(costs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="standard")
    args = ap.parse_args()
    style.apply()
    df, costs = load(args.profile)
    out = PROJECT_ROOT / "results" / "plots" / "comparison" / args.profile
    out.mkdir(parents=True, exist_ok=True)
    df.drop(columns="order").to_csv(PROJECT_ROOT / "results" / "metrics" / f"comparison_{args.profile}.csv", index=False)
    models = [m for m in ORDER if m in set(df.model)]
    colors = {m: style.SERIES[i] for i, m in enumerate(ORDER)}

    whole = df[df.region == "whole"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    w = 0.8 / len(models)
    for ax, metric, title in zip(axes, ("mae", "psnr", "ssim"), ("MAE (lower is better)", "PSNR dB (higher is better)",
                                                                 "SSIM (higher is better)")):
        for k, m in enumerate(models):
            v = [whole.query("dataset == @d and model == @m")[metric].squeeze() if len(whole.query("dataset == @d and model == @m")) else np.nan
                 for d in DATASETS]
            ax.bar(np.arange(3) + (k - (len(models) - 1) / 2) * w, v, w * 0.92, color=colors[m], label=LABEL[m])
        ax.set_xticks(range(3), DATASETS); ax.set_title(title)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Test tiles, whole image ({args.profile})", fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "01_whole_image.png"); plt.close(fig)

    r2 = df[(df.dataset == "RICE2") & (df.region != "whole")]
    if len(r2):
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        for ax, metric in zip(axes, ("mae", "psnr")):
            for k, m in enumerate(models):
                v = [r2.query("region == @r and model == @m")[metric].squeeze() if len(r2.query("region == @r and model == @m")) else np.nan
                     for r in ("cloud", "clear")]
                ax.bar(np.arange(2) + (k - (len(models) - 1) / 2) * w, v, w * 0.92, color=colors[m], label=LABEL[m])
            ax.set_xticks(range(2), ["cloud pixels", "clear pixels"]); ax.set_title(f"RICE-II {metric.upper()} by real-mask region")
        axes[0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "02_rice2_regions.png"); plt.close(fig)

    runs = sorted((PROJECT_ROOT / "checkpoints" / "recon" / args.profile).glob("*/history.csv"))
    if runs:
        fig, axes = plt.subplots(1, len(DATASETS), figsize=(16, 3.6))
        for ax, d in zip(axes, DATASETS):
            for h in runs:
                arch, ds = parse_run(h.parent.name)
                if ds != d:
                    continue
                H = pd.read_csv(h)
                ax.plot(H.epoch, H.val_mae, color=colors[arch], label=f"{LABEL[arch]} val")
                ax.plot(H.epoch, H.train_l1, color=colors[arch], ls="--", lw=1.2, label=f"{LABEL[arch]} train L1")
            ax.set_title(d); ax.set_xlabel("epoch"); ax.set_ylabel("MAE / L1")
            ax.legend(fontsize=7)
        fig.suptitle("Training curves (validation MAE; training L1 dashed)", fontweight="bold")
        fig.tight_layout(); fig.savefig(out / "03_training_curves.png"); plt.close(fig)

    cols = ["dataset", "region", "model", "images", "mae", "rmse", "psnr", "ssim", "pooled_r2"]
    tab = df[cols].rename(columns={"images": "tiles"}).copy()
    tab["model"] = tab.model.map(LABEL)
    L = [f"# Results ({args.profile} runs): reconstruction models on the test split", "",
         "Generated by `scripts/compare_models.py`. All models are evaluated on the same held-out test tiles "
         "(RICE: 4 x 256 px tiles per 512 px image; SEN12MS-CR: 256 px patches, RGB reflectance). Metrics are tile means; "
         "R² is pooled over all test pixels. Cloud / clear rows use the real RICE-II masks; the other datasets have none.", "",
         tab.round(4).to_markdown(index=False), "", "## Cost", "", costs.to_markdown(index=False), "",
         "Neural-network training and inference: " + (costs.device.dropna().iloc[-1] if len(costs) else "") +
         ". Inference time is per 256 px tile, model forward pass only (batched, after warm-up); tree-model time "
         "includes feature extraction on CPU.", "", "## Figures", ""]
    L += [f"- `results/plots/comparison/{args.profile}/{p.name}`" for p in sorted(out.glob("*.png"))]
    (PROJECT_ROOT / "docs" / f"results_{args.profile}.md").write_text("\n".join(L), encoding="utf-8")
    print(tab.round(4).to_string(index=False))
    print(costs.to_string(index=False))


if __name__ == "__main__":
    main()
