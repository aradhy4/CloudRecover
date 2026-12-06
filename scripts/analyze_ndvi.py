"""Phases 8 / 14: multispectral auxiliary input (SAR substitute) and NDVI preservation on SEN12MS-CR (test split).

Runs compared on the same SEN12MS-CR test tiles:
  unet_SEN12MSCR             RGB in  -> RGB out        (Phase 6, optical-only baseline)
  unet_SEN12MSCR_in4_out4    RGB+NIR in -> RGB+NIR out
  unet_SEN12MSCR_in13_out4   all 13 S2 bands in -> RGB+NIR out   (auxiliary-band fusion, ablation row F)
SAR (Sentinel-1) is NOT available in the downloaded archive; the extra Sentinel-2 bands are an auxiliary-input
substitute and are reported as such, never as SAR results.
NDVI = (B8 - B4) / (B8 + B4) from reflectance; NDVI MAE is computed per tile against the clear reference.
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
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loaders import load_manifest, make_dataset  # noqa: E402
from src.data.sen12mscr import DISPLAY_GAIN  # noqa: E402
from src.inference.reconstruct import load_recon_model, reconstruct  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402
from src.utils.device import get_device  # noqa: E402
from src.visualization import style  # noqa: E402

RUNS = {"unet_SEN12MSCR": "RGB -> RGB", "unet_SEN12MSCR_in4_out4": "RGB+NIR -> RGB+NIR",
        "unet_SEN12MSCR_in13_out4": "13 bands -> RGB+NIR"}
CHANGE_BINS = [0, 0.1, 0.3, 0.6, 1.0001]
CHANGE_LABELS = ["<10%", "10-30%", "30-60%", ">60%"]


def ndvi(a):
    return (a[3] - a[0]) / (a[3] + a[0] + 1e-6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="standard")
    ap.add_argument("--examples", type=int, default=5)
    args = ap.parse_args()
    prof = args.profile
    style.apply()
    met = PROJECT_ROOT / "results" / "metrics" / "recon" / prof
    out = PROJECT_ROOT / "results" / "ndvi" / prof
    out.mkdir(parents=True, exist_ok=True)
    man = load_manifest("SEN12MSCR")[["uid", "season", "change_fraction"]]

    rows = []
    for run, desc in RUNS.items():
        f = met / run / "summary.csv"
        if not f.exists():
            print(f"missing {run}: skipped"); continue
        s = pd.read_csv(f)
        for _, r in s[s.region == "whole"].iterrows():
            rows.append({"run": run, "input_output": desc if r.model != "identity" else "identity (input)", "model": r.model,
                         "mae": r.mae, "psnr": r.psnr, "ssim": r.ssim, "pooled_r2": r.get("pooled_r2", np.nan), "tiles": r.images})
    rgb = pd.DataFrame(rows).drop_duplicates(subset=["model"]).reset_index(drop=True)
    rgb.to_csv(out / "rgb_metrics_by_input.csv", index=False)

    nd = []
    for run in list(RUNS)[1:]:
        f = met / run / "nir_ndvi_per_tile.csv"
        if f.exists():
            nd.append(pd.read_csv(f).assign(run=run))
    report = {"rgb_by_input": rgb.round(4).to_dict("records")}
    if nd:
        nd = pd.concat(nd).merge(man, on="uid")
        nruns = [r for r in list(RUNS)[1:] if r in set(nd.run)]       # NIR-output runs that exist
        nd["change_bin"] = pd.cut(nd.change_fraction, CHANGE_BINS, labels=CHANGE_LABELS, right=False)
        cols = ["nir_mae_model", "nir_mae_identity", "ndvi_mae_model", "ndvi_mae_identity"]
        overall = nd.groupby("run")[cols].mean().reset_index()
        season = nd.groupby(["run", "season"])[cols].mean().reset_index()
        change = nd.groupby(["run", "change_bin"], observed=False)[cols].mean().reset_index()
        for n_, d in (("ndvi_overall", overall), ("ndvi_by_season", season), ("ndvi_by_change", change)):
            d.to_csv(out / f"{n_}.csv", index=False); report[n_] = d.round(4).to_dict("records")
        print(overall.round(4).to_string(index=False)); print(season.round(4).to_string(index=False))

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
        axes[0].bar(range(len(rgb)), rgb.mae, color=["#9a9a9a" if m == "identity" else style.SERIES[k % 8] for k, m in enumerate(rgb.model)])
        for j, v in enumerate(rgb.mae):
            axes[0].text(j, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
        axes[0].set_xticks(range(len(rgb)), [d.replace(" -> ", "\n-> ") for d in rgb.input_output], fontsize=8)
        axes[0].set_title("SEN12MS-CR test: RGB MAE by input bands"); axes[0].set_ylabel("mean tile MAE (reflectance)")
        seasons = sorted(nd.season.unique())
        xx = np.arange(len(seasons)); w = 0.26
        ident = nd[nd.run == nruns[0]].groupby("season").ndvi_mae_identity.mean().reindex(seasons)
        axes[1].bar(xx - w, ident, w, color="#9a9a9a", label="identity (cloudy NDVI)")
        for k, run in enumerate(nruns):
            d = season[season.run == run].set_index("season").reindex(seasons)
            axes[1].bar(xx + k * w, d.ndvi_mae_model, w, color=style.SERIES[k + 1], label=RUNS[run])
        axes[1].set_xticks(xx, seasons); axes[1].set_title("NDVI MAE by season"); axes[1].legend(fontsize=8)
        xx = np.arange(len(CHANGE_LABELS))
        ident = nd[nd.run == nruns[0]].groupby("change_bin", observed=False).ndvi_mae_identity.mean().reindex(CHANGE_LABELS)
        axes[2].plot(xx, ident, marker="o", color="#9a9a9a", label="identity")
        for k, run in enumerate(nruns):
            d = change[change.run == run].set_index("change_bin").reindex(CHANGE_LABELS)
            axes[2].plot(xx, d.ndvi_mae_model, marker="o", color=style.SERIES[k + 1], label=RUNS[run])
        axes[2].set_xticks(xx, CHANGE_LABELS); axes[2].set_xlabel("changed-pixel fraction (cloud proxy)")
        axes[2].set_title("NDVI MAE by change fraction"); axes[2].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "01_ndvi_summary.png"); plt.close(fig)

        # example NDVI maps (shared inference function)
        device = get_device("auto")
        ck = PROJECT_ROOT / "checkpoints" / "recon" / prof / "unet_SEN12MSCR_in13_out4" / "best.pt"
        if ck.exists():
            model, info = load_recon_model(ck, device)
            te = make_dataset("SEN12MSCR", "test", bands="all_rgbn_first", cache=False)
            ids = np.linspace(0, len(te) - 1, args.examples).astype(int)
            fig, axes = plt.subplots(len(ids), 5, figsize=(14, 2.9 * len(ids)))
            for i, k in enumerate(ids):
                b = te[int(k)]
                x, y = b["cloudy"].numpy(), b["clear"].numpy()
                p = reconstruct(model, torch.from_numpy(x[:13])[None].to(device))[0].cpu().numpy()
                rgbv = lambda a: np.clip(np.transpose(a[:3], (1, 2, 0)) / DISPLAY_GAIN, 0, 1)  # noqa: E731
                panels = [(rgbv(x), "cloudy RGB"), (ndvi(x), "cloudy NDVI"), (ndvi(p), "reconstructed NDVI (13-band model)"),
                          (ndvi(y), "clear NDVI"), (rgbv(p), "reconstructed RGB")]
                for j, (im, t) in enumerate(panels):
                    a = axes[i, j]
                    a.imshow(im, cmap="RdYlGn", vmin=-0.2, vmax=0.8) if im.ndim == 2 else a.imshow(im)
                    a.set_xticks([]); a.set_yticks([])
                    if i == 0:
                        a.set_title(t, fontsize=9)
                axes[i, 0].set_ylabel(b["uid"], fontsize=7)
            fig.tight_layout(); fig.savefig(out / "02_ndvi_examples.png", dpi=90); plt.close(fig)
    (out / "ndvi_summary.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(rgb.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
