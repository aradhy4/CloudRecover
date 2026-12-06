"""Phase 9: MC Dropout uncertainty for the trained U-Nets (T = 5, 10, 20, 30 passes).

  python scripts/analyze_uncertainty.py --profile standard [--runs unet_RICE1 unet_RICE2 unet_SEN12MSCR]

One 30-pass MC run per batch; T = 5/10/20 use the first T samples of the same sequence (nested).
Validation: calibration scale s (sigma -> std), isotonic error model (sigma -> expected |error|) and the
recommended T (smallest T whose validation AUSE is within 5 % of the best). Test: everything reported.
Uncertainty statistics use 4,096 fixed random pixels per tile; image metrics use every pixel.
Outputs: results/uncertainty/<profile>/<run>/{summary.json, per_T.csv, curves.npz, calibration.json}, plots.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loaders import make_dataset  # noqa: E402
from src.evaluation.metrics import MetricAccumulator  # noqa: E402
from src.inference.reconstruct import load_recon_model  # noqa: E402
from src.uncertainty.mc_dropout import mc_predict  # noqa: E402
from src.uncertainty.metrics import (ErrorModel, correlations, fit_scale, interval_coverage,  # noqa: E402
                                     reliability_bins, risk_coverage, sparsification)
from src.utils.config import PROJECT_ROOT  # noqa: E402
from src.utils.device import get_device  # noqa: E402
from src.visualization import style  # noqa: E402

T_LIST = (5, 10, 20, 30)
PX_PER_TILE = 4096
BANDS_FOR = {3: "rgb", 4: "rgbn", 13: "all_rgbn_first"}


def run_split(model, info, split: str, batch: int, device, with_images: bool, n_examples: int = 0):
    """Returns per-T pixel samples {T: dict(err, sig, resid, rsig, region)}, MetricAccumulator per T, examples, ms/tile."""
    name, nin, nout = info["dataset"], info["in_bands"], info["out_bands"]
    ds = make_dataset(name, split, cache=False, bands=BANDS_FOR[max(nin, nout)])
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=4 if name == "SEN12MSCR" else 0)
    rng = np.random.default_rng(123)
    px = {T: {"err": [], "sig": [], "resid": [], "rsig": [], "region": []} for T in T_LIST}
    acc = {T: MetricAccumulator() for T in T_LIST} if with_images else None
    examples, k, t_total, n_tiles = [], 0, 0.0, 0
    ex_ids = set(np.linspace(0, len(ds) - 1, n_examples).astype(int).tolist()) if n_examples else set()
    for b in dl:
        x = b["cloudy"][:, :nin]
        y = b["clear"][:, :3].numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        _, _, samples = mc_predict(model, x, passes=max(T_LIST), seed=k, return_samples=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_total += time.time() - t0
        samples = samples[:, :, :3]                         # RGB
        for T in T_LIST:
            s = samples[:T]
            mu = s.mean(0)
            sd = (s - mu).pow(2).mean(0).sqrt()
            mu, sd = mu.cpu().numpy(), sd.cpu().numpy()
            for i in range(len(mu)):
                flat = np.random.default_rng(k * 1000 + i).choice(mu.shape[-1] * mu.shape[-2], PX_PER_TILE, replace=False)
                m_i = mu[i].reshape(3, -1)[:, flat]; y_i = y[i].reshape(3, -1)[:, flat]; s_i = sd[i].reshape(3, -1)[:, flat]
                px[T]["err"].append(np.abs(m_i - y_i).mean(0)); px[T]["sig"].append(s_i.mean(0))
                px[T]["resid"].append((m_i - y_i).ravel()); px[T]["rsig"].append(s_i.ravel())
                reg = (b["mask"][i, 0].numpy().ravel()[flat] > 0.5).astype(np.int8) if b["has_mask"][i] > 0 else np.full(PX_PER_TILE, -1, np.int8)
                px[T]["region"].append(reg)
                if with_images:
                    mask = b["mask"][i, 0].numpy() if b["has_mask"][i] > 0 else None
                    acc[T].add(mu[i], y[i], mask, model=f"mc{T}", dataset=name, uid=b["uid"][i])
                    if T == 20 and (k + i) in ex_ids:
                        examples.append((b["cloudy"][i, :3].numpy(), mu[i], sd[i].mean(0), np.abs(mu[i] - y[i]).mean(0), y[i], b["uid"][i]))
        k += len(x)
        n_tiles += len(x)
    for T in T_LIST:
        px[T] = {key: np.concatenate(v) for key, v in px[T].items()}
    return px, acc, examples, 1000 * t_total / max(n_tiles, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="standard")
    ap.add_argument("--runs", nargs="*", default=["unet_RICE1", "unet_RICE2", "unet_SEN12MSCR"])
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    device = get_device("auto")
    style.apply()
    rows = []
    for run in args.runs:
        ck = PROJECT_ROOT / "checkpoints" / "recon" / args.profile / run / "best.pt"
        if not ck.exists():
            print(f"skip {run}: no checkpoint"); continue
        out = PROJECT_ROOT / "results" / "uncertainty" / args.profile / run
        out.mkdir(parents=True, exist_ok=True)
        model, info = load_recon_model(ck, device)
        name = info["dataset"]
        print(f"=== {run}: validation")
        pv, _, _, _ = run_split(model, info, "val", args.batch, device, with_images=False)
        cal, val_ause = {}, {}
        for T in T_LIST:
            v = pv[T]
            cal[T] = {"scale": fit_scale(v["resid"], v["rsig"]), "error_model": ErrorModel().fit(v["sig"], v["err"]).state()}
            val_ause[T] = sparsification(v["err"], v["sig"])["ause"]
        best = min(val_ause.values())
        t_rec = min(T for T in T_LIST if val_ause[T] <= best * 1.05)
        print(f"  val AUSE {val_ause} -> recommended T = {t_rec}")
        print(f"=== {run}: test")
        pt, acc, examples, ms = run_split(model, info, "test", args.batch, device, with_images=True, n_examples=6)
        per_T, curves = [], {}
        for T in T_LIST:
            t = pt[T]
            sp = sparsification(t["err"], t["sig"])
            cov_raw = interval_coverage(t["resid"], t["rsig"], 1.0)
            cov_cal = interval_coverage(t["resid"], t["rsig"], cal[T]["scale"])
            rb = reliability_bins(t["resid"], t["rsig"], cal[T]["scale"])
            summ = acc[T].summary()
            whole = summ[summ.region == "whole"].iloc[0]
            rec = {"run": run, "dataset": name, "T": T, "mae": whole.mae, "psnr": whole.psnr, "ssim": whole.ssim,
                   **correlations(t["err"], t["sig"]), "ause": sp["ause"], "aurg": sp["aurg"], "val_ause": val_ause[T],
                   "scale_from_val": cal[T]["scale"], "uce_calibrated": rb["uce"],
                   **{f"coverage_raw_{k}": v for k, v in cov_raw.items()}, **{f"coverage_cal_{k}": v for k, v in cov_cal.items()},
                   **{f"risk_at_{k}": v for k, v in risk_coverage(t["err"], t["sig"]).items()},
                   "mean_sigma": float(t["sig"].mean()), "mc_ms_per_tile_30_passes": ms, "mc_ms_per_tile_est": ms * T / max(T_LIST)}
            if (t["region"] >= 0).any():
                for rv, rn in ((1, "cloud"), (0, "clear")):
                    m = t["region"] == rv
                    rec[f"{rn}_mean_sigma"] = float(t["sig"][m].mean()); rec[f"{rn}_mean_err"] = float(t["err"][m].mean())
                    rec[f"{rn}_spearman"] = correlations(t["err"][m], t["sig"][m])["spearman"]
                cloud_r = summ[summ.region == "cloud"]
                if len(cloud_r):
                    rec["cloud_mae"] = float(cloud_r.mae.iloc[0]); rec["clear_mae"] = float(summ[summ.region == "clear"].mae.iloc[0])
            per_T.append(rec)
            curves[T] = (sp, rb)
            acc[T].per_image().to_csv(out / f"per_tile_T{T}.csv", index=False)
        df = pd.DataFrame(per_T)
        df.to_csv(out / "per_T.csv", index=False)
        (out / "calibration.json").write_text(json.dumps({"recommended_T": t_rec, "val_ause": val_ause,
                                                          "per_T": {str(T): cal[T] for T in T_LIST}}, indent=1), encoding="utf-8")
        np.savez_compressed(out / "curves.npz", **{f"T{T}_{k}": np.asarray(v) for T, (sp, rb) in curves.items()
                                                  for k, v in {**{f"sp_{a}": sp[a] for a in ("fractions", "uncertainty", "oracle")},
                                                               **{f"rb_{a}": rb[a] for a in ("pred_sigma", "obs_rmse", "count")}}.items()})
        rows += per_T
        print(df[["T", "mae", "psnr", "spearman", "pearson", "ause", "coverage_raw_0.90", "coverage_cal_0.90", "mc_ms_per_tile_est"]].round(4).to_string(index=False))

        # plots
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
        for T, col in zip(T_LIST, style.SERIES):
            sp, rb = curves[T]
            axes[0].plot(sp["fractions"], sp["uncertainty"], color=col, label=f"T={T} (AUSE {sp['ause']:.3f})")
        axes[0].plot(curves[30][0]["fractions"], curves[30][0]["oracle"], color="#888888", ls="--", label="oracle")
        axes[0].set_xlabel("fraction of most-uncertain pixels removed"); axes[0].set_ylabel("mean error (relative)")
        axes[0].set_title("Sparsification"); axes[0].legend(fontsize=8)
        sp, rb = curves[t_rec]
        lim = max(rb["pred_sigma"].max(), rb["obs_rmse"].max()) * 1.05
        axes[1].plot([0, lim], [0, lim], color="#bbbbbb", ls="--", lw=1)
        axes[1].plot(rb["pred_sigma"], rb["obs_rmse"], marker="o", color=style.SERIES[0], label=f"calibrated (s={cal[t_rec]['scale']:.2f} from val)")
        rb_raw = reliability_bins(pt[t_rec]["resid"], pt[t_rec]["rsig"], 1.0)
        axes[1].plot(rb_raw["pred_sigma"], rb_raw["obs_rmse"], marker="o", color=style.SERIES[1], label="raw MC std")
        axes[1].set_xlabel("predicted std"); axes[1].set_ylabel("observed RMSE"); axes[1].set_title(f"Reliability diagram (T={t_rec})")
        axes[1].legend(fontsize=8)
        x = np.arange(4)
        r = df[df["T"] == t_rec].iloc[0]
        axes[2].bar(x - 0.2, [r[f"coverage_raw_{p}"] for p in ("0.50", "0.80", "0.90", "0.95")], 0.38, color=style.SERIES[1], label="raw")
        axes[2].bar(x + 0.2, [r[f"coverage_cal_{p}"] for p in ("0.50", "0.80", "0.90", "0.95")], 0.38, color=style.SERIES[0], label="calibrated")
        axes[2].scatter(x, [0.5, 0.8, 0.9, 0.95], color=style.TEXT, marker="_", s=400, zorder=3, label="nominal")
        axes[2].set_xticks(x, ["50%", "80%", "90%", "95%"]); axes[2].set_ylim(0, 1); axes[2].set_title("Interval coverage (test)")
        axes[2].legend(fontsize=8)
        fig.suptitle(f"{run}: MC Dropout uncertainty (test split)", fontweight="bold")
        fig.tight_layout(); fig.savefig(out / "01_uncertainty_quality.png"); plt.close(fig)

        disp = (lambda a: np.clip(np.transpose(a, (1, 2, 0)) / 0.3, 0, 1)) if name == "SEN12MSCR" else (lambda a: np.clip(np.transpose(a, (1, 2, 0)), 0, 1))
        n = len(examples)
        if n:
            fig, axes = plt.subplots(n, 5, figsize=(14, 2.8 * n))
            axes = np.atleast_2d(axes)
            vmax = float(np.percentile(np.concatenate([e[2].ravel() for e in examples]), 99))
            emax = float(np.percentile(np.concatenate([e[3].ravel() for e in examples]), 99))
            for i, (c, mu, sd, er, y, uid) in enumerate(examples):
                for j, (im, t) in enumerate(((disp(c), "cloudy"), (disp(mu), "MC mean (T=20)"), (disp(y), "clear reference"))):
                    axes[i, j].imshow(im); axes[i, j].set_title(t if i == 0 else "", fontsize=9)
                axes[i, 3].imshow(sd, cmap="magma", vmin=0, vmax=vmax); axes[i, 4].imshow(er, cmap="magma", vmin=0, vmax=emax)
                axes[i, 0].set_ylabel(uid, fontsize=8)
                if i == 0:
                    axes[i, 3].set_title("MC std (uncertainty)", fontsize=9); axes[i, 4].set_title("|error|", fontsize=9)
            for a in axes.flat:
                a.set_xticks([]); a.set_yticks([])
            fig.tight_layout(); fig.savefig(out / "02_examples.png", dpi=100); plt.close(fig)
    if rows:
        allr = pd.DataFrame(rows)
        allr.to_csv(PROJECT_ROOT / "results" / "uncertainty" / args.profile / "summary_all.csv", index=False)


if __name__ == "__main__":
    main()
