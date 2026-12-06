"""Phase 13: robustness and generalisation of the reconstruction models (standard profile, test splits only).

1. Cloud coverage  : tile-level coverage from the TRUE mask (RICE-II), 5 bins; per-model MAE, cloud MAE.
2. Thin vs thick   : RICE-II mask classes (white = thick, blue/yellow = thin), per-pixel MAE per class.
                     (Coverage is NOT optical thickness: they are reported separately.)
3. Terrain         : RICE-I / RICE-II terrain proxy from the manifest (clear-image brightness class).
4. SEN12MS-CR      : per season and per change-fraction bin (change_fraction is only a proxy for cloud amount;
                     SEN12MS-CR has no masks).
5. Cross-dataset   : RICE-I model on RICE-II test and RICE-II model on RICE-I test (unseen sensor scenes / cloud
                     types), compared with in-domain models and identity.
6. Radiometric perturbations of the TEST INPUT only (Gaussian noise, gain): a sensitivity check, not new data.
   No clouds are synthesised; the clear references are unchanged.
All test scenes are unseen by construction (scene-group splits, docs/preprocessing_report*.md).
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
from src.data.loaders import load_manifest  # noqa: E402
from src.data.rice import COVERAGE_BINS, COVERAGE_LABELS, load_mask, load_rgb_uint8, mask_classes  # noqa: E402
from src.evaluation.metrics import MetricAccumulator  # noqa: E402
from src.inference.reconstruct import load_recon_model, reconstruct  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402
from src.utils.device import get_device  # noqa: E402
from src.visualization import style  # noqa: E402

PERTURB = [("none", 0.0, 1.0), ("noise 0.01", 0.01, 1.0), ("noise 0.03", 0.03, 1.0),
           ("gain 0.9", 0.0, 0.9), ("gain 1.1", 0.0, 1.1)]
CHANGE_BINS = [0, 0.1, 0.3, 0.6, 1.0001]
CHANGE_LABELS = ["<10%", "10-30%", "30-60%", ">60%"]


def tiles(a):
    for oy in (0, 256):
        for ox in (0, 256):
            yield f"{oy}_{ox}", a[..., oy:oy + 256, ox:ox + 256]


def run_rice(models: dict, ds: str, device, limit=None, perturb=False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full-image inference of every model on the RICE test split -> per-tile metrics and thin/thick MAE."""
    man = load_manifest(ds)
    te = man[(man.split == "test") & ~man.excluded].reset_index(drop=True)
    if limit:
        te = te.head(limit)
    acc = MetricAccumulator()
    tt = []
    rng = np.random.default_rng(0)
    for r in te.itertuples():
        x = load_rgb_uint8(r.cloudy_path).astype(np.float32).transpose(2, 0, 1) / 255
        y = load_rgb_uint8(r.clear_path).astype(np.float32).transpose(2, 0, 1) / 255
        m = load_mask(r.mask_path) if r.has_mask else None
        cls = mask_classes(load_rgb_uint8(r.mask_path)) if r.has_mask else None
        conds = PERTURB if perturb else PERTURB[:1]
        noise = rng.standard_normal(x.shape).astype(np.float32)
        for pname, sd, gain in conds:
            xin = np.clip(x * gain + sd * noise, 0, 1)
            preds = {"identity": xin}
            for name, mdl in models.items():
                preds[name] = reconstruct(mdl, torch.from_numpy(xin)[None].to(device))[0].cpu().numpy()
            for name, p in preds.items():
                yt = dict(tiles(y)); mt = dict(tiles(m)) if m is not None else {}
                for o, pt in tiles(p):
                    acc.add(pt, yt[o], mt.get(o), model=name, perturbation=pname, uid=r.uid, origin=o, terrain=r.terrain)
                if cls is not None and pname == "none":
                    e = np.abs(p - y).mean(0)
                    tt.append({"model": name, "uid": r.uid, "thin_sum": float(e[cls == 1].sum()), "thin_n": int((cls == 1).sum()),
                               "thick_sum": float(e[cls == 2].sum()), "thick_n": int((cls == 2).sum())})
    per = acc.per_image()
    per["dataset"] = ds
    if "cloud_n" in per:
        per["tile_coverage"] = per.cloud_n.fillna(0) / 65536
        per["coverage_bin"] = pd.cut(per.tile_coverage, COVERAGE_BINS, labels=COVERAGE_LABELS, right=False)
    return per, pd.DataFrame(tt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="standard")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    prof = args.profile
    device = get_device("auto")
    style.apply()
    ck = PROJECT_ROOT / "checkpoints" / "recon" / prof
    out = PROJECT_ROOT / "results" / "robustness" / prof
    out.mkdir(parents=True, exist_ok=True)
    load = lambda run: load_recon_model(ck / run / "best.pt", device)[0]  # noqa: E731
    report = {}

    # ---- RICE-II test: in-domain U-Net / autoencoder + cross-dataset RICE-I U-Net, with perturbations
    pick = lambda d: {k: load(v) for k, v in d.items() if (ck / v / "best.pt").exists()}  # noqa: E731  (missing runs skipped)
    m2 = pick({"unet_RICE2": "unet_RICE2", "autoencoder_RICE2": "autoencoder_RICE2", "unet_RICE1 (cross)": "unet_RICE1"})
    per2, tt2 = run_rice(m2, "RICE2", device, args.limit, perturb=True)
    m1 = pick({"unet_RICE1": "unet_RICE1", "autoencoder_RICE1": "autoencoder_RICE1", "unet_RICE2 (cross)": "unet_RICE2"})
    per1, _ = run_rice(m1, "RICE1", device, args.limit, perturb=False)
    per = pd.concat([per1, per2], ignore_index=True)
    per.to_csv(out / "per_tile.csv", index=False)

    clean = per[per.perturbation == "none"]
    cross = clean.groupby(["dataset", "model"]).agg(tiles=("whole_mae", "size"), mae=("whole_mae", "mean"),
                                                   psnr=("whole_psnr", "mean"), ssim=("whole_ssim", "mean")).reset_index()
    cross.to_csv(out / "cross_dataset.csv", index=False)
    r2c = clean[clean.dataset == "RICE2"]
    cov = r2c.groupby(["coverage_bin", "model"], observed=False).agg(tiles=("whole_mae", "size"), whole_mae=("whole_mae", "mean"),
                                                                     cloud_mae=("cloud_mae", "mean"), clear_mae=("clear_mae", "mean")).reset_index()
    cov.to_csv(out / "rice2_by_coverage.csv", index=False)
    g = tt2.groupby("model")[["thin_sum", "thin_n", "thick_sum", "thick_n"]].sum()
    thin = pd.DataFrame({"thin_mae": g.thin_sum / g.thin_n, "thick_mae": g.thick_sum / g.thick_n,
                         "thin_pixels": g.thin_n, "thick_pixels": g.thick_n}).reset_index()
    thin.to_csv(out / "rice2_thin_thick.csv", index=False)
    terr = clean.groupby(["dataset", "terrain", "model"]).agg(tiles=("whole_mae", "size"), mae=("whole_mae", "mean")).reset_index()
    terr.to_csv(out / "by_terrain.csv", index=False)
    pert = per[per.dataset == "RICE2"].groupby(["perturbation", "model"]).agg(mae=("whole_mae", "mean"), psnr=("whole_psnr", "mean"),
                                                                               ssim=("whole_ssim", "mean")).reset_index()
    pert.to_csv(out / "rice2_perturbations.csv", index=False)

    # ---- SEN12MS-CR: per season / change-fraction bin from the Phase 6 per-tile metrics (no re-inference)
    s12 = PROJECT_ROOT / "results" / "metrics" / "recon" / prof / "unet_SEN12MSCR" / "per_tile.csv"
    if s12.exists():
        pt = pd.read_csv(s12)
        man = load_manifest("SEN12MSCR")[["uid", "season", "change_fraction"]]
        pt = pt.merge(man, on="uid")
        pt["change_bin"] = pd.cut(pt.change_fraction, CHANGE_BINS, labels=CHANGE_LABELS, right=False)
        sea = pt.groupby(["season", "model"]).agg(tiles=("whole_mae", "size"), mae=("whole_mae", "mean"), psnr=("whole_psnr", "mean"),
                                                  ssim=("whole_ssim", "mean")).reset_index()
        chg = pt.groupby(["change_bin", "model"], observed=False).agg(tiles=("whole_mae", "size"), mae=("whole_mae", "mean")).reset_index()
        sea.to_csv(out / "sen12_by_season.csv", index=False); chg.to_csv(out / "sen12_by_change.csv", index=False)
        report["sen12_by_season"] = sea.round(4).to_dict("records"); report["sen12_by_change"] = chg.round(4).to_dict("records")
    report.update(cross_dataset=cross.round(4).to_dict("records"), rice2_thin_thick=thin.round(4).to_dict("records"),
                  rice2_by_coverage=cov.round(4).to_dict("records"), perturbations=pert.round(4).to_dict("records"))
    (out / "robustness_summary.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    for name, df in (("cross-dataset", cross), ("RICE-II thin/thick", thin), ("RICE-II coverage", cov), ("perturbations", pert)):
        print(f"\n== {name}\n{df.round(4).to_string(index=False)}")

    # ---- plots
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    models2 = ["identity", "unet_RICE2", "autoencoder_RICE2", "unet_RICE1 (cross)"]
    cols = {"identity": "#9a9a9a", "unet_RICE2": style.SERIES[0], "autoencoder_RICE2": style.SERIES[1], "unet_RICE1 (cross)": style.SERIES[6]}
    models2 = [m for m in models2 if m in set(cov.model)]
    for mname in models2:
        d = cov[cov.model == mname]
        axes[0].plot(d.coverage_bin.astype(str), d.whole_mae, marker="o", color=cols[mname], label=mname)
    axes[0].set_title("RICE-II test: MAE by tile cloud coverage"); axes[0].set_xlabel("cloud coverage (true mask)")
    axes[0].set_ylabel("mean tile MAE"); axes[0].legend(fontsize=8)
    xx = np.arange(len(models2))
    th = thin.set_index("model").reindex(models2)
    axes[1].bar(xx - 0.2, th.thin_mae, 0.38, color=style.SERIES[3], label="thin cloud pixels")
    axes[1].bar(xx + 0.2, th.thick_mae, 0.38, color=style.SERIES[7], label="thick cloud pixels")
    axes[1].set_xticks(xx, [m.replace("_", "\n", 1) for m in models2], fontsize=8); axes[1].legend(fontsize=8)
    axes[1].set_title("RICE-II test: per-pixel MAE, thin vs thick")
    for k, mname in enumerate(models2):
        d = pert[pert.model == mname].set_index("perturbation").reindex([p[0] for p in PERTURB])
        axes[2].plot(range(len(PERTURB)), d.mae, marker="o", color=cols[mname], label=mname)
    axes[2].set_xticks(range(len(PERTURB)), [p[0] for p in PERTURB], fontsize=8)
    axes[2].set_title("RICE-II test: input radiometric perturbations"); axes[2].set_ylabel("mean tile MAE"); axes[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "01_rice2_robustness.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, ds in zip(ax, ("RICE1", "RICE2")):
        d = cross[cross.dataset == ds]
        colour = lambda m: "#9a9a9a" if m == "identity" else (style.SERIES[6] if "cross" in m else  # noqa: E731
                                                                style.SERIES[1] if "autoencoder" in m else style.SERIES[0])
        a.bar(range(len(d)), d.mae, color=[colour(m) for m in d.model])
        for j, v in enumerate(d.mae):
            a.text(j, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
        a.set_xticks(range(len(d)), [m.replace(" ", "\n") for m in d.model], fontsize=8); a.set_title(f"{ds} test: in-domain vs cross-dataset")
        a.set_ylabel("mean tile MAE")
    fig.tight_layout(); fig.savefig(out / "02_cross_dataset.png"); plt.close(fig)


if __name__ == "__main__":
    main()
