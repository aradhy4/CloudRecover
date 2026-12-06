"""Check that reconstructed images match the reported metrics, and save them losslessly.

For every trained reconstruction run (checkpoints/recon/<profile>/<run>/best.pt):
  1. Consistency: re-run the shared inference function (src/inference/reconstruct.py) on evenly spaced test
     tiles, recompute the metrics and compare with results/metrics/recon/<profile>/<run>/per_tile.csv.
     Any difference above tolerance fails the run.
  2. Saved-image fidelity: write the prediction as a lossless PNG (8-bit RICE, 16-bit SEN12MS-CR), read it
     back and check it equals the evaluated array up to the format's quantisation.
  3. Full-image check (RICE, 512 px): reconstruct whole test images in one pass (what the GUI shows) and
     report whole / cloud / clear metrics next to the tile-based numbers, so the full image has its own
     measured quality.
Outputs: results/metrics/recon/<profile>/<run>/verification.json, results/predictions/recon/<profile>/<run>/full/,
docs/verification_<profile>.md. Exit code 1 if any consistency check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loaders import load_manifest, make_dataset  # noqa: E402
from src.data.rice import load_mask, load_rgb_uint8  # noqa: E402
from src.evaluation.metrics import MetricAccumulator, image_metrics  # noqa: E402
from src.inference.reconstruct import load_recon_model, reconstruct, to_uint8, to_uint16  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402
from src.utils.device import get_device  # noqa: E402

BANDS_FOR = {3: "rgb", 4: "rgbn", 13: "all_rgbn_first"}
# Tolerance = half of the last reported digit (MAE/RMSE/SSIM 4 decimals, PSNR 2 decimals), so a pass guarantees
# that every reported number is reproduced exactly. Re-running inference on the GPU differs by up to ~4e-5 MAE /
# 2e-3 dB from the batched evaluation (cuDNN picks different kernels for batch vs single images). The first
# tolerances (1e-5 / 1e-3 dB), set on smoke models, flagged these float differences on the standard runs (2026-12-05).
TOL = {"whole_mae": 5e-5, "whole_rmse": 5e-5, "whole_ssim": 5e-5, "whole_psnr": 5e-3}


def verify_run(run_dir: Path, profile: str, n_tiles: int, n_full: int, device) -> dict:
    run = run_dir.name
    model, info = load_recon_model(run_dir / "best.pt", device)
    name, nin, nout = info["dataset"], info["in_bands"], info["out_bands"]
    mdir = PROJECT_ROOT / "results" / "metrics" / "recon" / profile / run
    pdir = PROJECT_ROOT / "results" / "predictions" / "recon" / profile / run / "full"
    pdir.mkdir(parents=True, exist_ok=True)
    rec = pd.read_csv(mdir / "per_tile.csv")
    rec = rec[rec.model == run].reset_index(drop=True)
    te = make_dataset(name, "test", cache=False, bands=BANDS_FOR[max(nin, nout)])
    where = {(te.df.uid[i], f"{o[0]}_{o[1]}"): k for k, (i, o) in enumerate(te.index)}
    pick = rec.iloc[np.linspace(0, len(rec) - 1, min(n_tiles, len(rec))).astype(int)]

    # 1 + 2: consistency and lossless round trip
    worst = {k: 0.0 for k in TOL}
    rt_err = 0.0
    for r in pick.itertuples():
        b = te[where[(r.uid, r.origin)]]
        pred = reconstruct(model, b["cloudy"], nin).cpu().numpy()
        y = b["clear"][:nout].numpy()
        mask = b["mask"][0].numpy() if b["has_mask"] > 0 else None
        m = image_metrics(pred[:3], y[:3], mask)
        for k in TOL:
            worst[k] = max(worst[k], abs(m[k] - getattr(r, k)))
        if name == "SEN12MSCR":
            q = to_uint16(pred); back = cv2.imread(_save(pdir / f"tile_{r.uid}.png", q), cv2.IMREAD_UNCHANGED)[..., ::-1] / 10000.0
            rt_err = max(rt_err, float(np.abs(back - np.transpose(np.clip(pred[:3], 0, 1), (1, 2, 0))).max()))
        else:
            q = to_uint8(pred); back = cv2.imread(_save(pdir / f"tile_{r.uid}_{r.origin}.png", q))[..., ::-1] / 255.0
            rt_err = max(rt_err, float(np.abs(back - np.transpose(np.clip(pred[:3], 0, 1), (1, 2, 0))).max()))
    consistent = all(worst[k] <= TOL[k] for k in TOL)
    q_step = 0.5 / 10000 if name == "SEN12MSCR" else 0.5 / 255
    out = {"run": run, "dataset": name, "tiles_checked": len(pick), "max_abs_diff_vs_reported": worst,
           "consistent": consistent, "png_roundtrip_max_error": rt_err, "png_quantisation_bound": q_step,
           "png_ok": rt_err <= q_step + 1e-6}   # + float32 rounding

    # 3: whole 512 px images (RICE); SEN12MS-CR patches are already whole images
    if name in ("RICE1", "RICE2"):
        man = load_manifest(name)
        man = man[(man.split == "test") & ~man.excluded].reset_index(drop=True)
        acc_full, acc_tiles = MetricAccumulator(), MetricAccumulator()
        for j, r in enumerate(man.itertuples()):
            c = torch.from_numpy(load_rgb_uint8(r.cloudy_path).astype(np.float32) / 255).permute(2, 0, 1)
            y = load_rgb_uint8(r.clear_path).astype(np.float32).transpose(2, 0, 1) / 255
            mask = load_mask(r.mask_path) > 0 if r.has_mask else None
            full = reconstruct(model, c).cpu().numpy()
            stitched = np.zeros_like(full)
            for oy in (0, 256):
                for ox in (0, 256):
                    stitched[:, oy:oy + 256, ox:ox + 256] = reconstruct(model, c[:, oy:oy + 256, ox:ox + 256]).cpu().numpy()
            acc_full.add(full, y, mask, model="full_image", uid=r.uid)
            acc_tiles.add(stitched, y, mask, model="stitched_tiles", uid=r.uid)
            acc_full.add(c.numpy(), y, mask, model="identity", uid=r.uid)
            if j < n_full:
                for tag, arr in (("cloudy", c.numpy()), ("pred_full", full), ("clear", y)):
                    _save(pdir / f"{r.uid}_{tag}.png", to_uint8(arr))
                if mask is not None:
                    _save(pdir / f"{r.uid}_mask.png", (mask * 255).astype(np.uint8))
        s = pd.concat([acc_full.summary("model"), acc_tiles.summary("model")])
        out["full_image_metrics"] = s[["model", "region", "images", "mae", "psnr", "ssim"]].round(5).to_dict(orient="records")
        s.to_csv(mdir / "full_image_metrics.csv", index=False)
    else:
        man = load_manifest(name)
        man = man[(man.split == "test") & ~man.excluded].reset_index(drop=True)
        for r in man.iloc[np.linspace(0, len(man) - 1, n_full).astype(int)].itertuples():
            b = te[where[(r.uid, "0_0")]]
            pred = reconstruct(model, b["cloudy"], nin).cpu().numpy()
            for tag, arr in (("cloudy", b["cloudy"].numpy()), ("pred", pred), ("clear", b["clear"].numpy())):
                _save(pdir / f"{r.uid}_{tag}_u16.png", to_uint16(arr))
                _save(pdir / f"{r.uid}_{tag}_preview.png", to_uint8(np.clip(arr[:3] / 0.3, 0, 1)))
    (mdir / "verification.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


def _save(path: Path, img: np.ndarray) -> str:
    cv2.imwrite(str(path), img[..., ::-1] if img.ndim == 3 else img)   # RGB -> BGR for OpenCV, lossless PNG
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="standard")
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--tiles", type=int, default=40)
    ap.add_argument("--full", type=int, default=8, help="images saved per run")
    args = ap.parse_args()
    device = get_device("auto")
    root = PROJECT_ROOT / "checkpoints" / "recon" / args.profile
    runs = [d for d in sorted(root.iterdir()) if (d / "best.pt").exists() and (not args.runs or d.name in args.runs)]
    results = []
    for d in runs:
        if not (PROJECT_ROOT / "results" / "metrics" / "recon" / args.profile / d.name / "per_tile.csv").exists():
            print(f"skip {d.name}: not evaluated yet"); continue
        r = verify_run(d, args.profile, args.tiles, args.full, device)
        results.append(r)
        print(f"{r['run']}: consistent={r['consistent']} max diff {r['max_abs_diff_vs_reported']} png_ok={r['png_ok']}")
        for row in r.get("full_image_metrics", []):
            if row["region"] == "whole":
                print(f"    {row['model']:15s} MAE {row['mae']:.4f} PSNR {row['psnr']:.2f} SSIM {row['ssim']:.4f}")
    L = [f"# Reconstruction verification ({args.profile})", "",
         "Generated by `scripts/verify_reconstructions.py`. Re-runs the shared inference function on test tiles and "
         "compares with the reported per-tile metrics; checks the saved PNGs; measures whole-image (512 px) quality "
         "for RICE (what the GUI displays).", "",
         "| Run | Tiles re-checked | Max |Δ MAE| | Max |Δ PSNR| | Max |Δ SSIM| | Consistent | PNG round-trip error | PNG ok |",
         "|---|---|---|---|---|---|---|---|"]
    for r in results:
        w = r["max_abs_diff_vs_reported"]
        L.append(f"| {r['run']} | {r['tiles_checked']} | {w['whole_mae']:.1e} | {w['whole_psnr']:.1e} | {w['whole_ssim']:.1e} | "
                 f"{'yes' if r['consistent'] else '**NO**'} | {r['png_roundtrip_max_error']:.1e} | {'yes' if r['png_ok'] else '**NO**'} |")
    L += ["", "## Whole-image (512 px) vs tile-based quality, RICE test images", "",
          "| Run | Evaluation | Region | Images | MAE | PSNR | SSIM |", "|---|---|---|---|---|---|---|"]
    for r in results:
        for row in r.get("full_image_metrics", []):
            L.append(f"| {r['run']} | {row['model']} | {row['region']} | {row['images']} | {row['mae']:.4f} | {row['psnr']:.2f} | {row['ssim']:.4f} |")
    (PROJECT_ROOT / "docs" / f"verification_{args.profile}.md").write_text("\n".join(L), encoding="utf-8")
    if not all(r["consistent"] and r["png_ok"] for r in results):
        print("VERIFICATION FAILED"); sys.exit(1)
    print("all runs verified")


if __name__ == "__main__":
    main()
