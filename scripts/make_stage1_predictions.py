"""Phase 10 (step 1): leakage-safe stage-1 predictions for the CloudRecover refinement stage (RICE-II).

For every RICE-II image, at full 512 px resolution:
  prob  : cloud probability from the segmentation U-Net
  mean  : MC Dropout mean of the reconstruction U-Net (T passes)
  std   : MC Dropout std (per channel)
  det   : deterministic U-Net output (val / test only; for ablation row A)
Training images are predicted by the fold models that did NOT see their scene (3-fold, scene groups);
validation and test images by the main models trained on the whole training split.
Saved as float16 in data/processed/stage1/<profile>/<uid>.npz plus meta.json (no image is modified).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loaders import load_manifest  # noqa: E402
from src.data.rice import load_rgb_uint8  # noqa: E402
from src.inference.reconstruct import load_recon_model, reconstruct  # noqa: E402
from src.models.unet import UNet  # noqa: E402
from src.preprocessing.splitting import group_folds  # noqa: E402
from src.uncertainty.mc_dropout import mc_predict  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402
from src.utils.device import get_device  # noqa: E402


def load_seg(path: Path, device) -> torch.nn.Module:
    s = torch.load(path, map_location=device, weights_only=False)
    m = UNet(**s["model_config"]).to(device).eval()
    m.load_state_dict(s["model"])
    return m


@torch.no_grad()
def seg_prob(model, x: torch.Tensor) -> torch.Tensor:
    model.eval()
    return torch.sigmoid(model(x[None].to(next(model.parameters()).device)).float())[0, 0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="standard")
    ap.add_argument("--T", type=int, default=None, help="MC passes (default: recommended T from Phase 9)")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N images per split")
    args = ap.parse_args()
    device = get_device("auto")
    prof = args.profile
    ckr = PROJECT_ROOT / "checkpoints" / "recon" / prof
    cks = PROJECT_ROOT / "checkpoints" / "seg" / prof
    cal = PROJECT_ROOT / "results" / "uncertainty" / prof / "unet_RICE2" / "calibration.json"
    T = args.T or (json.loads(cal.read_text())["recommended_T"] if cal.exists() else 20)
    out = PROJECT_ROOT / "data" / "processed" / "stage1" / prof
    out.mkdir(parents=True, exist_ok=True)

    man = load_manifest("RICE2")
    man = man[~man.excluded].reset_index(drop=True)
    folds = group_folds(man[man.split == "train"], "group", args.n_folds)
    main_r, _ = load_recon_model(ckr / "unet_RICE2" / "best.pt", device)
    main_s = load_seg(cks / "unet_seg_RICE2" / "best.pt", device)
    fold_r = {f: load_recon_model(ckr / f"unet_RICE2_fold{f}of{args.n_folds}" / "best.pt", device)[0] for f in range(args.n_folds)}
    fold_s = {f: load_seg(cks / f"unet_seg_RICE2_fold{f}of{args.n_folds}" / "best.pt", device) for f in range(args.n_folds)}

    if args.limit:
        man = man.groupby("split").head(args.limit).reset_index(drop=True)
    t0, stds = time.time(), []
    for i, r in enumerate(man.itertuples()):
        x = torch.from_numpy(load_rgb_uint8(r.cloudy_path).astype(np.float32) / 255).permute(2, 0, 1)
        if r.split == "train":
            f = folds[r.group]
            rm, sm, src = fold_r[f], fold_s[f], f"fold{f}"
        else:
            rm, sm, src = main_r, main_s, "main"
        prob = seg_prob(sm, x).cpu().numpy()
        mean, std = mc_predict(rm, x, passes=T, seed=int(r.sample_id))
        rec = {"prob": prob.astype(np.float16), "mean": mean.cpu().numpy().astype(np.float16),
               "std": std.cpu().numpy().astype(np.float16)}
        if r.split != "train":
            rec["det"] = reconstruct(rm, x).cpu().numpy().astype(np.float16)
        np.savez_compressed(out / f"{r.uid}.npz", source=src, **rec)
        if r.split == "train":
            stds.append(np.percentile(std.mean(0).cpu().numpy(), 99))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(man)} [{time.time() - t0:.0f}s]", flush=True)
    meta = {"T": T, "n_folds": args.n_folds, "fold_of_group": {g: int(f) for g, f in folds.items()},
            "unc_scale": float(1.0 / max(np.median(stds), 1e-6)) if stds else 1.0,
            "unc_scale_note": "uncertainty input = mean-channel MC std * unc_scale, clipped to [0, 1]; "
                              "unc_scale = 1 / median over training images of the 99th-percentile std (OOF train only)",
            "images": len(man), "seconds": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "fold_of_group"}, indent=1))


if __name__ == "__main__":
    main()
