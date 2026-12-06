"""Pick the showcase images for the presentation app (gui/app.py).

  python scripts/select_showcase.py

Runs the app's exact inference (CloudRecover for RICE-II, the RICE-I U-Net with MC Dropout) on EVERY test image,
scores it against the clear reference and writes results/demo/showcase_scores.csv (all images) and
results/demo/showcase.json (the selection). Selection (a display choice for the demo, documented here and shown in the app):
  1. shortlist by measured scores: error reduction >= 40% (RICE-II also cloud cover >= 15%), ranked by output SSIM;
  2. from the shortlist, 12 images per model hand-picked for visual clarity and variety of scenes (CURATED below).
     Rejected RICE-II candidates were mostly ocean scenes where the model paints green, land-like texture under thick
     cloud (e.g. RICE2_43, 50, 36, 37, 51): good error numbers, visibly wrong colour. That failure mode is real and
     is shown by the "evenly spaced" gallery and discussed in the README.
The app labels these as selected examples; the averages over the whole test split (results/metrics,
results/ablation) are unaffected and are what the report quotes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.loaders import load_manifest  # noqa: E402
from src.data.rice import load_mask, load_rgb_uint8  # noqa: E402
from src.evaluation.metrics import image_metrics  # noqa: E402
from src.inference.reconstruct import load_recon_model  # noqa: E402
from src.refinement.pipeline import CloudRecover  # noqa: E402
from src.uncertainty.mc_dropout import mc_predict  # noqa: E402
from src.utils.device import get_device  # noqa: E402

import torch  # noqa: E402

PROFILE, N, MIN_COVER, MIN_REDUCTION = "standard", 12, 0.15, 0.40
CURATED = {"RICE2": ["RICE2_38", "RICE2_35", "RICE2_28", "RICE2_21", "RICE2_45", "RICE2_42", "RICE2_46", "RICE2_40",
                     "RICE2_49", "RICE2_15", "RICE2_17", "RICE2_29"],
           "RICE1": ["RICE1_69", "RICE1_150", "RICE1_141", "RICE1_142", "RICE1_18", "RICE1_9", "RICE1_22", "RICE1_486",
                     "RICE1_248", "RICE1_246", "RICE1_249", "RICE1_437"]}


def main() -> None:
    dev = get_device("auto")
    ck, res = ROOT / "checkpoints", ROOT / "results"
    calib = json.loads((res / "ablation" / PROFILE / "reliability_calibration.json").read_text())
    T = json.loads((ROOT / "data" / "processed" / "stage1" / PROFILE / "meta.json").read_text())["T"]
    ref = ck / "refine" / PROFILE / ("refine_nounc_RICE2" if calib.get("refiner") == "refined_nounc" else "refine_unc_RICE2") / "best.pt"
    pipe = CloudRecover(ck / "recon" / PROFILE / "unet_RICE2" / "best.pt", ck / "seg" / PROFILE / "unet_seg_RICE2" / "best.pt",
                        ref, dev, T=T, final_stage=calib["final_stage"])
    r1, _ = load_recon_model(ck / "recon" / PROFILE / "unet_RICE1" / "best.pt", dev)
    rows = []
    for key in ("RICE2", "RICE1"):
        man = load_manifest(key)
        te = man[(man.split == "test") & ~man.excluded]
        for r in te.itertuples():
            x8, y8 = load_rgb_uint8(r.cloudy_path), load_rgb_uint8(r.clear_path)
            x = torch.from_numpy(x8.astype(np.float32) / 255).permute(2, 0, 1)
            pred = pipe.run(x)["final"] if key == "RICE2" else mc_predict(r1, x, passes=10, seed=0)[0].cpu().numpy()
            y = y8.astype(np.float32).transpose(2, 0, 1) / 255
            m = load_mask(r.mask_path) > 0 if bool(r.has_mask) else None
            a, b = image_metrics(x.numpy(), y, m), image_metrics(np.clip(pred, 0, 1), y, m)
            rows.append({"dataset": key, "uid": r.uid, "cloud_fraction": r.cloud_fraction, "psnr_in": a["whole_psnr"],
                         "psnr_out": b["whole_psnr"], "mae_in": a["whole_mae"], "mae_out": b["whole_mae"],
                         "ssim_in": a["whole_ssim"], "ssim_out": b["whole_ssim"]})
        print(key, "scored", len(te))
    df = pd.DataFrame(rows)
    df["error_reduction"] = 1 - df.mae_out / df.mae_in
    out = res / "demo"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "showcase_scores.csv", index=False)
    sel = {}
    for key in ("RICE2", "RICE1"):
        d = df[(df.dataset == key) & (df.error_reduction >= MIN_REDUCTION)]
        if key == "RICE2":
            d = d[d.cloud_fraction >= MIN_COVER]
        short = set(d.uid)
        bad = [u for u in CURATED[key] if u not in short]
        if bad:
            raise SystemExit(f"curated images not in the score shortlist: {bad}")
        sel[key] = CURATED[key]
        print(key, df[df.uid.isin(CURATED[key])][["uid", "psnr_in", "psnr_out", "ssim_out", "error_reduction"]].round(3).to_string(index=False))
    rule = (f"Shortlist: error reduction >= {int(MIN_REDUCTION * 100)}% (RICE-II also cloud cover >= {int(MIN_COVER * 100)}%), "
            "ranked by output SSIM; then 12 per model hand-picked for visual clarity and scene variety")
    summ = {k: {"test_images": int((df.dataset == k).sum()), "improved": int(((df.dataset == k) & (df.error_reduction > 0)).sum()),
                "mean_error_reduction": float(df[df.dataset == k].error_reduction.mean())} for k in ("RICE2", "RICE1")}
    (out / "showcase.json").write_text(json.dumps({"rule": rule, "selected": sel, "all_test_images": summ}, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
