"""Phase 10 (step 2): train the uncertainty-guided refinement U-Net (RICE-II).

  python scripts/train_refinement.py --config configs/refine_standard.yaml --variant unc     # with uncertainty input
  python scripts/train_refinement.py --config configs/refine_standard.yaml --variant nounc   # ablation: without

Inputs per pixel: blended initial reconstruction (3), cloudy (3), cloud probability (1)[, uncertainty (1)].
Training uses out-of-fold stage-1 predictions (scripts/make_stage1_predictions.py), so the refiner learns
on stage-1 errors that look like test-time errors. The loss is applied to the final blended output
(the pipeline's actual output) with the same weights as Phase 6.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loaders import load_manifest  # noqa: E402
from src.refinement.data import RefinementDataset  # noqa: E402
from src.refinement.pipeline import build_refiner, refine_input, soft_blend  # noqa: E402
from src.models.unet import count_parameters  # noqa: E402
from src.training.losses import ReconstructionLoss, ssim  # noqa: E402
from src.training.trainer import Trainer  # noqa: E402
from src.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from src.utils.device import get_device  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def forward(model, b, device, unc_scale, use_unc):
    c, p = b["cloudy"].to(device), b["prob"].to(device)
    init = soft_blend(c, b["mean"].to(device), p)
    inp = refine_input(init, c, p, b["std"].to(device), unc_scale, use_unc)
    return soft_blend(c, model(inp), p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", choices=["unc", "nounc"], default="unc")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    R = cfg["refine"]
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device("auto")
    use_unc = args.variant == "unc"
    s1dir = PROJECT_ROOT / "data" / "processed" / "stage1" / R["stage1_profile"]
    meta1 = json.loads((s1dir / "meta.json").read_text())
    unc_scale = meta1["unc_scale"]
    run = f"refine_{args.variant}_RICE2"
    ck = resolve_path(cfg["paths"]["checkpoints"]) / "refine" / R["profile"] / run
    man = load_manifest("RICE2")
    tr = RefinementDataset(man, "train", s1dir, augment=True, max_samples=R.get("train_images"), seed=seed)
    va = RefinementDataset(man, "val", s1dir, max_samples=R.get("val_images"), seed=seed)
    model = build_refiner(use_unc, R["base"], R["dropout"])
    print(f"{run}: params {count_parameters(model):,}, train {len(tr)} images, val {len(va)} tiles, "
          f"stage-1 T={meta1['T']}, unc_scale={unc_scale:.2f}")
    L = R["loss"]
    loss_fn = ReconstructionLoss(L["w_l1"], L["w_ssim"], L["w_cloud"])

    def step(m, b, dev):
        return loss_fn(forward(m, b, dev, unc_scale, use_unc), b["clear"].to(dev), b["mask"].to(dev), b["has_mask"].to(dev))

    def validate(m, loader, dev):
        e = n = cl = cn = ss = 0.0
        for b in loader:
            out = forward(m, b, dev, unc_scale, use_unc).float().clamp(0, 1)
            y, mk = b["clear"].to(dev), b["mask"].to(dev)
            err = (out - y).abs()
            e += float(err.mean(dim=(1, 2, 3)).sum()); n += len(y)
            cl += float((err * mk).sum()); cn += float(mk.sum()) * 3
            ss += float(ssim(out, y)) * len(y)
        return {"val_mae": e / n, "val_cloud_mae": cl / max(cn, 1), "val_ssim": ss / n}

    tl = DataLoader(tr, batch_size=R["batch_size"], shuffle=True, drop_last=True)
    vl = DataLoader(va, batch_size=R["batch_size"])
    trainer = Trainer(model, step, validate, ck, device, lr=R["lr"], weight_decay=R["weight_decay"], epochs=R["epochs"],
                      warmup_epochs=R["warmup_epochs"], patience=R["patience"], monitor="val_mae", mode="min",
                      grad_clip=R["grad_clip"], amp=R.get("amp", True),
                      meta={"task": "refinement", "variant": args.variant, "unc_scale": unc_scale, "stage1_T": meta1["T"],
                            "refine_config": R, "seed": seed})
    if args.resume:
        trainer.resume()
    print(json.dumps(trainer.fit(tl, vl, on_epoch_start=tr.reseed)))


if __name__ == "__main__":
    main()
