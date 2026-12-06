"""Phase 6: train and evaluate the convolutional autoencoder and the U-Net (from scratch) for cloud removal.

  python scripts/train_reconstruction.py --config configs/recon_smoke.yaml --model unet --dataset RICE2
  ... --resume          continue from <run>/latest.pt
  ... --eval-only       only evaluate <run>/best.pt on the test split

Train: training split only (random crops / patches + flips / rot90). Model selection and early stopping:
validation split. Test split: evaluated once with the best checkpoint at the end.
Outputs: checkpoints/recon/<profile>/<model>_<dataset>/{best,latest}.pt, history.csv
         results/metrics/recon/<profile>/<model>_<dataset>/{per_tile,summary}.csv, costs.json
         results/predictions/recon/<profile>/<model>_<dataset>/*.png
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
from torch.utils.data import DataLoader, RandomSampler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.datasets import worker_init_fn  # noqa: E402
from src.data.loaders import make_dataset  # noqa: E402
from src.evaluation.metrics import MetricAccumulator  # noqa: E402
from src.inference.reconstruct import reconstruct  # noqa: E402
from src.models.unet import build_model, count_parameters  # noqa: E402
from src.training.losses import ReconstructionLoss, ssim  # noqa: E402
from src.training.trainer import Trainer, load_checkpoint_model  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.device import get_device  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


# Channel routing (Phase 8): the model sees the first N_IN input bands and predicts the first N_OUT bands.
# RICE and RGB-only runs: 3 -> 3. SEN12MS-CR band order is R, G, B, NIR, then the other 9 bands.
N_IN, N_OUT = 3, 3
BANDS_FOR = {3: "rgb", 4: "rgbn", 13: "all_rgbn_first"}


def io(batch, device):
    return (batch["cloudy"][:, :N_IN].to(device, non_blocking=True),
            batch["clear"][:, :N_OUT].to(device, non_blocking=True))


def make_step(loss_fn):
    def step(model, batch, device):
        x, y = io(batch, device)
        pred = model(x)
        return loss_fn(pred, y, batch["mask"].to(device), batch["has_mask"].to(device))
    return step


def validate(model, loader, device) -> dict:
    mae, mse_img, ss, cl_abs, cl_n, n = 0.0, [], 0.0, 0.0, 0.0, 0
    for b in loader:
        x, y = io(b, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            p = model(x)
        p, y = p.float().clamp(0, 1)[:, :3], y[:, :3]          # model selection on RGB
        e = (p - y).abs()
        mae += float(e.mean(dim=(1, 2, 3)).sum())
        mse_img.append(((p - y) ** 2).mean(dim=(1, 2, 3)).cpu())
        ss += float(ssim(p, y)) * len(x)
        m = b["mask"].to(device) * b["has_mask"].to(device).view(-1, 1, 1, 1)
        cl_abs += float((e * m).sum()); cl_n += float(m.sum()) * p.shape[1]
        n += len(x)
    mse = torch.cat(mse_img).clamp_min(1e-12)
    out = {"val_mae": mae / n, "val_psnr": float((10 * torch.log10(1 / mse)).mean()), "val_ssim": ss / n}
    if cl_n > 0:
        out["val_cloud_mae"] = cl_abs / cl_n
    return out


def to_display(x: np.ndarray, dataset: str) -> np.ndarray:
    return np.clip(x / 0.3, 0, 1) if dataset == "SEN12MSCR" else np.clip(x, 0, 1)


@torch.no_grad()
def evaluate(model, name: str, run: str, R: dict, device, out_metrics: Path, out_pred: Path, seed: int) -> dict:
    te = make_dataset(name, "test", max_samples=R.get("test_images"), seed=seed, cache=False, bands=BANDS_FOR[max(N_IN, N_OUT)])
    extra = []
    loader = DataLoader(te, batch_size=R["batch_size"], shuffle=False, num_workers=R["num_workers"].get(name, 0))
    acc = MetricAccumulator()
    n_tiles = len(te)
    ex = set(np.linspace(0, n_tiles - 1, R.get("examples", 4)).astype(int).tolist())
    model.eval()
    warm = te[0]["cloudy"][None, :N_IN].to(device)
    for _ in range(3):                      # cuDNN autotune / allocation outside the timed region
        model(warm)
    t_model, k = 0.0, 0
    for b in loader:
        x = b["cloudy"][:, :N_IN].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        p = reconstruct(model, x)              # the same function the GUI and verification use
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_model += time.time() - t0
        p, x_np, y_np = p.cpu().numpy(), b["cloudy"][:, :N_OUT].numpy(), b["clear"][:, :N_OUT].numpy()
        for i in range(len(p)):
            mask = b["mask"][i, 0].numpy() if b["has_mask"][i] > 0 else None
            meta = dict(dataset=name, uid=b["uid"][i], origin=f"{int(b['origin'][i][0])}_{int(b['origin'][i][1])}")
            acc.add(x_np[i][:3], y_np[i][:3], mask, model="identity", **meta)      # metrics on RGB
            acc.add(p[i][:3], y_np[i][:3], mask, model=run, **meta)
            if N_OUT >= 4:                                                          # NIR and NDVI (SEN12MS-CR)
                nd = lambda a: (a[3] - a[0]) / (a[3] + a[0] + 1e-6)  # noqa: E731
                extra.append({**meta, "nir_mae_model": float(np.abs(p[i][3] - y_np[i][3]).mean()),
                              "nir_mae_identity": float(np.abs(x_np[i][3] - y_np[i][3]).mean()),
                              "ndvi_mae_model": float(np.abs(nd(p[i]) - nd(y_np[i])).mean()),
                              "ndvi_mae_identity": float(np.abs(nd(x_np[i]) - nd(y_np[i])).mean())})
            if k in ex:
                cols = [("cloudy input", x_np[i]), (run, p[i]), ("clear reference", y_np[i]),
                        ("|error| (RGB)", np.abs(p[i][:3] - y_np[i][:3]).mean(0))]
                fig, ax = plt.subplots(1, len(cols), figsize=(3 * len(cols), 3.2))
                for a, (t, im) in zip(ax, cols):
                    if im.ndim == 3:
                        a.imshow(to_display(np.transpose(im[:3], (1, 2, 0)), name))
                    else:
                        a.imshow(im, cmap="magma", vmin=0, vmax=0.3)
                    a.set_title(t, fontsize=9); a.axis("off")
                fig.suptitle(f"{name} {meta['uid']} tile {meta['origin']}", fontsize=10)
                fig.tight_layout(); fig.savefig(out_pred / f"{meta['uid']}_{meta['origin']}.png", dpi=110); plt.close(fig)
            k += 1
    out_metrics.mkdir(parents=True, exist_ok=True)
    acc.per_image().to_csv(out_metrics / "per_tile.csv", index=False)
    if extra:
        ex_df = pd.DataFrame(extra)
        ex_df.to_csv(out_metrics / "nir_ndvi_per_tile.csv", index=False)
        print("NIR / NDVI MAE (model vs identity):", ex_df.drop(columns=["dataset", "uid", "origin"]).mean().round(4).to_dict())
    summ = acc.summary(["dataset", "model"])
    summ.to_csv(out_metrics / "summary.csv", index=False)
    print(summ[["model", "region", "images", "mae", "psnr", "ssim", "pooled_r2"]].round(4).to_string(index=False))
    return {"test_tiles": n_tiles, "inference_ms_per_tile": round(1000 * t_model / max(n_tiles, 1), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, choices=["unet", "autoencoder"])
    ap.add_argument("--dataset", required=True, choices=["RICE1", "RICE2", "SEN12MSCR"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--fold", type=int, default=None, help="K-fold: train without this fold's training scenes; no test evaluation")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--in-bands", type=int, default=3, choices=[3, 4, 13], help="SEN12MS-CR only: 3 RGB, 4 RGB+NIR, 13 all")
    ap.add_argument("--out-bands", type=int, default=3, choices=[3, 4], help="SEN12MS-CR only: 3 RGB, 4 RGB+NIR")
    args = ap.parse_args()
    cfg = load_config(args.config)
    R = cfg["recon"]
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    prof, name, run = R["profile"], args.dataset, f"{args.model}_{args.dataset}"
    if args.fold is not None:
        run = f"{run}_fold{args.fold}of{args.n_folds}"
    ck = resolve_path(cfg["paths"]["checkpoints"]) / "recon" / prof / run
    out_m = resolve_path(cfg["paths"]["results"]) / "metrics" / "recon" / prof / run
    out_p = resolve_path(cfg["paths"]["results"]) / "predictions" / "recon" / prof / run
    for d in (ck, out_m, out_p):
        d.mkdir(parents=True, exist_ok=True)
    print(f"device {device} | {run} | profile {prof}")

    global N_IN, N_OUT
    N_IN, N_OUT = args.in_bands, args.out_bands
    if name != "SEN12MSCR" and (N_IN, N_OUT) != (3, 3):
        raise SystemExit("RICE is RGB only")
    if (N_IN, N_OUT) != (3, 3):
        run = f"{run}_in{N_IN}_out{N_OUT}"
        ck, out_m, out_p = (d.parent / run for d in (ck, out_m, out_p))
        for d in (ck, out_m, out_p):
            d.mkdir(parents=True, exist_ok=True)
    bands = BANDS_FOR[max(N_IN, N_OUT)]
    mk = dict(in_ch=N_IN, out_ch=N_OUT, base=R["base"], depth=R["depth"], dropout=R["dropout"])
    model = build_model(args.model, **mk)
    n_params = count_parameters(model)
    print(f"parameters: {n_params:,}")
    meta = {"model": args.model, "dataset": name, "in_bands": N_IN, "out_bands": N_OUT, "profile": prof, "recon_config": R, "seed": seed}
    summary = {}
    if not args.eval_only:
        nw = R["num_workers"].get(name, 0)
        tr = make_dataset(name, "train", augment=True, max_samples=R.get("train_images"), seed=seed, cache=(nw == 0), bands=bands,
                          fold=args.fold, n_folds=args.n_folds)
        va = make_dataset(name, "val", max_samples=R.get("val_images"), seed=seed, cache=(nw == 0), bands=bands)
        spe = R.get("samples_per_epoch", {}).get(name)
        sampler = RandomSampler(tr, num_samples=min(spe, len(tr))) if spe else RandomSampler(tr)
        tl = DataLoader(tr, batch_size=R["batch_size"], sampler=sampler, num_workers=nw, drop_last=True,
                        worker_init_fn=worker_init_fn if nw else None, pin_memory=device.type == "cuda",
                        persistent_workers=nw > 0)   # workers keep their own RNG streams across epochs
        vl = DataLoader(va, batch_size=R["batch_size"], shuffle=False, num_workers=nw, persistent_workers=nw > 0)
        print(f"train images {len(tr)} (per epoch {len(sampler)}), val tiles {len(va)}")
        L = R["loss"]
        trainer = Trainer(model, make_step(ReconstructionLoss(L["w_l1"], L["w_ssim"], L["w_cloud"])), validate, ck,
                          device, lr=R["lr"], weight_decay=R["weight_decay"], epochs=R["epochs"],
                          warmup_epochs=R["warmup_epochs"], patience=R["patience"], monitor="val_mae", mode="min",
                          grad_clip=R["grad_clip"], amp=R.get("amp", True), meta=meta, ema_decay=R.get("ema_decay"))
        if args.resume:
            trainer.resume()
        summary = trainer.fit(tl, vl, on_epoch_start=tr.reseed)
    best = ck / "best.pt"
    if args.fold is not None:
        print(f"fold model trained ({summary}); the test split is not used by fold models")
        return
    model, state = load_checkpoint_model(best, lambda **kw: build_model(args.model, **kw), device)
    ev = evaluate(model, name, run, R, device, out_m, out_p, seed)
    costs = {"run": run, "parameters": n_params, "checkpoint_mb": round(best.stat().st_size / 1e6, 2),
             "weights_mb": round(sum(v.numel() * v.element_size() for v in state["model"].values()) / 1e6, 2),
             "best_epoch": int(np.argmin([h["val_mae"] for h in state["history"]]) + 1),
             "epochs_run": len(state["history"]), "best_val_mae": state["best"],
             "train_time_s": round(sum(h["train_time_s"] for h in state["history"]), 1),
             "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device), **ev, **summary}
    (out_m / "costs.json").write_text(json.dumps(costs, indent=2), encoding="utf-8")
    print(json.dumps(costs, indent=1))


if __name__ == "__main__":
    main()
