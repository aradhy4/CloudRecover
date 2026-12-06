"""Phase 7: cloud segmentation U-Net trained from scratch on the real RICE-II masks.

  python scripts/train_segmentation.py --config configs/seg_standard.yaml [--resume] [--eval-only]

RICE-II is the only dataset with ground-truth masks, so it is the only one used for training and for
quantitative evaluation. The decision threshold is chosen on the validation split (max F1) and then
applied unchanged to the test split. Thin / thick recall uses the colour classes of the real masks.
Outputs: checkpoints/seg/<profile>/unet_seg_RICE2/, results/metrics/seg/<profile>/, results/plots/seg/<profile>/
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
from src.data.loaders import load_manifest, make_dataset  # noqa: E402
from src.data.rice import COVERAGE_LABELS, load_rgb_uint8, mask_classes  # noqa: E402
from src.evaluation.segmentation_metrics import SegAccumulator, image_iou_dice  # noqa: E402
from src.models.unet import UNet, count_parameters  # noqa: E402
from src.training.losses import SegmentationLoss  # noqa: E402
from src.training.trainer import Trainer, load_checkpoint_model  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.device import get_device  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.visualization import style  # noqa: E402


def make_step(loss_fn):
    def step(model, batch, device):
        return loss_fn(model(batch["cloudy"].to(device)), batch["mask"].to(device))
    return step


@torch.no_grad()
def predict(model, loader, device):
    for b in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(b["cloudy"].to(device))
        yield b, torch.sigmoid(logits.float()).cpu().numpy()[:, 0]


def validate(model, loader, device) -> dict:
    acc = SegAccumulator()
    for b, p in predict(model, loader, device):
        acc.add(p, b["mask"].numpy()[:, 0])
    m = acc.threshold_metrics(0.5)
    return {"val_iou": float(m["iou"]), "val_f1": float(m["f1"]), "val_auc": acc.roc_auc()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--fold", type=int, default=None, help="K-fold: train without this fold's training scenes; no test evaluation")
    ap.add_argument("--n-folds", type=int, default=3)
    args = ap.parse_args()
    cfg = load_config(args.config)
    S = cfg["seg"]
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    prof, run = S["profile"], "unet_seg_RICE2"
    if args.fold is not None:
        run = f"{run}_fold{args.fold}of{args.n_folds}"
    ck = resolve_path(cfg["paths"]["checkpoints"]) / "seg" / prof / run
    out_m = resolve_path(cfg["paths"]["results"]) / "metrics" / "seg" / prof
    out_p = resolve_path(cfg["paths"]["results"]) / "plots" / "seg" / prof
    for d in (ck, out_m, out_p):
        d.mkdir(parents=True, exist_ok=True)
    mk = dict(in_ch=3, out_ch=1, base=S["base"], depth=S["depth"], dropout=S["dropout"], out_act="none")
    model = UNet(**mk)
    print(f"device {device} | {run} | profile {prof} | parameters {count_parameters(model):,}")
    bs = S["batch_size"]
    summary = {}
    if not args.eval_only:
        tr = make_dataset("RICE2", "train", augment=True, max_samples=S.get("train_images"), seed=seed,
                          fold=args.fold, n_folds=args.n_folds)
        va = make_dataset("RICE2", "val", max_samples=S.get("val_images"), seed=seed)
        tl = DataLoader(tr, batch_size=bs, shuffle=True, drop_last=True)
        vl = DataLoader(va, batch_size=bs)
        L = S["loss"]
        trainer = Trainer(model, make_step(SegmentationLoss(L["w_bce"], L["w_dice"])), validate, ck, device,
                          lr=S["lr"], weight_decay=S["weight_decay"], epochs=S["epochs"], warmup_epochs=S["warmup_epochs"],
                          patience=S["patience"], monitor="val_iou", mode="max", grad_clip=S["grad_clip"],
                          amp=S.get("amp", True), meta={"task": "segmentation", "dataset": "RICE2", "seg_config": S, "seed": seed},
                          ema_decay=S.get("ema_decay"))
        if args.resume:
            trainer.resume()
        summary = trainer.fit(tl, vl, on_epoch_start=tr.reseed)

    if args.fold is not None:
        print(f"fold model trained ({summary}); the test split is not used by fold models")
        return
    model, state = load_checkpoint_model(ck / "best.pt", lambda **kw: UNet(**kw), device)
    # threshold from validation only
    va = make_dataset("RICE2", "val", max_samples=S.get("val_images"), seed=seed)
    vacc = SegAccumulator()
    for b, p in predict(model, DataLoader(va, batch_size=bs), device):
        vacc.add(p, b["mask"].numpy()[:, 0])
    thr = vacc.best_threshold("f1")
    print(f"validation-selected threshold {thr:.3f} (val F1 {vacc.threshold_metrics(thr)['f1']:.4f}, "
          f"at 0.5: {vacc.threshold_metrics(0.5)['f1']:.4f})")

    # test
    te = make_dataset("RICE2", "test", max_samples=S.get("test_images"), seed=seed)
    man = load_manifest("RICE2").set_index("uid")
    acc, rows = SegAccumulator(), []
    cls_cache: dict[str, np.ndarray] = {}
    thin_hit = thin_n = thick_hit = thick_n = 0
    t_model, n_tiles = 0.0, 0
    examples = []
    ex_ids = set(np.linspace(0, len(te) - 1, S.get("examples", 6)).astype(int).tolist())
    loader = DataLoader(te, batch_size=bs)
    k = 0
    for b in loader:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(b["cloudy"].to(device))
        prob = torch.sigmoid(logits.float()).cpu().numpy()[:, 0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_model += time.time() - t0
        for i in range(len(prob)):
            uid, (y, x) = b["uid"][i], b["origin"][i].tolist()
            t = b["mask"][i, 0].numpy()
            acc.add(prob[i], t)
            if uid not in cls_cache:
                cls_cache[uid] = mask_classes(load_rgb_uint8(man.loc[uid].mask_path))
            cls = cls_cache[uid][y:y + 256, x:x + 256]
            pred = prob[i] >= thr
            thin_hit += int((pred & (cls == 1)).sum()); thin_n += int((cls == 1).sum())
            thick_hit += int((pred & (cls == 2)).sum()); thick_n += int((cls == 2).sum())
            iou, dice = image_iou_dice(pred, t)
            rows.append({"uid": uid, "origin": f"{y}_{x}", "coverage_bin": man.loc[uid].coverage_bin,
                         "true_cloud_fraction": float(t.mean()), "pred_cloud_fraction": float(pred.mean()),
                         "iou": iou, "dice": dice, "pixel_accuracy": float((pred == (t > 0.5)).mean())})
            if k in ex_ids:
                examples.append((b["cloudy"][i].permute(1, 2, 0).numpy(), t, prob[i], pred, uid, f"{y}_{x}"))
            k += 1
            n_tiles += 1

    res = {"threshold_selected_on_val": thr, "test_at_selected": acc.threshold_metrics(thr),
           "test_at_0.5": acc.threshold_metrics(0.5), "roc_auc": acc.roc_auc(), "average_precision": acc.average_precision(),
           "thin_cloud_recall": thin_hit / thin_n if thin_n else None, "thick_cloud_recall": thick_hit / thick_n if thick_n else None,
           "thin_pixels": thin_n, "thick_pixels": thick_n, "test_tiles": n_tiles,
           "inference_ms_per_tile": round(1000 * t_model / max(n_tiles, 1), 2),
           "parameters": count_parameters(model), "epochs_run": len(state["history"]),
           "best_val_iou": state["best"], "train_time_s": round(sum(h["train_time_s"] for h in state["history"]), 1),
           "weights_mb": round(sum(v.numel() * v.element_size() for v in state["model"].values()) / 1e6, 2), **summary}
    per = pd.DataFrame(rows)
    per.to_csv(out_m / "per_tile.csv", index=False)
    by_cov = per.groupby("coverage_bin").agg(tiles=("uid", "size"), mean_iou=("iou", "mean"), mean_dice=("dice", "mean"),
                                             pixel_accuracy=("pixel_accuracy", "mean"),
                                             true_cover=("true_cloud_fraction", "mean"),
                                             pred_cover=("pred_cloud_fraction", "mean")).reindex(COVERAGE_LABELS)
    by_cov.to_csv(out_m / "by_coverage.csv")
    res["mean_tile_iou"] = float(per.iou.mean()); res["mean_tile_dice"] = float(per.dice.mean())
    res["tiles_without_cloud_or_prediction"] = int(per.iou.isna().sum())
    np.savez_compressed(out_m / "curves.npz", pos=acc.pos, neg=acc.neg, val_pos=vacc.pos, val_neg=vacc.neg)
    (out_m / "metrics.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1, default=float))
    print(json.dumps(res["test_at_selected"], indent=1, default=float))
    print(by_cov.round(3).to_string())

    # plots
    style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    fpr, tpr = acc.roc()
    axes[0].plot(fpr, tpr, color=style.SERIES[0]); axes[0].plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--")
    axes[0].set_title(f"ROC (AUC {res['roc_auc']:.3f})"); axes[0].set_xlabel("false positive rate"); axes[0].set_ylabel("true positive rate")
    r, p = acc.pr()
    axes[1].plot(r, p, color=style.SERIES[0])
    sm = res["test_at_selected"]
    axes[1].scatter([sm["recall"]], [sm["precision"]], color=style.SERIES[1], zorder=3, s=40, label=f"threshold {thr:.2f} (from val)")
    axes[1].set_title(f"Precision-recall (AP {res['average_precision']:.3f})"); axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision")
    axes[1].legend()
    cm = np.array([[sm["tn"], sm["fp"]], [sm["fn"], sm["tp"]]], float)
    cmn = cm / cm.sum(1, keepdims=True)
    axes[2].imshow(cmn, cmap=style.SEQ, vmin=0, vmax=1); axes[2].grid(False)
    for (i, j), v in np.ndenumerate(cmn):
        axes[2].text(j, i, f"{v:.3f}\n({int(cm[i, j]):,} px)", ha="center", va="center",
                     color="white" if v > 0.6 else style.TEXT, fontsize=9)
    axes[2].set_xticks([0, 1], ["pred clear", "pred cloud"]); axes[2].set_yticks([0, 1], ["true clear", "true cloud"])
    axes[2].set_title("Confusion matrix (row-normalised)")
    fig.suptitle("RICE-II test split: cloud segmentation U-Net", fontweight="bold")
    fig.tight_layout(); fig.savefig(out_p / "01_roc_pr_confusion.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(range(5), by_cov.mean_iou, marker="o", color=style.SERIES[0], label="mean tile IoU")
    ax.plot(range(5), by_cov.pixel_accuracy, marker="o", color=style.SERIES[1], label="pixel accuracy")
    ax.set_xticks(range(5), [f"{c}\n(n={int(n) if np.isfinite(n) else 0})" for c, n in zip(COVERAGE_LABELS, by_cov.tiles)])
    ax.set_xlabel("coverage group of the source image"); ax.set_ylim(0, 1.02); ax.legend()
    ax.set_title("Segmentation quality by cloud coverage")
    fig.tight_layout(); fig.savefig(out_p / "02_by_coverage.png"); plt.close(fig)

    n = len(examples)
    fig, axes = plt.subplots(4, n, figsize=(2.6 * n, 10.5))
    for j, (img, t, pr, pd_, uid, o) in enumerate(examples):
        axes[0, j].imshow(np.clip(img, 0, 1)); axes[0, j].set_title(f"{uid} {o}", fontsize=8)
        axes[1, j].imshow(t, cmap="gray", vmin=0, vmax=1)
        axes[2, j].imshow(pr, cmap=style.SEQ, vmin=0, vmax=1)
        err = np.zeros(t.shape + (3,)); err[(pd_ == 1) & (t < .5)] = [0.95, 0.45, 0.19]; err[(pd_ == 0) & (t > .5)] = [0.15, 0.49, 0.88]
        err[(pd_ == 1) & (t > .5)] = [0.85, 0.85, 0.85]
        axes[3, j].imshow(err)
    for a in axes.flat:
        a.axis("off")
    for i, lab in enumerate(["input", "true mask", "cloud probability", "TP grey / FP orange / FN blue"]):
        axes[i, 0].text(-0.06, 0.5, lab, transform=axes[i, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
    fig.tight_layout(); fig.savefig(out_p / "03_examples.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    main()
