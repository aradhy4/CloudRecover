"""Phases 10-12: evaluate the CloudRecover pipeline, its ablations and reliability maps on RICE-II.

Ablation rows (all on the same RICE-II test tiles; whole 512 px inference, metrics on the 4 x 256 tiles):
  A  U-Net (deterministic)
  B  A + soft mask guidance (predicted cloud probability)
  C  B with the MC Dropout mean (T passes) instead of the deterministic output
  D  C + refinement WITHOUT the uncertainty input, final soft blending
  E  C + refinement WITH the uncertainty input, no final blending
  G  C + uncertainty-guided refinement + final soft blending (full two-stage pipeline)
  final  CloudRecover as deployed: the configuration among C, D and G with the lowest VALIDATION MAE (selected
         before the test split is touched), with its uncertainty and reliability maps
  oracle  A blended with the TRUE mask (upper bound for mask guidance; not deployable)
  (F, the auxiliary-input fusion row, is the multispectral SEN12MS-CR experiment of Phase 8: SAR is unavailable.)
Reliability: s (std scale) and an isotonic error model sigma -> expected |error| are fitted on VALIDATION
pixels; pixels are labelled high (expected error <= 0.03, ~8 grey levels), medium (<= 0.08, ~20 grey
levels) or low reliability. Thresholds are fixed in advance, not tuned on test.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loaders import load_manifest  # noqa: E402
from src.data.rice import COVERAGE_LABELS, load_mask, load_rgb_uint8, mask_classes  # noqa: E402
from src.evaluation.metrics import MetricAccumulator  # noqa: E402
from src.inference.reconstruct import reconstruct  # noqa: E402
from src.models.unet import UNet, count_parameters  # noqa: E402
from src.refinement.pipeline import CloudRecover, load_stage1, refine_input, soft_blend  # noqa: E402
from src.uncertainty.mc_dropout import mc_predict  # noqa: E402
from src.uncertainty.metrics import (RELIABILITY, ErrorModel, correlations, fit_scale, interval_coverage,  # noqa: E402
                                     reliability_classes, risk_coverage, sparsification)
from src.utils.config import PROJECT_ROOT  # noqa: E402
from src.utils.device import get_device  # noqa: E402
from src.visualization import style  # noqa: E402

T_HIGH, T_LOW = 0.03, 0.08
ROWS = ["A", "B", "C", "D", "E", "G", "final", "oracle"]
CANDIDATES = {"C": "stage1", "D": "refined_nounc", "G": "refined_unc"}   # final-configuration candidates
DESC = {"A": "U-Net", "B": "+ soft mask guidance", "C": "+ MC Dropout mean", "D": "+ refinement (no uncertainty input)",
        "E": "+ uncertainty-guided refinement, no final blend", "G": "+ uncertainty-guided refinement + final blend",
        "final": "CloudRecover final (configuration selected on validation)", "oracle": "U-Net + true-mask blend (upper bound)"}
PX = 4096


def load_refiner(path: Path, device):
    s = torch.load(path, map_location=device, weights_only=False)
    m = UNet(**s["model_config"]).to(device).eval(); m.load_state_dict(s["model"])
    return m, s["meta"]


def tiles(a: np.ndarray):
    for oy in (0, 256):
        for ox in (0, 256):
            yield f"{oy}_{ox}", (a[..., oy:oy + 256, ox:ox + 256] if a is not None else None)


@torch.no_grad()
def predict_image(r, s1dir, ref_u, ref_n, unc_scale, T, device, seed):
    s1 = load_stage1(s1dir / f"{r.uid}.npz")
    x = torch.from_numpy(load_rgb_uint8(r.cloudy_path).astype(np.float32) / 255).permute(2, 0, 1)[None].to(device)
    p = torch.from_numpy(s1["prob"])[None, None].to(device)
    mu = torch.from_numpy(s1["mean"])[None].to(device); s_1 = torch.from_numpy(s1["std"])[None].to(device)
    det = torch.from_numpy(s1["det"])[None].to(device)
    init = soft_blend(x, mu, p)
    out = {"A": det, "B": soft_blend(x, det, p), "C": init}
    inp_n = refine_input(init, x, p, s_1, unc_scale, False)
    out["D"] = soft_blend(x, reconstruct(ref_n, inp_n), p)
    _, s2n = mc_predict(ref_n, inp_n, passes=T, seed=seed)
    inp_u = refine_input(init, x, p, s_1, unc_scale, True)
    ref = reconstruct(ref_u, inp_u)
    out["E"] = ref
    out["G"] = soft_blend(x, ref, p)
    _, s2 = mc_predict(ref_u, inp_u, passes=T, seed=seed)
    stds = {"C": p * s_1, "D": p * torch.sqrt(s2n ** 2 + (p * s_1) ** 2), "G": p * torch.sqrt(s2 ** 2 + (p * s_1) ** 2)}
    res = {k: v[0].float().clamp(0, 1).cpu().numpy() for k, v in out.items()}
    for k, v in stds.items():
        res[f"std_{k}"] = v[0].float().cpu().numpy()
    res["prob"] = s1["prob"]; res["mc_std"] = s1["std"]
    res["cloudy"] = x[0].cpu().numpy()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="standard")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    prof = args.profile
    device = get_device("auto")
    style.apply()
    s1dir = PROJECT_ROOT / "data" / "processed" / "stage1" / prof
    meta1 = json.loads((s1dir / "meta.json").read_text())
    T = meta1["T"]
    rdir = PROJECT_ROOT / "checkpoints" / "refine" / prof
    ref_u, mu_ = load_refiner(rdir / "refine_unc_RICE2" / "best.pt", device)
    ref_n, _ = load_refiner(rdir / "refine_nounc_RICE2" / "best.pt", device)
    unc_scale = mu_["unc_scale"]
    out = PROJECT_ROOT / "results" / "ablation" / prof
    out.mkdir(parents=True, exist_ok=True)
    man = load_manifest("RICE2")
    man = man[~man.excluded]

    # ---------------- validation: calibration of the final uncertainty
    va = man[man.split == "val"].reset_index(drop=True)
    if args.limit:
        va = va.head(args.limit)
    vs = {k: ([], [], [], []) for k in CANDIDATES}
    v_mae = {k: [] for k in CANDIDATES}
    for i, r in enumerate(va.itertuples()):
        res = predict_image(r, s1dir, ref_u, ref_n, unc_scale, T, device, seed=int(r.sample_id))
        y = load_rgb_uint8(r.clear_path).astype(np.float32).transpose(2, 0, 1) / 255
        idx = np.random.default_rng(i).choice(512 * 512, PX, replace=False)
        yy = y.reshape(3, -1)[:, idx]
        for k, (e_, s_, r_, rs_) in vs.items():
            v_mae[k].append(float(np.abs(res[k] - y).mean()))
            g, sd = res[k].reshape(3, -1)[:, idx], res[f"std_{k}"].reshape(3, -1)[:, idx]
            e_.append(np.abs(g - yy).mean(0)); s_.append(sd.mean(0)); r_.append((g - yy).ravel()); rs_.append(sd.ravel())
    val_mae = {k: float(np.mean(v)) for k, v in v_mae.items()}
    fin = min(val_mae, key=val_mae.get)
    print(f"validation MAE of final-configuration candidates: {val_mae} -> selected {fin} ({CANDIDATES[fin]})")
    v_err, v_sig, v_res, v_rsig = map(np.concatenate, vs[fin])
    scale = fit_scale(v_res, v_rsig)
    em = ErrorModel().fit(v_sig, v_err)
    calib = {"final_stage": "stage1" if fin == "C" else "refined", "final_row": fin, "refiner": CANDIDATES[fin],
             "val_mae_candidates": val_mae, "scale": scale, "error_model": em.state(), "t_high": T_HIGH, "t_low": T_LOW, "T": T, "unc_scale": unc_scale}
    (out / "reliability_calibration.json").write_text(json.dumps(calib), encoding="utf-8")
    print(f"validation: scale {scale:.3f}, val pixels {len(v_err)}")

    # ---------------- test
    te = man[man.split == "test"].reset_index(drop=True)
    if args.limit:
        te = te.head(args.limit)
    acc = MetricAccumulator()
    t_err, t_sig, t_res, t_rsig, t_rel, t_reg = [], [], [], [], [], []
    thin_thick = {k: {"thin": [0.0, 0], "thick": [0.0, 0]} for k in ROWS + ["identity"]}
    examples = []
    ex_ids = set(np.linspace(0, len(te) - 1, 6).astype(int).tolist())
    for i, r in enumerate(te.itertuples()):
        res = predict_image(r, s1dir, ref_u, ref_n, unc_scale, T, device, seed=int(r.sample_id))
        res["final"], res["final_std"] = res[fin], res[f"std_{fin}"]
        y = load_rgb_uint8(r.clear_path).astype(np.float32).transpose(2, 0, 1) / 255
        m = load_mask(r.mask_path)
        cls = mask_classes(load_rgb_uint8(r.mask_path))
        res["oracle"] = np.clip(m * res["A"] + (1 - m) * res["cloudy"], 0, 1)
        res["identity"] = res["cloudy"]
        for k in ROWS + ["identity"]:
            for o, t in tiles(res[k]):
                acc.add(t, dict(tiles(y))[o], dict(tiles(m))[o], model=k, uid=r.uid, origin=o, coverage_bin=r.coverage_bin)
            e = np.abs(res[k] - y).mean(0)
            for cv, cn in ((1, "thin"), (2, "thick")):
                sel = cls == cv
                thin_thick[k][cn][0] += float(e[sel].sum()); thin_thick[k][cn][1] += int(sel.sum())
        idx = np.random.default_rng(10_000 + i).choice(512 * 512, PX, replace=False)
        g, sd, yy = res["final"].reshape(3, -1)[:, idx], res["final_std"].reshape(3, -1)[:, idx], y.reshape(3, -1)[:, idx]
        sig = sd.mean(0)
        t_err.append(np.abs(g - yy).mean(0)); t_sig.append(sig); t_res.append((g - yy).ravel()); t_rsig.append(sd.ravel())
        t_rel.append(reliability_classes(em.predict(sig), T_HIGH, T_LOW)); t_reg.append(m.ravel()[idx] > 0.5)
        if i in ex_ids:
            rel_map = reliability_classes(em.predict(res["final_std"].mean(0)), T_HIGH, T_LOW)
            examples.append((r.uid, res, y, m, rel_map))
        if (i + 1) % 25 == 0:
            print(f"  test {i + 1}/{len(te)}", flush=True)
    t_err, t_sig, t_res, t_rsig, t_rel, t_reg = map(np.concatenate, (t_err, t_sig, t_res, t_rsig, t_rel, t_reg))

    summ = acc.summary("model")
    summ["row"] = summ.model; summ["description"] = summ.model.map({**DESC, "identity": "identity (input)"})
    summ.to_csv(out / "ablation_summary.csv", index=False)
    acc.per_image().to_csv(out / "ablation_per_tile.csv", index=False)
    tt = pd.DataFrame([{"model": k, "thin_mae": v["thin"][0] / max(v["thin"][1], 1), "thick_mae": v["thick"][0] / max(v["thick"][1], 1),
                        "thin_px": v["thin"][1], "thick_px": v["thick"][1]} for k, v in thin_thick.items()])
    tt.to_csv(out / "thin_thick.csv", index=False)
    per = acc.per_image()
    cov = per.groupby(["coverage_bin", "model"]).whole_mae.mean().unstack().reindex(COVERAGE_LABELS)
    cov.to_csv(out / "by_coverage.csv")

    sp = sparsification(t_err, t_sig)
    rel_rows = []
    for c, name in enumerate(RELIABILITY):
        sel = t_rel == c
        rel_rows.append({"reliability": name, "pixel_share": float(sel.mean()),
                         "mean_abs_error": float(t_err[sel].mean()) if sel.any() else np.nan,
                         "share_in_true_cloud": float(t_reg[sel].mean()) if sel.any() else np.nan})
    unc = {"final_row": fin, "final_stage": calib["final_stage"], "val_mae_candidates": val_mae, "T": T, **correlations(t_err, t_sig), "ause": sp["ause"], "aurg": sp["aurg"], "scale_from_val": scale,
           "coverage_raw": interval_coverage(t_res, t_rsig, 1.0), "coverage_calibrated": interval_coverage(t_res, t_rsig, scale),
           "risk_coverage": risk_coverage(t_err, t_sig), "reliability_classes": rel_rows,
           "thresholds": {"high_max_expected_error": T_HIGH, "low_min_expected_error": T_LOW}}

    # costs (per 512 px image, GPU, forward passes only)
    pipe = CloudRecover(PROJECT_ROOT / "checkpoints" / "recon" / prof / "unet_RICE2" / "best.pt",
                        PROJECT_ROOT / "checkpoints" / "seg" / prof / "unet_seg_RICE2" / "best.pt",
                        rdir / ("refine_nounc_RICE2" if fin == "D" else "refine_unc_RICE2") / "best.pt", device, T=T,
                        final_stage=calib["final_stage"])
    x = torch.from_numpy(load_rgb_uint8(te.cloudy_path.iloc[0]).astype(np.float32) / 255).permute(2, 0, 1)
    pipe.run(x)
    times = {}
    for label, fn in (("segmentation", lambda: torch.sigmoid(pipe.seg(x[None].to(device)))),
                      ("unet_deterministic", lambda: reconstruct(pipe.recon, x[None])),
                      (f"unet_mc_T{T}", lambda: mc_predict(pipe.recon, x[None], passes=T)),
                      ("full_pipeline", lambda: pipe.run(x))):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(3):
            with torch.no_grad():
                fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times[label] = round((time.time() - t0) / 3 * 1000, 1)
    unc["costs_ms_per_512px_image"] = times
    unc["refiner_parameters"] = count_parameters(ref_u)
    (out / "pipeline_uncertainty.json").write_text(json.dumps(unc, indent=1, default=float), encoding="utf-8")
    show = summ[["row", "description", "region", "images", "mae", "psnr", "ssim", "pooled_r2"]]
    print(show.round(4).to_string(index=False)); print(tt.round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in unc.items() if k not in ("risk_coverage",)}, indent=1, default=float))

    # ---------------- plots
    order = ["identity"] + ROWS
    w = summ[summ.region == "whole"].set_index("row").reindex(order)
    c_ = summ[summ.region == "cloud"].set_index("row").reindex(order)
    k_ = summ[summ.region == "clear"].set_index("row").reindex(order)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, dfm, title in zip(axes, (w, c_, k_), ("whole image", "cloud pixels (true mask)", "clear pixels (true mask)")):
        cols = [style.SERIES[2] if r_ == "final" else ("#bbbbbb" if r_ in ("identity", "oracle") else style.SERIES[0]) for r_ in order]
        ax.bar(range(len(order)), dfm.mae, color=cols)
        for j, v in enumerate(dfm.mae):
            ax.text(j, v, f"{v:.4f}", ha="center", va="bottom", fontsize=7, color=style.TEXT2)
        ax.set_xticks(range(len(order)), ["in"] + [r_ if r_ != "final" else "final\n(=" + fin + ")" for r_ in ROWS]); ax.set_title(f"MAE, {title}")
    fig.suptitle(f"RICE-II test: ablation A-G (lower is better; grey = references, green = CloudRecover final = row {fin}, "
                 "selected on validation)", fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "01_ablation_mae.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].plot(sp["fractions"], sp["uncertainty"], color=style.SERIES[0], label=f"final uncertainty (AUSE {sp['ause']:.3f})")
    axes[0].plot(sp["fractions"], sp["oracle"], color="#888888", ls="--", label="oracle")
    axes[0].set_xlabel("fraction of most-uncertain pixels removed"); axes[0].set_ylabel("mean error (relative)")
    axes[0].set_title("Sparsification, CloudRecover output"); axes[0].legend(fontsize=8)
    rr = pd.DataFrame(rel_rows)
    axes[1].bar(rr.reliability, rr.mean_abs_error, color=[style.SERIES[2], style.SERIES[3], style.SERIES[7]])
    axes[1].axhline(T_HIGH, color="#999999", ls=":", lw=1); axes[1].axhline(T_LOW, color="#999999", ls=":", lw=1)
    for j, rrow in rr.iterrows():
        axes[1].text(j, rrow.mean_abs_error, f"{rrow.mean_abs_error:.3f}\n{100 * rrow.pixel_share:.1f}% of px", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylabel("observed mean |error| on test"); axes[1].set_title("Reliability classes (calibrated on val)")
    covr, covc = unc["coverage_raw"], unc["coverage_calibrated"]
    xx = np.arange(4)
    axes[2].bar(xx - 0.2, list(covr.values()), 0.38, color=style.SERIES[1], label="raw")
    axes[2].bar(xx + 0.2, list(covc.values()), 0.38, color=style.SERIES[0], label=f"calibrated (s={scale:.2f})")
    axes[2].scatter(xx, [0.5, 0.8, 0.9, 0.95], color=style.TEXT, marker="_", s=400, zorder=3, label="nominal")
    axes[2].set_xticks(xx, ["50%", "80%", "90%", "95%"]); axes[2].set_ylim(0, 1); axes[2].legend(fontsize=8)
    axes[2].set_title("Interval coverage (test)")
    fig.tight_layout(); fig.savefig(out / "02_reliability.png"); plt.close(fig)

    rel_cmap = matplotlib.colors.ListedColormap([style.SERIES[2], style.SERIES[3], style.SERIES[7]])
    n = len(examples)
    fig, axes = plt.subplots(n, 7, figsize=(19, 2.9 * n))
    axes = np.atleast_2d(axes)
    hw = lambda a: np.clip(np.transpose(a, (1, 2, 0)), 0, 1)  # noqa: E731
    for i, (uid, res, y, m, rel_map) in enumerate(examples):
        panels = [(hw(res["cloudy"]), "cloudy input"), (res["prob"], "cloud probability"), (hw(res["A"]), "A: U-Net"),
                  (hw(res["final"]), f"CloudRecover final (= {fin})"), (res["final_std"].mean(0), "final uncertainty"),
                  (rel_map, "reliability (green high / yellow med / red low)"), (hw(y), "clear reference")]
        for j, (im, t) in enumerate(panels):
            if j == 1:
                axes[i, j].imshow(im, cmap=style.SEQ, vmin=0, vmax=1)
            elif j == 4:
                axes[i, j].imshow(im, cmap="magma", vmin=0, vmax=max(float(np.percentile(im, 99)), 1e-6))
            elif j == 5:
                axes[i, j].imshow(im, cmap=rel_cmap, vmin=0, vmax=2, interpolation="nearest")
            else:
                axes[i, j].imshow(im)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(t, fontsize=9)
        axes[i, 0].set_ylabel(uid, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "03_examples.png", dpi=90); plt.close(fig)

    # lossless outputs of the full pipeline for the example images (what the GUI shows)
    import cv2
    pdir = PROJECT_ROOT / "results" / "predictions" / "cloudrecover" / prof
    pdir.mkdir(parents=True, exist_ok=True)
    for uid, res, y, m, rel_map in examples:
        for tag in ("cloudy", "A", "G", "final"):
            cv2.imwrite(str(pdir / f"{uid}_{tag}.png"), (hw(res[tag]) * 255 + 0.5).astype(np.uint8)[..., ::-1])


if __name__ == "__main__":
    main()
