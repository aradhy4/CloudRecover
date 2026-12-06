"""CloudRecover GUI (Streamlit).  Run:  .venv/Scripts/streamlit run gui/app.py

Every number shown is read from files written by the experiment scripts (results/...), or computed live from a
reconstruction AND a ground-truth reference. Nothing is hard-coded. Uploaded images have no reference, so no
accuracy metric is shown for them. Missing checkpoints / result files are reported explicitly.
Inference uses the same code path as the evaluation scripts (src/refinement/pipeline.py -> CloudRecover.run).
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.loaders import load_manifest  # noqa: E402
from src.data.rice import load_mask, load_rgb_uint8  # noqa: E402

st.set_page_config(page_title="CloudRecover", layout="wide")
RES = ROOT / "results"
CK = ROOT / "checkpoints"
REL_COLORS = np.array([[0, 184, 148], [242, 166, 0], [236, 70, 71]], dtype=np.uint8)   # high / medium / low


# ------------------------------------------------------------------ helpers
def profiles() -> list[str]:
    found = [p for p in ("standard", "full", "smoke") if (CK / "recon" / p).exists()]
    return found or ["standard"]


PROFILE = st.sidebar.selectbox("Results profile", profiles(), help="smoke = 2-epoch code tests, NOT final results")
if PROFILE == "smoke":
    st.sidebar.warning("Smoke-test profile: tiny runs that only check the code. These numbers are not results.")


def read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def missing(what: str, path: Path) -> None:
    st.info(f"{what} not available yet: `{path.relative_to(ROOT)}` does not exist. Run the corresponding script first.")


def show_image(path: Path, caption: str | None = None) -> None:
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        missing(caption or path.name, path)


def ckpts(profile: str) -> dict[str, Path]:
    return {"reconstruction U-Net (RICE-II)": CK / "recon" / profile / "unet_RICE2" / "best.pt",
            "segmentation U-Net (RICE-II)": CK / "seg" / profile / "unet_seg_RICE2" / "best.pt",
            "refinement U-Net": CK / "refine" / profile / refiner_name(profile) / "best.pt"}


def final_config(profile: str) -> dict:
    """Final configuration selected on validation by scripts/evaluate_pipeline.py (default: full pipeline)."""
    c = read_json(RES / "ablation" / profile / "reliability_calibration.json") or {}
    return {"final_stage": c.get("final_stage", "refined"), "refiner": c.get("refiner", "refined_unc"), "row": c.get("final_row", "G")}


def refiner_name(profile: str) -> str:
    return "refine_nounc_RICE2" if final_config(profile)["refiner"] == "refined_nounc" else "refine_unc_RICE2"


@st.cache_resource(show_spinner="Loading models ...")
def load_pipeline(profile: str, T: int):
    import torch  # noqa: F401
    from src.refinement.pipeline import CloudRecover
    from src.utils.device import get_device
    c = ckpts(profile)
    ref = c["refinement U-Net"]
    return CloudRecover(c["reconstruction U-Net (RICE-II)"], c["segmentation U-Net (RICE-II)"], ref if ref.exists() else None,
                        get_device("auto"), T=T, final_stage=final_config(profile)["final_stage"])


def to_u8(chw: np.ndarray) -> np.ndarray:
    return (np.clip(np.transpose(chw, (1, 2, 0)), 0, 1) * 255 + 0.5).astype(np.uint8)


def heat(a: np.ndarray, vmax: float, cmap: str = "magma") -> np.ndarray:
    import matplotlib
    return (matplotlib.colormaps[cmap](np.clip(a / max(vmax, 1e-8), 0, 1))[..., :3] * 255).astype(np.uint8)


def png_bytes(img_u8: np.ndarray) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, format="PNG")
    return buf.getvalue()


# ------------------------------------------------------------------ pages
def page_dashboard():
    st.title("CloudRecover")
    st.markdown("Uncertainty-aware reconstruction of cloud-obscured satellite imagery. All models were trained from "
                "scratch on **RICE-I, RICE-II and SEN12MS-CR** (optical only, no SAR in the available archive). "
                "Splits are by scene group, so test scenes are never seen in training or calibration.")
    st.subheader("Model checkpoints")
    rows = [{"component": k, "checkpoint": str(v.relative_to(ROOT)), "available": v.exists()} for k, v in ckpts(PROFILE).items()]
    for run in ("unet_RICE1", "autoencoder_RICE1", "autoencoder_RICE2", "unet_SEN12MSCR", "unet_SEN12MSCR_in13_out4"):
        p = CK / "recon" / PROFILE / run / "best.pt"
        rows.append({"component": run, "checkpoint": str(p.relative_to(ROOT)), "available": p.exists()})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.subheader("Headline results (test split)")
    ab = read_csv(RES / "ablation" / PROFILE / "ablation_summary.csv")
    if ab is not None:
        w = ab[ab.region == "whole"].set_index("row")
        c = st.columns(4)
        for col, key, label in zip(c, ("identity", "A", "final", "oracle"), ("Cloudy input", "U-Net", "CloudRecover", "true-mask upper bound")):
            if key in w.index:
                col.metric(f"{label}: MAE", f"{w.loc[key, 'mae']:.4f}", help=f"PSNR {w.loc[key, 'psnr']:.2f} dB, SSIM {w.loc[key, 'ssim']:.3f}")
        st.caption("RICE-II test tiles; mean absolute error on [0, 1] scale (1/255 = 0.0039).")
    else:
        missing("Pipeline evaluation", RES / "ablation" / PROFILE / "ablation_summary.csv")
    comp = read_csv(RES / "metrics" / f"comparison_{PROFILE}.csv")
    if comp is not None:
        st.subheader("All models, whole-image metrics")
        st.dataframe(comp.round(4), hide_index=True, width="stretch")
    else:
        missing("Model comparison", RES / "metrics" / f"comparison_{PROFILE}.csv")
    status = ROOT / "PROJECT_STATUS.md"
    if status.exists():
        with st.expander("Project status and decisions log"):
            st.markdown(status.read_text(encoding="utf-8"))


def page_reconstruction():
    st.title("Cloud reconstruction")
    c = ckpts(PROFILE)
    miss = [f"{k}: `{v.relative_to(ROOT)}`" for k, v in c.items() if not v.exists()]
    if any(not c[k].exists() for k in list(c)[:2]):
        st.error("Required checkpoints are missing, so no reconstruction can be made:\n\n" + "\n\n".join(miss))
        return
    fc = final_config(PROFILE)
    if miss and fc["final_stage"] == "refined":
        st.warning("Refinement checkpoint missing; showing stage 1 only.\n\n" + "\n\n".join(miss))
    st.caption(f"Final configuration selected on validation: ablation row {fc['row']} "
               + ("(stage-1 soft-blended MC Dropout mean; refinement did not improve validation MAE)."
                  if fc["final_stage"] == "stage1" else "(with refinement)."))
    meta = read_json(ROOT / "data" / "processed" / "stage1" / PROFILE / "meta.json") or {}
    calib = read_json(RES / "ablation" / PROFILE / "reliability_calibration.json")
    T = st.sidebar.select_slider("MC Dropout passes T", [5, 10, 20, 30], value=meta.get("T", 20) if meta.get("T") in (5, 10, 20, 30) else 20)
    src = st.radio("Input", ["RICE-II test image (has a clear reference)", "Upload an RGB image (no reference)"], horizontal=True)
    ref = mask = None
    if src.startswith("RICE"):
        man = load_manifest("RICE2")
        te = man[(man.split == "test") & ~man.excluded].reset_index(drop=True)
        uid = st.selectbox("Test image", te.uid, format_func=lambda u: f"{u}  (cloud {100 * te.set_index('uid').cloud_fraction[u]:.0f}%)")
        r = te.set_index("uid").loc[uid]
        x = load_rgb_uint8(r.cloudy_path)
        ref, mask = load_rgb_uint8(r.clear_path), load_mask(r.mask_path)
    else:
        up = st.file_uploader("RGB image (PNG / JPG / TIFF, 8-bit)", type=["png", "jpg", "jpeg", "tif", "tiff"])
        if up is None:
            st.caption("The models were trained on RICE-II (Landsat-8 / Google Earth RGB, 512 px). Other sensors are out of domain.")
            return
        from PIL import Image
        x = np.array(Image.open(up).convert("RGB"))
        if max(x.shape[:2]) > 2048:
            st.error(f"Image is {x.shape[1]}x{x.shape[0]} px; the GUI accepts up to 2048 px per side (GPU memory).")
            return
    import torch
    pipe = load_pipeline(PROFILE, T)
    with st.spinner("Running segmentation, MC Dropout and refinement ..."):
        out = pipe.run(torch.from_numpy(x.astype(np.float32) / 255).permute(2, 0, 1))
    final = out.get("final", out["init"]); unc = out.get("final_std", out["mc_std"]).mean(0)
    cols = st.columns(4)
    cols[0].image(x, caption="cloudy input", width="stretch")
    cols[1].image(heat(out["prob"], 1.0, "viridis"), caption="cloud probability", width="stretch")
    cols[2].image(to_u8(out["det"]), caption="U-Net only (ablation A)", width="stretch")
    cols[3].image(to_u8(final), caption="CloudRecover output", width="stretch")
    cols = st.columns(4)
    vmax = float(np.percentile(unc, 99))
    cols[0].image(heat(unc, vmax), caption=f"uncertainty (std, 0 to {vmax:.3f})", width="stretch")
    if calib:
        from src.uncertainty.metrics import ErrorModel, reliability_classes
        em = ErrorModel.from_state(calib["error_model"])
        rel = reliability_classes(em.predict(unc.ravel()).reshape(unc.shape), calib["t_high"], calib["t_low"])
        cols[1].image(REL_COLORS[rel], caption="reliability: green high, yellow medium, red low", width="stretch")
        share = np.bincount(rel.ravel(), minlength=3) / rel.size
        cols[1].caption(f"high {100 * share[0]:.1f}%, medium {100 * share[1]:.1f}%, low {100 * share[2]:.1f}% of pixels "
                        f"(thresholds: expected error <= {calib['t_high']} / > {calib['t_low']}, calibrated on validation)")
    else:
        cols[1].info("Reliability calibration not available (run scripts/evaluate_pipeline.py).")
    if ref is not None:
        cols[2].image(ref, caption="clear reference (ground truth)", width="stretch")
        cols[3].image(heat(np.abs(final - ref.transpose(2, 0, 1) / 255).mean(0), 0.3), caption="|error| of CloudRecover", width="stretch")
        from src.evaluation.metrics import image_metrics
        y = ref.astype(np.float32).transpose(2, 0, 1) / 255
        rows = []
        for name, p in (("cloudy input", x.astype(np.float32).transpose(2, 0, 1) / 255), ("U-Net (A)", out["det"]), ("CloudRecover", final)):
            m = image_metrics(np.clip(p, 0, 1), y, mask)
            rows.append({"output": name, **{f"{reg} {k}": m.get(f"{reg}_{k}") for reg in ("whole", "cloud", "clear") for k in ("mae", "psnr", "ssim")}})
        st.subheader("Metrics against the clear reference (this image, full 512 px)")
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
        st.caption("Computed live from the displayed arrays. cloud / clear = pixels inside / outside the RICE-II mask.")
    else:
        st.info("No reference image exists for an upload, so no accuracy metric is shown. The uncertainty and reliability maps "
                "are model estimates, not measured errors.")
    st.download_button("Download CloudRecover output (lossless PNG)", png_bytes(to_u8(final)), "cloudrecover_output.png", "image/png")


def page_dataset():
    st.title("Dataset explorer")
    ds = st.selectbox("Dataset", ["RICE1", "RICE2", "SEN12MSCR"])
    man = load_manifest(ds)
    split = st.radio("Split", ["train", "val", "test"], horizontal=True)
    d = man[(man.split == split) & ~man.excluded].reset_index(drop=True)
    st.caption(f"{len(d)} images in {ds} {split} ({int(man.excluded.sum())} excluded overall).")
    if not len(d):
        return
    i = st.number_input("Index", 0, len(d) - 1, 0)
    r = d.iloc[int(i)]
    if ds == "SEN12MSCR":
        from src.data.sen12mscr import RGB, read_s2, rgb_uint8, to_reflectance
        cl, cr = (rgb_uint8(to_reflectance(read_s2(r.archive, p, RGB))) for p in (r.cloudy_path, r.clear_path))
        c = st.columns(2)
        c[0].image(cl, caption="cloudy (B4,B3,B2; fixed stretch)", width="stretch")
        c[1].image(cr, caption="clear", width="stretch")
    else:
        c = st.columns(3)
        c[0].image(load_rgb_uint8(r.cloudy_path), caption="cloudy", width="stretch")
        c[1].image(load_rgb_uint8(r.clear_path), caption="clear reference", width="stretch")
        if ds == "RICE2":
            c[2].image(load_rgb_uint8(r.mask_path), caption="mask (white thick, blue/yellow thin)", width="stretch")
    st.dataframe(r.drop(labels=[k for k in r.index if "path" in k or k == "archive"]).astype(str).to_frame("value"), width="stretch")


def page_eda():
    st.title("EDA dashboard")
    eda = RES / "eda"
    figs = sorted(eda.glob("*.png"))
    if not figs:
        missing("EDA plots", eda); return
    obs = ROOT / "docs" / "eda_observations.md"
    if obs.exists():
        with st.expander("Written observations (docs/eda_observations.md)"):
            st.markdown(obs.read_text(encoding="utf-8"))
    pick = st.multiselect("Plots", [f.name for f in figs], default=[f.name for f in figs[:4]])
    for name in pick:
        show_image(eda / name, name)


def page_performance():
    st.title("Model performance")
    t1, t2, t3, t4 = st.tabs(["Reconstruction", "Classical baselines", "Cloud segmentation", "Robustness / NDVI"])
    with t1:
        comp = read_csv(RES / "metrics" / f"comparison_{PROFILE}.csv")
        st.dataframe(comp.round(4), hide_index=True, width="stretch") if comp is not None else missing("comparison", RES / "metrics" / f"comparison_{PROFILE}.csv")
        for f in sorted((RES / "plots" / "comparison" / PROFILE).glob("*.png")):
            show_image(f, f.name)
        runs = sorted(p.name for p in (RES / "metrics" / "recon" / PROFILE).glob("*") if (p / "summary.csv").exists())
        if runs:
            run = st.selectbox("Run", runs)
            st.dataframe(pd.read_csv(RES / "metrics" / "recon" / PROFILE / run / "summary.csv").round(4), hide_index=True)
            costs = read_json(RES / "metrics" / "recon" / PROFILE / run / "costs.json")
            if costs:
                st.json(costs)
            preds = sorted((RES / "predictions" / "recon" / PROFILE / run).glob("*.png"))
            for f in preds[:6]:
                st.image(str(f), width="stretch")
    with t2:
        s = read_csv(RES / "metrics" / "ml_baselines" / PROFILE / "summary.csv")
        st.dataframe(s.round(4), hide_index=True, width="stretch") if s is not None else missing("ML baselines", RES / "metrics" / "ml_baselines" / PROFILE)
        for f in sorted((RES / "plots" / "ml_baselines" / PROFILE).glob("*.png")):
            show_image(f, f.name)
    with t3:
        m = read_json(RES / "metrics" / "seg" / PROFILE / "metrics.json")
        if m:
            c = st.columns(5)
            t = m["test_at_selected"]
            for col, k in zip(c, ("iou", "dice", "precision", "recall", "f1")):
                col.metric(k.upper() if k in ("iou",) else k.capitalize(), f"{t[k]:.3f}")
            st.caption(f"Threshold {m['threshold_selected_on_val']:.3f} chosen on validation; ROC-AUC {m['roc_auc']:.3f}, "
                       f"AP {m['average_precision']:.3f}; thin-cloud recall {m['thin_cloud_recall']:.3f}, thick {m['thick_cloud_recall']:.3f}.")
            with st.expander("All segmentation metrics"):
                st.json(m)
        else:
            missing("Segmentation metrics", RES / "metrics" / "seg" / PROFILE / "metrics.json")
        for f in sorted((RES / "plots" / "seg" / PROFILE).glob("*.png")):
            show_image(f, f.name)
    with t4:
        for f in sorted((RES / "robustness" / PROFILE).glob("*.png")) + sorted((RES / "ndvi" / PROFILE).glob("*.png")):
            show_image(f, f.name)
        for f in ("cross_dataset.csv", "rice2_thin_thick.csv", "rice2_perturbations.csv"):
            d = read_csv(RES / "robustness" / PROFILE / f)
            if d is not None:
                st.markdown(f"**{f}**"); st.dataframe(d.round(4), hide_index=True)


def page_uncertainty():
    st.title("Uncertainty analysis")
    base = RES / "uncertainty" / PROFILE
    s = read_csv(base / "summary_all.csv")
    if s is None:
        missing("MC Dropout analysis", base / "summary_all.csv")
    else:
        st.subheader("MC Dropout quality by number of passes T (test split; calibration fitted on validation)")
        st.dataframe(s.round(4), hide_index=True, width="stretch")
        for run in sorted(p.name for p in base.iterdir() if p.is_dir()):
            with st.expander(run):
                cal = read_json(base / run / "calibration.json")
                if cal:
                    st.json(cal)
                for f in sorted((base / run).glob("*.png")):
                    show_image(f, f.name)
    st.subheader("Final CloudRecover uncertainty (configuration selected on validation)")
    u = read_json(RES / "ablation" / PROFILE / "pipeline_uncertainty.json")
    if u:
        c = st.columns(4)
        c[0].metric("Spearman (error vs std)", f"{u.get('spearman', float('nan')):.3f}")
        c[1].metric("AUSE", f"{u['ause']:.4f}")
        c[2].metric("scale s (val)", f"{u['scale_from_val']:.2f}")
        c[3].metric("MC passes T", u["T"])
        st.dataframe(pd.DataFrame(u["reliability_classes"]).round(4), hide_index=True)
        show_image(RES / "ablation" / PROFILE / "02_reliability.png", "reliability and calibration")
    else:
        missing("Pipeline uncertainty", RES / "ablation" / PROFILE / "pipeline_uncertainty.json")


def page_ablation():
    st.title("Ablation study (RICE-II test)")
    base = RES / "ablation" / PROFILE
    ab = read_csv(base / "ablation_summary.csv")
    if ab is None:
        missing("Ablation", base / "ablation_summary.csv"); return
    st.markdown("A U-Net; B + soft mask guidance; C + MC Dropout mean; D + refinement without uncertainty input; "
                "E + uncertainty-guided refinement without final blend; G + refinement with final blend; **final = CloudRecover as deployed: the row among C, D, G with the lowest validation MAE**; oracle = U-Net blended with the "
                "true mask (not deployable). F (auxiliary-input fusion) is the SEN12MS-CR multispectral experiment: no SAR exists here.")
    region = st.radio("Region", ["whole", "cloud", "clear"], horizontal=True)
    cols = ["row", "description", "images", "mae", "rmse", "psnr", "ssim", "pooled_r2"]
    st.dataframe(ab[ab.region == region][[c for c in cols if c in ab]].round(4), hide_index=True, width="stretch")
    for f in ("thin_thick.csv", "by_coverage.csv"):
        d = read_csv(base / f)
        if d is not None:
            st.markdown(f"**{f}**"); st.dataframe(d.round(4), width="stretch")
    for f in sorted(base.glob("*.png")):
        show_image(f, f.name)
    nd = read_csv(RES / "ndvi" / PROFILE / "rgb_metrics_by_input.csv")
    if nd is not None:
        st.subheader("F: auxiliary multispectral input (SEN12MS-CR, SAR substitute)")
        st.dataframe(nd.round(4), hide_index=True)


PAGES = {"Dashboard": page_dashboard, "Cloud Reconstruction": page_reconstruction, "Dataset Explorer": page_dataset,
         "EDA Dashboard": page_eda, "Model Performance": page_performance, "Uncertainty Analysis": page_uncertainty,
         "Ablation": page_ablation}
import os  # noqa: E402
if os.environ.get("CLOUDRECOVER_PAGE"):          # headless tests (tests/test_gui.py) render one page directly
    PAGES[os.environ["CLOUDRECOVER_PAGE"]]()
    st.stop()
pg = st.navigation([st.Page(page_dashboard, title="Dashboard", default=True),
                    st.Page(page_reconstruction, title="Cloud Reconstruction", url_path="reconstruction"),
                    st.Page(page_dataset, title="Dataset Explorer", url_path="dataset"),
                    st.Page(page_eda, title="EDA Dashboard", url_path="eda"),
                    st.Page(page_performance, title="Model Performance", url_path="performance"),
                    st.Page(page_uncertainty, title="Uncertainty Analysis", url_path="uncertainty"),
                    st.Page(page_ablation, title="Ablation", url_path="ablation")])
pg.run()
