"""CloudRecover: presentation app (one screen).

    .venv/Scripts/streamlit run gui/app.py

Choose a model, upload a cloudy image (optionally its clear reference) or pick a test example, press Reconstruct.
Uses the trained checkpoints (standard profile) through the same code path as the evaluation
(src/refinement/pipeline.py -> CloudRecover.run; src/uncertainty/mc_dropout.py). Scores are shown only when a clear
reference exists. The detailed multi-page results browser is gui/app_full.py.
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.loaders import load_manifest  # noqa: E402
from src.data.rice import load_mask, load_rgb_uint8  # noqa: E402

PROFILE = "standard"
CK = ROOT / "checkpoints"
RES = ROOT / "results"
MAX_SIDE = 1024
REL_COLORS = np.array([[0, 184, 148], [242, 166, 0], [236, 70, 71]], dtype=np.uint8)   # high / medium / low
MODELS = {
    "Thick clouds: CloudRecover (trained on RICE-II)": "RICE2",
    "Thin haze: U-Net (trained on RICE-I)": "RICE1",
}

st.set_page_config(page_title="CloudRecover", page_icon=":satellite:", layout="wide")


# ------------------------------------------------------------------ models (loaded once)
def _json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_resource(show_spinner="Loading the trained models ...")
def load_rice2():
    from src.refinement.pipeline import CloudRecover
    from src.utils.device import get_device
    calib = _json(RES / "ablation" / PROFILE / "reliability_calibration.json")
    T = _json(ROOT / "data" / "processed" / "stage1" / PROFILE / "meta.json").get("T", 10)
    ref = CK / "refine" / PROFILE / ("refine_nounc_RICE2" if calib.get("refiner") == "refined_nounc" else "refine_unc_RICE2") / "best.pt"
    pipe = CloudRecover(CK / "recon" / PROFILE / "unet_RICE2" / "best.pt", CK / "seg" / PROFILE / "unet_seg_RICE2" / "best.pt",
                        ref if ref.exists() else None, get_device("auto"), T=T,
                        final_stage=calib.get("final_stage", "refined"))
    return pipe, calib


@st.cache_resource(show_spinner="Loading the trained model ...")
def load_rice1():
    from src.inference.reconstruct import load_recon_model
    from src.utils.device import get_device
    model, _ = load_recon_model(CK / "recon" / PROFILE / "unet_RICE1" / "best.pt", get_device("auto"))
    return model


def required_checkpoints(key: str) -> list[Path]:
    if key == "RICE2":
        return [CK / "recon" / PROFILE / "unet_RICE2" / "best.pt", CK / "seg" / PROFILE / "unet_seg_RICE2" / "best.pt"]
    return [CK / "recon" / PROFILE / "unet_RICE1" / "best.pt"]


# ------------------------------------------------------------------ helpers
def prep(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        s = MAX_SIDE / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def to_u8(chw: np.ndarray) -> np.ndarray:
    return (np.clip(np.transpose(chw, (1, 2, 0)), 0, 1) * 255 + 0.5).astype(np.uint8)


def heat(a: np.ndarray, vmax: float, cmap: str = "magma") -> np.ndarray:
    import matplotlib
    return (matplotlib.colormaps[cmap](np.clip(a / max(vmax, 1e-8), 0, 1))[..., :3] * 255).astype(np.uint8)


def png_bytes(hwc: np.ndarray) -> bytes:
    buf = io.BytesIO(); Image.fromarray(hwc).save(buf, format="PNG"); return buf.getvalue()


@st.cache_data(show_spinner=False)
def test_examples(key: str, n: int = 6) -> list[dict]:
    """Test-split images (scenes never seen in training), evenly spaced over cloud cover where it is known.
    Fixed rule, not chosen by score: RICE-II images with < 10% cloud are skipped (nothing to remove)."""
    man = load_manifest(key)
    te = man[(man.split == "test") & ~man.excluded]
    if te.cloud_fraction.notna().all():
        te = te[te.cloud_fraction >= 0.10].sort_values("cloud_fraction")
    te = te.reset_index(drop=True)
    rows = te.iloc[np.linspace(0, len(te) - 1, n).astype(int)]
    return [{"uid": r.uid, "cloudy": r.cloudy_path, "clear": r.clear_path,
             "mask": r.mask_path if bool(r.has_mask) else None,
             "cover": None if np.isnan(r.cloud_fraction) else float(r.cloud_fraction)} for r in rows.itertuples()]


def run_model(key: str, x_u8: np.ndarray) -> dict:
    import torch
    x = torch.from_numpy(x_u8.astype(np.float32) / 255).permute(2, 0, 1)
    t0 = time.time()
    if key == "RICE2":
        pipe, calib = load_rice2()
        out = pipe.run(x)
        res = {"recon": out["final"], "prob": out["prob"], "std": out["final_std"].mean(0)}
        if calib:
            from src.uncertainty.metrics import ErrorModel, reliability_classes
            em = ErrorModel.from_state(calib["error_model"])
            res["rel"] = reliability_classes(em.predict(res["std"].ravel()).reshape(res["std"].shape), calib["t_high"], calib["t_low"])
    else:
        from src.uncertainty.mc_dropout import mc_predict
        mean, std = mc_predict(load_rice1(), x, passes=10, seed=0)
        res = {"recon": mean.cpu().numpy(), "std": std.cpu().numpy().mean(0)}
    res["seconds"] = time.time() - t0
    return res


def scores(x_u8, recon, ref_u8, mask):
    from src.evaluation.metrics import image_metrics
    y = ref_u8.astype(np.float32).transpose(2, 0, 1) / 255
    rows = []
    for name, p in (("Cloudy input", x_u8.astype(np.float32).transpose(2, 0, 1) / 255), ("Reconstructed", recon)):
        m = image_metrics(np.clip(p, 0, 1), y, mask)
        row = {"Image": name, "PSNR (dB) ↑": m["whole_psnr"], "SSIM ↑": m["whole_ssim"], "MAE ↓": m["whole_mae"]}
        if mask is not None and mask.any():
            row["MAE under cloud ↓"] = m["cloud_mae"]
        rows.append(row)
    return rows


# ------------------------------------------------------------------ page
st.title("CloudRecover")
st.markdown("Removes clouds from satellite images and shows **how much each reconstructed pixel can be trusted**. "
            "All models were trained from scratch on the RICE datasets.")

choice = st.radio("Model", list(MODELS), horizontal=True)
key = MODELS[choice]
missing = [p for p in required_checkpoints(key) if not p.exists()]
if missing:
    st.error("Trained checkpoint missing, so this model cannot run:\n\n" + "\n\n".join(f"`{p.relative_to(ROOT)}`" for p in missing))
    st.stop()

if st.session_state.get("model_key") != key:     # switching model clears the old input / result
    st.session_state.update(model_key=key, example=None, result=None)

left, right = st.columns([1, 2], gap="large")
with left:
    tab_up, tab_ex = st.tabs(["Upload an image", "Test examples"])
    with tab_up:
        up = st.file_uploader("Cloudy satellite image (PNG / JPG / TIFF)", type=["png", "jpg", "jpeg", "tif", "tiff"])
        up_ref = st.file_uploader("Clear image of the same place (optional, only for scoring)", type=["png", "jpg", "jpeg", "tif", "tiff"])
        if up is not None:
            st.session_state.example = None
    with tab_ex:
        st.caption("Images from the test split: scenes the models never saw during training.")
        ex = test_examples(key)
        cols = st.columns(3)
        for i, e in enumerate(ex):
            with cols[i % 3]:
                st.image(e["cloudy"], width="stretch")
                label = f"{100 * e['cover']:.0f}% cloud" if e["cover"] is not None else e["uid"]
                if st.button(label, key=f"ex_{key}_{i}", width="stretch"):
                    st.session_state.example = e; st.session_state.result = None

    x = ref = mask = None
    if st.session_state.get("example"):
        e = st.session_state.example
        x, ref = load_rgb_uint8(e["cloudy"]), load_rgb_uint8(e["clear"])
        mask = load_mask(e["mask"]) > 0 if e["mask"] else None
        st.info(f"Selected test example **{e['uid']}**")
    elif up is not None:
        x = prep(Image.open(up))
        if up_ref is not None:
            ref = np.asarray(Image.open(up_ref).convert("RGB").resize((x.shape[1], x.shape[0]), Image.BICUBIC), dtype=np.uint8)
    go = st.button("Reconstruct", type="primary", width="stretch", disabled=x is None)

with right:
    if x is None:
        st.info("Upload a cloudy image or pick a test example, then press **Reconstruct**.")
        st.stop()
    if go:
        with st.spinner("Reconstructing ..."):
            st.session_state.result = run_model(key, x)
    res = st.session_state.get("result")
    if res is None or res["recon"].shape[1:] != x.shape[:2]:
        st.image(x, caption="Cloudy input", width="stretch")
        st.stop()

    recon_u8 = to_u8(res["recon"])
    c = st.columns(3 if ref is not None else 2)
    c[0].image(x, caption="Cloudy input", width="stretch")
    c[1].image(recon_u8, caption="Reconstructed (CloudRecover)", width="stretch")
    if ref is not None:
        c[2].image(ref, caption="Real clear image (reference)", width="stretch")

    c = st.columns(2)
    if "prob" in res:
        c[0].image(heat(res["prob"], 1.0, "gray"), caption="Clouds detected (white = cloud)", width="stretch")
    else:
        vmax = float(np.percentile(res["std"], 99))
        c[0].image(heat(res["std"], vmax), caption="Model uncertainty (bright = less certain)", width="stretch")
    if "rel" in res:
        share = np.bincount(res["rel"].ravel(), minlength=3) / res["rel"].size
        c[1].image(REL_COLORS[res["rel"]], caption="How much to trust each pixel", width="stretch")
        c[1].markdown(f":green[■] **High** {100 * share[0]:.0f}%  :orange[■] **Medium** {100 * share[1]:.0f}%  "
                      f":red[■] **Low** {100 * share[2]:.0f}%")

    if ref is not None:
        import pandas as pd
        st.subheader("Score against the real clear image")
        df = pd.DataFrame(scores(x, res["recon"], ref, mask))
        st.dataframe(df.style.format(precision=4), hide_index=True, width="stretch")
        a, b = df.iloc[0], df.iloc[1]
        st.success(f"PSNR {a['PSNR (dB) ↑']:.2f} → {b['PSNR (dB) ↑']:.2f} dB, error (MAE) reduced by "
                   f"{100 * (1 - b['MAE ↓'] / a['MAE ↓']):.0f}%." if b["MAE ↓"] < a["MAE ↓"] else
                   f"On this image the reconstruction did not reduce the error (MAE {a['MAE ↓']:.4f} → {b['MAE ↓']:.4f}).")
    else:
        st.caption("No clear reference given, so no score is shown.")
    st.caption(f"Processed {x.shape[1]}×{x.shape[0]} px in {res['seconds']:.1f} s.")
    st.download_button("Download reconstructed image (PNG)", png_bytes(recon_u8), "cloudrecover_output.png", "image/png")
