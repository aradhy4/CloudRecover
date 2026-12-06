"""CloudRecover: presentation app.

    .venv/Scripts/streamlit run gui/app.py

Tabs: Try it (pick one of the built-in test images or upload one, get the reconstruction, cloud map, reliability map
and live scores), Models & results (every trained model with its test metrics, read from results/), How it works.
Inference uses the trained checkpoints (standard profile) through the evaluation code path
(src/refinement/pipeline.py -> CloudRecover.run; src/uncertainty/mc_dropout.py). Scores appear only when a clear
reference exists. Every number on the results tab is read from the result files; nothing is typed in.
The detailed multi-page results browser is gui/app_full.py.
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.loaders import load_manifest  # noqa: E402
from src.data.rice import load_mask, load_rgb_uint8  # noqa: E402

PROFILE = "standard"
CK, RES = ROOT / "checkpoints", ROOT / "results"
MAX_SIDE = 1024
N_EXAMPLES = 12
REL_COLORS = np.array([[0, 168, 136], [210, 142, 5], [235, 98, 99]], dtype=np.uint8)   # high / medium / low
MODELS = {"Thick clouds · CloudRecover (RICE-II)": "RICE2", "Thin haze · U-Net (RICE-I)": "RICE1"}
# chart colours: reference palette, dark-surface steps, fixed order (never cycled); grey = cloudy-input reference
SERIES = {"U-Net": "#338ced", "Autoencoder": "#e76624", "Random Forest": "#00a888", "XGBoost": "#d28e05",
          "U-Net (13 bands in)": "#e24d8b", "Cloudy input (no model)": "#6b7280"}
MODEL_NAMES = {"unet": "U-Net", "autoencoder": "Autoencoder", "random_forest": "Random Forest", "xgboost": "XGBoost",
               "unet_in13_out4": "U-Net (13 bands in)", "identity": "Cloudy input (no model)"}
DATASETS = {"RICE1": "RICE-I (haze)", "RICE2": "RICE-II (thick cloud)", "SEN12MSCR": "SEN12MS-CR (Sentinel-2)"}

st.set_page_config(page_title="CloudRecover", page_icon="🛰️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.hero {background: linear-gradient(120deg, #10213f 0%, #163a6b 55%, #1d5aa6 100%); border-radius: 18px;
       padding: 28px 34px; margin-bottom: 18px; border: 1px solid #24477a;}
.hero h1 {color: #ffffff; font-size: 2.5rem; margin: 0 0 6px 0; letter-spacing: -0.5px;}
.hero p {color: #c9d8f0; font-size: 1.05rem; margin: 0; max-width: 900px;}
.hero .chips {margin-top: 14px;}
.chip {display: inline-block; background: rgba(255,255,255,0.10); color: #e8edf5; border: 1px solid rgba(255,255,255,0.18);
       border-radius: 999px; padding: 3px 12px; margin: 0 6px 6px 0; font-size: 0.85rem;}
.step {font-size: 0.8rem; font-weight: 700; letter-spacing: 1.5px; color: #6aabf1; text-transform: uppercase; margin: 8px 0 2px 0;}
.card {background: #131c2e; border: 1px solid #22304a; border-radius: 14px; padding: 16px 18px; height: 100%;}
.card .label {color: #9aa8bd; font-size: 0.85rem;}
.card .value {color: #ffffff; font-size: 1.9rem; font-weight: 700; line-height: 1.2;}
.card .sub {color: #9aa8bd; font-size: 0.85rem;}
.card .up {color: #3ccf91; font-weight: 600;}
.card .down {color: #eb6263; font-weight: 600;}
.legend span {display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin: 0 6px -1px 12px;}
.small {color: #9aa8bd; font-size: 0.85rem;}
div[data-testid="stImage"] img {border-radius: 10px;}
.stTabs [data-baseweb="tab-list"] {gap: 8px;}
.stTabs [data-baseweb="tab"], button[role="tab"] {background: #131c2e; border-radius: 10px 10px 0 0; padding: 10px 22px !important;}
button[role="tab"] p {font-size: 1.05rem !important; font-weight: 600;}
button[role="tab"][aria-selected="true"] {background: #1b2b47;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data and models
def _json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _csv(p: Path) -> pd.DataFrame | None:
    return pd.read_csv(p) if p.exists() else None


@st.cache_resource(show_spinner="Loading the trained models ...")
def load_rice2():
    from src.refinement.pipeline import CloudRecover
    from src.utils.device import get_device
    calib = _json(RES / "ablation" / PROFILE / "reliability_calibration.json")
    T = _json(ROOT / "data" / "processed" / "stage1" / PROFILE / "meta.json").get("T", 10)
    ref = CK / "refine" / PROFILE / ("refine_nounc_RICE2" if calib.get("refiner") == "refined_nounc" else "refine_unc_RICE2") / "best.pt"
    pipe = CloudRecover(CK / "recon" / PROFILE / "unet_RICE2" / "best.pt", CK / "seg" / PROFILE / "unet_seg_RICE2" / "best.pt",
                        ref if ref.exists() else None, get_device("auto"), T=T, final_stage=calib.get("final_stage", "refined"))
    return pipe, calib


@st.cache_resource(show_spinner="Loading the trained model ...")
def load_rice1():
    from src.inference.reconstruct import load_recon_model
    from src.utils.device import get_device
    return load_recon_model(CK / "recon" / PROFILE / "unet_RICE1" / "best.pt", get_device("auto"))[0]


def required_checkpoints(key: str) -> list[Path]:
    if key == "RICE2":
        return [CK / "recon" / PROFILE / "unet_RICE2" / "best.pt", CK / "seg" / PROFILE / "unet_seg_RICE2" / "best.pt"]
    return [CK / "recon" / PROFILE / "unet_RICE1" / "best.pt"]


@st.cache_data(show_spinner=False)
def test_examples(key: str, mode: str = "best", n: int = N_EXAMPLES) -> list[dict]:
    """Test-split images (scenes never seen in training).
    mode "best": the showcase from scripts/select_showcase.py (all test images scored; shortlist by score, then picked by eye);
    mode "spread": evenly spaced over cloud cover, not chosen by score (RICE-II < 10% cloud skipped)."""
    man = load_manifest(key)
    te = man[(man.split == "test") & ~man.excluded]
    show = _json(RES / "demo" / "showcase.json").get("selected", {}).get(key)
    if mode == "best" and show:
        rows = te.set_index("uid").loc[show].reset_index()
    else:
        if te.cloud_fraction.notna().all():
            te = te[te.cloud_fraction >= 0.10].sort_values("cloud_fraction")
        te = te.reset_index(drop=True)
        rows = te.iloc[np.unique(np.linspace(0, len(te) - 1, n).astype(int))]
    return [{"uid": r.uid, "cloudy": r.cloudy_path, "clear": r.clear_path, "mask": r.mask_path if bool(r.has_mask) else None,
             "cover": None if np.isnan(r.cloud_fraction) else float(r.cloud_fraction)} for r in rows.itertuples()]


@st.cache_data(show_spinner=False)
def thumb(path: str, size: int = 220) -> np.ndarray:
    im = Image.open(path).convert("RGB"); im.thumbnail((size, size)); return np.asarray(im)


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


def scores(x_u8, recon, ref_u8, mask) -> pd.DataFrame:
    from src.evaluation.metrics import image_metrics
    y = ref_u8.astype(np.float32).transpose(2, 0, 1) / 255
    rows = []
    for name, p in (("Cloudy input", x_u8.astype(np.float32).transpose(2, 0, 1) / 255), ("Reconstructed", recon)):
        m = image_metrics(np.clip(p, 0, 1), y, mask)
        row = {"Image": name, "PSNR (dB) ↑": m["whole_psnr"], "SSIM ↑": m["whole_ssim"], "MAE ↓": m["whole_mae"]}
        if mask is not None and mask.any():
            row["MAE under cloud ↓"] = m["cloud_mae"]
        rows.append(row)
    return pd.DataFrame(rows)


def card(label: str, value: str, sub: str = "") -> str:
    return f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>'


def cards(items: list[tuple[str, str, str]]) -> None:
    for col, it in zip(st.columns(len(items)), items):
        col.markdown(card(*it), unsafe_allow_html=True)


# ------------------------------------------------------------------ header
st.markdown("""<div class="hero"><h1>🛰️ CloudRecover</h1>
<p>Removes clouds from satellite images and shows <b>how far each reconstructed pixel can be trusted</b>.
Every model was trained from scratch on public satellite datasets and is tested on scenes it never saw.</p>
<div class="chips"><span class="chip">Cloud detection</span><span class="chip">Cloud removal</span>
<span class="chip">Uncertainty (MC Dropout)</span><span class="chip">Reliability map</span>
<span class="chip">RICE-I · RICE-II · SEN12MS-CR</span></div></div>""", unsafe_allow_html=True)

tab_try, tab_res, tab_how = st.tabs(["🛰️  Try it", "📊  Models & results", "🧭  How it works"])

# ================================================================== TRY IT
with tab_try:
    st.markdown('<div class="step">Step 1 · choose a model</div>', unsafe_allow_html=True)
    choice = st.radio("Model", list(MODELS), horizontal=True, label_visibility="collapsed")
    key = MODELS[choice]
    missing = [p for p in required_checkpoints(key) if not p.exists()]
    if missing:
        st.error("Trained checkpoint missing, so this model cannot run:\n\n" + "\n\n".join(f"`{p.relative_to(ROOT)}`" for p in missing))
        st.stop()
    if st.session_state.get("model_key") != key:      # switching model clears the old input and result
        st.session_state.update(model_key=key, example=None, result=None, upload_go=False)

    st.markdown('<div class="step">Step 2 · click a test image (scenes never seen in training)</div>', unsafe_allow_html=True)
    sc = _json(RES / "demo" / "showcase.json")
    g1, g2 = st.columns([2, 3])
    mode = g1.radio("Gallery", ["Best examples", "Evenly spaced (not selected by score)"], horizontal=True,
                    label_visibility="collapsed", key=f"gallery_{key}")
    if sc.get("all_test_images", {}).get(key):
        t = sc["all_test_images"][key]
        g2.markdown(f'<div class="small" style="text-align:right">Whole test set: <b>{t["improved"]} of {t["test_images"]}</b> images '
                    f'improved · average error reduction <b>{100 * t["mean_error_reduction"]:.0f}%</b>. '
                    + ("Best examples = shortlisted by score (≥ 40% less error), then picked for clear, varied scenes." if mode.startswith("Best") else "")
                    + "</div>", unsafe_allow_html=True)
    ex = test_examples(key, "best" if mode.startswith("Best") else "spread")
    qp = st.query_params.get("example")              # e.g. ?example=RICE2_51 opens that test image directly
    if qp and not st.session_state.get("example") and not st.session_state.get("qp_done"):
        hit = [e for e in ex if e["uid"] == qp]
        if hit:
            st.session_state.update(example=hit[0], result=None, run_now=True, qp_done=True)
    per_row = 6
    for start in range(0, len(ex), per_row):
        cols = st.columns(per_row)
        for i, e in enumerate(ex[start:start + per_row], start):
            with cols[i - start]:
                st.image(thumb(e["cloudy"]), width="stretch")
                sel = st.session_state.get("example") and st.session_state.example["uid"] == e["uid"]
                label = (f"{100 * e['cover']:.0f}% cloud" if e["cover"] is not None else e["uid"].replace("_", " "))
                if st.button(("✓ " if sel else "▶ ") + label, key=f"ex_{key}_{i}", width="stretch",
                             type="primary" if sel else "secondary"):
                    st.session_state.update(example=e, result=None, run_now=True)
                    st.rerun()

    with st.expander("…or upload your own satellite image"):
        u1, u2 = st.columns(2)
        up = u1.file_uploader("Cloudy satellite image (PNG / JPG / TIFF)", type=["png", "jpg", "jpeg", "tif", "tiff"])
        up_ref = u2.file_uploader("Clear image of the same place (optional, only for scoring)", type=["png", "jpg", "jpeg", "tif", "tiff"])
        st.caption("The models learned from Landsat / Google Earth RGB scenes. Ordinary photos are outside what they learned.")
        if st.button("Reconstruct", type="primary", disabled=up is None):
            st.session_state.update(example=None, result=None, run_now=True, upload_go=True)

    x = ref = mask = None
    title = ""
    if st.session_state.get("example"):
        e = st.session_state.example
        x, ref = load_rgb_uint8(e["cloudy"]), load_rgb_uint8(e["clear"])
        mask = load_mask(e["mask"]) > 0 if e["mask"] else None
        title = f"Test scene {e['uid']}" + (f" · {100 * e['cover']:.0f}% cloud cover" if e["cover"] is not None else "")
    elif st.session_state.get("upload_go") and up is not None:
        x = prep(Image.open(up))
        if up_ref is not None:
            ref = np.asarray(Image.open(up_ref).convert("RGB").resize((x.shape[1], x.shape[0]), Image.BICUBIC), dtype=np.uint8)
        title = f"Your image · {up.name}"

    if x is not None:
        if st.session_state.pop("run_now", False) or st.session_state.get("result") is None:
            with st.spinner("Detecting clouds and reconstructing ..."):
                st.session_state.result = run_model(key, x)
        res = st.session_state.result
        st.markdown(f'<div class="step">Step 3 · result</div>', unsafe_allow_html=True)
        st.subheader(title)
        recon_u8 = to_u8(res["recon"])
        c = st.columns(3)
        c[0].image(x, caption="Cloudy input", width="stretch")
        c[1].image(recon_u8, caption="Reconstructed by CloudRecover", width="stretch")
        if ref is not None:
            c[2].image(ref, caption="Real clear image (for comparison only)", width="stretch")
        else:
            c[2].info("No clear reference for this image, so it cannot be scored.")

        if ref is not None:
            df = scores(x, res["recon"], ref, mask)
            a, b = df.iloc[0], df.iloc[1]
            red = 100 * (1 - b["MAE ↓"] / a["MAE ↓"])
            d_psnr = b["PSNR (dB) ↑"] - a["PSNR (dB) ↑"]
            cls = "up" if red > 0 else "down"
            items = [("Image quality (PSNR)", f"{b['PSNR (dB) ↑']:.1f} dB",
                      f'<span class="{cls}">{d_psnr:+.1f} dB</span> vs cloudy {a["PSNR (dB) ↑"]:.1f} dB'),
                     ("Structural similarity (SSIM)", f"{b['SSIM ↑']:.3f}", f"cloudy input {a['SSIM ↑']:.3f} · 1 = identical"),
                     ("Pixel error reduced", f'<span class="{cls}">{red:.0f}%</span>', f"MAE {a['MAE ↓']:.4f} → {b['MAE ↓']:.4f}")]
            if "MAE under cloud ↓" in df:
                items.append(("Error under the cloud", f"{b['MAE under cloud ↓']:.3f}", f"cloudy input {a['MAE under cloud ↓']:.3f}"))
            st.write("")
            cards(items)
            with st.expander("Score table"):
                st.dataframe(df.style.format(precision=4), hide_index=True, width="stretch")

        st.write("")
        c = st.columns(3)
        if "prob" in res:
            c[0].image(heat(res["prob"], 1.0, "gray"), caption="Clouds detected (white = cloud)", width="stretch")
        vmax = float(np.percentile(res["std"], 99))
        (c[1] if "prob" in res else c[0]).image(heat(res["std"], vmax), caption="Model uncertainty (bright = less certain)", width="stretch")
        if "rel" in res:
            share = np.bincount(res["rel"].ravel(), minlength=3) / res["rel"].size
            c[2].image(REL_COLORS[res["rel"]], caption="Reliability of each pixel", width="stretch")
            c[2].markdown(f'<div class="legend small"><span style="background:#00a888"></span>High {100 * share[0]:.0f}%'
                          f'<span style="background:#d28e05"></span>Medium {100 * share[1]:.0f}%'
                          f'<span style="background:#eb6263"></span>Low {100 * share[2]:.0f}%</div>', unsafe_allow_html=True)
        st.write("")
        d1, d2 = st.columns([1, 3])
        d1.download_button("⬇ Download reconstruction (PNG)", png_bytes(recon_u8), "cloudrecover_output.png", "image/png", width="stretch")
        d2.caption(f"{x.shape[1]}×{x.shape[0]} px processed in {res['seconds']:.2f} s. Scores are computed live from the images shown.")
    else:
        st.info("👆 Click any test image above to reconstruct it.")

# ================================================================== MODELS & RESULTS
with tab_res:
    comp = _csv(RES / "metrics" / f"comparison_{PROFILE}.csv")
    ab = _csv(RES / "ablation" / PROFILE / "ablation_summary.csv")
    seg = _json(RES / "metrics" / "seg" / PROFILE / "metrics.json")
    pu = _json(RES / "ablation" / PROFILE / "pipeline_uncertainty.json")
    calib = _json(RES / "ablation" / PROFILE / "reliability_calibration.json")
    if comp is None:
        st.warning(f"Results not found: `{(RES / 'metrics' / f'comparison_{PROFILE}.csv').relative_to(ROOT)}`. Run the evaluation scripts.")
        st.stop()
    st.caption("All numbers are measured on the **test split**: scenes that no model saw during training, read from the "
               "result files. Reconstruction quality is measured by PSNR, SSIM and MAE. *Accuracy* applies to cloud detection.")

    # ---- headline
    st.markdown("### Headline results")
    items = []
    if ab is not None:
        w = ab[ab.region == "whole"].set_index("row")
        fin = "final" if "final" in w.index else "G"
        items.append(("CloudRecover on RICE-II", f"{w.loc[fin, 'psnr']:.2f} dB",
                      f'PSNR · <span class="up">{w.loc[fin, "psnr"] - w.loc["identity", "psnr"]:+.1f} dB</span> vs cloudy input'))
        items.append(("Error reduction (RICE-II)", f"{100 * (1 - w.loc[fin, 'mae'] / w.loc['identity', 'mae']):.0f}%",
                      f"MAE {w.loc['identity', 'mae']:.4f} → {w.loc[fin, 'mae']:.4f}"))
    if seg:
        items.append(("Cloud detection accuracy", f"{100 * seg['test_at_selected']['accuracy']:.1f}%",
                      f"IoU {seg['test_at_selected']['iou']:.3f} · ROC-AUC {seg['roc_auc']:.3f}"))
    wc = comp[(comp.region == "whole") & (comp.model == "unet")].set_index("dataset")
    for d in ("RICE1", "SEN12MSCR"):
        if d in wc.index:
            items.append((f"U-Net on {DATASETS[d].split(' (')[0]}", f"{wc.loc[d, 'psnr']:.2f} dB", f"PSNR · SSIM {wc.loc[d, 'ssim']:.3f}"))
    cards(items)

    # ---- comparison chart
    st.markdown("### Reconstruction models compared")
    import plotly.graph_objects as go
    metric = st.radio("Metric", ["PSNR (dB) · higher is better", "SSIM · higher is better", "MAE · lower is better"],
                      horizontal=True, label_visibility="collapsed")
    mcol = {"P": "psnr", "S": "ssim", "M": "mae"}[metric[0]]
    w = comp[comp.region == "whole"].copy()
    w["Model"] = w.model.map(MODEL_NAMES).fillna(w.model)
    w["Dataset"] = w.dataset.map(DATASETS)
    fig = go.Figure()
    for name, color in SERIES.items():
        d = w[w.Model == name]
        if len(d):
            fig.add_bar(name=name, x=d.Dataset, y=d[mcol], marker_color=color, marker_line_width=0,
                        hovertemplate=f"<b>{name}</b><br>%{{x}}<br>{mcol.upper()} %{{y:.4f}}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, height=380, margin=dict(l=10, r=10, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e8edf5"),
                      legend=dict(orientation="h", y=-0.15), yaxis=dict(gridcolor="#22304a", zeroline=False, title=mcol.upper()),
                      xaxis=dict(showgrid=False))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Grey = the cloudy input with no model (the baseline every model must beat). "
               "The autoencoder was not trained on SEN12MS-CR (skipped to save time).")

    # ---- all trained models table
    st.markdown("### Every trained model")
    rows = []
    for d in ("RICE1", "RICE2", "SEN12MSCR"):
        for m in ("unet", "autoencoder", "unet_in13_out4"):
            run = f"{m}_{d}" if m != "unet_in13_out4" else "unet_SEN12MSCR_in13_out4"
            if m == "unet_in13_out4" and d != "SEN12MSCR":
                continue
            c = _json(RES / "metrics" / "recon" / PROFILE / run / "costs.json")
            r = w[(w.dataset == d) & (w.model == m)]
            if c and len(r):
                r = r.iloc[0]
                rows.append({"Model": MODEL_NAMES[m], "Task": "cloud removal", "Dataset": DATASETS[d],
                             "Parameters": f"{c['parameters'] / 1e6:.2f} M", "Epochs (best / run)": f"{c['best_epoch']} / {c['epochs_run']}",
                             "Training time": f"{c['train_time_s'] / 60:.1f} min", "Test PSNR (dB)": r.psnr, "Test SSIM": r.ssim, "Test MAE": r.mae})
    mlc = _csv(RES / "metrics" / "ml_baselines" / PROFILE / "costs.csv")
    if mlc is not None:
        for r in mlc.itertuples():
            t = w[(w.dataset == r.dataset) & (w.model == r.model)]
            if len(t):
                t = t.iloc[0]
                rows.append({"Model": MODEL_NAMES[r.model], "Task": "cloud removal", "Dataset": DATASETS[r.dataset],
                             "Parameters": f"{r.trees} trees", "Epochs (best / run)": "–", "Training time": f"{r.train_time_s / 60:.1f} min",
                             "Test PSNR (dB)": t.psnr, "Test SSIM": t.ssim, "Test MAE": t.mae})
    if seg:
        ss = _json(CK / "seg" / PROFILE / "unet_seg_RICE2" / "train_summary.json")
        rows.append({"Model": "Segmentation U-Net", "Task": "cloud detection", "Dataset": DATASETS["RICE2"],
                     "Parameters": f"{seg['parameters'] / 1e6:.2f} M", "Epochs (best / run)": f"– / {seg.get('epochs_run', '–')}",
                     "Training time": f"{ss['total_train_time_s'] / 60:.1f} min" if ss else "–",
                     "Test PSNR (dB)": np.nan, "Test SSIM": np.nan, "Test MAE": np.nan})
    if rows:
        tbl = pd.DataFrame(rows)
        st.dataframe(tbl.style.format({"Test PSNR (dB)": "{:.2f}", "Test SSIM": "{:.3f}", "Test MAE": "{:.4f}"}, na_rep="see below"),
                     hide_index=True, width="stretch", height=36 * (len(tbl) + 1) + 4)
    sizes = {d: load_manifest(d).query("~excluded").split.value_counts() for d in DATASETS}
    st.caption("Images per split (train / validation / test): " + " · ".join(
        f"{DATASETS[d]} {s.get('train', 0)} / {s.get('val', 0)} / {s.get('test', 0)}" for d, s in sizes.items())
        + ". Splits are by scene, so no test scene appears in training.")

    # ---- segmentation
    if seg:
        st.markdown("### Cloud detection (segmentation U-Net, RICE-II test)")
        t = seg["test_at_selected"]
        cards([("Accuracy", f"{100 * t['accuracy']:.1f}%", "pixels classified correctly"),
               ("Precision", f"{t['precision']:.3f}", "detected cloud that is cloud"),
               ("Recall", f"{t['recall']:.3f}", f"thick {seg['thick_cloud_recall']:.2f} · thin {seg['thin_cloud_recall']:.2f}"),
               ("IoU / Dice", f"{t['iou']:.3f} / {t['dice']:.3f}", "overlap with the true mask"),
               ("ROC-AUC", f"{seg['roc_auc']:.3f}", f"threshold {seg['threshold_selected_on_val']} chosen on validation")])

    # ---- ablation
    if ab is not None:
        st.markdown("### What each part of CloudRecover adds (RICE-II test)")
        names = {"identity": "Cloudy input", "A": "A · U-Net only", "B": "B · + cloud-mask blending", "C": "C · + MC Dropout mean",
                 "D": "D · + refinement (no uncertainty)", "E": "E · + refinement, no blending", "G": "G · + uncertainty-guided refinement",
                 "final": "CloudRecover (final)", "oracle": "Upper bound (true cloud mask)"}
        a = ab[ab.region == "whole"].set_index("row").reindex([k for k in names if k in set(ab.row)])
        colors = ["#338ced" if k == "final" else ("#6b7280" if k in ("identity", "oracle") else "#3b4a63") for k in a.index]
        f2 = go.Figure(go.Bar(y=[names[k] for k in a.index], x=a.psnr, orientation="h", marker_color=colors,
                              text=[f"{v:.2f} dB" for v in a.psnr], textposition="outside", textfont=dict(color="#e8edf5"),
                              customdata=np.stack([a.mae, a.ssim], 1),
                              hovertemplate="<b>%{y}</b><br>PSNR %{x:.2f} dB<br>MAE %{customdata[0]:.4f}<br>SSIM %{customdata[1]:.3f}<extra></extra>"))
        f2.update_layout(height=380, margin=dict(l=10, r=60, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(color="#e8edf5"), xaxis=dict(gridcolor="#22304a", title="PSNR (dB) · higher is better",
                                                                range=[0, float(a.psnr.max()) * 1.15]),
                         yaxis=dict(autorange="reversed"))
        st.plotly_chart(f2, width="stretch", config={"displayModeBar": False})
        if calib.get("val_mae_candidates"):
            v = calib["val_mae_candidates"]
            st.caption(f"The final configuration is the one with the lowest **validation** error (C {v['C']:.4f}, D {v['D']:.4f}, "
                       f"G {v['G']:.4f} MAE), chosen before testing. The refinement stage did not help on this small dataset, "
                       "so the final model is row C. This negative result is reported, not hidden.")

    # ---- reliability
    if pu:
        st.markdown("### Can the reliability map be trusted? (RICE-II test pixels)")
        rc = pd.DataFrame(pu["reliability_classes"]).set_index("reliability")
        cards([(f"{n.capitalize()} reliability", f"{100 * rc.loc[n, 'pixel_share']:.0f}% of pixels",
                f"real average error {rc.loc[n, 'mean_abs_error']:.3f}") for n in ("high", "medium", "low")]
              + [("Uncertainty vs real error", f"ρ = {pu['spearman']:.2f}", "Spearman rank correlation")])
        st.caption("Pixels the map marks as more reliable really do have smaller errors. The classes were calibrated on "
                   "validation data only.")

    # ---- multispectral
    nd = _csv(RES / "ndvi" / PROFILE / "ndvi_overall.csv")
    if nd is not None and len(nd):
        r = nd.iloc[0]
        st.markdown("### Extra bands and vegetation index (SEN12MS-CR test)")
        cards([("13-band model, RGB PSNR", f"{wc.loc['SEN12MSCR', 'psnr'] if 'SEN12MSCR' in wc.index else float('nan'):.2f} → "
                f"{comp[(comp.region == 'whole') & (comp.model == 'unet_in13_out4')].psnr.iloc[0]:.2f} dB", "RGB-only U-Net → 13 bands in"),
               ("NDVI error", f"{r.ndvi_mae_identity:.3f} → {r.ndvi_mae_model:.3f}", "cloudy input → reconstruction"),
               ("Near-infrared error", f"{r.nir_mae_identity:.3f} → {r.nir_mae_model:.3f}", "cloudy input → reconstruction")])
        st.caption("SAR (radar) data was not part of the available download; the extra Sentinel-2 bands are used instead.")

# ================================================================== HOW IT WORKS
with tab_how:
    st.markdown("### The pipeline")
    cols = st.columns(4)
    steps = [("1 · Detect", "A segmentation U-Net estimates, for every pixel, the probability that it is cloud."),
             ("2 · Reconstruct", "A reconstruction U-Net predicts the ground under the cloud. Dropout is kept on and the "
                                 "image is processed several times (MC Dropout); the spread of the answers is the uncertainty."),
             ("3 · Blend", "The reconstruction replaces the image only where cloud is likely, so clear pixels stay "
                           "exactly as they were photographed."),
             ("4 · Rate", "The uncertainty is calibrated on validation data and turned into a high / medium / low "
                          "reliability map, so users know which pixels are guesses.")]
    for c, (t, d) in zip(cols, steps):
        c.markdown(card(t, "", d).replace('<div class="value"></div>', ""), unsafe_allow_html=True)
    st.markdown("### How it was tested")
    st.markdown("""
- **Data:** RICE-I (500 haze pairs), RICE-II (736 thick-cloud triplets with cloud masks), SEN12MS-CR (Sentinel-2, 13 bands). No synthetic clouds.
- **Splits by scene:** neighbouring crops of the same scene are kept together, so no test scene is ever seen in training.
- **From scratch:** every network was trained from random initialisation; no pretrained weights.
- **No test data for tuning:** thresholds, calibration and the final configuration were all chosen on validation data.
- **Baselines:** the cloudy input itself, Random Forest, XGBoost, an autoencoder and a plain U-Net.
- **Verification:** the saved output images were re-scored and match the reported metrics.
""")
    st.markdown("### Limitations")
    st.markdown("""
- Under thick cloud the true ground is invisible, so the reconstruction is a smooth, plausible estimate. The reliability map marks these pixels in red.
- Thin haze is harder to detect than thick cloud (lower recall), so faint haze can remain.
- A model trained on one dataset does not transfer well to another sensor, so pick the model that matches the image.
""")
