"""Assemble the final results document from result files (no number is typed by hand).

  python scripts/write_final_report.py --profile standard

Writes docs/results_<profile>_final.md and replaces the block between
<!-- RESULTS:START --> and <!-- RESULTS:END --> in README.md with the same headline tables.
Sections whose result files do not exist are listed as missing, never filled in.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def md(df: pd.DataFrame, digits: int = 4) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])


def csv(p: Path) -> pd.DataFrame | None:
    return pd.read_csv(p) if p.exists() else None


def js(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def miss(p: Path) -> str:
    return f"*Not available: `{p.relative_to(ROOT)}` was not produced.*"


def sections(prof: str) -> tuple[list[str], list[str]]:
    full, head = [], []
    # ---- reconstruction comparison
    p = RES / "metrics" / f"comparison_{prof}.csv"
    comp = csv(p)
    full.append("## 1. Reconstruction: all models (test splits, whole image)\n")
    if comp is not None:
        w = comp[comp.region == "whole"][["dataset", "model", "images", "mae", "rmse", "psnr", "ssim", "pooled_r2"]]
        w = w.drop_duplicates(["dataset", "model"]).sort_values(["dataset", "mae"])
        full += ["Per-tile means over 256 px test tiles; pooled R² over all test pixels. Lower MAE/RMSE and higher PSNR/SSIM are better.\n",
                 md(w), ""]
        head += ["**Whole-image test metrics (per-tile means; pooled R²)**\n", md(w), ""]
        r2 = comp[(comp.dataset == "RICE2") & comp.region.isin(["cloud", "clear"])]
        if len(r2):
            piv = r2.pivot_table(index="model", columns="region", values="mae").reset_index().sort_values("cloud")
            full += ["RICE-II MAE inside / outside the true cloud mask:\n", md(piv), ""]
    else:
        full.append(miss(p))
    # ---- segmentation
    p = RES / "metrics" / "seg" / prof / "metrics.json"
    m = js(p)
    full.append("\n## 2. Cloud segmentation (RICE-II test)\n")
    if m:
        t = m["test_at_selected"]
        row = pd.DataFrame([{"threshold (val)": m["threshold_selected_on_val"], "IoU": t["iou"], "Dice": t["dice"], "precision": t["precision"],
                             "recall": t["recall"], "accuracy": t["accuracy"], "ROC-AUC": m["roc_auc"], "AP": m["average_precision"],
                             "thin recall": m["thin_cloud_recall"], "thick recall": m["thick_cloud_recall"]}])
        full += [md(row, 3), ""]
        head += ["**Cloud segmentation (RICE-II test, threshold chosen on validation)**\n", md(row, 3), ""]
    else:
        full.append(miss(p))
    # ---- uncertainty
    p = RES / "uncertainty" / prof / "summary_all.csv"
    u = csv(p)
    full.append("\n## 3. MC Dropout uncertainty (test; calibration on validation)\n")
    if u is not None:
        cols = ["run", "T", "mae", "spearman", "ause", "aurg", "scale_from_val", "coverage_cal_0.90", "uce_calibrated", "mc_ms_per_tile_est"]
        full += ["AUSE: area between the sparsification curve and the oracle (lower = better ranking); AURG: gain over random removal; "
                 "coverage at the calibrated 90% interval should be near 0.90.\n", md(u[[c for c in cols if c in u]]), ""]
        for run in u.run.unique():
            c = js(RES / "uncertainty" / prof / run / "calibration.json")
            if c:
                full.append(f"- {run}: recommended T = {c['recommended_T']} (smallest T within 5% of the best validation AUSE).")
        full.append("")
    else:
        full.append(miss(p))
    # ---- ablation
    p = RES / "ablation" / prof / "ablation_summary.csv"
    ab = csv(p)
    full.append("\n## 4. CloudRecover ablation (RICE-II test)\n")
    if ab is not None:
        piv = ab.pivot_table(index=["row", "description"], columns="region", values="mae").reset_index()
        order = ["identity", "A", "B", "C", "D", "E", "G", "final", "oracle"]
        piv["k"] = piv.row.map({k: i for i, k in enumerate(order)}); piv = piv.sort_values("k").drop(columns="k")
        w = ab[ab.region == "whole"].set_index("row")
        piv["PSNR"] = piv.row.map(w.psnr); piv["SSIM"] = piv.row.map(w.ssim)
        piv = piv.rename(columns={"whole": "MAE whole", "cloud": "MAE cloud", "clear": "MAE clear"})
        cal = js(RES / "ablation" / prof / "reliability_calibration.json") or {}
        sel = ""
        if "val_mae_candidates" in cal:
            sel = ("The final configuration is chosen by validation MAE among C, D and G ("
                   + ", ".join(f"{k}: {v:.4f}" for k, v in cal["val_mae_candidates"].items())
                   + f"), giving row **{cal['final_row']}**. The test split was not used for this choice.\n")
        full += ["MAE by region (true RICE-II mask) and whole-image PSNR/SSIM.\n", sel, md(piv), ""]
        head += ["**CloudRecover ablation (RICE-II test)**\n", sel, md(piv), ""]
        tt = csv(RES / "ablation" / prof / "thin_thick.csv")
        if tt is not None:
            full += ["Per-pixel MAE on thin and thick cloud (mask classes):\n", md(tt[["model", "thin_mae", "thick_mae"]]), ""]
        pu = js(RES / "ablation" / prof / "pipeline_uncertainty.json")
        if pu:
            rel = pd.DataFrame(pu["reliability_classes"])
            full += ["\n## 5. Final uncertainty and reliability (final configuration)\n",
                     f"Spearman(error, std) = {pu['spearman']:.3f}, AUSE = {pu['ause']:.4f}, AURG = {pu['aurg']:.4f}, "
                     f"scale from validation s = {pu['scale_from_val']:.3f}, T = {pu['T']}.\n",
                     "Reliability classes on test pixels (thresholds fixed in advance: expected |error| <= "
                     f"{pu['thresholds']['high_max_expected_error']} high, > {pu['thresholds']['low_min_expected_error']} low):\n",
                     md(rel), "",
                     "Interval coverage (nominal / raw / calibrated): " + ", ".join(
                         f"{k}: {pu['coverage_raw'][k]:.3f} / {pu['coverage_calibrated'][k]:.3f}" for k in pu["coverage_raw"]) + "\n",
                     "Inference cost per 512 px image (ms, GPU): " + ", ".join(f"{k} {v}" for k, v in pu["costs_ms_per_512px_image"].items()) + "\n"]
            head += ["**Reliability classes (test pixels; calibrated on validation)**\n", md(rel), ""]
    else:
        full.append(miss(p))
    # ---- robustness
    full.append("\n## 6. Robustness (Phase 13)\n")
    rb = RES / "robustness" / prof
    for f, title in (("cross_dataset.csv", "Cross-dataset (model trained on one RICE set, tested on the other)"),
                     ("rice2_by_coverage.csv", "RICE-II by tile cloud coverage"), ("rice2_thin_thick.csv", "RICE-II thin vs thick"),
                     ("by_terrain.csv", "By terrain proxy"), ("rice2_perturbations.csv", "Input radiometric perturbations (RICE-II)"),
                     ("sen12_by_season.csv", "SEN12MS-CR by season"), ("sen12_by_change.csv", "SEN12MS-CR by changed-pixel fraction")):
        d = csv(rb / f)
        full += [f"**{title}**\n", md(d) if d is not None else miss(rb / f), ""]
    # ---- NDVI
    full.append("\n## 7. Multispectral auxiliary input and NDVI (Phases 8 and 14, SEN12MS-CR test)\n")
    nd = RES / "ndvi" / prof
    for f, title in (("rgb_metrics_by_input.csv", "RGB reconstruction by input bands"), ("ndvi_overall.csv", "NIR / NDVI MAE"),
                     ("ndvi_by_season.csv", "NDVI MAE by season")):
        d = csv(nd / f)
        full += [f"**{title}**\n", md(d) if d is not None else miss(nd / f), ""]
        if f == "rgb_metrics_by_input.csv" and d is not None:
            head += ["**SEN12MS-CR: optical-only vs auxiliary multispectral input (SAR substitute)**\n",
                     md(d[["input_output", "model", "mae", "psnr", "ssim"]]), ""]
    # ---- ML costs
    full.append("\n## 8. Costs\n")
    rows = []
    for p in sorted((RES / "metrics" / "recon" / prof).glob("*/costs.json")):
        if "fold" in p.parent.name:
            continue
        c = js(p)
        rows.append({"run": p.parent.name, **{k: c.get(k) for k in ("parameters", "weights_mb", "train_time_s", "epochs_run",
                                                                      "best_epoch", "inference_ms_per_tile")}})
    full += [md(pd.DataFrame(rows)) if rows else "*no cost files*", ""]
    mlc = csv(RES / "metrics" / "ml_baselines" / prof / "costs.csv")
    if mlc is not None:
        full += ["Classical baselines:\n", md(mlc), ""]
    return full, head


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="standard")
    prof = ap.parse_args().profile
    full, head = sections(prof)
    title = f"# CloudRecover results ({prof} profile)\n\nGenerated by `scripts/write_final_report.py` from the files in `results/`. " \
            "Test splits are unseen scene groups; every calibration and threshold was fitted on validation data.\n"
    if prof == "smoke":
        title += "\n**Smoke profile: 2-epoch code tests. These are NOT results.**\n"
    out = ROOT / "docs" / f"results_{prof}_final.md"
    out.write_text(title + "\n" + "\n".join(full) + "\n", encoding="utf-8")
    print("wrote", out)
    readme = ROOT / "README.md"
    if prof != "smoke" and readme.exists():
        s = readme.read_text(encoding="utf-8")
        a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
        if a in s and b in s:
            block = f"{a}\n*Generated from `results/` by `scripts/write_final_report.py` (profile `{prof}`); full tables in " \
                    f"[docs/results_{prof}_final.md](docs/results_{prof}_final.md).*\n\n" + "\n".join(head) + f"\n{b}"
            s = s[: s.index(a)] + block + s[s.index(b) + len(b):]
            readme.write_text(s, encoding="utf-8")
            print("updated README results block")


if __name__ == "__main__":
    sys.exit(main())
