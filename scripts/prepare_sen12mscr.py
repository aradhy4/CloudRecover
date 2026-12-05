"""Phases 1/3 for SEN12MS-CR (optical part): inspection, validation, scene grouping, splitting.

Reads every cloudy/clear Sentinel-2 pair directly from the zip (nothing extracted or modified).
Outputs:
  data/manifests/sen12mscr_manifest.csv   one row per pair: members, checks, statistics, group, split
  data/splits/sen12mscr_splits.csv
  data/splits/sen12mscr_split_summary.json
  results/eda/sen12mscr_arrays.npz        per-band DN histograms and per-pair band means (for EDA)
  docs/preprocessing_report_sen12mscr.md

Usage: python scripts/prepare_sen12mscr.py [--limit N]   (--limit = smoke test on the first N pairs; no outputs saved)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.sen12mscr import (DISPLAY_GAIN, NIR, REFL_MAX, RGB, S2_BANDS, SEASON_ROI, ndvi, read_s2,  # noqa: E402
                                rgb_uint8, scan_sen12mscr, to_reflectance)
from src.preprocessing.cleaning import alignment_status, estimate_shift, texture  # noqa: E402
from src.preprocessing.duplicates import dhash_bits, near_duplicate_pairs  # noqa: E402
from src.preprocessing.grouping import merge_groups  # noqa: E402
from src.preprocessing.splitting import assert_no_leakage, group_split  # noqa: E402
from src.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402

SHIFT_TOL = 1.0
CHANGE_THR = 0.05      # reflectance; per-pixel |mean RGB difference| above this counts as "changed" (proxy only)
MIN_UNCHANGED = 0.2   # need >= 20% unchanged pixels for a meaningful shift estimate
MIN_TEXTURE_HASH = 3.0
HIST_EDGES = np.arange(0, 20001, 100)  # DN histogram bins; values above 20000 land in the last bin


def pair_stats(r, hist: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    rec = {"uid": r.uid, "error": ""}
    try:
        c_dn, l_dn = read_s2(r.archive, r.cloudy_path), read_s2(r.archive, r.clear_path)
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)
        return rec, np.full(13, np.nan), np.full(13, np.nan)
    rec["shape_ok"] = c_dn.shape == (13, 256, 256) and l_dn.shape == (13, 256, 256)
    rec["dtype"] = str(c_dn.dtype)
    for tag, dn in (("cloudy", c_dn), ("clear", l_dn)):
        rec[f"{tag}_nodata_fraction"] = float((dn == 0).all(0).mean())       # pixel zero in every band
        rec[f"{tag}_any_zero_band_fraction"] = float((dn == 0).any(0).mean())
        rec[f"{tag}_above_10000_fraction"] = float((dn[list(RGB)] > REFL_MAX).any(0).mean())
    for k, dn in enumerate((c_dn, l_dn)):
        for b in range(13):
            hist[k, b] += np.bincount(np.clip(dn[b].ravel() // 100, 0, len(HIST_EDGES) - 2),
                                      minlength=len(HIST_EDGES) - 1)
    c, l = to_reflectance(c_dn), to_reflectance(l_dn)
    c_rgb, l_rgb = c[list(RGB)], l[list(RGB)]
    rec["finite"] = bool(np.isfinite(c).all() and np.isfinite(l).all())
    rec["cloudy_rgb_mean"] = float(c_rgb.mean())
    rec["clear_rgb_mean"] = float(l_rgb.mean())
    rec["cloudy_rgb_std"] = float(c_rgb.std())
    rec["clear_rgb_std"] = float(l_rgb.std())
    d = np.abs(c_rgb - l_rgb).mean(0)
    rec["mae_cloudy_vs_clear"] = float(d.mean())
    rec["change_fraction"] = float((d > CHANGE_THR).mean())
    rec["brightening"] = float((c_rgb - l_rgb).mean())
    nd = ndvi(l)
    rec["clear_ndvi_mean"] = float(nd.mean())
    rec["clear_veg_fraction"] = float((nd > 0.3).mean())
    rec["clear_bright_fraction"] = float((l_rgb.mean(0) > DISPLAY_GAIN).mean())   # saturated in the preview
    c8, l8 = rgb_uint8(c_rgb), rgb_uint8(l_rgb)
    tex = texture(l8)
    # No masks exist: measure the shift only on pixels that did not change (proxy for cloud-free).
    unchanged = d <= CHANGE_THR
    rec["unchanged_fraction"] = float(unchanged.mean())
    if unchanged.mean() >= MIN_UNCHANGED:
        dx, dy, resp = estimate_shift(l8, c8, unchanged.astype(np.float32))
    else:
        dx, dy, resp = np.nan, np.nan, 0.0
    rec.update(shift_dx=dx, shift_dy=dy, shift_resp=resp, texture=tex)
    # Near-duplicate hashing only for textured clear references (flat / saturated previews all hash alike).
    rec["_dh_clear"] = dhash_bits(l8) if tex >= MIN_TEXTURE_HASH else None
    return rec, c.reshape(13, -1).mean(1), l.reshape(13, -1).mean(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, S = cfg["paths"], cfg["split"]
    archive = resolve_path(P["sen12mscr_zip"])
    hamming = cfg.get("grouping", {}).get("near_dup_hamming", 6)

    df, info = scan_sen12mscr(archive)
    print(f"pairs {len(df)}, missing {int(df.missing.sum())}, ignored entries {info['n_ignored']} {info['ignored_prefixes']}")
    if args.limit:
        df = df.sample(n=args.limit, random_state=cfg["seed"]).reset_index(drop=True)

    hist = np.zeros((2, 13, len(HIST_EDGES) - 1), np.int64)
    recs, cm, lm = [], [], []
    t0 = time.time()
    for i, r in enumerate(df[~df.missing].itertuples()):
        rec, a, b = pair_stats(r, hist)
        recs.append(rec); cm.append(a); lm.append(b)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(df)}  {time.time() - t0:.0f}s", flush=True)
    st = pd.DataFrame(recs)
    dh = st.pop("_dh_clear")
    df = df.merge(st, on="uid", how="left")
    print(f"read+stats {time.time() - t0:.0f}s")

    # near duplicates (clear and cloudy previews) across different scenes -> merge their groups
    has = dh.notna().to_numpy()
    keys = [(u, "clear") for u in st.uid[has]]
    bits = np.array(list(dh[has]))
    near = [(a[0], b[0], d) for a, b, d in near_duplicate_pairs(keys, bits, hamming) if a[0] != b[0]]
    scene_of = dict(zip(df.uid, df.scene_id))
    cross_scene = [(a, b, d) for a, b, d in near if scene_of[a] != scene_of[b]]
    merged = merge_groups(dict(zip(df.uid, df.scene_id)), [(a, b) for a, b, _ in cross_scene])
    df["group"] = df.uid.map(lambda u: f"S{merged[u]:03d}")

    df["alignment_status"] = [alignment_status(np.hypot(dx, dy), rr, t, SHIFT_TOL)
                              for dx, dy, rr, t in zip(df.shift_dx, df.shift_dy, df.shift_resp, df.texture)]
    err = df.error.fillna("") != ""
    bad = (df.shape_ok == False) | (df.finite == False)  # noqa: E712
    mis = df.alignment_status == "suspect"
    df["excluded"] = err | bad | mis
    df["exclude_reason"] = np.select([err, bad, mis], [df.error.fillna(""), "shape/finite check failed",
                                                       "misaligned (> 1 px, confident, textured)"], "")

    sel = ~df.excluded
    df["split"] = None
    df.loc[sel, "split"] = group_split(df[sel], "group", (S["train"], S["val"], S["test"]), seed=cfg["seed"],
                                       strat_col="mae_cloudy_vs_clear", cat_col="season",
                                       n_trials=20000 if args.limit else 300000,
                                       max_frac_dev=0.10 if args.limit else 0.03)
    assert_no_leakage(df[sel])

    summary = {"archive": str(archive), "scan": info, "pairs": len(df), "seed": cfg["seed"],
               "excluded": int(df.excluded.sum()),
               "near_duplicate_pairs": len(near), "near_duplicate_pairs_cross_scene": len(cross_scene),
               "scenes": int(df.scene_id.nunique()), "groups": int(df.group.nunique()),
               "alignment_status": df.alignment_status.value_counts().to_dict(),
               "nodata_pairs": int(((df.cloudy_nodata_fraction > 0) | (df.clear_nodata_fraction > 0)).sum()),
               "pairs_with_rgb_above_10000": int((df.cloudy_above_10000_fraction > 0).sum()),
               "exclude_reasons": df.exclude_reason[df.excluded].value_counts().to_dict(),
               "clear_bright_fraction_quantiles": df.clear_bright_fraction.quantile([.5, .9, .95, .99, 1]).round(3).to_dict(),
               "clear_refs_mostly_saturated_gt50pct": int((df.clear_bright_fraction > 0.5).sum()),
               "per_split": {}}
    for sp in ("train", "val", "test"):
        s = df[df.split == sp]
        summary["per_split"][sp] = {
            "pairs": len(s), "fraction": round(len(s) / sel.sum(), 3), "groups": int(s.group.nunique()),
            "seasons": s.season.value_counts().reindex(list(SEASON_ROI), fill_value=0).to_dict(),
            "mean_mae_cloudy_vs_clear": round(float(s.mae_cloudy_vs_clear.mean()), 4),
            "mean_change_fraction": round(float(s.change_fraction.mean()), 3),
            "mean_clear_ndvi": round(float(s.clear_ndvi_mean.mean()), 3)}
    print(json.dumps(summary, indent=1))
    if args.limit:
        print("smoke test only: nothing written")
        return

    man = resolve_path(P["manifests"]); spl = resolve_path(P["splits"])
    df.to_csv(man / "sen12mscr_manifest.csv", index=False)
    df[["uid", "dataset", "scene_id", "group", "split"]].to_csv(spl / "sen12mscr_splits.csv", index=False)
    pd.DataFrame(near, columns=["uid_a", "uid_b", "hamming"]).to_csv(man / "sen12mscr_near_duplicates.csv", index=False)
    (spl / "sen12mscr_split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    eda = resolve_path(P["results"]) / "eda"; eda.mkdir(parents=True, exist_ok=True)
    valid_uids = df.uid[~df.missing].to_numpy()
    np.savez_compressed(eda / "sen12mscr_arrays.npz", hist=hist, hist_edges=HIST_EDGES, bands=np.array(S2_BANDS),
                        uids=valid_uids.astype(str), cloudy_band_mean=np.array(cm), clear_band_mean=np.array(lm))
    write_report(summary, df)


def write_report(s: dict, df: pd.DataFrame) -> None:
    st = s["alignment_status"]
    L = ["# Preprocessing Report (SEN12MS-CR, optical part)", "",
         "Generated by `scripts/prepare_sen12mscr.py`. Patches are decoded from the downloaded zip in memory;",
         "nothing is extracted, copied or modified.", "",
         "## What the archive contains", "",
         f"- {s['pairs']} cloudy/clear Sentinel-2 L1C pairs (13 bands, uint16, 256x256), "
         f"{s['scenes']} scenes, four seasons (ROIs1158 spring, ROIs1868 summer, ROIs1970 fall, ROIs2017 winter).",
         f"- {s['scan']['n_ignored']} entries ignored: {', '.join(s['scan']['ignored_prefixes'])} "
         "(byte-identical copies of `summer/` files).",
         "- **No Sentinel-1 SAR.** The radar part of SEN12MS-CR is not in this archive. The full per-season S1",
         "  archives total 55.4 GB and do not fit on this machine, so SAR-assisted reconstruction is out of scope",
         "  (user decision, 2026-12-05). No SAR is simulated or substituted.",
         "- No cloud masks are provided and none are created. `change_fraction` (share of pixels whose mean RGB",
         f"  reflectance differs by > {CHANGE_THR} between cloudy and clear) is a descriptive proxy used only for",
         "  statistics and split balancing, never as a label.", "",
         "## Checks", "", "| Check | Result |", "|---|---|",
         f"| Unreadable / wrong shape / non-finite (excluded) | {s['excluded']} |",
         f"| Pairs with no-data pixels (all bands 0) | {s['nodata_pairs']} |",
         f"| Cloudy pairs with RGB DN > 10000 (clipped by scaling) | {s['pairs_with_rgb_above_10000']} |",
         f"| Near-duplicate previews (dHash, Hamming <= 6), all / across scenes | {s['near_duplicate_pairs']} / {s['near_duplicate_pairs_cross_scene']} |",
         f"| Alignment aligned / unverifiable / suspect | {st.get('aligned', 0)} / {st.get('unverifiable', 0)} / {st.get('suspect', 0)} |",
         "", "Alignment uses the RICE method on RGB previews (fixed stretch, reflectance 0.3 = white) without a mask,",
         "so thick cloud makes many estimates unverifiable rather than wrong.", "",
         "## Normalisation", "",
         "DN clipped to [0, 10000] and divided by 10000 (top-of-atmosphere reflectance in [0, 1]), as in DSen2-CR.",
         "RGB = B4, B3, B2; NIR = B8 (used for NDVI).", "",
         "## Grouping and splits", "",
         f"Patches of one scene overlap or neighbour each other, so whole scenes are split (groups = scenes, merged "
         f"when previews are near-duplicates across scenes): {s['groups']} groups. The assignment balances season and the",
         "mean cloudy-vs-clear MAE (a difficulty proxy) with the same worst-split search as RICE.", "",
         "| Split | Pairs | Fraction | Groups | spring/summer/fall/winter | Mean cloudy-vs-clear MAE | Mean change fraction | Mean clear NDVI |",
         "|---|---|---|---|---|---|---|---|"]
    for sp, d in s["per_split"].items():
        se = d["seasons"]
        L.append(f"| {sp} | {d['pairs']} | {d['fraction']} | {d['groups']} | {se['spring']}/{se['summer']}/{se['fall']}/{se['winter']} | "
                 f"{d['mean_mae_cloudy_vs_clear']} | {d['mean_change_fraction']} | {d['mean_clear_ndvi']} |")
    L += ["", "Leakage check: no uid and no group appears in more than one split."]
    (PROJECT_ROOT / "docs" / "preprocessing_report_sen12mscr.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
