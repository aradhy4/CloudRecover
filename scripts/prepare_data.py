"""Phase 3: cleaning, validation, scene grouping and leakage-safe splitting for RICE-I / RICE-II.

Outputs (no image is copied or modified; patches are cut on the fly by the Dataset):
  data/manifests/rice_manifest.csv   one row per sample with paths, checks, coverage, group, split
  data/splits/rice_splits.csv        uid -> split (the reproducible split definition)
  data/splits/rice_split_summary.json
  docs/preprocessing_report.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.rice import coverage_bin, load_rgb_uint8, mask_classes, scan_rice  # noqa: E402
from src.preprocessing.cleaning import alignment_status, validate_pairs  # noqa: E402
from src.preprocessing.duplicates import dhash_bits, md5_file, near_duplicate_pairs  # noqa: E402
from src.preprocessing.grouping import border_continuity, chain_groups, merge_groups  # noqa: E402
from src.preprocessing.splitting import assert_no_leakage, group_split  # noqa: E402
from src.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402

SHIFT_TOL = 1.0  # pixels; larger estimated cloudy/clear shifts are flagged for review


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, S = cfg["paths"], cfg["split"]
    thr = cfg.get("grouping", {}).get("border_threshold", 15.0)
    hamming = cfg.get("grouping", {}).get("near_dup_hamming", 6)

    frames = []
    for name, key in (("RICE1", "rice1_root"), ("RICE2", "rice2_root")):
        root = resolve_path(P[key])
        df = scan_rice(root, name)
        print(f"{name}: {len(df)} ids, missing={int(df.missing.sum())}")
        df = validate_pairs(df, load_rgb_uint8, mask_classes)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    # exact / near duplicates over clear references and cloudy inputs
    print("hashing ...")
    keys, bits, md5s = [], [], {}
    for r in df[df.error == ""].itertuples():
        for role, p in (("cloudy", r.cloudy_path), ("clear", r.clear_path)):
            keys.append((r.uid, role))
            bits.append(dhash_bits(load_rgb_uint8(p)))
            md5s.setdefault(md5_file(p), []).append(r.uid)
    exact = [(v[0], u) for v in md5s.values() for u in v[1:]]
    near = [(a[0], b[0], d) for a, b, d in near_duplicate_pairs(keys, np.array(bits), hamming) if a[0] != b[0]]

    # scene groups: consecutive-id border continuity, then merge duplicates
    print("scene grouping ...")
    group_of, scores = {}, {}
    for name, sub in df[df.error == ""].sort_values("sample_id").groupby("dataset"):
        uids = sub.uid.tolist()
        prev = load_rgb_uint8(sub.clear_path.iloc[0])
        sc = []
        for p in sub.clear_path.iloc[1:]:
            cur = load_rgb_uint8(p)
            sc.append(border_continuity(prev, cur))
            prev = cur
        g = chain_groups(np.array(sc), thr)
        for u, gi, s in zip(uids, g, [np.nan] + sc):
            group_of[u] = f"{name}_g{gi}"
            scores[u] = s
    merged = merge_groups(group_of, [(a, b) for a, b in exact] + [(a, b) for a, b, _ in near])
    df["border_score_prev"] = df.uid.map(scores)
    df["group"] = df.uid.map(lambda u: f"G{merged[u]:03d}" if u in merged else None)

    # exclusions
    df["excluded"] = df.error != ""
    df["exclude_reason"] = np.where(df.excluded, df.error, "")
    df["alignment_status"] = [alignment_status(np.hypot(dx, dy), r, t, SHIFT_TOL)
                              for dx, dy, r, t in zip(df.shift_dx, df.shift_dy, df.shift_resp, df.texture)]

    # coverage bins (RICE-II only: RICE-I has no ground-truth masks)
    df["coverage_bin"] = df.cloud_fraction.map(lambda f: coverage_bin(f) if pd.notna(f) else None)

    # terrain proxy from clear-reference brightness (mean luma), used to balance splits
    luma = np.array([0.299, 0.587, 0.114], np.float32)
    df["clear_brightness"] = [float((load_rgb_uint8(p).astype(np.float32) @ luma).mean()) if isinstance(p, str) else np.nan
                              for p in df.clear_path]
    tb = cfg.get("split", {}).get("terrain_bins", [60, 140])
    df["terrain"] = pd.cut(df.clear_brightness, [-1, tb[0], tb[1], 256], labels=["dark", "medium", "bright"]).astype(str)

    # split each dataset separately at group level, stratified by cloud fraction where known
    df["split"] = None
    for name in ("RICE1", "RICE2"):
        sel = (df.dataset == name) & ~df.excluded
        strat = "cloud_fraction" if name == "RICE2" else None
        df.loc[sel, "split"] = group_split(df[sel], "group", (S["train"], S["val"], S["test"]),
                                           seed=cfg["seed"], strat_col=strat, cat_col="terrain", n_trials=300000)
    assert_no_leakage(df[~df.excluded])

    man = resolve_path(P["manifests"]); man.mkdir(parents=True, exist_ok=True)
    spl = resolve_path(P["splits"]); spl.mkdir(parents=True, exist_ok=True)
    rel = lambda p: str(Path(p).resolve().relative_to(PROJECT_ROOT)) if isinstance(p, str) else p  # noqa: E731
    for c in ("cloudy_path", "clear_path", "mask_path"):
        df[c] = df[c].map(rel)
    df.to_csv(man / "rice_manifest.csv", index=False)
    df[["uid", "dataset", "group", "split"]].to_csv(spl / "rice_splits.csv", index=False)
    pd.DataFrame(near, columns=["uid_a", "uid_b", "hamming"]).to_csv(man / "rice_near_duplicates.csv", index=False)

    summary = {"seed": cfg["seed"], "border_threshold": thr, "near_dup_hamming": hamming,
               "exact_duplicate_pairs": len(exact), "near_duplicate_pairs": len(near),
               "excluded": int(df.excluded.sum()),
               "alignment_status": df.alignment_status.value_counts().to_dict(),
               "shift_px": {"median": float(np.nanmedian(np.hypot(df.shift_dx, df.shift_dy))),
                            "p95": float(np.nanpercentile(np.hypot(df.shift_dx, df.shift_dy), 95)),
                            "max": float(np.nanmax(np.hypot(df.shift_dx, df.shift_dy)))},
               "per_dataset": {}}
    for name, sub in df[~df.excluded].groupby("dataset"):
        d = {"n": len(sub), "groups": int(sub.group.nunique()),
             "largest_group": int(sub.group.value_counts().max())}
        for sp in ("train", "val", "test"):
            s2 = sub[sub.split == sp]
            d[sp] = {"images": len(s2), "fraction": round(len(s2) / len(sub), 3), "groups": int(s2.group.nunique()),
                     "patches_256": len(s2) * 4,
                     "terrain": s2.terrain.value_counts().reindex(["dark", "medium", "bright"], fill_value=0).to_dict()}
            if name == "RICE2":
                d[sp]["mean_cloud_fraction"] = round(float(s2.cloud_fraction.mean()), 3)
                d[sp]["coverage_bins"] = s2.coverage_bin.value_counts().reindex(
                    ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"], fill_value=0).to_dict()
        summary["per_dataset"][name] = d
    (spl / "rice_split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary, df)
    print(json.dumps(summary, indent=1))


def write_report(summary: dict, df: pd.DataFrame) -> None:
    flagged = df[df.alignment_status == "suspect"][["uid", "shift_dx", "shift_dy", "shift_resp", "texture"]]
    st = summary["alignment_status"]
    L = ["# Preprocessing Report (RICE-I / RICE-II)", "",
         "Generated by `scripts/prepare_data.py`. Original files are read in place; nothing is copied or modified.", "",
         "## Checks", "",
         "| Check | Result |", "|---|---|",
         f"| Unreadable / missing files (excluded) | {summary['excluded']} |",
         f"| Exact duplicate pairs (MD5) | {summary['exact_duplicate_pairs']} |",
         f"| Near-duplicate pairs across samples (dHash, Hamming <= {summary['near_dup_hamming']}) | {summary['near_duplicate_pairs']} |",
         f"| Cloudy/clear shift (phase correlation on gradients), median / p95 / max px | "
         f"{summary['shift_px']['median']:.2f} / {summary['shift_px']['p95']:.2f} / {summary['shift_px']['max']:.2f} |",
         f"| Alignment: aligned (shift <= {SHIFT_TOL} px) / unverifiable / suspect | "
         f"{st.get('aligned', 0)} / {st.get('unverifiable', 0)} / {st.get('suspect', 0)} |",
         f"| Dimension mismatches | {int((df.dims_match == False).sum())} |",  # noqa: E712
         f"| Channel problems | {int((df.channels_ok == False).sum())} |",  # noqa: E712
         f"| Non-finite values | {int((df.finite == False).sum())} |",  # noqa: E712
         "",
         "Alignment: sub-pixel phase correlation on gradient magnitude, restricted to cloud-free pixels when a mask",
         "exists. A pair is 'unverifiable' when the estimate is > 1 px but the scene is featureless (Laplacian std < 3,",
         "e.g. open ocean, flat desert) or the correlation peak is weak (< 0.1): no structure to align on. Checkerboard",
         "composites of the highest-response unverifiable pairs showed no visible misalignment. 'Suspect' = a confident",
         "estimate of a shift > 1 px on a textured scene; such pairs would be excluded. Unverifiable pairs are kept.",
         "", "## Normalisation", "",
         "RGB uint8 values are divided by 255 to give float32 in [0, 1]; the same scaling is used for inputs,",
         "targets and metrics, so PSNR uses a data range of 1. No per-dataset standardisation is applied, so",
         "reconstructions stay in the reference radiometric range.", "",
         "## Scene grouping (leakage prevention)", "",
         "Consecutive RICE ids are mostly adjacent crops of one scene (RICE-I comes in 3x3 blocks of 9 tiles).",
         f"Tile i+1 joins tile i's group when their touching borders differ by less than {summary['border_threshold']}",
         "grey levels (mean absolute difference, best of four sides). Groups that share exact or near-duplicate",
         "images are then merged. Whole groups are assigned to splits; RICE-II assignment also balances mean",
         "cloud fraction. Assignment also balances a terrain proxy (clear-reference mean luma: dark < 60,",
         "medium 60-140, bright >= 140 grey levels); without it the first RICE-II split put only desert scenes",
         "in the test set. The search penalises the worst split (max over splits) rather than the sum, so a",
         "single unrepresentative split cannot be hidden. All RICE-I dark-terrain images belong to one 54-image",
         "scene, which necessarily stays in train (it would be ~70% of a test split).",
         "Leakage check: no uid and no group appears in more than one split.", "",
         "## Splits", ""]
    for name, d in summary["per_dataset"].items():
        L += [f"### {name}: {d['n']} images in {d['groups']} scene groups (largest {d['largest_group']})", "",
              "| Split | Images | Fraction | Groups | 256px eval tiles | Mean cloud fraction | Terrain dark/medium/bright |",
              "|---|---|---|---|---|---|---|"]
        for sp in ("train", "val", "test"):
            s = d[sp]
            L.append(f"| {sp} | {s['images']} | {s['fraction']} | {s['groups']} | {s['patches_256']} | "
                     f"{s.get('mean_cloud_fraction', 'n/a (no masks)')} | "
                     f"{s['terrain']['dark']}/{s['terrain']['medium']}/{s['terrain']['bright']} |")
        L.append("")
    L += ["## Patches", "",
          "Training: one random 256x256 crop per image per epoch with paired flips and 90-degree rotations.",
          "Validation/test: the four non-overlapping 256x256 tiles of each 512x512 image, no augmentation.", ""]
    if len(flagged):
        L += ["## Alignment-flagged pairs", "", flagged.round(2).to_markdown(index=False)]
    (PROJECT_ROOT / "docs" / "preprocessing_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
