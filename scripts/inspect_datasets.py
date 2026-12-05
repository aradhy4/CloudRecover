"""Phase 1: read-only inspection of RICE-I, RICE-II and (if configured) SEN12MS-CR.

Writes:
  results/metrics/inspection_summary.json
  results/metrics/inspection_per_file.csv
  results/metrics/inspection_duplicates.csv
  docs/dataset_inspection_report.md
No dataset file is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocessing.duplicates import dhash_bits  # noqa: E402
from src.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def dhash(arr: np.ndarray, size: int = 16) -> int:
    """Difference hash as an int (shared implementation in src.preprocessing.duplicates)."""
    return int("".join(map(str, dhash_bits(arr, size))), 2)


def inspect_image(path: Path) -> dict:
    rec = {"path": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path),
           "ext": path.suffix.lower(), "bytes": path.stat().st_size, "ok": True, "error": ""}
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            rec["mode"] = im.mode
            rec["width"], rec["height"] = im.size
            arr = np.asarray(im)
    except Exception as e:  # corrupted / unreadable
        rec.update(ok=False, error=repr(e))
        return rec
    arr2 = arr if arr.ndim == 3 else arr[..., None]
    rec["channels"] = arr2.shape[2]
    rec["dtype"] = str(arr.dtype)
    af = arr2.astype(np.float64)
    rec["has_nan_inf"] = bool(not np.isfinite(af).all())
    rec["min"], rec["max"] = float(af.min()), float(af.max())
    rec["mean"], rec["std"] = float(af.mean()), float(af.std())
    for i, c in enumerate("RGB"[: arr2.shape[2]]):
        rec[f"mean_{c}"] = float(af[..., i].mean())
    rec["md5"] = md5(path)
    rec["dhash"] = dhash(arr if arr.ndim == 3 else arr) if arr.dtype == np.uint8 else None
    rec["_arr"] = arr
    return rec


def list_imgs(folder: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMG_EXT} if folder.is_dir() else {}


def inspect_rice(name: str, root: Path, roles: list[str]) -> tuple[dict, list[dict]]:
    summary: dict = {"dataset": name, "root": str(root), "exists": root.is_dir()}
    if not root.is_dir():
        return summary, []
    files = {r: list_imgs(root / r) for r in roles}
    summary["subfolders"] = sorted(p.name for p in root.iterdir() if p.is_dir())
    summary["counts"] = {r: len(v) for r, v in files.items()}
    keys = [set(v) for v in files.values()]
    paired = set.intersection(*keys)
    summary["paired_ids"] = len(paired)
    summary["unpaired"] = {r: sorted(set(v) - paired) for r, v in files.items() if set(v) - paired}
    rows = []
    mask_stats = []
    for role, d in files.items():
        for sid, p in d.items():
            rec = inspect_image(p)
            rec.update(dataset=name, role=role, sample_id=sid)
            arr = rec.pop("_arr", None)
            if role == "mask" and arr is not None:
                uniq = np.unique(arr)
                rec["mask_unique_values"] = " ".join(map(str, uniq[:10]))
                # RICE-II masks are colour-coded (see docs/dataset_inspection_report.md):
                # white = thick cloud; blue-only or yellow (R+G) = thin/semi-transparent cloud; black = clear.
                b = (arr > 127) if arr.ndim == 3 else (arr > 127)[..., None].repeat(3, -1)
                rec["mask_channels_identical"] = bool((b[..., 0] == b[..., 1]).all() and (b[..., 0] == b[..., 2]).all())
                rec["thick_fraction"] = float(b.all(-1).mean())
                rec["thin_fraction"] = float((b.any(-1) & ~b.all(-1)).mean())
                rec["cloud_fraction"] = float(b.any(-1).mean())
                mask_stats.append(rec["cloud_fraction"])
            rows.append(rec)
    df = pd.DataFrame(rows)
    ok = df[df.ok]
    summary["corrupted"] = df.loc[~df.ok, "path"].tolist()
    summary["resolutions"] = {f"{w}x{h}": int(n) for (w, h), n in Counter(zip(ok.width, ok.height)).items()}
    summary["modes"] = dict(Counter(ok["mode"]))
    summary["formats"] = dict(Counter(df.ext))
    summary["any_nan_inf"] = bool(ok.has_nan_inf.any())
    # pairing: same dimensions for every paired id
    mism = []
    for sid in paired:
        dims = {(r.width, r.height) for r in ok[ok.sample_id == sid].itertuples()}
        if len(dims) > 1:
            mism.append(sid)
    summary["pair_dimension_mismatches"] = sorted(mism)
    summary["intensity"] = {
        role: {"mean": float(g["mean"].mean()), "std_of_means": float(g["mean"].std()),
               "global_min": float(g["min"].min()), "global_max": float(g["max"].max()),
               **{f"mean_{c}": float(g[f"mean_{c}"].mean()) for c in "RGB" if f"mean_{c}" in g}}
        for role, g in ok.groupby("role") if role != "mask"
    }
    if mask_stats:
        ms = np.array(mask_stats)
        summary["mask"] = {
            "unique_value_sets": dict(Counter(ok.loc[ok.role == "mask", "mask_unique_values"])),
            "all_channels_identical": bool(ok.loc[ok.role == "mask", "mask_channels_identical"].all()),
            "cloud_fraction_mean": float(ms.mean()), "cloud_fraction_median": float(np.median(ms)),
            "cloud_fraction_min": float(ms.min()), "cloud_fraction_max": float(ms.max()),
            "coverage_bins_0_20_40_60_80_100": np.histogram(ms, bins=[0, .2, .4, .6, .8, 1.0000001])[0].tolist(),
            "masks_with_zero_cloud": int((ms == 0).sum()),
            "thick_fraction_mean": float(ok.loc[ok.role == "mask", "thick_fraction"].mean()),
            "thin_fraction_mean": float(ok.loc[ok.role == "mask", "thin_fraction"].mean()),
        }
    return summary, rows


def find_duplicates(rows: list[dict], max_hamming: int = 6) -> pd.DataFrame:
    """Exact (md5) and near (dHash Hamming distance) duplicates among non-mask images."""
    imgs = [r for r in rows if r.get("ok") and r["role"] != "mask" and r.get("dhash") is not None]
    out = []
    by_md5: dict[str, list] = {}
    for r in imgs:
        by_md5.setdefault(r["md5"], []).append(r)
    for g in by_md5.values():
        for a in g[1:]:
            out.append({"type": "exact", "a": g[0]["path"], "b": a["path"], "hamming": 0})
    hashes = np.array([r["dhash"] for r in imgs], dtype=object)
    bits = np.array([[int(b) for b in format(h, "0256b")] for h in hashes], dtype=np.uint8)
    for i in range(len(imgs)):
        d = (bits[i + 1:] != bits[i]).sum(1)
        for j in np.nonzero(d <= max_hamming)[0]:
            a, b = imgs[i], imgs[i + 1 + j]
            if a["md5"] == b["md5"]:
                continue
            # a cloudy image vs. its own clear reference is expected to be similar: skip same-id pairs
            if a["dataset"] == b["dataset"] and a["sample_id"] == b["sample_id"]:
                continue
            out.append({"type": "near", "a": a["path"], "b": b["path"], "hamming": int(d[j])})
    return pd.DataFrame(out, columns=["type", "a", "b", "hamming"])


def inspect_sen12mscr(root: Path | None) -> dict:
    if root is None or not root.exists():
        return {"dataset": "SEN12MS-CR", "status": "not available yet (path not configured or not found)",
                "root": str(root)}
    import rasterio
    tifs = sorted(root.rglob("*.tif"))
    summary = {"dataset": "SEN12MS-CR", "root": str(root), "n_tif": len(tifs)}
    kinds = Counter()
    for t in tifs:
        parts = t.parent.parent.name.split("_") if t.parent.parent != root else []
        kinds[t.parent.name.split("_")[-2] if "_" in t.parent.name else t.parent.name] += 1
    summary["folder_kind_counts"] = dict(kinds)
    samples = {}
    for t in tifs[:0] or []:
        pass
    # describe one file per modality
    for key in ("s1", "s2_cloudy", "s2"):
        cand = [t for t in tifs if f"_{key}_" in t.name or t.parent.name.endswith(f"_{key}") or f"/{key}_" in t.as_posix()]
        cand = [t for t in cand if not (key == "s2" and "cloudy" in t.as_posix())]
        if cand:
            with rasterio.open(cand[0]) as src:
                arr = src.read()
                samples[key] = {"example": str(cand[0]), "count": len(cand), "bands": src.count,
                                "dtype": src.dtypes[0], "shape": [src.height, src.width], "crs": str(src.crs),
                                "descriptions": list(src.descriptions),
                                "band_min": arr.reshape(src.count, -1).min(1).tolist(),
                                "band_max": arr.reshape(src.count, -1).max(1).tolist(),
                                "band_mean": arr.reshape(src.count, -1).astype(float).mean(1).tolist(),
                                "nan_count": int(np.isnan(arr).sum()) if arr.dtype.kind == "f" else 0}
    summary["modalities"] = samples
    return summary


def system_info() -> dict:
    import torch
    du = shutil.disk_usage(PROJECT_ROOT)
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "cpu": platform.processor(), "logical_cpus": psutil.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "disk_free_gb": round(du.free / 2**30, 1), "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1))
    return info


def write_report(summary: dict, dups: pd.DataFrame, path: Path) -> None:
    L = ["# Dataset Inspection Report", "",
         "Generated by `scripts/inspect_datasets.py` (read-only; no dataset file was modified).", "",
         "## System", "", "| Item | Value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in summary["system"].items()]
    for ds in summary["datasets"]:
        L += ["", f"## {ds['dataset']}", ""]
        if not ds.get("exists", True) or "status" in ds:
            L += [f"Status: {ds.get('status', 'folder not found')} (`{ds.get('root')}`)"]
            if "modalities" not in ds:
                continue
        L += ["```json", json.dumps({k: v for k, v in ds.items() if k != "dataset"}, indent=2), "```"]
    L += ["", "## Duplicate check", "",
          f"Exact duplicates (identical bytes): {int((dups.type == 'exact').sum()) if len(dups) else 0}",
          f"Near duplicates (16x16 dHash, Hamming <= 6 of 256 bits, excluding an image vs. its own pair): "
          f"{int((dups.type == 'near').sum()) if len(dups) else 0}",
          "", "Full list: `results/metrics/inspection_duplicates.csv`.",
          "", "## Interpretation notes (from visual inspection, not official documentation)", "",
          "- RICE-II masks are 3-channel colour codes, not identical-channel binary masks. Pixel classes found:",
          "  black (clear), white (thick/opaque cloud), blue-only and yellow (R+G) (thin, semi-transparent haze;",
          "  yellow occurs mainly over bright desert scenes). Binary cloud mask = any channel > 127.",
          "- Near-duplicates form one group of RICE-II clear references (IDs 578-720): homogeneous open-ocean",
          "  scenes, probably crops of one Landsat scene. Splits keep each near-duplicate group in a single split.",
          "- RICE-I has no masks; no ground-truth masks are invented for it."]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P = cfg["paths"]
    s1, r1 = inspect_rice("RICE-I", resolve_path(P["rice1_root"]), ["cloud", "label"])
    s2, r2 = inspect_rice("RICE-II", resolve_path(P["rice2_root"]), ["cloud", "label", "mask"])
    s3 = inspect_sen12mscr(resolve_path(P.get("sen12mscr_root")))
    rows = r1 + r2
    dups = find_duplicates(rows)
    out = PROJECT_ROOT / "results" / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).drop(columns=["dhash"], errors="ignore").to_csv(out / "inspection_per_file.csv", index=False)
    dups.to_csv(out / "inspection_duplicates.csv", index=False)
    summary = {"system": system_info(), "datasets": [s1, s2, s3]}
    (out / "inspection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary, dups, PROJECT_ROOT / "docs" / "dataset_inspection_report.md")
    print(json.dumps(summary, indent=1)[:6000])
    print("duplicates:", dups.type.value_counts().to_dict() if len(dups) else {})


if __name__ == "__main__":
    main()
