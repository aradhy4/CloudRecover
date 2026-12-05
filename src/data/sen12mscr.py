"""SEN12MS-CR (optical part) read in place from the downloaded zip archive.

The archive the project has (`Data.zip`) contains Sentinel-2 L1C patches only:
  <season>/ROIsXXXX_<season>_s2_<scene>_p<patch>.tif               cloud-free reference
  <season>_cloudy/ROIsXXXX_<season>_s2_cloudy_<scene>_p<patch>.tif  cloudy observation
13 bands, uint16 top-of-atmosphere reflectance x 10000, 256 x 256 px.
The Sentinel-1 (VV/VH) part of SEN12MS-CR is NOT in the archive, so no SAR is loaded and none is
substituted. `spring_cloudy/summer/` holds byte-identical copies of `summer/` files and is ignored.

Nothing is extracted: members are decoded from the zip into memory (rasterio MemoryFile).
Scaling follows common SEN12MS-CR practice (e.g. DSen2-CR): clip DN to [0, 10000] and divide by
10000, giving reflectance in [0, 1].
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
RGB = (3, 2, 1)          # 0-based indices of B4, B3, B2
NIR = 7                  # B8
REFL_MAX = 10000.0
DISPLAY_GAIN = 0.3       # reflectance mapped to full display range for RGB previews / uint8 checks
SEASON_ROI = {"spring": "ROIs1158", "summer": "ROIs1868", "fall": "ROIs1970", "winter": "ROIs2017"}
_NAME = re.compile(r"^(?P<season>spring|summer|fall|winter)(?P<cloudy>_cloudy)?/"
                   r"(?P<roi>ROIs\d+)_(?P=season)_(?P<kind>s2_cloudy|s2)_(?P<scene>\d+)_p(?P<patch>\d+)\.tif$")

_ZIPS: dict[str, zipfile.ZipFile] = {}


def _zip(path: str | Path) -> zipfile.ZipFile:
    key = str(path)
    if key not in _ZIPS:
        _ZIPS[key] = zipfile.ZipFile(key)
    return _ZIPS[key]


def close_archives() -> None:
    for z in _ZIPS.values():
        z.close()
    _ZIPS.clear()


def scan_sen12mscr(zip_path: str | Path) -> tuple[pd.DataFrame, dict]:
    """One row per cloudy/clear pair. Returns (pairs, info) where info counts ignored entries."""
    names = _zip(zip_path).namelist()
    clear, cloudy, ignored = {}, {}, []
    for n in names:
        if n.endswith("/"):
            continue
        m = _NAME.match(n)
        if not m or (m["cloudy"] is not None) != (m["kind"] == "s2_cloudy"):
            ignored.append(n)
            continue
        key = (m["season"], m["roi"], int(m["scene"]), int(m["patch"]))
        (cloudy if m["cloudy"] else clear)[key] = n
    keys = sorted(set(clear) | set(cloudy))
    rows = []
    for season, roi, scene, patch in keys:
        k = (season, roi, scene, patch)
        rows.append({"dataset": "SEN12MSCR", "season": season, "roi": roi, "scene": scene, "patch": patch,
                     "sample_id": f"{season}_{scene}_p{patch}", "uid": f"S12_{season}_{scene}_p{patch}",
                     "scene_id": f"{roi}_{season}_{scene}", "archive": str(zip_path),
                     "cloudy_path": cloudy.get(k), "clear_path": clear.get(k),
                     "missing": k not in clear or k not in cloudy})
    info = {"n_entries": len(names), "n_ignored": len(ignored),
            "ignored_prefixes": sorted({i.rsplit("/", 1)[0] for i in ignored})}
    return pd.DataFrame(rows), info


def read_s2(archive: str | Path, member: str, bands: tuple[int, ...] | None = None) -> np.ndarray:
    """Raw uint16 DN array (C, H, W). `bands` are 0-based indices into S2_BANDS."""
    from rasterio.io import MemoryFile
    data = _zip(archive).read(member)
    with MemoryFile(data) as mf, mf.open() as src:
        idx = None if bands is None else [b + 1 for b in bands]
        return src.read(idx)


def to_reflectance(dn: np.ndarray) -> np.ndarray:
    return np.clip(dn.astype(np.float32), 0.0, REFL_MAX) / REFL_MAX


def rgb_uint8(refl_rgb_chw: np.ndarray, gain: float = DISPLAY_GAIN) -> np.ndarray:
    """(3,H,W) reflectance -> (H,W,3) uint8 with a fixed linear stretch (same gain for every image)."""
    x = np.clip(refl_rgb_chw / gain, 0.0, 1.0)
    return (np.transpose(x, (1, 2, 0)) * 255.0 + 0.5).astype(np.uint8)


def ndvi(refl: np.ndarray, red: int = RGB[0], nir: int = NIR, eps: float = 1e-6) -> np.ndarray:
    """NDVI from a full 13-band reflectance stack (C,H,W)."""
    r, n = refl[red].astype(np.float32), refl[nir].astype(np.float32)
    return (n - r) / (n + r + eps)
