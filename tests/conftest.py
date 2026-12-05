import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import load_config, resolve_path  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def rice_roots(cfg):
    r1, r2 = resolve_path(cfg["paths"]["rice1_root"]), resolve_path(cfg["paths"]["rice2_root"])
    if not (r1.is_dir() and r2.is_dir()):
        pytest.skip("RICE datasets not available")
    return r1, r2


@pytest.fixture(scope="session")
def manifest():
    p = ROOT / "data" / "manifests" / "rice_manifest.csv"
    if not p.exists():
        pytest.skip("run scripts/prepare_data.py first")
    df = pd.read_csv(p)
    for c in ("cloudy_path", "clear_path", "mask_path"):
        df[c] = df[c].map(lambda x: str(ROOT / x) if isinstance(x, str) else x)
    return df
