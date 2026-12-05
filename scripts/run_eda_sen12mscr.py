"""Phase 4 for SEN12MS-CR (optical part): plots + summary from the prepare_sen12mscr.py statistics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import PROJECT_ROOT  # noqa: E402
from src.visualization import eda_sen12mscr as E, style  # noqa: E402


def main() -> None:
    style.apply()
    out = PROJECT_ROOT / "results" / "eda"
    df = pd.read_csv(PROJECT_ROOT / "data" / "manifests" / "sen12mscr_manifest.csv")
    df["excluded"] = df.excluded.astype(bool)
    arr = dict(np.load(out / "sen12mscr_arrays.npz"))
    figs = {"18_s12_band_histograms": E.plot_band_histograms(arr), "19_s12_band_means": E.plot_band_means(arr),
            "20_s12_difficulty_season_ndvi": E.plot_difficulty(df), "21_s12_split_composition": E.plot_split_composition(df),
            "22_s12_representative": E.plot_representative(df), "23_s12_band_correlation": E.plot_band_correlation(arr)}
    for k, f in figs.items():
        f.savefig(out / f"{k}.png")
    bt = E.band_table(arr)
    bt.to_csv(out / "sen12mscr_band_table.csv", index=False)
    m = df[~df.excluded]
    tr, te = m[m.split == "train"], m[m.split == "test"]
    ks = stats.ks_2samp(tr.mae_cloudy_vs_clear, te.mae_cloudy_vs_clear)
    by_season = m.groupby("season")[["mae_cloudy_vs_clear", "change_fraction", "clear_ndvi_mean", "brightening"]].median()
    summary = {
        "pairs": len(df), "used": len(m),
        "identity_mae_rgb": {"mean": float(m.mae_cloudy_vs_clear.mean()), "median": float(m.mae_cloudy_vs_clear.median())},
        "change_fraction": {"mean": float(m.change_fraction.mean()),
                            "share_pairs_lt_10pct_changed": float((m.change_fraction < .1).mean()),
                            "share_pairs_gt_90pct_changed": float((m.change_fraction > .9).mean())},
        "brightening_mean": float(m.brightening.mean()),
        "share_pairs_darker_when_cloudy": float((m.brightening < 0).mean()),
        "clear_ndvi_mean": float(m.clear_ndvi_mean.mean()),
        "clear_refs_mostly_saturated_gt50pct": int((m.clear_bright_fraction > .5).sum()),
        "spearman_change_vs_mae": float(stats.spearmanr(m.change_fraction, m.mae_cloudy_vs_clear).statistic),
        "median_by_season": by_season.round(4).to_dict(orient="index"),
        "ks_train_vs_test_identity_mae": {"D": float(ks.statistic), "p": float(ks.pvalue)},
        "bands": bt.round(4).to_dict(orient="records"),
        "sar": "not available: the downloaded archive has no Sentinel-1 data (see PROJECT_STATUS.md)",
    }
    (out / "sen12mscr_eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "bands"}, indent=1))


if __name__ == "__main__":
    main()
