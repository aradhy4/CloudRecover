"""Phase 5: classical ML baselines (Random Forest, XGBoost) for per-pixel cloud removal.

Per dataset (RICE1, RICE2, SEN12MSCR-RGB), separately:
  1. sample pixels from random 256 px crops of TRAINING images (src/models/pixel_features.py);
     RICE-II samples are balanced cloud/clear using the real masks (sampling only, not a feature)
  2. choose hyper-parameters on VALIDATION pixels (small grid fitted on a training subsample)
  3. fit the selected model on the full training sample (XGBoost early-stops on validation pixels)
  4. predict every TEST tile pixel by pixel and compute whole / cloud / clear metrics, next to the
     identity baseline (output = cloudy input)
Test data are never used before step 4.

Usage: python scripts/train_ml_baselines.py --config configs/ml_smoke.yaml
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loaders import make_dataset  # noqa: E402
from src.evaluation.metrics import MetricAccumulator  # noqa: E402
from src.models.pixel_features import FEATURE_NAMES, pixel_features, sample_pixels  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

warnings.filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*")

try:
    import xgboost as xgb
    HAVE_XGB = True
except ImportError:  # documented fallback
    HAVE_XGB = False


def hwc(t) -> np.ndarray:
    return t.permute(1, 2, 0).numpy()


def collect(ds, n_px: int, rng, balanced: bool, max_tiles: int | None = None):
    X, Y, C = [], [], []
    n_tiles = len(ds) if max_tiles is None else min(max_tiles, len(ds))
    for k in range(n_tiles):
        b = ds[k]
        c, l = hwc(b["cloudy"]), hwc(b["clear"])
        m = b["mask"][0].numpy() if (balanced and b["has_mask"] > 0) else None
        idx = sample_pixels(*c.shape[:2], n_px, rng, m)
        F = pixel_features(c)[idx]
        cf, lf = c.reshape(-1, 3)[idx], l.reshape(-1, 3)[idx]
        X.append(F); Y.append(lf - cf); C.append(cf)
    return np.concatenate(X), np.concatenate(Y).astype(np.float32), np.concatenate(C)


def make_rf(p: dict, cfg: dict, seed: int):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=cfg["n_estimators"], max_samples=cfg["max_samples"],
                                 max_features=0.5, n_jobs=-1, random_state=seed, **p)


def fit_xgb(p: dict, cfg: dict, seed: int, X, Y, Xv, Yv):
    if HAVE_XGB:
        m = xgb.XGBRegressor(n_estimators=cfg["n_estimators"], early_stopping_rounds=cfg["early_stopping_rounds"],
                             tree_method="hist", device="cuda", subsample=0.8, colsample_bytree=0.8,
                             eval_metric="mae", random_state=seed, **p)
        m.fit(X, Y, eval_set=[(Xv, Yv)], verbose=False)
        return m
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.multioutput import MultiOutputRegressor
    m = MultiOutputRegressor(HistGradientBoostingRegressor(max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                                                           max_iter=cfg["n_estimators"], early_stopping=True,
                                                           random_state=seed))
    m.fit(X, Y)
    return m


def model_complexity(name: str, m) -> dict:
    if name == "random_forest":
        return {"trees": len(m.estimators_), "nodes": int(sum(e.tree_.node_count for e in m.estimators_))}
    if HAVE_XGB:
        b = m.get_booster()
        return {"trees": int(b.num_boosted_rounds()) * 3, "nodes": int(len(b.trees_to_dataframe())),
                "best_iteration": int(m.best_iteration)}
    return {"trees": None, "nodes": None}


def feature_importance(name: str, m) -> np.ndarray:
    if name == "random_forest" or HAVE_XGB:
        return np.asarray(m.feature_importances_)
    return np.full(len(FEATURE_NAMES), np.nan)


def to_display(x: np.ndarray, dataset: str) -> np.ndarray:
    return np.clip(x / 0.3, 0, 1) if dataset == "SEN12MSCR" else np.clip(x, 0, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    M = cfg["ml"]
    seed = cfg["seed"]
    set_seed(seed)
    prof = M["profile"]
    out = resolve_path(cfg["paths"]["results"]) / "metrics" / "ml_baselines" / prof
    pred_dir = resolve_path(cfg["paths"]["results"]) / "predictions" / "ml" / prof
    ck = resolve_path(cfg["paths"]["checkpoints"]) / "ml" / prof
    for d in (out, pred_dir, ck):
        d.mkdir(parents=True, exist_ok=True)
    print(f"profile={prof} xgboost={'yes (cuda)' if HAVE_XGB else 'no -> HistGradientBoosting'}")

    for name in (args.datasets or M["datasets"]):
        acc = MetricAccumulator()
        selection, costs, importances = {}, [], []
        rng = np.random.default_rng(seed)
        print(f"\n=== {name} ===")
        # 1. training pixels
        tr = make_dataset(name, "train", augment=False, max_samples=M["train_images"], seed=seed)
        n_img = len(tr.df)
        px = int(min(M["px_per_image"], M["max_train_pixels"] // max(n_img, 1)))
        t0 = time.time()
        X, Y, _ = collect(tr, px, rng, balanced=True)
        va = make_dataset(name, "val", max_samples=M["val_images"], seed=seed)
        tiles_per = max(len(va) // max(len(va.df), 1), 1)
        Xv, Yv, Cv = collect(va, max(M["val_px_per_image"] // tiles_per, 1), rng, balanced=False)
        print(f"train px {len(X)} ({n_img} images x {px}), val px {len(Xv)}, features {X.shape[1]} "
              f"[{time.time() - t0:.0f}s]")
        sel = rng.choice(len(X), size=min(M["selection_pixels"], len(X)), replace=False)

        models = {}
        # 2-3. Random Forest
        grid = [dict(zip(M["rf"]["grid"], v)) for v in itertools.product(*M["rf"]["grid"].values())]
        scores = []
        for p in grid:
            m = make_rf(p, M["rf"], seed).fit(X[sel], Y[sel])
            scores.append(float(np.abs(m.predict(Xv) - Yv).mean()))
            print(f"  RF {p} val MAE {scores[-1]:.4f}")
        best = grid[int(np.argmin(scores))]
        t0 = time.time()
        models["random_forest"] = make_rf(best, M["rf"], seed).fit(X, Y)
        rf_time = time.time() - t0
        selection[f"{name}/random_forest"] = {"grid": grid, "val_mae": scores, "selected": best}

        grid = [dict(zip(M["xgb"]["grid"], v)) for v in itertools.product(*M["xgb"]["grid"].values())]
        scores = []
        for p in grid:
            m = fit_xgb(p, M["xgb"], seed, X[sel], Y[sel], Xv, Yv)
            scores.append(float(np.abs(m.predict(Xv) - Yv).mean()))
            print(f"  XGB {p} val MAE {scores[-1]:.4f}")
        best = grid[int(np.argmin(scores))]
        t0 = time.time()
        models["xgboost" if HAVE_XGB else "hist_gradient_boosting"] = fit_xgb(best, M["xgb"], seed, X, Y, Xv, Yv)
        xgb_time = time.time() - t0
        selection[f"{name}/xgboost"] = {"grid": grid, "val_mae": scores, "selected": best}

        val_identity = float(np.abs(Yv).mean())
        for mn, m in models.items():
            path = ck / f"{name}_{mn}.joblib"
            joblib.dump(m, path, compress=3)
            vm = float(np.abs(m.predict(Xv) - Yv).mean())
            costs.append({"dataset": name, "model": mn, "train_pixels": len(X),
                          "train_time_s": round(rf_time if mn == "random_forest" else xgb_time, 1),
                          "val_pixel_mae": vm, "val_pixel_mae_identity": val_identity,
                          "checkpoint_mb": round(path.stat().st_size / 1e6, 2), **model_complexity(mn, m)})
            importances.append(pd.Series(feature_importance(mn, m), index=FEATURE_NAMES, name=f"{name}/{mn}"))
            print(f"  final {mn}: val pixel MAE {vm:.4f} (identity {val_identity:.4f}), "
                  f"{costs[-1]['checkpoint_mb']} MB")

        # 4. test tiles
        te = make_dataset(name, "test", max_samples=M["test_images"], seed=seed)
        n_tiles = len(te)
        ex_ids = set(np.linspace(0, n_tiles - 1, M["examples"]).astype(int).tolist())
        t_inf = {k: 0.0 for k in models}
        t0 = time.time()
        for k in range(n_tiles):
            b = te[k]
            c, l = hwc(b["cloudy"]), hwc(b["clear"])
            mask = b["mask"][0].numpy() if b["has_mask"] > 0 else None
            meta = dict(dataset=name, uid=b["uid"], origin=f"{int(b['origin'][0])}_{int(b['origin'][1])}")
            acc.add(c, l, mask, channel_axis=-1, model="identity", **meta)
            preds = {}
            for mn, m in models.items():
                t1 = time.time()
                F = pixel_features(c)
                preds[mn] = np.clip(c + m.predict(F).reshape(c.shape), 0, 1)
                t_inf[mn] += time.time() - t1
                acc.add(preds[mn], l, mask, channel_axis=-1, model=mn, **meta)
            if k in ex_ids:
                cols = [("cloudy input", c)] + [(mn, p) for mn, p in preds.items()] + [("clear reference", l)]
                if mask is not None:
                    cols.append(("cloud mask", np.repeat(mask[..., None], 3, -1)))
                fig, ax = plt.subplots(1, len(cols), figsize=(3 * len(cols), 3.2))
                for a, (t, im) in zip(ax, cols):
                    a.imshow(to_display(im, name) if t != "cloud mask" else im); a.set_title(t, fontsize=9); a.axis("off")
                fig.suptitle(f"{name} {b['uid']} tile {meta['origin']}", fontsize=10)
                fig.tight_layout(); fig.savefig(pred_dir / f"{name}_{b['uid']}_{meta['origin']}.png", dpi=110)
                plt.close(fig)
            if (k + 1) % 200 == 0:
                print(f"  test {k + 1}/{n_tiles} [{time.time() - t0:.0f}s]", flush=True)
        for c_ in costs:
            if c_["dataset"] == name:
                c_["test_tiles"] = n_tiles
                c_["inference_ms_per_tile"] = round(1000 * t_inf[c_["model"]] / n_tiles, 1)
        s = acc.summary(["dataset", "model"])
        print(s[["model", "region", "images", "mae", "psnr", "ssim", "pooled_r2"]].round(4).to_string(index=False))
        # write this dataset's results immediately (a crash later cannot lose them)
        d = out / name
        d.mkdir(exist_ok=True)
        acc.per_image().to_csv(d / "per_tile.csv", index=False)
        s.to_csv(d / "summary.csv", index=False)
        pd.DataFrame(costs).to_csv(d / "costs.csv", index=False)
        pd.concat(importances, axis=1).to_csv(d / "feature_importance.csv")
        (d / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        merge_outputs(out)
    (out / "config_used.json").write_text(json.dumps(M, indent=2), encoding="utf-8")
    print(f"written to {out}")


def merge_outputs(out: Path) -> None:
    """Combine the per-dataset result folders into the top-level files used by the reports."""
    dirs = [d for d in sorted(out.iterdir()) if d.is_dir() and (d / "summary.csv").exists()]
    for f in ("per_tile.csv", "summary.csv", "costs.csv"):
        pd.concat([pd.read_csv(d / f) for d in dirs], ignore_index=True).to_csv(out / f, index=False)
    pd.concat([pd.read_csv(d / "feature_importance.csv", index_col=0) for d in dirs], axis=1).to_csv(out / "feature_importance.csv")
    sel = {}
    for d in dirs:
        sel.update(json.loads((d / "selection.json").read_text()))
    (out / "selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
