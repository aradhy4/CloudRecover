"""Group-level train/val/test splitting with leakage checks."""
from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def group_split(df: pd.DataFrame, group_col: str, fracs=(0.7, 0.15, 0.15), seed: int = 42,
                strat_col: str | None = None, n_trials: int = 100000, cat_col: str | None = None,
                cat_weight: float = 1.0, max_frac_dev: float | None = 0.03) -> pd.Series:
    """Assign whole groups to train/val/test.

    Seeded random search (reproducible): each trial assigns every group to a split with
    probabilities `fracs`. Trials whose split sizes deviate from the targets by more than
    max_frac_dev (absolute fraction) are rejected. Among the rest the score is
      sum |size - target|
      + 0.5 * max_k |mean strat_col in split k - overall| / std          (if strat_col)
      + cat_weight * max_k TV(category distribution of split k, overall)  (if cat_col)
    and the lowest score wins. The worst split (max over k) is penalised rather than the sum,
    so one badly unrepresentative split cannot be hidden by two good ones.
    Every split must receive at least one group.
    """
    groups = df[group_col].drop_duplicates().to_numpy()
    gi = pd.Index(groups)
    n = df.groupby(group_col).size().reindex(gi).to_numpy().astype(float)
    n_total = n.sum()
    if strat_col:
        ssum = df.groupby(group_col)[strat_col].sum().reindex(gi).to_numpy()
        overall, spread = df[strat_col].mean(), df[strat_col].std() + 1e-9
    if cat_col:
        cat = pd.crosstab(df[group_col], df[cat_col]).reindex(gi).to_numpy().astype(float)
        cat_overall = cat.sum(0) / n_total
    rng = np.random.default_rng(seed)
    target = np.asarray(fracs, float)
    best, best_score = None, np.inf
    for _ in range(n_trials):
        lab = rng.choice(3, size=len(groups), p=target)
        sizes = np.bincount(lab, weights=n, minlength=3)
        if (sizes == 0).any():
            continue
        dev = np.abs(sizes / n_total - target)
        if max_frac_dev is not None and dev.max() > max_frac_dev:
            continue
        score = dev.sum()
        if strat_col:
            means = np.bincount(lab, weights=ssum, minlength=3) / sizes
            score += 0.5 * np.abs(means - overall).max() / spread
        if cat_col:
            tv = max(0.5 * np.abs(cat[lab == k].sum(0) / cat[lab == k].sum() - cat_overall).sum() for k in range(3))
            score += cat_weight * tv
        if score < best_score:
            best_score, best = score, lab.copy()
    if best is None:
        raise ValueError(f"no valid split of {len(groups)} groups within max_frac_dev={max_frac_dev}")
    return df[group_col].map(dict(zip(groups, (SPLITS[k] for k in best))))


def assert_no_leakage(df: pd.DataFrame, group_col: str = "group", id_col: str = "uid",
                      split_col: str = "split") -> None:
    """Raise if any sample id or group appears in more than one split."""
    per_id = df.groupby(id_col)[split_col].nunique()
    if (per_id > 1).any():
        raise AssertionError(f"ids in several splits: {per_id[per_id > 1].index.tolist()[:5]}")
    per_group = df.groupby(group_col)[split_col].nunique()
    if (per_group > 1).any():
        raise AssertionError(f"groups in several splits: {per_group[per_group > 1].index.tolist()[:5]}")


def group_folds(df: pd.DataFrame, group_col: str = "group", k: int = 3) -> dict:
    """Assign whole groups to k folds, largest first into the currently smallest fold (deterministic).
    Used for out-of-fold stage-1 predictions on the training split (no image is predicted by a model
    that saw its scene)."""
    sizes = df.groupby(group_col).size().sort_values(ascending=False, kind="stable")
    load, out = [0] * k, {}
    for g, n in sizes.items():
        f = int(np.argmin(load))
        out[g] = f
        load[f] += int(n)
    return out
