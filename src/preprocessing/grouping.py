"""Scene grouping for leakage-safe splitting.

Phase 3 analysis showed RICE tiles with consecutive ids are usually spatially adjacent
crops of the same scene (shared borders continue: median border MAE 1.2-5.0 grey levels
vs 41-45 for random pairs; RICE-I tiles come in 3x3 blocks of 9). Splitting tiles
independently would therefore leak scene content between train and test.
"""
from __future__ import annotations

import numpy as np


def border_continuity(prev: np.ndarray, cur: np.ndarray) -> float:
    """Smallest mean absolute difference between touching borders of two tiles (any of 4 sides)."""
    p, c = prev.astype(np.float32), cur.astype(np.float32)
    return float(min(np.abs(p[:, -1] - c[:, 0]).mean(), np.abs(p[-1] - c[0]).mean(),
                     np.abs(p[:, 0] - c[:, -1]).mean(), np.abs(p[0] - c[-1]).mean()))


def chain_groups(sorted_scores: np.ndarray, threshold: float) -> np.ndarray:
    """Group ids for n items given n-1 continuity scores between consecutive items.

    Item i+1 joins item i's group when score[i] < threshold.
    """
    return np.concatenate([[0], np.cumsum(np.asarray(sorted_scores) >= threshold)]).astype(int)


class UnionFind:
    def __init__(self, items):
        self.p = {x: x for x in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def merge_groups(group_of: dict, linked_pairs: list[tuple]) -> dict:
    """Merge groups whose members appear together in linked_pairs (e.g. near-duplicates)."""
    uf = UnionFind(set(group_of.values()))
    for a, b in linked_pairs:
        if a in group_of and b in group_of:
            uf.union(group_of[a], group_of[b])
    roots = {}
    return {k: roots.setdefault(uf.find(g), len(roots)) for k, g in group_of.items()}
