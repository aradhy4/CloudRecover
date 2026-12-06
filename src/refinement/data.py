"""Dataset for the refinement stage: RICE-II images + stored stage-1 predictions (leakage-safe).

Training images use out-of-fold stage-1 predictions; validation / test use the main models' predictions.
train: random 256 crop + paired flips / rot90 applied identically to every map. val/test: 4 fixed tiles.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.rice import load_mask, load_rgb_uint8
from src.preprocessing.augment import paired_augment
from src.preprocessing.patches import random_origin, tile_origins
from src.refinement.pipeline import load_stage1


class RefinementDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, split: str, stage1_dir: Path, patch_size: int = 256,
                 augment: bool | None = None, cache: bool = True, max_samples: int | None = None, seed: int = 42):
        df = manifest[(manifest.split == split) & ~manifest.excluded & (manifest.dataset == "RICE2")]
        df = df[[Path(stage1_dir, f"{u}.npz").exists() for u in df.uid]]
        if max_samples:
            df = df.sample(n=min(max_samples, len(df)), random_state=seed)
        self.df, self.dir, self.size, self.cache = df.reset_index(drop=True), Path(stage1_dir), patch_size, cache
        self.train = split == "train"
        self.augment = self.train if augment is None else augment
        if self.augment and not self.train:
            raise ValueError("augmentation is only allowed on the training split")
        self.rng = np.random.default_rng(seed)
        self._mem: dict[int, dict] = {}
        self.index = [(i, None) for i in range(len(self.df))] if self.train else \
            [(i, o) for i in range(len(self.df)) for o in tile_origins(512, 512, patch_size)]

    def __len__(self) -> int:
        return len(self.index)

    def _load(self, i: int) -> dict:
        if i in self._mem:
            return self._mem[i]
        r = self.df.iloc[i]
        s1 = load_stage1(self.dir / f"{r.uid}.npz")
        d = {"cloudy": load_rgb_uint8(r.cloudy_path).astype(np.float32) / 255,
             "clear": load_rgb_uint8(r.clear_path).astype(np.float32) / 255,
             "mask": load_mask(r.mask_path)[..., None].astype(np.float32),
             "prob": s1["prob"][..., None], "mean": np.transpose(s1["mean"], (1, 2, 0)),
             "std": np.transpose(s1["std"], (1, 2, 0))}
        if "det" in s1:
            d["det"] = np.transpose(s1["det"], (1, 2, 0))
        if self.cache:
            self._mem[i] = d
        return d

    def __getitem__(self, k: int) -> dict:
        i, origin = self.index[k]
        d = self._load(i)
        s = self.size
        y, x = origin if origin is not None else random_origin(512, 512, s, self.rng)
        keys = list(d)
        arrs = [d[key][y:y + s, x:x + s] for key in keys]
        if self.augment:
            arrs = paired_augment(arrs, self.rng)
        out = {key: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1) for key, a in zip(keys, arrs)}
        out.update(uid=self.df.uid[i], origin=torch.tensor([y, x]), has_mask=torch.tensor(1.0))
        return out

    def reseed(self, epoch: int, worker: int = 0) -> None:
        self.epoch = epoch
        self.rng = np.random.default_rng([20_000 + epoch, worker])
