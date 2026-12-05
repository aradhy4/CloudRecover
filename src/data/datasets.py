"""PyTorch datasets for RICE-I / RICE-II and SEN12MS-CR (optical) built from the split manifests.

train : one random patch_size crop per image per epoch + paired flips / rot90.
val/test : every fixed non-overlapping tile of every image (deterministic, no augmentation).
Values are float32 in [0, 1]. Masks exist only for RICE-II; for RICE-I the mask tensor is
zeros and has_mask = 0, so losses / metrics that need a mask must check has_mask.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.rice import load_mask, load_rgb_uint8
from src.preprocessing.augment import paired_augment
from src.preprocessing.patches import random_origin, tile_origins


class RICEPairDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, split: str, patch_size: int = 256,
                 augment: bool | None = None, cache: bool = True, datasets: list[str] | None = None,
                 max_samples: int | None = None, seed: int = 42):
        df = manifest[(manifest.split == split) & (~manifest.excluded)]
        if datasets:
            df = df[df.dataset.isin(datasets)]
        if max_samples:
            df = df.sample(n=min(max_samples, len(df)), random_state=seed)
        self.df = df.reset_index(drop=True)
        self.split, self.size, self.cache = split, patch_size, cache
        self.train = split == "train"
        self.augment = self.train if augment is None else augment
        if self.augment and not self.train:
            raise ValueError("augmentation is only allowed on the training split")
        self._mem: dict[int, tuple] = {}
        self.rng = np.random.default_rng(seed)
        if self.train:
            self.index = [(i, None) for i in range(len(self.df))]
        else:
            self.index = [(i, o) for i, r in enumerate(self.df.itertuples())
                          for o in tile_origins(int(r.height), int(r.width), patch_size)]

    def __len__(self) -> int:
        return len(self.index)

    def _load(self, i: int):
        if i in self._mem:
            return self._mem[i]
        r = self.df.iloc[i]
        c, l = load_rgb_uint8(r.cloudy_path), load_rgb_uint8(r.clear_path)
        m = (load_mask(r.mask_path) > 0).astype(np.uint8) if r.has_mask else None
        if self.cache:
            self._mem[i] = (c, l, m)
        return c, l, m

    def __getitem__(self, k: int) -> dict:
        i, origin = self.index[k]
        c, l, m = self._load(i)
        h, w = c.shape[:2]
        y, x = origin if origin is not None else random_origin(h, w, self.size, self.rng)
        s = self.size
        c, l = c[y:y + s, x:x + s], l[y:y + s, x:x + s]
        m = m[y:y + s, x:x + s] if m is not None else None
        if self.augment:
            c, l, m = paired_augment([c, l, m], self.rng)
        r = self.df.iloc[i]
        to_t = lambda a: torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1)  # noqa: E731
        mask = torch.from_numpy(m.astype(np.float32))[None] if m is not None else torch.zeros(1, s, s)
        return {"cloudy": to_t(c), "clear": to_t(l), "mask": mask,
                "has_mask": torch.tensor(float(m is not None)),
                "uid": r.uid, "dataset": r.dataset, "origin": torch.tensor([y, x])}

    def reseed(self, epoch: int, worker: int = 0) -> None:
        """Different random crops / augmentations each epoch (and DataLoader worker), still reproducible."""
        self.epoch = epoch
        self.rng = np.random.default_rng([10_000 + epoch, worker])


def worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker its own augmentation stream (otherwise workers repeat each other)."""
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    if hasattr(ds, "reseed"):
        ds.reseed(getattr(ds, "epoch", 0), worker_id + 1)


BAND_SETS = {"rgb": (3, 2, 1), "rgbn": (3, 2, 1, 7), "all": tuple(range(13)),
             # all 13 bands with R, G, B, NIR first, so a residual model can add its RGB(+NIR) input directly
             "all_rgbn_first": (3, 2, 1, 7, 0, 4, 5, 6, 8, 9, 10, 11, 12)}


class SEN12MSCRDataset(Dataset):
    """SEN12MS-CR optical pairs decoded from the zip archive (see src/data/sen12mscr.py).

    bands: "rgb" (B4,B3,B2), "rgbn" (+B8, for NDVI) or "all" (13 bands). Reflectance in [0, 1].
    train: whole 256 patch (or a random crop if patch_size < 256) + paired flips / rot90.
    val/test: fixed tiles, no augmentation. There are no cloud masks: mask = zeros, has_mask = 0.
    cache keeps the selected uint16 bands in RAM (RGB ~ 0.8 MB per pair).
    """

    def __init__(self, manifest: pd.DataFrame, split: str, bands: str = "rgb", patch_size: int = 256,
                 augment: bool | None = None, cache: bool = False, max_samples: int | None = None,
                 seed: int = 42, seasons: list[str] | None = None):
        df = manifest[(manifest.split == split) & (~manifest.excluded.astype(bool))]
        if seasons:
            df = df[df.season.isin(seasons)]
        if max_samples:
            df = df.sample(n=min(max_samples, len(df)), random_state=seed)
        self.df = df.reset_index(drop=True)
        self.bands = BAND_SETS[bands] if isinstance(bands, str) else tuple(bands)
        self.split, self.size, self.cache = split, patch_size, cache
        self.train = split == "train"
        self.augment = self.train if augment is None else augment
        if self.augment and not self.train:
            raise ValueError("augmentation is only allowed on the training split")
        self._mem: dict[int, tuple] = {}
        self.rng = np.random.default_rng(seed)
        self.index = ([(i, None) for i in range(len(self.df))] if self.train else
                      [(i, o) for i in range(len(self.df)) for o in tile_origins(256, 256, patch_size)])

    def __len__(self) -> int:
        return len(self.index)

    def _load(self, i: int):
        if i in self._mem:
            return self._mem[i]
        from src.data.sen12mscr import read_s2
        r = self.df.iloc[i]
        c, l = read_s2(r.archive, r.cloudy_path, self.bands), read_s2(r.archive, r.clear_path, self.bands)
        out = (np.transpose(c, (1, 2, 0)), np.transpose(l, (1, 2, 0)))  # HWC uint16
        if self.cache:
            self._mem[i] = out
        return out

    def __getitem__(self, k: int) -> dict:
        from src.data.sen12mscr import to_reflectance
        i, origin = self.index[k]
        c, l = self._load(i)
        s = self.size
        y, x = origin if origin is not None else random_origin(256, 256, s, self.rng)
        c, l = c[y:y + s, x:x + s], l[y:y + s, x:x + s]
        if self.augment:
            c, l = paired_augment([c, l], self.rng)
        to_t = lambda a: torch.from_numpy(to_reflectance(np.ascontiguousarray(a))).permute(2, 0, 1)  # noqa: E731
        r = self.df.iloc[i]
        return {"cloudy": to_t(c), "clear": to_t(l), "mask": torch.zeros(1, s, s), "has_mask": torch.tensor(0.0),
                "uid": r.uid, "dataset": r.dataset, "origin": torch.tensor([y, x])}

    def reseed(self, epoch: int, worker: int = 0) -> None:
        self.epoch = epoch
        self.rng = np.random.default_rng([10_000 + epoch, worker])
