"""Single inference path for reconstruction models.

Used by the test evaluation, the verification script, saved images and the GUI, so a displayed image is
exactly the tensor whose metrics are reported. Inference is fp32, model in eval mode, output clamped to [0, 1].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.models.unet import build_model

MULTIPLE = 16          # U-Net / autoencoder depth 4 -> spatial size must be divisible by 2^4


def load_recon_model(ckpt: str | Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    s = torch.load(ckpt, map_location=device, weights_only=False)
    meta = s["meta"]
    model = build_model(meta["model"], **s["model_config"]).to(device).eval()
    model.load_state_dict(s["model"])
    info = {"model": meta["model"], "dataset": meta["dataset"], "in_bands": meta.get("in_bands", 3),
            "out_bands": meta.get("out_bands", 3), "epochs": len(s["history"]), "best_val_mae": s["best"]}
    return model, info


@torch.no_grad()
def reconstruct(model: torch.nn.Module, cloudy: torch.Tensor, in_bands: int | None = None) -> torch.Tensor:
    """cloudy: (N, C, H, W) or (C, H, W) float in [0, 1]. Any H, W: reflect-padded to a multiple of 16
    and cropped back. Returns the clamped prediction on the same device as the input."""
    single = cloudy.dim() == 3
    x = cloudy[None] if single else cloudy
    if in_bands is not None:
        x = x[:, :in_bands]
    dev = next(model.parameters()).device
    x = x.to(dev, dtype=torch.float32)
    h, w = x.shape[-2:]
    ph, pw = (-h) % MULTIPLE, (-w) % MULTIPLE
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    model.eval()
    y = model(x).float().clamp(0, 1)[..., :h, :w]
    return y[0] if single else y


def to_uint8(img_chw: np.ndarray) -> np.ndarray:
    """[0, 1] (C, H, W) -> (H, W, C) uint8, exact inverse of the RICE /255 scaling up to rounding."""
    return (np.clip(np.transpose(img_chw[:3], (1, 2, 0)), 0, 1) * 255 + 0.5).astype(np.uint8)


def to_uint16(img_chw: np.ndarray) -> np.ndarray:
    """SEN12MS-CR reflectance [0, 1] -> (H, W, C) uint16 DN (x 10000), lossless at the data's precision."""
    return (np.clip(np.transpose(img_chw[:3], (1, 2, 0)), 0, 1) * 10000 + 0.5).astype(np.uint16)
