"""Monte Carlo Dropout (Gal & Ghahramani, 2016) for the reconstruction networks.

At inference, BatchNorm stays in eval mode (fixed running statistics) while the Dropout2d layers are
switched to training mode, so every forward pass samples a different sub-network. T passes give a
per-pixel predictive mean and standard deviation. The std is epistemic (model) uncertainty only;
calibration against observed errors is done on the validation split (src/uncertainty/metrics.py).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.inference.reconstruct import MULTIPLE

DROPOUT_TYPES = (nn.Dropout, nn.Dropout2d, nn.Dropout3d)


def enable_mc_dropout(model: nn.Module) -> int:
    """model.eval() and then dropout layers back to train(). Returns the number of dropout layers."""
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, DROPOUT_TYPES):
            m.train()
            n += 1
    return n


@torch.no_grad()
def mc_predict(model: nn.Module, x: torch.Tensor, passes: int = 20, seed: int | None = 0,
               in_bands: int | None = None, return_samples: bool = False):
    """x: (N, C, H, W) or (C, H, W) in [0, 1]. Returns (mean, std[, samples]) clamped to [0, 1],
    same layout as x (channels = model outputs). Deterministic for a given seed."""
    single = x.dim() == 3
    x = x[None] if single else x
    if in_bands is not None:
        x = x[:, :in_bands]
    dev = next(model.parameters()).device
    x = x.to(dev, dtype=torch.float32)
    h, w = x.shape[-2:]
    ph, pw = (-h) % MULTIPLE, (-w) % MULTIPLE
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    if enable_mc_dropout(model) == 0:
        raise ValueError("model has no dropout layers: MC Dropout is undefined")
    gen_state = torch.random.get_rng_state(), (torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None)
    if seed is not None:
        torch.manual_seed(seed)
    # shifted sums (relative to the first sample) avoid float32 cancellation in E[y^2] - E[y]^2
    y0 = s1 = s2 = None
    samples = [] if return_samples else None
    for _ in range(passes):
        y = model(x).float().clamp(0, 1)[..., :h, :w]
        if y0 is None:
            y0, s1, s2 = y, torch.zeros_like(y), torch.zeros_like(y)
        d = y - y0
        s1 += d
        s2 += d * d
        if return_samples:
            samples.append(y)
    model.eval()
    torch.random.set_rng_state(gen_state[0])
    if gen_state[1] is not None:
        torch.cuda.set_rng_state(gen_state[1], dev)
    m1 = s1 / passes
    mean = y0 + m1
    std = (s2 / passes - m1 * m1).clamp_min(0).sqrt()
    out = [mean[0], std[0]] if single else [mean, std]
    if return_samples:
        st = torch.stack(samples, 0)
        out.append(st[:, 0] if single else st)
    return tuple(out)
