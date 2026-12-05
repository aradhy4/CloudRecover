"""Reconstruction losses.

ReconstructionLoss = w_l1 * L1 + w_ssim * (1 - SSIM) + w_cloud * L1 over cloud pixels
The cloud term applies only to samples with a real mask (has_mask = 1, RICE-II); elsewhere it is 0.
Default weights (configs/recon_*.yaml): w_l1 = 1.0, w_ssim = 0.2, w_cloud = 1.0. L1 keeps colours
right, the SSIM term keeps local structure (Zhao et al., 2017, "Loss functions for image restoration
with neural networks"), and the cloud term stops the easy clear pixels from dominating the gradient.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _gauss(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return g[:, None] @ g[None, :]


def ssim_map(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0, size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-pixel SSIM (N, C, H', W') with a Gaussian window, valid convolution (no padding). Computed in fp32."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        return _ssim_map(x.float(), y.float(), data_range, size, sigma)


def _ssim_map(x: torch.Tensor, y: torch.Tensor, data_range: float, size: int, sigma: float) -> torch.Tensor:
    c = x.shape[1]
    w = _gauss(size, sigma, x.device).expand(c, 1, size, size)
    mu_x, mu_y = F.conv2d(x, w, groups=c), F.conv2d(y, w, groups=c)
    sxx = F.conv2d(x * x, w, groups=c) - mu_x ** 2
    syy = F.conv2d(y * y, w, groups=c) - mu_y ** 2
    sxy = F.conv2d(x * y, w, groups=c) - mu_x * mu_y
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))


def ssim(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    return ssim_map(x, y, data_range).mean()


class ReconstructionLoss(nn.Module):
    def __init__(self, w_l1: float = 1.0, w_ssim: float = 0.2, w_cloud: float = 1.0):
        super().__init__()
        self.w_l1, self.w_ssim, self.w_cloud = w_l1, w_ssim, w_cloud

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None,
                has_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
        # Always fp32, even inside an autocast region: SSIM's variance terms (E[x^2] - mu^2) cancel
        # catastrophically in fp16 and corrupted the gradients in the first standard run.
        with torch.autocast(device_type=pred.device.type, enabled=False):
            return self._forward(pred.float(), target.float(), mask, has_mask)

    def _forward(self, pred, target, mask, has_mask):
        l1 = (pred - target).abs()
        loss_l1 = l1.mean()
        loss_ssim = 1 - ssim(pred, target) if self.w_ssim > 0 else pred.new_zeros(())
        loss_cloud = pred.new_zeros(())
        if self.w_cloud > 0 and mask is not None and has_mask is not None and has_mask.sum() > 0:
            m = mask * has_mask.view(-1, 1, 1, 1)
            denom = m.sum() * pred.shape[1]
            if denom > 0:
                loss_cloud = (l1 * m).sum() / denom
        total = self.w_l1 * loss_l1 + self.w_ssim * loss_ssim + self.w_cloud * loss_cloud
        return total, {"l1": float(loss_l1.detach()), "ssim_loss": float(loss_ssim.detach()), "cloud_l1": float(loss_cloud.detach())}


class SegmentationLoss(nn.Module):
    """w_bce * BCE-with-logits + w_dice * (1 - soft Dice) for binary cloud masks (computed in fp32).

    BCE gives well-behaved per-pixel probabilities; the Dice term counters class imbalance (most RICE-II
    pixels are clear) by scoring the overlap of the cloud region directly (Milletari et al., 2016).
    """

    def __init__(self, w_bce: float = 1.0, w_dice: float = 1.0, eps: float = 1.0):
        super().__init__()
        self.w_bce, self.w_dice, self.eps = w_bce, w_dice, eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits, target = logits.float(), target.float()
            bce = F.binary_cross_entropy_with_logits(logits, target)
            p = torch.sigmoid(logits)
            inter = (p * target).sum(dim=(1, 2, 3))
            dice = (2 * inter + self.eps) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + self.eps)
            dl = 1 - dice.mean()
            total = self.w_bce * bce + self.w_dice * dl
        return total, {"bce": float(bce.detach()), "dice_loss": float(dl.detach())}
