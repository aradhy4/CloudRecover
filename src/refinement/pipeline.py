"""CloudRecover: mask-guided, uncertainty-aware two-stage reconstruction (RICE-II, RGB).

Stage 1   p      = sigmoid(SegUNet(cloudy))                       cloud probability
          mu, s1 = MC-Dropout mean / std of ReconUNet(cloudy)     initial reconstruction + uncertainty
          init   = p * mu + (1 - p) * cloudy                      soft mask guidance (clear pixels kept)
Stage 2   inp    = [init, cloudy, p, u]   (u = scaled mean-channel s1, omitted in the 'nounc' variant)
          ref    = RefineUNet(inp) = init + correction           residual refinement
          final  = p * ref + (1 - p) * cloudy                     final soft blending
Uncertainty is recomputed after refinement: MC Dropout over RefineUNet gives s2, and since the blended
initial estimate has std p * s1, final std = p * sqrt(s2^2 + (p * s1)^2) (independence assumption).
Final output: the configuration (stage-1 blend, or refinement with / without the uncertainty input) is selected on
VALIDATION MAE by scripts/evaluate_pipeline.py and stored as "final_stage" in reliability_calibration.json;
for the stage-1 choice, final = init and final std = p * s1.
The components are standard techniques (U-Net, MC Dropout, soft masking, residual refinement); the
contribution is their combination and evaluation, not a new method.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.inference.reconstruct import load_recon_model, reconstruct
from src.models.unet import UNet
from src.uncertainty.mc_dropout import mc_predict


def soft_blend(cloudy: torch.Tensor, recon: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
    """prob: (..., 1, H, W) or broadcastable; 1 = cloud -> take recon, 0 = clear -> keep cloudy."""
    return prob * recon + (1 - prob) * cloudy


def unc_input(std: torch.Tensor, unc_scale: float) -> torch.Tensor:
    """(N, 3, H, W) per-channel std -> (N, 1, H, W) in [0, 1]."""
    return (std.mean(1, keepdim=True) * unc_scale).clamp(0, 1)


def refine_input(init, cloudy, prob, std=None, unc_scale: float = 1.0, use_unc: bool = True) -> torch.Tensor:
    parts = [init, cloudy, prob]
    if use_unc:
        parts.append(unc_input(std, unc_scale))
    return torch.cat(parts, 1)


def build_refiner(use_unc: bool = True, base: int = 32, dropout: float = 0.1) -> UNet:
    return UNet(in_ch=8 if use_unc else 7, out_ch=3, base=base, depth=4, dropout=dropout, out_act="residual")


class CloudRecover:
    """End-to-end inference used by evaluation and the GUI (one code path)."""

    def __init__(self, recon_ckpt: Path, seg_ckpt: Path, refine_ckpt: Path | None, device, T: int = 20,
                 unc_scale: float = 1.0, use_unc: bool = True, final_stage: str = "refined"):
        """final_stage: "stage1" (final = soft-blended MC mean) or "refined" (final = blended refiner output)."""
        if final_stage not in ("stage1", "refined"):
            raise ValueError(final_stage)
        self.device, self.T, self.unc_scale, self.use_unc = device, T, unc_scale, use_unc
        self.final_stage = final_stage
        self.recon, _ = load_recon_model(recon_ckpt, device)
        s = torch.load(seg_ckpt, map_location=device, weights_only=False)
        self.seg = UNet(**s["model_config"]).to(device).eval(); self.seg.load_state_dict(s["model"])
        self.refiner = None
        if refine_ckpt is not None and Path(refine_ckpt).exists():
            r = torch.load(refine_ckpt, map_location=device, weights_only=False)
            self.refiner = UNet(**r["model_config"]).to(device).eval(); self.refiner.load_state_dict(r["model"])
            self.use_unc = r["model_config"]["in_ch"] == 8
            self.unc_scale = r["meta"].get("unc_scale", unc_scale)

    @torch.no_grad()
    def run(self, cloudy: torch.Tensor, seed: int = 0) -> dict:
        """cloudy: (3, H, W) in [0, 1]. Returns numpy arrays (C, H, W) / (H, W)."""
        x = cloudy[None].to(self.device, torch.float32)
        prob = torch.sigmoid(self.seg.eval()(_pad(x)).float())[..., : x.shape[-2], : x.shape[-1]]
        det = reconstruct(self.recon, x)
        mu, s1 = mc_predict(self.recon, x, passes=self.T, seed=seed)
        init = soft_blend(x, mu, prob)
        out = {"prob": prob[0, 0], "det": det[0], "det_blend": soft_blend(x, det, prob)[0], "mc_mean": mu[0],
               "mc_std": s1[0], "init": init[0]}
        if self.refiner is not None and self.final_stage == "refined":
            inp = refine_input(init, x, prob, s1, self.unc_scale, self.use_unc)
            ref, s2 = mc_predict(self.refiner, inp, passes=self.T, seed=seed + 1)
            ref_det = reconstruct(self.refiner, inp)
            out.update(refined=ref_det[0], final=soft_blend(x, ref_det, prob)[0], refined_mc=ref[0],
                       final_std=(prob * torch.sqrt(s2 ** 2 + (prob * s1) ** 2))[0])
        else:   # stage-1 configuration (selected on validation) or no refiner: the refiner is not run
            out.update(final=init[0], final_std=(prob * s1)[0])
        return {k: v.float().cpu().numpy() for k, v in out.items()}


def _pad(x: torch.Tensor, multiple: int = 16) -> torch.Tensor:
    import torch.nn.functional as F
    ph, pw = (-x.shape[-2]) % multiple, (-x.shape[-1]) % multiple
    return F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x


def load_stage1(path: Path) -> dict:
    z = np.load(path)
    return {k: z[k].astype(np.float32) for k in z.files if k != "source"}
