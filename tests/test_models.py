"""Model shapes, residual start, loss properties and exact checkpoint resume (mechanics only: random
tensors exercise the code paths; they are never used as training data for any reported result)."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.models.unet import ConvAutoencoder, UNet, build_model, count_parameters
from src.training.losses import ReconstructionLoss, ssim
from src.training.trainer import Trainer


def test_shapes_and_ranges():
    x = torch.rand(2, 3, 64, 64)
    for m in (UNet(base=8), UNet(base=8, out_act="sigmoid"), ConvAutoencoder(base=8)):
        m.eval()
        assert m(x).shape == (2, 3, 64, 64)
    seg = UNet(in_ch=3, out_ch=1, base=8, out_act="none").eval()
    assert seg(x).shape == (2, 1, 64, 64)
    assert 0 <= ConvAutoencoder(base=8).eval()(x).min() and ConvAutoencoder(base=8).eval()(x).max() <= 1
    assert count_parameters(UNet(base=32)) > count_parameters(UNet(base=16))
    assert build_model("unet", base=8).config["base"] == 8


def test_residual_unet_starts_as_identity_and_extra_inputs():
    x = torch.rand(2, 5, 32, 32)                     # e.g. RGB + cloud prob + uncertainty
    m = UNet(in_ch=5, out_ch=3, base=8).eval()
    assert torch.allclose(m(x), x[:, :3])


def test_dropout_layers_present_for_mc_dropout():
    m = UNet(base=8, dropout=0.2)
    drops = [l for l in m.modules() if isinstance(l, torch.nn.Dropout2d)]
    assert len(drops) == 5                           # bottleneck + 4 decoder blocks
    m.train()
    x = torch.rand(1, 3, 32, 32)
    torch.nn.init.normal_(m.head.weight)             # non-zero head so dropout changes the output
    assert not torch.allclose(m(x), m(x))


def test_loss_properties():
    y = torch.rand(2, 3, 32, 32)
    assert torch.isclose(ssim(y, y), torch.tensor(1.0), atol=1e-5)
    lf = ReconstructionLoss(1.0, 0.2, 1.0)
    l0, _ = lf(y, y, torch.ones(2, 1, 32, 32), torch.ones(2))
    assert float(l0) < 1e-5
    p = y + 0.1
    mask = torch.zeros(2, 1, 32, 32); mask[:, :, :16] = 1
    _, parts = lf(p, y, mask, torch.tensor([1.0, 0.0]))
    assert np.isclose(parts["l1"], 0.1, atol=1e-5) and np.isclose(parts["cloud_l1"], 0.1, atol=1e-5)
    _, parts = lf(p, y, mask, torch.zeros(2))       # no real mask -> no cloud term
    assert parts["cloud_l1"] == 0


class _Toy(Dataset):
    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.x = torch.rand(8, 3, 16, 16, generator=g)

    def __len__(self):
        return 8

    def __getitem__(self, i):
        return {"cloudy": self.x[i], "clear": self.x[i].flip(-1)}


def _step(model, b, device):
    loss = (model(b["cloudy"]) - b["clear"]).abs().mean()
    return loss, {}


def _val(model, loader, device):
    return {"val_mae": float(sum((model(b["cloudy"]) - b["clear"]).abs().mean() for b in loader))}


def _trainer(tmp, epochs):
    torch.manual_seed(0)
    m = UNet(base=4, depth=2, dropout=0.0)
    return Trainer(m, _step, _val, tmp, torch.device("cpu"), epochs=epochs, warmup_epochs=1, patience=99, amp=False)


def test_resume_is_exact(tmp_path):
    dl = lambda: DataLoader(_Toy(), batch_size=4, shuffle=False)  # noqa: E731
    a = _trainer(tmp_path / "a", 3); a.fit(dl(), dl())
    b = _trainer(tmp_path / "b", 3); b.epochs = 2; b.fit(dl(), dl())
    c = _trainer(tmp_path / "b", 3); assert c.resume(); assert c.epoch == 2
    c.fit(dl(), dl())
    for k, v in a.model.state_dict().items():
        assert torch.allclose(v.float(), c.model.state_dict()[k].float()), k
    assert (tmp_path / "a" / "best.pt").exists() and (tmp_path / "a" / "history.csv").exists()
    assert len(c.history) == 3


def test_loss_is_fp32_under_autocast():
    """Regression: SSIM inside fp16 autocast corrupted gradients in the first standard run."""
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA autocast")
    g = torch.Generator().manual_seed(0)
    y = torch.rand(2, 3, 64, 64, generator=g).cuda() * 0.1 + 0.05     # dark, low-variance like real scenes
    p = (y + 0.01 * torch.randn(y.shape, generator=g).cuda()).requires_grad_(True)
    lf = ReconstructionLoss(1.0, 0.2, 0.0)
    ref, _ = lf(p, y)
    gref = torch.autograd.grad(ref, p)[0]
    with torch.autocast("cuda", dtype=torch.float16):
        amp, _ = lf(p, y)
    gamp = torch.autograd.grad(amp, p)[0]
    assert amp.dtype == torch.float32
    assert torch.allclose(ref, amp) and torch.allclose(gref, gamp, rtol=1e-4, atol=1e-8)


def test_resume_is_exact_with_ema(tmp_path):
    dl = lambda: DataLoader(_Toy(), batch_size=4, shuffle=False)  # noqa: E731

    def tr(d, epochs):
        torch.manual_seed(0)
        return Trainer(UNet(base=4, depth=2, dropout=0.0), _step, _val, d, torch.device("cpu"), epochs=epochs,
                       warmup_epochs=1, patience=99, amp=False, ema_decay=0.9)
    a = tr(tmp_path / "a", 3); a.fit(dl(), dl())
    b = tr(tmp_path / "b", 3); b.epochs = 2; b.fit(dl(), dl())
    c = tr(tmp_path / "b", 3); assert c.resume(); c.fit(dl(), dl())
    for k, v in a.eval_model.state_dict().items():
        assert torch.allclose(v.float(), c.eval_model.state_dict()[k].float()), k
    # the checkpoint's "model" entry holds the EMA weights used for evaluation
    s = torch.load(tmp_path / "a" / "latest.pt", weights_only=False)
    assert all(torch.equal(s["model"][k], v) for k, v in a.eval_model.state_dict().items())
    assert not all(torch.equal(s["model"][k], v) for k, v in a.model.state_dict().items())
