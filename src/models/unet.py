"""U-Net (Ronneberger et al., 2015) and a convolutional autoencoder, both built from scratch.

No pretrained weights are used anywhere; weights use PyTorch's default (Kaiming-uniform) init.
Dropout2d layers sit in the bottleneck and every decoder block so the same network can be used
for Monte Carlo Dropout (Gal & Ghahramani, 2016) in Phase 9: dropout stays active while BatchNorm
is put in eval mode (see src/uncertainty).
"""
from __future__ import annotations

import torch
from torch import nn


class DoubleConv(nn.Sequential):
    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                  nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        super().__init__(*layers)


class UNet(nn.Module):
    """Encoder-decoder with skip connections.

    in_ch: input channels (3 = RGB; more when a cloud mask / uncertainty map is concatenated).
    out_ch: output channels.
    out_act: "residual" = first out_ch input channels + learned correction (long skip as in DSen2-CR,
             Meraner et al., 2020; the head starts at zero, so training starts from the identity mapping and
             clear pixels are preserved by default); "sigmoid" = direct image in [0, 1];
             "none" = logits (segmentation).
    """

    def __init__(self, in_ch: int = 3, out_ch: int = 3, base: int = 32, depth: int = 4,
                 dropout: float = 0.1, out_act: str = "residual"):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([DoubleConv(in_ch, ch[0])] + [DoubleConv(ch[i], ch[i + 1]) for i in range(depth - 1)])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(ch[depth - 1], ch[depth], dropout)
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([DoubleConv(2 * ch[i], ch[i], dropout) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], out_ch, 1)
        if out_act == "residual":
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.out_act = out_act
        self.config = dict(in_ch=in_ch, out_ch=out_ch, base=base, depth=depth, dropout=dropout, out_act=out_act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = x
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else self.pool(x))
            skips.append(x)
        x = self.bottleneck(self.pool(x))
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], dim=1))
        y = self.head(x)
        if self.out_act == "residual":
            return inp[:, :y.shape[1]] + y
        return torch.sigmoid(y) if self.out_act == "sigmoid" else y


class ConvAutoencoder(nn.Module):
    """Plain encoder-decoder without skip connections (baseline that must squeeze all detail through
    the bottleneck; isolates the benefit of the U-Net skips)."""

    def __init__(self, in_ch: int = 3, out_ch: int = 3, base: int = 32, depth: int = 4, dropout: float = 0.1):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        enc = [nn.Sequential(nn.Conv2d(in_ch, ch[0], 3, padding=1, bias=False), nn.BatchNorm2d(ch[0]), nn.ReLU(inplace=True))]
        for i in range(depth):
            enc.append(nn.Sequential(nn.Conv2d(ch[i], ch[i + 1], 4, stride=2, padding=1, bias=False),
                                     nn.BatchNorm2d(ch[i + 1]), nn.ReLU(inplace=True),
                                     nn.Conv2d(ch[i + 1], ch[i + 1], 3, padding=1, bias=False),
                                     nn.BatchNorm2d(ch[i + 1]), nn.ReLU(inplace=True)))
        self.encoder = nn.Sequential(*enc)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        dec = []
        for i in reversed(range(depth)):
            dec.append(nn.Sequential(nn.ConvTranspose2d(ch[i + 1], ch[i], 4, stride=2, padding=1, bias=False),
                                     nn.BatchNorm2d(ch[i]), nn.ReLU(inplace=True),
                                     nn.Conv2d(ch[i], ch[i], 3, padding=1, bias=False), nn.BatchNorm2d(ch[i]),
                                     nn.ReLU(inplace=True)))
        self.decoder = nn.Sequential(*dec)
        self.head = nn.Conv2d(ch[0], out_ch, 1)
        self.config = dict(in_ch=in_ch, out_ch=out_ch, base=base, depth=depth, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.head(self.decoder(self.drop(self.encoder(x)))))


def build_model(name: str, **kw) -> nn.Module:
    if name == "unet":
        return UNet(**kw)
    if name == "autoencoder":
        kw.pop("out_act", None)
        return ConvAutoencoder(**kw)
    raise KeyError(name)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
