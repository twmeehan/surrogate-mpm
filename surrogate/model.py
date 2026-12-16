"""3D U-Net that predicts the implicit solve's velocity correction.

Input (B, 36, Z, Y, X), output (B, 3, Z, Y, X) in units of the target scale.
Crops are multiples of 16, so up to four halvings are exact. The output is
zeroed on components that are not unknowns of the solve (no mass, or held).
"""
import torch
import torch.nn as nn


def block(cin, cout, groups=8, norm="group"):
    """Two 3x3x3 convolutions. norm="none" keeps the block free of per-sample
    normalisation, which would discard the input's amplitude (the correction is
    linear in b, so its size must follow the input's)."""
    nf = (lambda c: nn.GroupNorm(min(groups, c), c)) if norm == "group" else (lambda c: nn.Identity())
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1), nf(cout), nn.SiLU(),
        nn.Conv3d(cout, cout, 3, padding=1), nf(cout), nn.SiLU())


class UNet3D(nn.Module):
    def __init__(self, cin=36, cout=3, base=16, levels=4, norm="group", skip=None):
        """skip: input channels fed to the output through a learned linear 1x1
        convolution (for example the elastic solver iterates)."""
        super().__init__()
        self.skip_ch = list(skip) if skip else None
        if self.skip_ch:
            self.skip = nn.Conv3d(len(self.skip_ch), cout, 1, bias=False)
            nn.init.zeros_(self.skip.weight)
        ch = [base * 2 ** i for i in range(levels)]
        self.enc = nn.ModuleList()
        c = cin
        for w in ch:
            self.enc.append(block(c, w, norm=norm)); c = w
        self.down = nn.ModuleList([nn.Conv3d(ch[i], ch[i], 2, stride=2) for i in range(levels - 1)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in range(levels - 1)])
        self.dec = nn.ModuleList([block(2 * ch[i], ch[i], norm=norm) for i in range(levels - 1)])
        self.head = nn.Conv3d(ch[0], cout, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)   # starts as the solver's own guess (dv = 0)

    def forward(self, x, free):
        skips = []
        h = x
        for i, enc in enumerate(self.enc):
            h = enc(h)
            if i < len(self.down):
                skips.append(h)
                h = self.down[i](h)
        for i in reversed(range(len(self.dec))):
            h = self.up[i](h)
            h = self.dec[i](torch.cat([h, skips[i]], 1))
        out = self.head(h)
        if self.skip_ch:
            out = out + self.skip(x[:, self.skip_ch])
        return out * free


def count_params(m):
    return sum(p.numel() for p in m.parameters())
