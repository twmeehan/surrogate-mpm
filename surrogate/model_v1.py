"""3D U-Net that predicts the implicit solve's velocity correction.

Input (B, 36, Z, Y, X), output (B, 3, Z, Y, X) in units of the target scale.
Crops are multiples of 16, so up to four halvings are exact. The output is
zeroed on components that are not unknowns of the solve (no mass, or held).
"""
import torch
import torch.nn as nn


def block(cin, cout, groups=8):
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1), nn.GroupNorm(min(groups, cout), cout), nn.SiLU(),
        nn.Conv3d(cout, cout, 3, padding=1), nn.GroupNorm(min(groups, cout), cout), nn.SiLU())


class UNet3D(nn.Module):
    def __init__(self, cin=36, cout=3, base=16, levels=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(levels)]
        self.enc = nn.ModuleList()
        c = cin
        for w in ch:
            self.enc.append(block(c, w)); c = w
        self.down = nn.ModuleList([nn.Conv3d(ch[i], ch[i], 2, stride=2) for i in range(levels - 1)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in range(levels - 1)])
        self.dec = nn.ModuleList([block(2 * ch[i], ch[i]) for i in range(levels - 1)])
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
        return self.head(h) * free


def count_params(m):
    return sum(p.numel() for p in m.parameters())
