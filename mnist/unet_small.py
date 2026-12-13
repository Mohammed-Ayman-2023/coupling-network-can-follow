"""A small U-Net velocity model (PyTorch, CPU) for 16x16 or 32x32 images."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def temb(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    a = t[:, None] * 1000.0 * freqs[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Res(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin); self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(8, cout); self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, te):
        h = self.c1(F.silu(self.n1(x))) + self.t(te)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Two resolution levels + bottleneck; ch -> 2ch -> 2ch."""
    def __init__(self, ch=64, cin=3, tdim=128):
        super().__init__()
        self.tdim = tdim
        self.tm = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv2d(cin, ch, 3, padding=1)
        self.d1 = Res(ch, ch, tdim); self.down1 = nn.Conv2d(ch, ch, 3, stride=2, padding=1)
        self.d2 = Res(ch, 2 * ch, tdim); self.down2 = nn.Conv2d(2 * ch, 2 * ch, 3, stride=2, padding=1)
        self.mid = Res(2 * ch, 2 * ch, tdim)
        self.up2 = nn.Upsample(scale_factor=2); self.u2 = Res(4 * ch, 2 * ch, tdim)
        self.up1 = nn.Upsample(scale_factor=2); self.u1 = Res(3 * ch, ch, tdim)
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, cin, 3, padding=1))

    def forward(self, x, t):
        te = self.tm(temb(t, self.tdim))
        h0 = self.inp(x)
        h1 = self.d1(h0, te)
        h2 = self.d2(self.down1(h1), te)
        m = self.mid(self.down2(h2), te)
        u = self.u2(torch.cat([self.up2(m), h2], 1), te)
        u = self.u1(torch.cat([self.up1(u), h1], 1), te)
        return self.out(u)
