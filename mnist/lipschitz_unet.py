"""Certified-Lipschitz variant of the small U-Net (E12, spectral-normalisation capacity experiment).

GroupNorm is not globally Lipschitz, so the certified variant replaces every GroupNorm by the identity. Every
convolution on the x-path is projected after each optimiser step so that its operator norm (as a linear map on its
actual input shape, padding and stride included) is at most c. Time enters only through biases, so the bound holds
for v(., t) at every t. The certified bound composes the per-layer norms through the U-Net graph:
  SiLU: 1.0998 (max of its derivative);  nearest x2 upsampling: 2;  concatenation of g, h: sqrt(Lg^2 + Lh^2);
  residual block: a^2 n(c1) n(c2) + n(skip)   (n(identity skip) = 1).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from unet_small import UNet

A_SILU = 1.0998


def make_lipschitz_unet(ch):
    m = UNet(ch, cin=1)
    for mod in list(m.modules()):
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.GroupNorm):
                setattr(mod, name, nn.Identity())
    return m


# (attribute path, input shape (C, H, W)) of every x-path convolution, for ch channels at 28 x 28
def conv_specs(ch):
    s = [("inp", (1, 28, 28)),
         ("d1.c1", (ch, 28, 28)), ("d1.c2", (ch, 28, 28)),
         ("down1", (ch, 28, 28)),
         ("d2.c1", (ch, 14, 14)), ("d2.c2", (2 * ch, 14, 14)), ("d2.skip", (ch, 14, 14)),
         ("down2", (2 * ch, 14, 14)),
         ("mid.c1", (2 * ch, 7, 7)), ("mid.c2", (2 * ch, 7, 7)),
         ("u2.c1", (4 * ch, 14, 14)), ("u2.c2", (2 * ch, 14, 14)), ("u2.skip", (4 * ch, 14, 14)),
         ("u1.c1", (3 * ch, 28, 28)), ("u1.c2", (ch, 28, 28)), ("u1.skip", (3 * ch, 28, 28)),
         ("out.2", (ch, 28, 28))]
    return s


def _get(m, path):
    for p in path.split("."):
        m = m[int(p)] if p.isdigit() else getattr(m, p)
    return m


class Projector:
    """Keeps every x-path conv at operator norm <= c (power iteration with persistent vectors)."""

    def __init__(self, model, ch, c, seed=0):
        self.c = c; self.specs = conv_specs(ch); self.model = model
        g = torch.Generator().manual_seed(seed)
        self.u = {p: torch.randn((1,) + shp, generator=g) for p, shp in self.specs}

    @staticmethod
    def _op(conv, x):
        return F.conv2d(x, conv.weight, None, conv.stride, conv.padding)

    def norm(self, conv, path, iters):
        x = self.u[path]
        for _ in range(iters):
            x = x / x.norm()
            y = self._op(conv, x)
            x = self._adj(conv, x, y)               # A^T A x
        self.u[path] = x.detach()
        xn = x / x.norm()
        return float(self._op(conv, xn).norm())

    @staticmethod
    def _adj(conv, x, y):
        xr = x.detach().requires_grad_(True)
        out = F.conv2d(xr, conv.weight.detach(), None, conv.stride, conv.padding)
        return torch.autograd.grad(out, xr, y.detach())[0]

    @torch.no_grad()
    def project(self, iters=1):
        norms = {}
        for p, _ in self.specs:
            conv = _get(self.model, p)
            with torch.enable_grad():
                n = self.norm(conv, p, iters)
            norms[p] = n
            if n > self.c:
                conv.weight.mul_(self.c / n)
        return norms


def certified_bound(n):
    """Global Lipschitz bound of x -> v(x, t) from per-layer operator norms n[path]."""
    a = A_SILU
    res = lambda p, skip: a * a * n[p + ".c1"] * n[p + ".c2"] + (n[p + ".skip"] if skip else 1.0)
    L0 = n["inp"]
    L1 = L0 * res("d1", False)
    L2 = L1 * n["down1"] * res("d2", True)
    Lm = L2 * n["down2"] * res("mid", False)
    Lu2 = math.sqrt((2 * Lm) ** 2 + L2 ** 2) * res("u2", True)
    Lu1 = math.sqrt((2 * Lu2) ** 2 + L1 ** 2) * res("u1", True)
    return a * n["out.2"] * Lu1


def exact_norms(model, ch, iters=200, seed=1):
    pr = Projector(model, ch, float("inf"), seed)
    with torch.enable_grad():
        return {p: pr.norm(_get(model, p), p, iters) for p, _ in pr.specs}


# ------------------------------------------------------------------ certified MLP (E12, main arm)
class LipMLP(nn.Module):
    """v(x, t) = W3 silu(W2 silu(W1 x + e1(t)) + e2(t)) + e3(t), x flattened. Time enters only through biases, so
    Lip_x v(., t) <= a^2 ||W1|| ||W2|| ||W3|| for every t (a = max SiLU slope). Same call signature as the U-Net."""

    def __init__(self, width=1024, tdim=128, d=784):
        super().__init__()
        from unet_small import temb
        self.temb, self.tdim = temb, tdim
        self.W = nn.ModuleList([nn.Linear(d, width, bias=False), nn.Linear(width, width, bias=False),
                                nn.Linear(width, d, bias=False)])
        self.T = nn.Sequential(nn.Linear(tdim, 256), nn.SiLU(), nn.Linear(256, 2 * width + d))
        self.width = width

    def forward(self, x, t):
        shp = x.shape; h = x.reshape(len(x), -1)
        e = self.T(self.temb(t, self.tdim)); w = self.width
        h = F.silu(self.W[0](h) + e[:, :w]); h = F.silu(self.W[1](h) + e[:, w:2 * w])
        return (self.W[2](h) + e[:, 2 * w:]).reshape(shp)


class MLPProjector:
    def __init__(self, model, c, seed=0):
        self.m, self.c = model, c
        g = torch.Generator().manual_seed(seed)
        self.u = [torch.randn(l.weight.shape[1], generator=g) for l in model.W]

    @torch.no_grad()
    def norms(self, iters=1):
        out = []
        for i, l in enumerate(self.m.W):
            v = self.u[i]
            for _ in range(iters):
                v = l.weight.T @ (l.weight @ v); v = v / v.norm()
            self.u[i] = v; out.append(float((l.weight @ v).norm()))
        return out

    @torch.no_grad()
    def project(self, iters=1):
        for l, n in zip(self.m.W, self.norms(iters)):
            if n > self.c:
                l.weight.mul_(self.c / n)


def mlp_cap(L):
    return (L / A_SILU ** 2) ** (1 / 3)


def mlp_certified(model):
    return A_SILU ** 2 * float(np.prod([torch.linalg.matrix_norm(l.weight.detach(), 2) for l in model.W]))
