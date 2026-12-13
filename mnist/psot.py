"""Principal-subspace semidiscrete OT (PSOT): entropic semidiscrete OT with cost ||P_k(x0 - y)||^2/(2d),
P_k = projector on the data's top-k PCA directions (same scale and eps as the full-space SD arm).
The coupling depends on the noise only through k linear features."""
import numpy as np


def _probs(Z, Yk, yy, g, eps, d):
    s = (g[None] + (Z @ Yk.T) / d - yy[None]) / eps
    s -= s.max(1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(1, keepdims=True)


class PSOT:
    def __init__(self, Y, k, eps=0.001, seed=0, schedule=((0.01, 300, 2e-3), (0.003, 300, 1e-3), (0.001, 600, 5e-4))):
        Y = Y.reshape(len(Y), -1).astype(np.float64)
        self.n, self.d = Y.shape
        U = np.linalg.svd(Y - Y.mean(0), full_matrices=False)[2]
        self.Uk = U[:k]
        self.Yk = Y @ self.Uk.T
        self.yy = (self.Yk ** 2).sum(1) / (2 * self.d)
        self.eps = eps
        rng = np.random.default_rng(seed)
        n = self.n
        g = np.zeros(n); m = np.zeros(n); v = np.zeros(n); t = 0
        for e, iters, lr in schedule:
            gb = np.zeros(n); nb = 0
            for it in range(iters):
                Z = rng.standard_normal((2048, k))               # P_k x0 ~ N(0, I_k) in the PCA basis
                grad = 1.0 / n - _probs(Z, self.Yk, self.yy, g, e, self.d).mean(0)
                t += 1
                m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
                step = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * it / iters)))
                g += step * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-12)
                if it >= iters // 2:
                    gb += g; nb += 1
            g = gb / nb
        self.g = g
        probs = np.zeros(n)
        for _ in range(10):
            probs += _probs(rng.standard_normal((2000, k)), self.Yk, self.yy, g, eps, self.d).sum(0)
        share = probs / probs.sum() * n
        self.max_share, self.frac_unused = float(share.max()), float((share < 0.25).mean())

    def sample(self, x0, rng):
        Z = x0.reshape(len(x0), -1).astype(np.float64) @ self.Uk.T
        p = _probs(Z, self.Yk, self.yy, self.g, self.eps, self.d)
        cdf = np.cumsum(p, 1); u = rng.random(len(p))[:, None] * cdf[:, -1:]
        return np.minimum((cdf < u).sum(1), self.n - 1)


class WienerOT(PSOT):
    """Wiener-filtered semidiscrete OT: cost sum_i w_i <u_i, x0 - y>^2 / (2d) over all principal directions u_i,
    with w_i = lambda_i / (lambda_i + tau). PSOT is the hard-threshold limit (w_i in {0, 1})."""

    def __init__(self, Y, tau, eps=0.001, seed=0, schedule=((0.01, 300, 2e-3), (0.003, 300, 1e-3), (0.001, 600, 5e-4))):
        Y = Y.reshape(len(Y), -1).astype(np.float64)
        self.n, self.d = Y.shape
        _, s, U = np.linalg.svd(Y - Y.mean(0), full_matrices=False)
        lam = s ** 2 / len(Y)
        w = lam / (lam + tau)
        keep = w > 1e-3                                   # drop directions with negligible weight
        self.w = w[keep]; self.k_eff = float(w.sum())
        self.Uk = U[keep] * np.sqrt(self.w)[:, None]     # scaled projection: x -> sqrt(w) * U x
        self.Yk = Y @ self.Uk.T
        self.yy = (self.Yk ** 2).sum(1) / (2 * self.d)
        self.eps = eps
        rng = np.random.default_rng(seed); n = self.n; k = self.Uk.shape[0]
        g = np.zeros(n); m = np.zeros(n); v = np.zeros(n); t = 0
        for e, iters, lr in schedule:
            gb = np.zeros(n); nb = 0
            for it in range(iters):
                Z = rng.standard_normal((2048, k)) * np.sqrt(self.w)[None]   # law of sqrt(w) U x0
                grad = 1.0 / n - _probs(Z, self.Yk, self.yy, g, e, self.d).mean(0)
                t += 1
                m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
                step = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * it / iters)))
                g += step * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-12)
                if it >= iters // 2:
                    gb += g; nb += 1
            g = gb / nb
        self.g = g
        probs = np.zeros(n)
        for _ in range(10):
            probs += _probs(rng.standard_normal((2000, k)) * np.sqrt(self.w)[None], self.Yk, self.yy, g, eps, self.d).sum(0)
        share = probs / probs.sum() * n
        self.max_share, self.frac_unused = float(share.max()), float((share < 0.25).mean())


def tau_for_keff(Y, keff):
    """Bisection (in log tau) for the Wiener parameter giving sum_i lambda_i/(lambda_i+tau) = keff."""
    Y = Y.reshape(len(Y), -1).astype(np.float64)
    lam = np.linalg.svd(Y - Y.mean(0), compute_uv=False) ** 2 / len(Y)
    lo, hi = -6.0, 4.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (lam / (lam + 10 ** mid)).sum() > keff:
            lo = mid
        else:
            hi = mid
    return 10 ** ((lo + hi) / 2)
