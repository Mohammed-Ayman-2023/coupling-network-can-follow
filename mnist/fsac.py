"""F-SAC: filtered, Bures-normalized, globally matched self-aligned coupling.

Matching features live in the data's top-k principal subspace (hard filter, as in PSOT):
    z(x0)  = U_k x0                       (noise coefficients, N(0, I_k))
    p(x0)  = U_k (x1_hat(x0) - mean)      (the model's one-step prediction, in the same coordinates)
    h_raw  = (1 - beta) * z(x0) + beta * p(x0)
    h      = S^{-1/2} (h_raw - m)          (Gaussian-OT / Bures map from N(m, S) to N(0, I_k): the matching features
                                           always have the law of PSOT's noise coefficients, which undoes the
                                           concentration of posterior-mean predictions and keeps the dual well-conditioned)
Pairing: entropic semidiscrete OT between the law of h(x0) and the n training images (coefficients y_k), cost
||h - y_k||^2 / (2d), eps = 1e-3, potentials refitted on a cached pool of h-values (warm-started).
beta = 0 is exactly PSOT; beta = 1 is Bures-whitened global SAM."""
import numpy as np


def sqrtm_psd(S):
    w, V = np.linalg.eigh((S + S.T) / 2)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def bures_map(Sp, Sd, reg=1e-4):
    Sp = Sp + reg * np.eye(len(Sp))
    r = sqrtm_psd(Sp)
    w, V = np.linalg.eigh(Sp)
    r_inv = (V / np.sqrt(np.clip(w, reg, None))) @ V.T
    return r_inv @ sqrtm_psd(r @ Sd @ r) @ r_inv


def probs(H, Yk, yy, g, eps, d):
    s = (g[None] + (H @ Yk.T) / d - yy[None]) / eps
    s -= s.max(1, keepdims=True); p = np.exp(s)
    return p / p.sum(1, keepdims=True)


class FSAC:
    def __init__(self, Y, k, eps=1e-3, seed=0):
        Y = Y.reshape(len(Y), -1).astype(np.float64)
        self.n, self.d = Y.shape
        self.mean = Y.mean(0)
        _, s, U = np.linalg.svd(Y - self.mean, full_matrices=False)
        self.Uk = U[:k]
        self.Yk = (Y - self.mean) @ self.Uk.T                     # centred data coefficients
        self.std = self.Yk.std(0)
        self.Sd = np.cov(self.Yk, rowvar=False); self.md = self.Yk.mean(0)
        self.yy = (self.Yk ** 2).sum(1) / (2 * self.d)
        self.eps, self.k = eps, k
        self.g = np.zeros(self.n); self.A = np.eye(k); self.mp = np.zeros(k)
        self.rng = np.random.default_rng(seed)
        self.log = []

    def raw(self, x0, x1hat, beta):
        z = x0.reshape(len(x0), -1).astype(np.float64) @ self.Uk.T
        if beta == 0 or x1hat is None:
            return z
        p = (x1hat.reshape(len(x1hat), -1).astype(np.float64) - self.mean) @ self.Uk.T
        return (1 - beta) * z + beta * p

    def features(self, x0, x1hat, beta):
        h = self.raw(x0, x1hat, beta)
        if beta == 0 or x1hat is None:
            return h
        return (h - self.mp[None]) @ self.A.T

    def refit(self, x0_pool, x1hat_pool, beta, iters=400, lr=1e-3, update_bures=True):
        if x1hat_pool is not None and beta > 0 and update_bures:
            hr = self.raw(x0_pool, x1hat_pool, beta)
            self.mp = hr.mean(0)
            S = np.cov(hr, rowvar=False) + 1e-6 * np.eye(self.k)
            w, V = np.linalg.eigh(S)
            self.A = (V / np.sqrt(np.clip(w, 1e-8, None))) @ V.T     # S^{-1/2}: Gaussian-OT map to N(0, I)
        H = self.features(x0_pool, x1hat_pool, beta)
        # scores are computed per minibatch (H @ Yk^T for the whole pool would need len(H) x N memory)
        hd = lambda r: H[r] @ self.Yk.T / self.d
        n = self.n; g = self.g.copy(); m = np.zeros(n); v = np.zeros(n); gb = np.zeros(n); nb = 0
        for it in range(iters):
            rows = self.rng.integers(0, len(H), 2048)
            s = (g[None] + hd(rows) - self.yy[None]) / self.eps
            s -= s.max(1, keepdims=True); pp = np.exp(s); pp /= pp.sum(1, keepdims=True)
            grad = 1.0 / n - pp.mean(0)
            m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
            st = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * it / iters)))
            g += st * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v / (1 - 0.999 ** (it + 1))) + 1e-12)
            if it >= iters // 2:
                gb += g; nb += 1
        self.g = gb / nb
        tot = np.zeros(n)
        for i in range(0, len(H), 4096):
            s = (self.g[None] + hd(np.arange(i, min(i + 4096, len(H)))) - self.yy[None]) / self.eps
            s -= s.max(1, keepdims=True); pp = np.exp(s); pp /= pp.sum(1, keepdims=True); tot += pp.sum(0)
        pm_ = tot / len(H); share = pm_ * n
        rec = dict(beta=float(beta), max_share=float(share.max()), below_quarter=float((share < 0.25).mean()),
                   tv=float(0.5 * np.abs(pm_ - 1 / n).sum()))
        self.log.append(rec)
        return rec

    def sample(self, x0, x1hat, beta, rng):
        p = probs(self.features(x0, x1hat, beta), self.Yk, self.yy, self.g, self.eps, self.d)
        cdf = np.cumsum(p, 1); u = rng.random(len(p))[:, None] * cdf[:, -1:]
        return np.minimum((cdf < u).sum(1), self.n - 1)


def init_fit(f, x0_pool):
    """Annealed initial fit at beta = 0 (identical feature law to PSOT)."""
    eps0 = f.eps
    for e, it, lr in [(0.01, 300, 2e-3), (0.003, 300, 1e-3), (0.001, 600, 5e-4)]:
        f.eps = e
        rec = f.refit(x0_pool, None, 0.0, iters=it, lr=lr)
    f.eps = eps0
    return rec


def beta_at(s, warmup, steps, beta_max):
    if s < warmup:
        return 0.0
    return float(beta_max * min(1.0, (s - warmup) / max(1, 0.6 * steps - warmup)))
