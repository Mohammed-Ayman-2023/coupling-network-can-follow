"""ReCouple (Lim et al., 2026, "Coarse-Graining Optimal Transport ...") re-implemented from the paper
(Algorithm 3 and Appendix E.2); the authors' code is not public.

ReCouple builds ONE fixed bank of (noise, image) pairs: draw N Gaussian noises; for R random directions, sort noises and
images by their projection, cut both sorted lists into blocks of B, solve the exact squared-distance assignment inside
each block, and keep the proposal (or the identity pairing) with the lowest mean cost. Training then samples pairs from
this fixed bank. ReCouple-AS adds the annealed spatial Jacobian penalty of Algorithm 5 (see `as_penalty_weight`).
Paper defaults (CIFAR-10): B = 2048, R = 32, eta = 0.25, sigma = 0.05 x RMS per-pixel data std, penalty cosine-annealed
to zero over the first 70% of updates. ReCouple+ / ++ (pooled capacity-M banks) are not implemented: their bank
construction is reported to take ~8 hours at M = 10, and the paper finds them weaker at 1-2 steps.
"""
import math
import numpy as np
from scipy.optimize import linear_sum_assignment


def build_bank(Y, B=2048, R=32, seed=0, log=print):
    """Y: (N, d) float array of images. Returns (Z, perm): noise bank Z (N, d) and perm such that image i is paired with
    noise Z[perm[i]]; plus the cost of the chosen proposal."""
    rng = np.random.default_rng(seed)
    N, d = Y.shape
    Y = np.asarray(Y, np.float32); Z = rng.standard_normal((N, d)).astype(np.float32)
    best = np.arange(N); best_cost = float(((Y - Z) ** 2).sum(1).mean()); chosen = "identity"
    for r in range(R):
        th = rng.standard_normal(d).astype(np.float32); th /= np.linalg.norm(th)
        sy, sz = np.argsort(Y @ th), np.argsort(Z @ th)
        perm = np.empty(N, np.int64)
        for b0 in range(0, N, B):
            iy, iz = sy[b0:b0 + B], sz[b0:b0 + B]
            C = (Y[iy] ** 2).sum(1)[:, None] + (Z[iz] ** 2).sum(1)[None] - 2 * Y[iy] @ Z[iz].T
            rows, cols = linear_sum_assignment(C)
            perm[iy[rows]] = iz[cols]
        cost = float(((Y - Z[perm]) ** 2).sum(1).mean())
        if cost < best_cost:
            best, best_cost, chosen = perm, cost, f"proposal {r}"
        log(f"  ReCouple proposal {r + 1}/{R}: cost {cost:.2f} (best {best_cost:.2f})")
    return Z, best, dict(cost=best_cost, identity_cost=float(((Y - Z) ** 2).sum(1).mean()), chosen=chosen, B=B, R=R)


def as_penalty_weight(step, total, lam0, frac=0.7):
    """Algorithm 5: lambda_j = lam0/2 (1 + cos(pi j / J_AS)) for j < J_AS = frac * total, else 0."""
    jas = max(2, round(frac * total))
    return 0.5 * lam0 * (1 + math.cos(math.pi * step / jas)) if step < jas else 0.0
