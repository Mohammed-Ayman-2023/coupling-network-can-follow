"""Appendix table 'clustered floor' on MNIST: the lower bound on one-step W2 that every one-step map with Lipschitz
constant L_f obeys under ANY coupling, from single-linkage clusters of the 5,000 training images at threshold Delta
(best radius r on a grid), with the output-spread term. Prints the LaTeX rows of the appendix table.

    python analysis/clustered_floor.py            # needs data/mnist.npz; about 20 s
"""
import os, sys
import numpy as np
from scipy.stats import norm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mnist"))
import pilot_memorization as pm  # noqa: E402

Y = pm.subsets("data/mnist.npz", 5000)[0].astype(np.float64); N, d = Y.shape
sq = (Y ** 2).sum(1); Dm = np.sqrt(np.clip(sq[:, None] + sq[None] - 2 * Y @ Y.T, 0, None)); np.fill_diagonal(Dm, 0)
D0 = Dm[np.triu_indices(N, 1)].min(); trS = ((Y - Y.mean(0)) ** 2).sum(1).mean()
mst = minimum_spanning_tree(csr_matrix(np.triu(Dm))).tocoo()


def masses(Delta):
    if Delta <= D0 + 1e-9:
        return np.full(N, 1 / N)
    keep = mst.data < Delta
    G = csr_matrix((mst.data[keep], (mst.row[keep], mst.col[keep])), shape=(N, N))
    return np.bincount(connected_components(G, directed=False)[1]) / N


psi = lambda p, s: norm.cdf(norm.ppf(p) + s) - p


def floor_S(m, s):
    pt = np.minimum(psi(m / 2, s), psi(0.5, s)); tot = pt.sum(); mx = pt.max(); o = np.argsort(-pt / m)
    cw = np.cumsum(m[o]); cv = np.cumsum(pt[o])

    def K(B):
        i = np.searchsorted(cw, B)
        if i >= len(cw):
            return cv[-1]
        return (cv[i - 1] if i else 0) + (B - (cw[i - 1] if i else 0)) * pt[o][i] / m[o][i]
    T = lambda S: tot - K(2 * S) - mx
    if T(0) <= 0:
        return 0.0
    lo, hi = 0.0, T(0)
    for _ in range(100):
        mid = (lo + hi) / 2
        if mid >= T(mid):
            hi = mid
        else:
            lo = mid
    return hi


def best(Delta, L, m):
    return max((r * np.sqrt(floor_S(m, (Delta - 2 * r) / (2 * L))), r) for r in np.linspace(0.02, 0.98, 49) * Delta / 2)


Ls = [1, 2.5, 5, 10, 14, 25, 50, 138]
print(f"Delta_0 = {D0:.2f}; sqrt(tr Sigma) = {np.sqrt(trS):.2f}")
print("Delta (clusters) & " + " & ".join(f"L_f={L:g}" for L in Ls))
for De in (2.36, 4, 6, 8, 10, 12):
    m = masses(De); vals = [best(De, L, m)[0] for L in Ls]
    lab = "single images" if De <= D0 + 1e-9 else f"${De:g}$ (${len(m):,}$)".replace(",", "{,}")
    print(lab + " & " + " & ".join(f"${v:.2f}$" for v in vals) + "\\\\")
print("spread term & " + " & ".join(f"${max(0.0, np.sqrt(trS) - L * np.sqrt(d)):.2f}$" for L in Ls) + "\\\\")
