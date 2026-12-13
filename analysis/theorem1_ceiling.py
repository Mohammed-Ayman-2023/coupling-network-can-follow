"""Theorem 1 (isoperimetric ceiling) on MNIST: the largest share of Gaussian noise that ANY one-step map with Lipschitz
constant L_f can send within delta of its assigned image, under ANY coupling of N(0, I) to the 5,000 training images.
Images are grouped into single-linkage clusters at threshold Delta; noises faithful to different clusters are at least
s = (Delta - 2 delta) / L_f apart, and Gaussian isoperimetry turns that separation into the ceiling (fractional knapsack,
mnist/isoperimetric_ceiling.py). delta = a quarter of the median nearest-neighbour distance between training images.

    python analysis/theorem1_ceiling.py            # needs data/mnist.npz (docs/REPRODUCE.md)
"""
import os, sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mnist"))
import pilot_memorization as pm  # noqa: E402
from isoperimetric_ceiling import ceiling  # noqa: E402

Y = pm.subsets("data/mnist.npz", 5000)[0].astype(np.float64); N = len(Y)
sq = (Y ** 2).sum(1); Dm = np.sqrt(np.clip(sq[:, None] + sq[None] - 2 * Y @ Y.T, 0, None)); np.fill_diagonal(Dm, np.inf)
nn = Dm.min(1); delta = 0.25 * np.median(nn); Delta0 = nn.min()
print(f"N = {N}; delta = {delta:.3f}; smallest image distance Delta_0 = {Delta0:.2f} (single images are vacuous when Delta_0 < 2 delta)")
np.fill_diagonal(Dm, 0); mst = minimum_spanning_tree(csr_matrix(np.triu(Dm))).tocoo()
for Delta in (8.0, 10.0):
    keep = mst.data < Delta
    lab = connected_components(csr_matrix((mst.data[keep], (mst.row[keep], mst.col[keep])), shape=(N, N)), directed=False)[1]
    m = np.bincount(lab) / N
    caps = {L: ceiling(m, max(Delta - 2 * delta, 0) / L) for L in (2.5, 5, 10, 20)}
    print(f"Delta = {Delta:g}: {len(m)} clusters, largest {100 * m.max():.1f}% of the mass; ceiling on the faithful share: "
          + ", ".join(f"L_f = {L:g}: {100 * c:.1f}%" for L, c in caps.items()))
