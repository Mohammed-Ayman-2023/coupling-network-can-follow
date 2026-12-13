"""Universal ceiling on one-step faithfulness from Gaussian isoperimetry (Theorem: isoperimetric ceiling).
Any marginal-preserving hard coupling of N(0, I_d) (any d, any partition, any embedding) to N images, learned by a
G-Lipschitz one-step map: noises that are delta-faithful to images in different single-linkage clusters (threshold
Delta0) are at least s = (Delta0 - 2 delta)/G apart, so the s/2-neighbourhoods of the clusters' faithful sets are
disjoint. With h(a) = Phi(Phi^-1(a) + s/2) (concave), sum_c h(a_c) <= 1 and a_c <= m_c; the maximum of sum a_c is
bounded by the fractional knapsack with weights h(m)/m, solved by filling the largest clusters first. We report the ceiling for MNIST/CIFAR subsets.
"""
import json, os, sys
import numpy as np
from scipy.stats import norm
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, os.path.dirname(__file__))
import cfg  # noqa: E402
import pilot_memorization as pm  # noqa


def ceiling(masses, s):
    h = lambda a: norm.cdf(norm.ppf(np.clip(a, 1e-300, 1)) + s / 2)
    m = np.sort(masses)[::-1]; budget = 1.0; tot = 0.0
    for mc in m:
        cost = h(mc)
        if cost <= budget:
            budget -= cost; tot += mc
        else:  # fractional-knapsack relaxation (valid upper bound): h(a) >= a h(m)/m on [0, m]
            tot += budget * mc / cost; break
    return min(tot, 1.0)


def run(Y, name, Gs=(2.5, 5, 10, 20)):
    Y = Y.astype(np.float64); N = len(Y); sq = (Y ** 2).sum(1)
    Dm = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * Y @ Y.T, 0)); np.fill_diagonal(Dm, np.inf)
    gap = float(np.median(Dm.min(1))); out = dict(N=N, median_nn=gap, rows=[])
    for frac in (0.125, 0.25):
        delta = frac * gap
        for D0 in np.quantile(Dm.min(1), [0.05, 0.25, 0.5, 0.75]):
            ncomp, lab = connected_components(Dm < D0, directed=False)
            masses = np.bincount(lab) / N
            for G in Gs:
                s = max(D0 - 2 * delta, 0) / G
                out["rows"].append(dict(delta_frac=frac, Delta0=float(D0), clusters=int(ncomp), largest=float(masses.max()),
                                        G=G, s=s, ceiling=ceiling(masses, s)))
    best = {}
    for r in out["rows"]:
        key = (r["delta_frac"], r["G"]); best[key] = min(best.get(key, 1.0), r["ceiling"])
    out["best"] = {f"delta={k[0]}gap,G={k[1]}": v for k, v in best.items()}
    print(name, json.dumps(out["best"], indent=0)); return out


if __name__ == "__main__":
    res = {f"{cfg.NAME}_5000": run(pm.subsets(cfg.DATA, 5000)[0], f"{cfg.NAME}_5000")}
    Yall = pm.subsets(cfg.DATA, 5000)[0]
    res[f"{cfg.NAME}_500"] = run(Yall[:500], f"{cfg.NAME}_500")
    json.dump(res, open(os.path.join(cfg.RES, "isoperimetric_ceiling.json"), "w"), indent=1)
