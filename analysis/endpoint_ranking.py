"""How well the realizable one-step risk e0 + V0 ranks trained MNIST U-Nets by one-step FD (paper: rho = 1.00 over the
nine configurations, 0.52 for V0 alone; 0.98 over the individual networks), with leave-one-out and a seed bootstrap.

    python analysis/endpoint_ranking.py [paper_results/mnist/checks/e11_network.json]
"""
import json, re, sys
import numpy as np
from scipy.stats import spearmanr

E = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "paper_results/mnist/checks/e11_network.json"))
CFG = [("IND", "Independent", r"^IND_seed\d+$"), ("SD_eps0.001", "SD (16 ch, 10k)", r"^SD_seed\d+$"),
       ("SD_eps0.001", "SD 32 ch", r"^SD_ch32_seed\d+$"), ("SD_eps0.001", "SD 16k steps", r"^SD_cm16k_seed\d+$"),
       ("SD_eps0.001", "SD 8 ch", r"^SD_ch8_seed\d+$"), ("SD_eps0.01", "SD eps 1e-2", r"^SD_eps0.01_seed\d+$"),
       ("SD_eps0.1", "SD eps 1e-1", r"^SD_eps0.1_seed\d+$"), ("PSOT_k16", "PSOT_16", r"^PSOT_k16_seed\d+$"),
       ("FSAC_k16_beta0", "F-SAC_16, beta 0", r"^FSAC_k16_w2000_r2000_b0_seed\d+$")]
rows = []
for key, lab, pat in CFG:
    rec = E[key]; V0 = rec["V0"]
    for n, r in rec["networks"].items():
        if re.match(pat, n) and r.get("fd1") is not None and "e0" in r:
            rows.append((lab, n, r["e0"] + V0, V0, r["fd1"]))
labs = [c[1] for c in CFG]


def means(rs):
    return np.array([[np.mean([r[k] for r in rs if r[0] == l]) for k in (2, 3, 4)] for l in labs if any(r[0] == l for r in rs)])


M = means(rows)
print(f"{'configuration':20s} {'n':>2s} {'e0+V0':>7s} {'V0':>6s} {'FD1':>6s}")
for l, m in zip(labs, M):
    print(f"{l:20s} {sum(r[0] == l for r in rows):2d} {m[0]:7.3f} {m[1]:6.3f} {m[2]:6.0f}")
print(f"\nconfiguration means (n = {len(M)}): rho(e0+V0, FD1) = {spearmanr(M[:, 0], M[:, 2])[0]:.2f}; rho(V0, FD1) = {spearmanr(M[:, 1], M[:, 2])[0]:.2f}")
A = np.array([[r[2], r[3], r[4]] for r in rows]); rn = spearmanr(A[:, 0], A[:, 2])
print(f"networks (n = {len(A)}): rho(e0+V0, FD1) = {rn[0]:.2f} (p = {rn[1]:.1e}); rho(V0, FD1) = {spearmanr(A[:, 1], A[:, 2])[0]:.2f}")
loo = [spearmanr(np.delete(M[:, 0], i), np.delete(M[:, 2], i))[0] for i in range(len(M))]
rng = np.random.default_rng(0); B = []
for _ in range(5000):
    rs = []
    for l in labs:
        sub = [r for r in rows if r[0] == l]; rs += [sub[i] for i in rng.integers(0, len(sub), len(sub))]
    Mb = means(rs); B.append(spearmanr(Mb[:, 0], Mb[:, 2])[0])
B = np.array(B)
print(f"leave-one-configuration-out rho: min {min(loo):.2f}; seed bootstrap: 95% interval [{np.percentile(B, 2.5):.3f}, "
      f"{np.percentile(B, 97.5):.3f}], share with rho = 1: {(B > 0.9999).mean():.2f}")
