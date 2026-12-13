"""Numerical checks of the couplings on MNIST (N = 5,000).
(1) Pool-size sweep: F-SAC_16 coupling at beta = 0.5 rebuilt with the final EMA model of FSAC_k16_seed0, potentials
    fitted on pools of n_p in {8192, 32768, 65536, 131072, 262144} noises (same optimizer as training), balance measured
    on the SAME 65,536 held-out fresh noises: TV to uniform, split-half TV noise floor, max / 99th-pct / min share.
(2) Entropic vs hard assignment at eps = 1e-3: mean max-probability, share with p_max > 0.9, mean entropy (nats), and
    E||m_eps(x) - y_argmax(x)|| relative to the median nearest-neighbour image distance (SD, PSOT_16, F-SAC beta = 0.5).
(3) F-SAC at beta = 0 vs PSOT_16: same feature U_k x (no whitening at beta = 0), different potential fits; argmax
    agreement on 32,768 fresh noises and TV between the two marginals.
(4) Theorem 1 on MNIST: minimum image separation, single-linkage clusters at separation Delta_0, and the clustered
    ceiling; the one-step floors R_L (isoperimetric, spread).
"""
import json, os, sys
import numpy as np, torch
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(__file__))
import cfg, pilot_memorization as pm
from unet_small import UNet
from fsac import FSAC, init_fit, probs
from psot import PSOT, _probs

torch.set_num_threads(1)
D = 784
Y = pm.subsets(cfg.DATA, 5000)[0].astype(np.float32); N = len(Y)
out = {}


def fit_on_H(fs, H, iters=400, lr=1e-3, seed=0):
    """Exactly the stochastic ascent of FSAC.refit, on precomputed whitened features H."""
    rng = np.random.default_rng(seed); n = fs.n; g = fs.g.copy(); m = np.zeros(n); v = np.zeros(n); gb = np.zeros(n); nb = 0
    for it in range(iters):
        rows = rng.integers(0, len(H), 2048)
        s = (g[None] + H[rows] @ fs.Yk.T / fs.d - fs.yy[None]) / fs.eps
        s -= s.max(1, keepdims=True); pp = np.exp(s); pp /= pp.sum(1, keepdims=True)
        grad = 1.0 / n - pp.mean(0)
        m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
        st = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * it / iters)))
        g += st * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v / (1 - 0.999 ** (it + 1))) + 1e-12)
        if it >= iters // 2:
            gb += g; nb += 1
    fs.g = gb / nb


def balance(P_sum_halves):
    a, b = P_sum_halves; t = a + b; p = t / t.sum(); s = p * N
    pa, pb = a / a.sum(), b / b.sum()
    return dict(tv=float(0.5 * np.abs(p - 1 / N).sum()), tv_noise_floor=float(0.25 * np.abs(pa - pb).sum()),
                max_share=float(s.max()), p99_share=float(np.percentile(s, 99)), min_share=float(s.min()))


# ---------- (1) pool sweep
net = UNet(16, cin=1); net.load_state_dict(torch.load("results/mnist/unet/weights/FSAC_k16_seed0.pt", map_location="cpu")); net.eval()
def feats_raw(fs, n, seed, beta=0.5):
    g = torch.Generator().manual_seed(seed); R = []
    with torch.no_grad():
        for i in range(0, n, 1024):
            z = torch.randn(min(1024, n - i), 1, 28, 28, generator=g); xh = z + net(z, torch.zeros(len(z)))
            R.append(fs.raw(z.reshape(len(z), -1).numpy(), xh.reshape(len(z), -1).numpy(), beta))
    return np.concatenate(R)
fs0 = FSAC(Y, 16); init_fit(fs0, np.random.default_rng(1).standard_normal((8192, D)).astype(np.float32))
g_init = fs0.g.copy()
Rv = feats_raw(fs0, 65536, seed=999)                       # held-out evaluation noises (raw features)
out["pool_sweep"] = {}
for npool in ((131072,) if os.environ.get('ONLY131') else (8192, 32768, 65536, 131072, 262144)):
    fs = FSAC(Y, 16); fs.g = g_init.copy()
    Rp = feats_raw(fs, npool, seed=npool)
    fs.mp = Rp.mean(0); S = np.cov(Rp, rowvar=False) + 1e-6 * np.eye(16); w, V = np.linalg.eigh(S)
    fs.A = (V / np.sqrt(np.clip(w, 1e-8, None))) @ V.T
    Hp = (Rp - fs.mp[None]) @ fs.A.T; del Rp
    fit_on_H(fs, Hp)
    halves = [np.zeros(N), np.zeros(N)]
    for b, i in enumerate(range(0, len(Hp), 4096)):
        halves[b % 2] += probs(Hp[i:i + 4096], fs.Yk, fs.yy, fs.g, fs.eps, D).sum(0)
    in_sample = balance(halves); del Hp
    Hv = (Rv - fs.mp[None]) @ fs.A.T; halves = [np.zeros(N), np.zeros(N)]; pmax = []; ent = []
    for b, i in enumerate(range(0, len(Hv), 4096)):
        P = probs(Hv[i:i + 4096], fs.Yk, fs.yy, fs.g, fs.eps, D); halves[b % 2] += P.sum(0)
        pmax.append(P.max(1)); ent.append(-(P * np.log(np.clip(P, 1e-30, None))).sum(1))
    out["pool_sweep"][npool] = dict(in_sample=in_sample, held_out=balance(halves))
    if npool == 131072:
        pm_ = np.concatenate(pmax); en = np.concatenate(ent)
        out["fsac_entropic"] = dict(mean_pmax=float(pm_.mean()), share_pmax_gt_0p9=float((pm_ > 0.9).mean()), mean_entropy=float(en.mean()))
        fs_best = fs
    print("pool", npool, out["pool_sweep"][npool], flush=True)

# ---------- (2) entropic vs hard: SD and PSOT
rng = np.random.default_rng(7); X = rng.standard_normal((8192, D)).astype(np.float64)
nn_d = np.load("results/mnist/nn_median.npy") if os.path.exists("results/mnist/nn_median.npy") else None
Yd = Y.astype(np.float64)
g_sd = np.load("assets/sd_potentials/g_geo_n5000_eps0.001.npy"); yy = (Yd ** 2).sum(1) / (2 * D)
def sdp(x):
    s = (g_sd[None] + x @ Yd.T / D - yy[None]) / 1e-3; s -= s.max(1, keepdims=True); p = np.exp(s); return p / p.sum(1, keepdims=True)
ps = PSOT(Y, 16)
def stats_of(P):
    m = P @ Yd; a = P.argmax(1)
    return dict(mean_pmax=float(P.max(1).mean()), share_pmax_gt_0p9=float((P.max(1) > 0.9).mean()),
                mean_entropy=float((-(P * np.log(np.clip(P, 1e-30, None))).sum(1)).mean()),
                median_dist_m_to_argmax=float(np.median(np.linalg.norm(m - Yd[a], axis=1))))
P_sd = np.concatenate([sdp(X[i:i + 1024]) for i in range(0, len(X), 1024)])
P_ps = np.concatenate([_probs(X[i:i + 1024] @ ps.Uk.T, ps.Yk, ps.yy, ps.g, ps.eps, D) for i in range(0, len(X), 1024)])
out["entropic"] = dict(SD=stats_of(P_sd), PSOT_16=stats_of(P_ps))
# typical nearest-neighbour image distance (for scale)
sub = Yd[:2000]; dd = np.sqrt(np.maximum((sub ** 2).sum(1)[:, None] + (Yd ** 2).sum(1)[None] - 2 * sub @ Yd.T, 0))
dd[np.arange(2000), np.arange(2000)] = np.inf
out["median_nn_image_distance"] = float(np.median(dd.min(1)))
print("entropic", out["entropic"], out.get("fsac_entropic"), out["median_nn_image_distance"], flush=True)

# ---------- (3) F-SAC beta = 0 vs PSOT
P_f0 = np.concatenate([probs((X[i:i + 1024] @ fs0.Uk.T).astype(np.float32), fs0.Yk, fs0.yy, g_init, fs0.eps, D) for i in range(0, len(X), 1024)])
agree = float((P_f0.argmax(1) == P_ps.argmax(1)).mean())
q1, q2 = P_f0.mean(0), P_ps.mean(0)
out["beta0_vs_psot"] = dict(argmax_agreement=agree, tv_between_marginals=float(0.5 * np.abs(q1 - q2).sum()),
                            same_feature=bool(np.allclose(fs0.Uk, ps.Uk, atol=1e-5) or np.allclose(np.abs(fs0.Uk @ ps.Uk.T), np.eye(16), atol=1e-4)))
print("beta0 vs psot", out["beta0_vs_psot"], flush=True)

# ---------- (4) Theorem 1 and R_L on MNIST
Yf = Yd; sq = (Yf ** 2).sum(1); dmin = np.inf; Dall = []
for i in range(0, N, 500):
    d = np.sqrt(np.maximum(sq[i:i + 500, None] + sq[None] - 2 * Yf[i:i + 500] @ Yf.T, 0)); d[np.arange(len(d)), np.arange(i, i + len(d))] = np.inf
    dmin = min(dmin, d.min()); Dall.append(d)
Dm = np.concatenate(Dall)
out["min_separation"] = float(dmin)
from scipy.sparse.csgraph import connected_components
def ceiling_clustered(masses, s):
    h = lambda a: norm.cdf(norm.ppf(a) + s / 2)
    w = np.array([h(m) / m for m in masses]); o = np.argsort(w); m_ = np.array(masses)[o]; hs = np.array([h(m) for m in m_])
    c = np.cumsum(hs)
    if c[-1] <= 1:
        return 1.0
    cs = int(np.argmax(c > 1)); return float(min(1.0, m_[:cs].sum() + (1 - (c[cs - 1] if cs > 0 else 0)) / w[o][cs]))
delta = 2.55; out["clustered"] = {}
for D0 in (6.0, 8.0, 10.0):
    ncomp, lab = connected_components(Dm < D0, directed=False)
    masses = np.bincount(lab) / N
    rec = dict(n_clusters=int(ncomp), largest_cluster_mass=float(masses.max()))
    for L in (2.5, 5.0, 10.0, 14.0):
        rec[f"ceiling_L{L:g}"] = ceiling_clustered(masses, (D0 - 2 * delta) / L)
    out["clustered"][D0] = rec
    print("clusters", D0, rec, flush=True)
trS = float(((Yf - Yf.mean(0)) ** 2).sum(1).mean())
def R_iso(L, D0=dmin):
    IN = norm.pdf(norm.ppf(1 / (2 * N))); s = min(D0 / (4 * L), -norm.ppf(4 / N))
    return float(np.sqrt(D0 ** 2 / 16 * 0.75 * N * s * IN / (1 + 2 * N * s * IN)))
out["R_L"] = {str(L): dict(iso=R_iso(L), spread=float(max(0.0, np.sqrt(trS) - L * np.sqrt(D)))) for L in (0.25, 0.5, 1, 2, 5, 10, 137)}
out["sqrt_trSigma1"] = float(np.sqrt(trS))
print("R_L", out["R_L"], "sqrt trS", np.sqrt(trS), "dmin", dmin, flush=True)
json.dump(out, open("results/mnist/coupling_checks.json", "w"), indent=1, default=str)
print("saved")
