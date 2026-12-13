"""Two checks on MNIST (N = 5,000, d = 784).

(A) Marginal balance on FRESH noise (what training sees) vs. on the fitting pool (what the run logged).
    SD (stored potentials, eps = 1e-3), PSOT_16 (fitted on fresh Gaussian draws), F-SAC_16 at beta = 0.5.
(B) E11 for F-SAC with beta > 0. The coupling at the end of training is defined by the last refit (step 8,000,
    beta = 0.5) made with the EMA network of that step, which was not saved. We approximate it by one refit, exactly as
    in training (pool of 8,192 noises, warm-started from the annealed beta = 0 fit), made with the FINAL EMA network.
    On E11's 2,000 noises we then compute V0, e0 and tr Cov(f) exactly as e11_network.py does.
Balance metrics: max share = max_j N p_j; TV = 0.5 sum_j |p_j - 1/N|; tv_noise = TV between two independent halves
(the sampling-noise floor of TV at this sample size).
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import cfg, pilot_memorization as pm
from unet_small import UNet
from fsac import FSAC, init_fit, probs
from psot import PSOT, _probs

torch.set_num_threads(2)
D = 784
Y = pm.subsets(cfg.DATA, 5000)[0].astype(np.float64); N = len(Y)
out = {}


def stats(P):                 # P: list of (n_i, N) probability-sum chunks from two halves
    a, b = P
    p = (a + b) / (a + b).sum(); pa, pb = a / a.sum(), b / b.sum()
    return dict(max_share=float(p.max() * N), tv=float(0.5 * np.abs(p - 1 / N).sum()),
                tv_noise=float(0.5 * np.abs(pa - pb).sum() / 2))


def accumulate(prob_fn, gen_fn, n=2 ** 16, bs=2048):
    acc = [np.zeros(N), np.zeros(N)]
    for i in range(n // bs):
        acc[i % 2] += prob_fn(gen_fn(bs)).sum(0)
    return stats(acc)


rng = np.random.default_rng(12345)
# SD
g = np.load("assets/sd_potentials/g_geo_n5000_eps0.001.npy"); yy = (Y ** 2).sum(1) / (2 * D)
def sdp(x):
    s = (g[None] + x @ Y.T / D - yy[None]) / 1e-3; s -= s.max(1, keepdims=True); p = np.exp(s); return p / p.sum(1, keepdims=True)
out["SD_eps1e-3"] = dict(fresh=accumulate(sdp, lambda b: rng.standard_normal((b, D)), n=2 ** 15))
print("SD", out["SD_eps1e-3"], flush=True)
# PSOT_16
ps = PSOT(Y.astype(np.float32), 16)
out["PSOT_16"] = dict(fresh=accumulate(lambda z: _probs(z @ ps.Uk.T, ps.Yk, ps.yy, ps.g, ps.eps, D),
                                       lambda b: rng.standard_normal((b, D))))
print("PSOT", out["PSOT_16"], flush=True)

# F-SAC beta = 0.5, per seed
X0 = torch.from_numpy(np.random.default_rng(777).standard_normal((2000, D)))
Yt = torch.from_numpy(Y)
trY = float(((Y - Y.mean(0)) ** 2).sum(1).mean() / D)
for seed in range(3):
    name = f"FSAC_k16_seed{seed}"
    net = UNet(16, cin=1); net.load_state_dict(torch.load(f"results/mnist/unet/weights/{name}.pt", map_location="cpu")); net.eval()
    one = lambda z: (z + net(z.float().reshape(-1, 1, 28, 28), torch.zeros(len(z))).reshape(len(z), D).double())
    fs = FSAC(Y.astype(np.float32), 16)
    init_fit(fs, np.random.default_rng(1).standard_normal((8192, D)).astype(np.float32))
    with torch.no_grad():
        zp = torch.randn(8192, D, generator=torch.Generator().manual_seed(100 + seed), dtype=torch.float64)
        xp = torch.cat([one(zp[i:i + 512]) for i in range(0, 8192, 512)])
    rec = fs.refit(zp.numpy(), xp.numpy(), 0.5)
    gen = torch.Generator().manual_seed(200 + seed)
    def fresh(b):
        with torch.no_grad():
            z = torch.randn(b, D, generator=gen, dtype=torch.float64); return z.numpy(), one(z).numpy()
    def pf(zx):
        z, x = zx; return probs(fs.features(z, x, 0.5), fs.Yk, fs.yy, fs.g, fs.eps, D)
    bal_fresh = accumulate(pf, fresh, n=2 ** 15)
    # E11 quantities for this coupling on E11's noises
    with torch.no_grad():
        F = torch.cat([one(X0[i:i + 500]) for i in range(0, 2000, 500)]).numpy()
    P = probs(fs.features(X0.numpy(), F, 0.5), fs.Yk, fs.yy, fs.g, fs.eps, D)
    M = P @ Y
    V0 = float(((P * (Y ** 2).sum(1)[None]).sum(1) - (M ** 2).sum(1)).clip(0).mean() / D)
    e0 = float(((F - M) ** 2).sum(1).mean() / D)
    trf = float(((F - F.mean(0)) ** 2).sum(1).mean() / D)
    fd1 = json.load(open(f"results/mnist/unet/runs/{name}.json"))["eval"]["1"]["fd"]
    out[name] = dict(in_sample=dict(max_share=rec["max_share"], tv=rec["tv"]), fresh=bal_fresh,
                     V0=V0, e0=e0, total=V0 + e0, trf=trf, fd1=fd1)
    print(name, out[name], flush=True)
out["_trY"] = trY
json.dump(out, open("results/mnist/balance_and_fsac_e11.json", "w"), indent=1)
print("saved")
