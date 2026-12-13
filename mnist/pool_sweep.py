"""F-SAC marginal balance against refitting-pool size, per training seed,
for BOTH marginals on the same 65,536 held-out fresh noises:
  soft  q_j = mean_m pi_eps(j | h(x_m))           (the entropic coupling that training samples from)
  hard  q_j = share of argmax_j pi_eps(j | h(x_m)) (the eps -> 0 limit that Theorem 1 is about)
each with its split-half sampling-noise floor. Same procedure as coupling_checks.py section (1), with the final
EMA model of the given seed. Run: CFM_DATA=data/mnist.npz CFM_RESULTS=results/mnist python3 mnist/pool_sweep.py SEED
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import cfg, pilot_memorization as pm
from unet_small import UNet
from fsac import FSAC, init_fit, probs

torch.set_num_threads(1)
seed = int(sys.argv[1]); D = 784
Y = pm.subsets(cfg.DATA, 5000)[0].astype(np.float32); N = len(Y)
OUTP = os.path.join(cfg.RES, f"pool_sweep_seed{seed}.json")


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


def balance(halves):
    a, b = halves; t = a + b; p = t / t.sum(); s = p * N
    pa, pb = a / a.sum(), b / b.sum()
    return dict(tv=float(0.5 * np.abs(p - 1 / N).sum()), tv_noise_floor=float(0.25 * np.abs(pa - pb).sum()),
                max_share=float(s.max()), p99_share=float(np.percentile(s, 99)), min_share=float(s.min()))


net = UNet(16, cin=1)
net.load_state_dict(torch.load(f"results/mnist/unet/weights/FSAC_k16_seed{seed}.pt", map_location="cpu")); net.eval()


def feats_raw(fs, n, s_, beta=0.5):
    g = torch.Generator().manual_seed(s_); R = []
    with torch.no_grad():
        for i in range(0, n, 1024):
            z = torch.randn(min(1024, n - i), 1, 28, 28, generator=g); xh = z + net(z, torch.zeros(len(z)))
            R.append(fs.raw(z.reshape(len(z), -1).numpy(), xh.reshape(len(z), -1).numpy(), beta))
    return np.concatenate(R)


fs0 = FSAC(Y, 16); init_fit(fs0, np.random.default_rng(1).standard_normal((8192, D)).astype(np.float32))
g_init = fs0.g.copy()
Rv = feats_raw(fs0, 65536, s_=999)                       # held-out evaluation noises, the same for every pool size
out = json.load(open(OUTP)) if os.path.exists(OUTP) else {}
for npool in (8192, 32768, 65536, 131072):
    if str(npool) in out:
        continue
    fs = FSAC(Y, 16); fs.g = g_init.copy()
    Rp = feats_raw(fs, npool, s_=npool + 1000 * seed)
    fs.mp = Rp.mean(0); S = np.cov(Rp, rowvar=False) + 1e-6 * np.eye(16); w, V = np.linalg.eigh(S)
    fs.A = (V / np.sqrt(np.clip(w, 1e-8, None))) @ V.T
    Hp = (Rp - fs.mp[None]) @ fs.A.T; del Rp
    fit_on_H(fs, Hp, seed=seed)
    soft_in = [np.zeros(N), np.zeros(N)]
    for b, i in enumerate(range(0, len(Hp), 4096)):
        soft_in[b % 2] += probs(Hp[i:i + 4096], fs.Yk, fs.yy, fs.g, fs.eps, D).sum(0)
    del Hp
    Hv = (Rv - fs.mp[None]) @ fs.A.T
    soft, hard = [np.zeros(N), np.zeros(N)], [np.zeros(N), np.zeros(N)]; pmax = []
    for b, i in enumerate(range(0, len(Hv), 4096)):
        P = probs(Hv[i:i + 4096], fs.Yk, fs.yy, fs.g, fs.eps, D)
        soft[b % 2] += P.sum(0); hard[b % 2] += np.bincount(P.argmax(1), minlength=N); pmax.append(P.max(1))
    out[str(npool)] = dict(pool_soft=balance(soft_in), held_out_soft=balance(soft), held_out_hard=balance(hard),
                           mean_pmax=float(np.concatenate(pmax).mean()))
    print(seed, npool, json.dumps(out[str(npool)]), flush=True)
    json.dump(out, open(OUTP + ".tmp", "w"), indent=1); os.replace(OUTP + ".tmp", OUTP)
out["_done"] = True
json.dump(out, open(OUTP + ".tmp", "w"), indent=1); os.replace(OUTP + ".tmp", OUTP)
