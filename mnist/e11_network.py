"""E11, network side: does the trained network realize the coupling's ideal one-step map?

At t = 0 the exact flow-matching field of a coupling pi is u0(x) = m(x) - x with m(x) = E_pi[X1 | X0 = x], so the
exact one-step output is m(x). For every saved network f(x) = x + v(x, 0) and every coupling whose conditional
law pi(j | x) can be recomputed exactly, on 2,000 fixed noises we measure (all per pixel, d = 784):
  V0      E ||Y - m(X0)||^2 / d          conditional variance of the coupling (irreducible loss at t = 0)
  e0      E ||f(X0) - m(X0)||^2 / d       the network's error against the ideal one-step map
  trf     tr Cov(f(X0)) / d               spread of the network's one-step outputs (data: trY)
  trm     tr Cov(m(X0)) / d               spread of the ideal one-step outputs (= trY - V0)
  Gtar    op norm of d(m - x)/dx          gain the exact field needs at t = 0 (median, p90 over 200 points)
  Gnet    op norm of dv(x, 0)/dx          gain the network actually has at t = 0 (median, p90)
Couplings with an exactly recomputable conditional: IND (m = data mean), SD at eps (stored potentials), PSOT_k16
(deterministic refit, seed 0, as in training), F-SAC at beta = 0 (deterministic init fit, as in training).
MBOT, MAC and F-SAC with beta > 0 have no stored conditional: only trf and Gnet are reported for them.
Run: CFM_DATA=data/mnist.npz CFM_RESULTS=results/mnist python mnist/e11_network.py
"""
import glob, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
import cfg  # noqa: E402
import pilot_memorization as pm  # noqa: E402
from unet_small import UNet  # noqa: E402

torch.set_num_threads(1)
D = 784
W = os.path.join(cfg.RES, "unet", "weights"); R = os.path.join(cfg.RES, "unet", "runs")
POT = "assets/sd_potentials/g_geo_n5000_eps{}.npy"
OUTP = os.path.join(cfg.RES, "e11_network.json")

Y = pm.subsets(cfg.DATA, 5000)[0].astype(np.float64); N = len(Y)
Yt = torch.from_numpy(Y)
trY = float(((Y - Y.mean(0)) ** 2).sum(1).mean() / D)
X0 = torch.from_numpy(np.random.default_rng(777).standard_normal((2000, D)))
XG = X0[:200]                                         # points for the gain estimates


def cond_map(kind, eps=None):
    """Returns logits(x) -> (B, N) in torch float64 (differentiable), or None for IND."""
    if kind == "IND":
        return None
    if kind == "SD":
        g = torch.from_numpy(np.load(POT.format(eps))); yy = (Yt ** 2).sum(1) / (2 * D)
        return lambda x: (g[None] + x @ Yt.T / D - yy[None]) / eps
    if kind == "PSOT":
        from psot import PSOT
        p = PSOT(Y.astype(np.float32), 16)
        Uk, Yk, yy, g = (torch.from_numpy(np.asarray(v, dtype=np.float64)) for v in (p.Uk, p.Yk, p.yy, p.g))
        return lambda x: (g[None] + (x @ Uk.T) @ Yk.T / D - yy[None]) / p.eps
    if kind == "FSAC0":
        from fsac import FSAC, init_fit
        f = FSAC(Y.astype(np.float32), 16)
        init_fit(f, np.random.default_rng(1).standard_normal((8192, D)).astype(np.float32))
        Uk, Yk, yy, g = (torch.from_numpy(np.asarray(v, dtype=np.float64)) for v in (f.Uk, f.Yk, f.yy, f.g))
        return lambda x: (g[None] + (x @ Uk.T) @ Yk.T / D - yy[None]) / f.eps
    raise ValueError(kind)


def m_of(lg, x):
    if lg is None:
        return Yt.mean(0, keepdim=True).expand(len(x), D)
    return torch.softmax(lg(x), 1) @ Yt


def coupling_stats(lg):
    V0, M = [], []
    for s in range(0, len(X0), 250):
        x = X0[s:s + 250]
        if lg is None:
            m = Yt.mean(0, keepdim=True).expand(len(x), D); v = torch.full((len(x),), trY * D)
        else:
            p = torch.softmax(lg(x), 1); m = p @ Yt
            v = (p * (Yt ** 2).sum(1)[None]).sum(1) - (m ** 2).sum(1)
        V0.append(v.clamp_min(0) / D); M.append(m)
    M = torch.cat(M)
    return float(torch.cat(V0).mean()), M


def opnorm_sym(fun, x, iters=30):
    """Largest |eigenvalue| of the (symmetric) Jacobian of fun at each row of x, by power iteration with JVPs."""
    v = torch.randn_like(x)
    for _ in range(iters):
        v = v / v.norm(dim=1, keepdim=True)
        _, v = torch.func.jvp(fun, (x,), (v,))
    return (v.norm(dim=1)).numpy()   # |A v| with |v| = 1 at convergence


def opnorm_gen(fun, x, iters=20):
    """Largest singular value of the Jacobian of fun at each row of x (power iteration on J^T J)."""
    v = torch.randn_like(x)
    for _ in range(iters):
        v = v / v.norm(dim=1, keepdim=True)
        xr = x.detach().requires_grad_(True)
        y = fun(xr)
        _, jv = torch.func.jvp(fun, (x,), (v,))
        v = torch.autograd.grad((y * jv.detach()).sum(), xr)[0]
    v = v / v.norm(dim=1, keepdim=True)
    _, jv = torch.func.jvp(fun, (x,), (v,))
    return jv.norm(dim=1).numpy()


def net_stats(wpath, ch, M):
    if "_mlp" in os.path.basename(wpath):
        import lipschitz_unet as lu
        net = lu.LipMLP()
    elif "_snL" in os.path.basename(wpath):
        import lipschitz_unet as lu
        net = lu.make_lipschitz_unet(ch)
    else:
        net = UNet(ch, cin=1)
    net.load_state_dict(torch.load(wpath, map_location="cpu")); net.eval()
    for p_ in net.parameters():
        p_.requires_grad_(False)
    vel = lambda x: net(x.float().reshape(-1, 1, 28, 28), torch.zeros(len(x))).reshape(len(x), D).double()
    with torch.no_grad():
        F = torch.cat([X0[s:s + 500] + vel(X0[s:s + 500]) for s in range(0, len(X0), 500)])
    r = dict(trf=float(((F - F.mean(0)) ** 2).sum(1).mean() / D))
    if M is not None:
        r["e0"] = float(((F - M) ** 2).sum(1).mean() / D)
    gn = np.concatenate([opnorm_gen(vel, XG[s:s + 50]) for s in range(0, len(XG), 50)])
    r.update(Gnet_median=float(np.median(gn)), Gnet_p90=float(np.percentile(gn, 90)))
    return r


def fd1(name):
    p = os.path.join(R, name + ".json")
    if not os.path.exists(p):
        return None
    e = json.load(open(p))["eval"]["1"]
    return dict(fd1=e.get("fd"), fd1_indep=e.get("fd_indep"))


# (coupling key, kind, eps, list of (run-name pattern, ch))
GROUPS = [
    ("IND", "IND", None, [("IND_seed*", 16), ("IND_snL*_seed*", 16), ("IND_mlp*_seed*", 16)]),
    ("SD_eps0.001", "SD", 0.001, [("SD_seed*", 16), ("SD_snL*_seed*", 16), ("SD_mlp*_seed*", 16), ("SD_ch8_seed*", 8), ("SD_ch32_seed*", 32), ("SD_cm16k_seed*", 16)]),
    ("SD_eps0.01", "SD", 0.01, [("SD_eps0.01_seed*", 16)]),
    ("SD_eps0.1", "SD", 0.1, [("SD_eps0.1_seed*", 16)]),
    ("PSOT_k16", "PSOT", None, [("PSOT_k16_seed*", 16)]),
    ("FSAC_k16_beta0", "FSAC0", None, [("FSAC_k16_w2000_r2000_b0_seed*", 16)]),
    ("no_exact_conditional", None, None, [("FSAC_k16_seed*", 16), ("FSAC_k16_snL*_seed*", 16), ("FSAC_k16_mlp*_seed*", 16), ("REFLOW_tFSAC_k16_seed*", 16), ("FSAC_k16_ch8_seed*", 8), ("FSAC_k16_ch32_seed*", 32),
                                          ("MBOT_seed*", 16), ("MAC_lam1_k0.5_official_w4100_seed*", 16),
                                          ("MACFULL_w4100_seed*", 16), ("REFLOW_seed*", 16)]),
]

out = json.load(open(OUTP)) if os.path.exists(OUTP) else {}
out["_data"] = dict(trY=trY, n_noise=len(X0), n_gain=len(XG))
for key, kind, eps, runs in GROUPS:
    rec = out.setdefault(key, {"networks": {}})
    M = None
    if kind is not None:
        if "V0" not in rec or "Gtar_median" not in rec:
            lg = cond_map(kind, eps)
            V0, M = coupling_stats(lg)
            rec.update(V0=V0, trm=float(((M - M.mean(0)) ** 2).sum(1).mean() / D))
            if lg is None:
                rec.update(Gtar_median=1.0, Gtar_p90=1.0)   # u0 = mean - x: Jacobian -I
            else:
                gt = np.concatenate([opnorm_gen(lambda x: m_of(lg, x) - x, XG[s:s + 50]) for s in range(0, len(XG), 50)])
                rec.update(Gtar_median=float(np.median(gt)), Gtar_p90=float(np.percentile(gt, 90)))
            print(key, {k: v for k, v in rec.items() if k != "networks"}, flush=True)
        else:
            M = coupling_stats(cond_map(kind, eps))[1]
    for pat, ch in runs:
        for wp in sorted(glob.glob(os.path.join(W, pat + ".pt"))):
            name = os.path.basename(wp)[:-3]
            if "_samples" in name or name in rec["networks"]:
                continue
            if pat == "SD_seed*" and not name[len("SD_seed"):].isdigit():
                continue
            r = net_stats(wp, ch, M); r.update(ch=ch, **(fd1(name) or {}))
            rec["networks"][name] = r
            print(" ", name, r, flush=True)
            json.dump(out, open(OUTP + ".tmp", "w"), indent=1); os.replace(OUTP + ".tmp", OUTP)
json.dump(out, open(OUTP + ".tmp", "w"), indent=1); os.replace(OUTP + ".tmp", OUTP)
print("saved", OUTP)
