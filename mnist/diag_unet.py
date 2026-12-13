"""E1 -- realizability diagnostics for a trained U-Net (any dataset): the three measurements behind the paper's theory.

  (a) Verified-neighbour bound (Corollary L*): for 1,000 noises, distance to the cell boundary, a partner point proven to
      lie in the neighbouring Laguerre cell, the required gain L*, the network's measured gain along the same segment,
      the share of noises the bound allows to be followed, the share actually followed, and lemma violations (must be 0).
  (b) Ideal-map sharpness: how close the coupling's own regression target m_eps(x) = E[X1 | X0 = x] is to the assigned
      image (answers "flow matching regresses on a blend").
  (c) Realized temperature eps_eff: the temperature whose ideal map best matches the trained one-step map.

The geometry is that of the coupling the model was trained with: SD (full space) or PSOT_k. For FSAC the PSOT_k geometry
(its beta = 0 coupling) is used and the output is labelled accordingly.

    CFM_DATA=data/mnist.npz python mnist/diag_unet.py --weights results/mnist/unet/weights/SD_seed0.pt --arm SD
    CFM_DATA=data/fashion_mnist.npz python mnist/diag_unet.py --weights .../PSOT_k16_seed0.pt --arm PSOT --k 16
Output: <CFM_RESULTS>/diag/<weights name>.json  (+ per-noise arrays .npz)
"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
import cfg  # noqa: E402
import pilot_memorization as pm  # noqa: E402
from psot import PSOT, _probs  # noqa: E402
from unet_small import UNet  # noqa: E402

D = 784
ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True); ap.add_argument("--arm", required=True, choices=["SD", "PSOT", "FSAC"])
ap.add_argument("--k", type=int, default=16); ap.add_argument("--n", type=int, default=5000)
ap.add_argument("--eps", type=float, default=1e-3); ap.add_argument("--noises", type=int, default=1000)
ap.add_argument("--ch", type=int, default=16)
ap.add_argument("--eps_grid", default="0.001,0.003,0.01,0.03,0.1", help="temperatures for eps_eff; empty to skip")
ap.add_argument("--skip_bound", action="store_true", help="only (b) and (c) and fidelity (fast)")
a = ap.parse_args()
torch.set_num_threads(max(1, os.cpu_count() or 1))
name = os.path.splitext(os.path.basename(a.weights))[0]
outdir = os.path.join(cfg.RES, "diag"); os.makedirs(outdir, exist_ok=True)   # interior partner point
t0 = time.time()

Y = pm.subsets(cfg.DATA, a.n)[0].astype(np.float64); N = len(Y)
sq = (Y ** 2).sum(1)
nnd = np.sort(np.sqrt(np.maximum(sq[:1000, None] + sq[None] - 2 * Y[:1000] @ Y.T, 0)), 1)[:, 1]
GAP = float(np.median(nnd))
X = np.random.default_rng(31).standard_normal((a.noises, D))

net = UNet(a.ch, cin=1); net.load_state_dict(torch.load(a.weights, map_location="cpu")); net.eval()
@torch.no_grad()
def f(x):
    out = []
    for i in range(0, len(x), 500):
        xb = torch.from_numpy(np.asarray(x[i:i + 500], np.float32)).reshape(-1, 1, 28, 28)
        out.append((xb + net(xb, torch.zeros(len(xb)))).reshape(len(xb), -1).double().numpy())
    return np.concatenate(out)


def coupling(eps, schedule=None):
    """(P, Yk, g): x -> features x @ P (P=None: identity), data features Yk, potentials g, fitted at temperature eps."""
    kk = D if a.arm == "SD" else a.k
    gp = f"assets/sd_potentials/g_geo_n5000_eps{eps:g}.npy"
    if a.arm == "SD" and cfg.NAME == "mnist" and a.n == 5000 and os.path.exists(gp):
        return None, Y, np.load(gp)
    sch = schedule or tuple(s for s in ((0.01, 300, 2e-3), (0.003, 300, 1e-3), (0.001, 600, 5e-4)) if s[0] >= eps) \
        or ((eps, 600, 5e-4),)
    if sch[-1][0] != eps: sch = sch + ((eps, 600, 5e-4),)
    ps = PSOT(Y.astype(np.float32), kk, eps=eps, seed=0, schedule=sch)
    return ps.Uk.T.astype(np.float64), ps.Yk.astype(np.float64), ps.g


def scores(P, Yk, g, Xs):
    H = Xs @ P if P is not None else Xs
    return g[None] + H @ Yk.T / D - (Yk ** 2).sum(1)[None] / (2 * D)


def geometry(P, Yk, g):
    S = scores(P, Yk, g, X); T = S.argmax(1); rows = np.arange(len(X)); sk = (Yk ** 2).sum(1)
    dk = np.sqrt(np.maximum(sk[T][:, None] + sk[None] - 2 * Yk[T] @ Yk.T, 1e-18))
    R = (S[rows, T][:, None] - S) * D / dk; R[rows, T] = np.inf
    js = R.argmin(1); rho = R[rows, js]
    dirk = Yk[js] - Yk[T]; dirk /= np.linalg.norm(dirk, axis=1, keepdims=True)
    slope = dirk @ Yk.T / D; tau_exit = np.full(len(X), np.inf)
    for r_ in range(len(X)):
        j = js[r_]; ds = slope[r_] - slope[r_, j]; gap = S[r_, j] - S[r_]; m = ds > 1e-15; m[j] = False
        if m.any(): tau_exit[r_] = (gap[m] / ds[m]).min()
    eta = np.maximum(np.minimum(rho, 0.5 * (tau_exit - rho)), 0)   # x' strictly inside C_j* (rho + eta < tau_exit)
    u = dirk @ P.T if P is not None else dirk
    return S, T, js, rho, eta, u, R


def auc(score, label):
    r = np.argsort(np.argsort(score)) + 1; p = label.sum(); q = len(label) - p
    return float((r[label].sum() - p * (p + 1) / 2) / max(p * q, 1))


P, Yk, g = coupling(a.eps)
fx = f(X)
S, T, js, rho, eta, u, R = geometry(P, Yk, g)
nn = np.concatenate([(sq[None] - 2 * fx[i:i + 250] @ Y.T).argmin(1) for i in range(0, len(X), 250)])
err = np.linalg.norm(fx - Y[T], axis=1)
res = dict(name=name, arm=a.arm, k=None if a.arm == "SD" else a.k, dataset=cfg.NAME, n=N, noises=len(X), GAP=GAP,
           geometry="PSOT_k (beta=0) geometry" if a.arm == "FSAC" else a.arm,
           nn_fidelity=float((nn == T).mean()), median_output_error=float(np.median(err)), median_rho=float(np.median(rho)))

# (b) ideal-map sharpness at the training temperature
Z = S / a.eps; Z -= Z.max(1, keepdims=True); W = np.exp(Z); W /= W.sum(1, keepdims=True)
m_ideal = W @ Y; err_ideal = np.linalg.norm(m_ideal - Y[T], axis=1)
nn_ideal = (sq[None] - 2 * m_ideal @ Y.T).argmin(1)
res["ideal_map"] = dict(delta_acc={str(fr): float((err_ideal <= fr * GAP).mean()) for fr in (0.125, 0.25, 0.5)},
                        nn_fidelity=float((nn_ideal == T).mean()), median_error=float(np.median(err_ideal)),
                        median_max_weight=float(np.median(W.max(1))))
res["network"] = dict(delta_acc={str(fr): float((err <= fr * GAP).mean()) for fr in (0.125, 0.25, 0.5)})
print("ideal map", res["ideal_map"], "| network", res["network"], "nn-fid", res["nn_fidelity"], flush=True)

# (a) verified-neighbour bound
if not a.skip_bound:
    seg = rho + eta; xp = X + seg[:, None] * u; fxp = f(xp)
    gap_ij = np.linalg.norm(Y[T] - Y[js], axis=1)
    secant = np.linalg.norm(fx - fxp, axis=1) / np.maximum(seg, 1e-12)
    dmax = np.zeros(len(X)); h = 1e-3
    for a_ in np.linspace(0, 1, 9):
        p0 = X + (a_ * seg)[:, None] * u
        dmax = np.maximum(dmax, np.linalg.norm(f(p0 + h * u) - f(p0 - h * u), axis=1) / (2 * h))
    # is the partner really in the neighbouring cell?
    Sp = scores(P, Yk, g, xp); in_cell = Sp.argmax(1) == js
    res["bound"] = dict(partner_in_cell=float(in_cell.mean()), median_gap=float(np.median(gap_ij)),
                        segment_gain=dict(median=float(np.median(dmax)), p90=float(np.quantile(dmax, 0.9)),
                                          p99=float(np.quantile(dmax, 0.99)), max=float(dmax.max())), by_delta={})
    for fr in (0.125, 0.25, 0.5):
        delta = fr * GAP; Lst = np.maximum(gap_ij - 2 * delta, 0) / np.maximum(seg, 1e-12); acc = err <= delta
        both = acc & (np.linalg.norm(fxp - Y[js], axis=1) <= delta)
        res["bound"]["by_delta"][str(fr)] = dict(
            delta=delta, median_Lstar=float(np.median(Lst)), allowed_p99=float((Lst <= np.quantile(dmax, 0.99)).mean()),
            allowed_max=float((Lst <= dmax.max()).mean()), observed=float(acc.mean()),
            auc_nn=auc(-Lst, nn == T), lemma_violations=int((both & (secant < Lst - 1e-9)).sum()))
    print("bound", json.dumps(res["bound"])[:600], flush=True)
    np.savez(os.path.join(outdir, f"{name}.npz"), gap=gap_ij, seg=seg, rho=rho, eta=eta, dmax=dmax, err=err, GAP=GAP)

# (c) realized temperature
if a.eps_grid:
    curve = {}
    for e in [float(v) for v in a.eps_grid.split(",")]:
        Pe, Yke, ge = (P, Yk, g) if e == a.eps else coupling(e)
        Se = scores(Pe, Yke, ge, X) / e; Se -= Se.max(1, keepdims=True); We = np.exp(Se); We /= We.sum(1, keepdims=True)
        curve[str(e)] = float(((fx - We @ Y) ** 2).sum(1).mean() / D)
        print(f"  eps {e:g}: mse {curve[str(e)]:.5f}", flush=True)
    curve["inf"] = float(((fx - Y.mean(0)) ** 2).sum(1).mean() / D)
    best = min(curve, key=curve.get)
    res["realized_temperature"] = dict(mse=curve, eps_eff=best)
    print("eps_eff", best, flush=True)

res["minutes"] = (time.time() - t0) / 60
json.dump(res, open(os.path.join(outdir, f"{name}.json"), "w"), indent=1)
print("saved", os.path.join(outdir, f"{name}.json"), f"({res['minutes']:.1f} min)")
