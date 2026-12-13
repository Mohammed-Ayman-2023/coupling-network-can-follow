"""4-layer MLP flow matching on MNIST with several couplings. The paper reports the arms FSAC (--k 16 --tag _k16_b0.5),
PSOT (--k 16 --tag _k16) and SD, seeds 0-2 (docs/REPRODUCE.md); the other arms are exploratory. The original notes of
this experiment follow (SAC is the earlier, full-dimensional form of F-SAC).

Experiment 6: Self-Aligned Semidiscrete Coupling (SAC) vs. standard couplings for flow matching.

Hypothesis. A coupling helps a trained flow model only through the part of its noise->data assignment
the network can realize. Geometric couplings (minibatch OT, semidiscrete OT) assign each noise to a
data point by pixel distance; the network cannot represent that assignment (it is a highly
discontinuous map), so the student learns only a smoothed version. SAC instead assigns each noise x0
to the training image closest to where the *current model* already sends it (its one-step prediction
x1_hat(x0)), while keeping the data marginal exactly uniform through semidiscrete OT potentials:

    pi_SAC(j | x0) = softmax_j( (g_j - ||x1_hat(x0) - y_j||^2 / (2d)) / eps ),   g fitted so E[pi(j|x0)] = 1/n.

Its fixed point is a coupling the model already realizes (a rectified coupling) with data endpoints,
i.e. reflow without generated targets and without rollouts. Baselines: IND, MBOT (exact minibatch OT,
k = B), SD (geometric semidiscrete OT, eps = 0.001), MAC (model-aligned top-k reweighting).

Run:  python mnist/mlp_couplings.py --arm SAC --seed 0
      python mnist/mlp_couplings.py --report
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(__file__))
import exp5_mnist_training as e5  # noqa: E402
import pilot_memorization as pm   # noqa: E402

D = 784
EXP5_OUT = "assets/fd_classifier"
ARMS = ["IND", "MBOT", "SD", "MAC", "SAM", "SAMS", "SAMH", "PSOT", "WOT", "FSAC", "SAC"]
NFES = [1, 2, 4, 10, 50]


# --------------------------------------------------------------------------- helpers
def weighted_grads(model, x, t, target, w):
    """MSE gradients with per-sample weights (mean over samples of w_i * ||out_i - target_i||^2 / d)."""
    out, acts, ders = model.forward(x, t, cache=True)
    diff = out - target
    loss = float(((diff ** 2).mean(1) * w).mean())
    delta = (2.0 / diff.size) * diff * w[:, None]
    gW, gb = [None] * len(model.W), [None] * len(model.W)
    for i in reversed(range(len(model.W))):
        gW[i] = acts[i].T @ delta
        gb[i] = delta.sum(0)
        if i > 0:
            delta = (delta @ model.W[i].T) * ders[i - 1]
    return loss, gW + gb


def x1hat(model, pre, x, t):
    tt = np.full(len(x), t, np.float32)
    sk, c = pre.skip(x, tt)
    return sk + c * model.forward(x, tt)


class Swap:
    """Temporarily load EMA weights into the model."""
    def __init__(self, model, ema):
        self.m, self.e = model, ema

    def __enter__(self):
        self.live = [p for p in self.m.params()]
        n = len(self.m.W)
        self.m.W, self.m.b = self.e[:n], self.e[n:]
        return self.m

    def __exit__(self, *a):
        n = len(self.m.W)
        self.m.W, self.m.b = self.live[:n], self.live[n:]


def fit_sd(points_fn, Yf, yy, eps, iters, batch, rng, g0=None, lr=3e-4):
    """Semi-dual Adam ascent for entropic semidiscrete OT between the law of points_fn(x0) and uniform data."""
    n = len(Yf)
    g = np.zeros(n) if g0 is None else g0.copy()
    m = np.zeros(n); v = np.zeros(n); gbar = np.zeros(n); nb = 0
    for it in range(iters):
        x0 = rng.standard_normal((batch, D)).astype(np.float32)
        p = pm.sd_probs(points_fn(x0), Yf, yy, g, eps)
        grad = 1.0 / n - p.mean(0)
        step = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * it / iters)))
        m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
        g += step * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v / (1 - 0.999 ** (it + 1))) + 1e-12)
        if it >= iters // 2:
            gbar += g; nb += 1
    return gbar / nb


def sample_cat(p, rng):
    cdf = np.cumsum(p, 1)
    u = rng.random(len(p))[:, None] * cdf[:, -1:]
    return np.minimum((cdf < u).sum(1), p.shape[1] - 1)


def knn_radii(F, k=3):
    d = ((F ** 2).sum(1)[:, None] + (F ** 2).sum(1)[None, :] - 2 * F @ F.T)
    d = np.sqrt(np.maximum(d, 0))
    return np.sort(d, 1)[:, k]


def precision_recall(fr, fg, k=3):
    """Improved precision/recall (Kynkaanniemi et al., 2019) on classifier features."""
    fr = fr.astype(np.float64); fg = fg.astype(np.float64)
    rr, rg = knn_radii(fr, k), knn_radii(fg, k)
    dgr = np.sqrt(np.maximum((fg ** 2).sum(1)[:, None] + (fr ** 2).sum(1)[None, :] - 2 * fg @ fr.T, 0))
    prec = float((dgr <= rr[None, :]).any(1).mean())
    rec = float((dgr.T <= rg[None, :]).any(1).mean())
    return prec, rec


def generate_curv(model, pre, z, nfe):
    """Euler generation; also returns curvature kappa = mean_i ||(x_end - x_start) - v_i||^2 / d."""
    x = z.copy(); vs = []
    for i in range(nfe):
        t = np.full(len(x), i / nfe, np.float32)
        v = e5.velocity(model, x, t, "precond", pre)
        vs.append(v); x = x + v / nfe
    disp = x - z
    kappa = float(np.mean([((disp - v) ** 2).mean() for v in vs]))
    return np.clip(x, -1, 1), kappa


# --------------------------------------------------------------------------- one run
def run(a):
    arm, seed = a.arm, a.seed
    path = os.path.join(a.out, "runs", f"{arm}{a.tag}_seed{seed}.json")
    if os.path.exists(path):
        print("exists", path); return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = a.n
    Y, ylab, Yho, xte, yte = pm.subsets(a.mnist, n)
    Yf = Y.astype(np.float32)
    yy = (Y.astype(np.float64) ** 2).sum(1) / (2 * D)
    cl = e5.load_classifier(EXP5_OUT)
    tst = np.load(os.path.join(EXP5_OUT, "test_feature_stats.npz"))
    e5.FREQS = np.geomspace(1.0, 16.0, 32)
    rng = np.random.default_rng(7000 + seed)
    pre = e5.Precond(Y)
    model = e5.MLP(a.width, rng)
    if a.init:                                   # warm start (reflow fine-tunes its teacher, as in Liu et al.)
        zi = np.load(a.init); arrs = [zi[f"arr_{i}"] for i in range(len(zi.files))]
        model.W, model.b = [w.copy() for w in arrs[:4]], [b.copy() for b in arrs[4:]]
    ema = [p.copy() for p in model.params()]
    opt = e5.Adam(model.params())
    B, eps = a.batch, a.eps
    exposure = np.zeros(n)
    log = dict(refits=[])
    t_start = time.time()

    # geometric semidiscrete potentials (SD arm, SAC warm-up, and the fidelity reference)
    gpath = a.gfile or os.path.join(a.out, "potentials", f"g_geo_n{n}_eps{eps}.npy")
    if os.path.exists(gpath):
        g_geo = np.load(gpath)
    else:
        os.makedirs(os.path.dirname(gpath), exist_ok=True)
        g_geo = fit_sd(lambda x0: x0, Yf, yy, eps, 600, 2048, np.random.default_rng(1), lr=3e-4)
        np.save(gpath, g_geo)
    g_sac = g_geo.copy()
    if arm == "FSAC":
        from fsac import FSAC, init_fit, beta_at
        beta_cur = [0.0]
        fs = FSAC(Y, a.k)
        rec = init_fit(fs, np.random.default_rng(1).standard_normal((8192, D)).astype(np.float32))
        log["fsac_init"] = rec; print(f"  FSAC init (k={a.k}): {rec}", flush=True)
    if arm == "WOT":
        from psot import WienerOT, tau_for_keff
        tau = tau_for_keff(Y, a.keff); psot = WienerOT(Y, tau)
        log["wot"] = dict(keff=a.keff, tau=tau, k_eff=psot.k_eff, max_share=psot.max_share, frac_unused=psot.frac_unused)
        print(f"  WOT k_eff={psot.k_eff:.1f} tau={tau:.3f}: max share {psot.max_share:.2f}, below 1/4 {psot.frac_unused:.4f}", flush=True)
    if arm == "PSOT":
        from psot import PSOT
        psot = PSOT(Y, a.k)
        log["psot"] = dict(k=a.k, max_share=psot.max_share, frac_unused=psot.frac_unused)
        print(f"  PSOT k={a.k}: max share {psot.max_share:.2f}, unused {psot.frac_unused:.4f}", flush=True)
    sac_aligned = False
    if arm == "REFLOW":
        zp = np.load(a.pairs); P0, P1 = zp["x0"], zp["x1"]
        log["reflow"] = dict(pairs=a.pairs, n_pairs=len(P0))

    for s in range(a.steps):
        w = np.ones(B, np.float32)
        x0 = rng.standard_normal((B, D)).astype(np.float32)
        if arm == "IND" or arm == "MAC":
            j = rng.integers(0, n, B)
        elif arm == "REFLOW":
            pi = rng.integers(0, len(P0), B)
            x0 = P0[pi].astype(np.float32)
            j = rng.integers(0, n, B)                # exposure bookkeeping only; targets are the teacher's samples
        elif arm == "MBOT":
            idx = rng.choice(n, B, replace=False)
            _, col = linear_sum_assignment(e5.cost(x0, Yf[idx]))
            j = idx[col]
        elif arm == "FSAC":
            if s >= a.warmup and (s - a.warmup) % a.refit_every == 0:
                beta_cur[0] = beta_at(s + 1, a.warmup, a.steps, a.beta_max)   # piecewise-constant between refits
            beta = beta_cur[0]
            if beta > 0 and (s - a.warmup) % a.refit_every == 0:
                tr = time.time()
                zp = np.random.default_rng(s).standard_normal((8192, D)).astype(np.float32)
                with Swap(model, ema) as mm:
                    pool = np.concatenate([x1hat(mm, pre, zp[i:i + 1024], 0.0) for i in range(0, 8192, 1024)])
                rec = fs.refit(zp, pool, beta)
                rec.update(step=s, seconds=time.time() - tr); log.setdefault("fsac", []).append(rec)
                print(f"  [refit @ {s}] beta {beta:.2f} max share {rec['max_share']:.2f} tv {rec['tv']:.3f} ({rec['seconds']:.0f}s)", flush=True)
            if beta > 0:
                with Swap(model, ema) as mm:
                    xh = x1hat(mm, pre, x0, 0.0)
                j = fs.sample(x0, xh, beta, rng)
            else:
                j = fs.sample(x0, None, 0.0, rng)
        elif arm in ("PSOT", "WOT"):
            j = psot.sample(x0, rng)
        elif arm == "SAMS":
            # ablation: same as SAM but the predictor is frozen at the end of warm-up (a static teacher)
            idx = rng.choice(n, B, replace=False)
            if s == a.warmup:
                frozen = [e_.copy() for e_ in ema]
            if s >= a.warmup:
                with Swap(model, frozen) as mm:
                    pts = x1hat(mm, pre, x0, 0.0)
            else:
                pts = x0
            _, col = linear_sum_assignment(e5.cost(pts, Yf[idx]))
            j = idx[col]
        elif arm == "SAMH":
            # hybrid: match on a mix of the model's prediction and the raw noise (alpha = a.mix)
            idx = rng.choice(n, B, replace=False)
            if s >= a.warmup:
                with Swap(model, ema) as mm:
                    pts = (1 - a.mix) * x1hat(mm, pre, x0, 0.0) + a.mix * x0
            else:
                pts = x0
            _, col = linear_sum_assignment(e5.cost(pts, Yf[idx]))
            j = idx[col]
        elif arm == "SAM":
            # self-aligned minibatch OT: exact matching on the model's own one-step predictions
            # (geometric minibatch OT during warm-up); the batch of data indices is a uniform
            # sample, so the data marginal stays exactly uniform.
            idx = rng.choice(n, B, replace=False)
            if s >= a.warmup:
                with Swap(model, ema) as mm:
                    pts = x1hat(mm, pre, x0, 0.0)
            else:
                pts = x0
            Cb = e5.cost(pts, Yf[idx])
            _, col = linear_sum_assignment(Cb)
            j = idx[col]
            if s >= a.warmup:
                # self-consistency: share of noises matched to the image their own prediction is nearest to
                log.setdefault("agree", []).append(float((col == Cb.argmin(1)).mean()))
        elif arm == "SD":
            j = sample_cat(pm.sd_probs(x0, Yf, yy, g_geo, eps), rng)
        elif arm == "SAC":
            if s >= a.warmup and (s - a.warmup) % a.refit_every == 0:
                tr = time.time()
                with Swap(model, ema) as mm:
                    fn = lambda z: x1hat(mm, pre, z, 0.0)
                    g_sac = fit_sd(fn, Yf, yy, eps, a.refit_iters, 1024, np.random.default_rng(s), g0=g_sac, lr=3e-4)
                    tv, floor = sd_tv(fn, Yf, yy, g_sac, eps, 20000, np.random.default_rng(3))
                sac_aligned = True
                log["refits"].append(dict(step=s, seconds=time.time() - tr, tv=tv, tv_floor=floor))
                print(f"  [refit @ {s}] {time.time()-tr:.0f}s, marginal TV {tv:.4f} (MC floor {floor:.4f})", flush=True)
            if sac_aligned:
                with Swap(model, ema) as mm:
                    pts = x1hat(mm, pre, x0, 0.0)
                j = sample_cat(pm.sd_probs(pts, Yf, yy, g_sac, eps), rng)
            else:
                j = sample_cat(pm.sd_probs(x0, Yf, yy, g_geo, eps), rng)
        x1 = P1[pi].astype(np.float32) if arm == "REFLOW" else Y[j]
        t = rng.random(B).astype(np.float32)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        sk, c = pre.skip(xt, t)
        target = (x1 - sk) / c
        if arm == "MAC" and s >= a.warmup:
            # MAC (Lin et al.): pair error at t = 0 and t = 1, top-k fraction gets weight 1 + lambda
            z0 = np.zeros(B, np.float32); z1 = np.full(B, 0.9, np.float32)   # t = 1 is singular for the preconditioned velocity
            e0 = ((e5.velocity(model, x0, z0, "precond", pre) - (x1 - x0)) ** 2).mean(1)
            e1 = ((e5.velocity(model, 0.1 * x0 + 0.9 * x1, z1, "precond", pre) - (x1 - x0)) ** 2).mean(1)
            sel = np.argsort(e0 + e1)[: int(a.mac_k * B)]
            w[sel] += a.mac_lambda
        np.add.at(exposure, j, w)
        loss, gr = weighted_grads(model, xt, t, target, w)
        lr = a.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * s / a.steps)))
        opt.step(model.params(), gr, lr)
        for e_, p in zip(ema, model.params()):
            e_ *= 0.999; e_ += 0.001 * p
        if s == 199:
            per = (time.time() - t_start) / 200
            print(f"[{arm} seed {seed}] {per*1e3:.1f} ms/step -> ~{per*a.steps/60:.1f} min", flush=True)
        if (s + 1) % 5000 == 0:
            print(f"  step {s+1}, {(time.time()-t_start)/60:.1f} min", flush=True)
    train_min = (time.time() - t_start) / 60

    # ---------------- evaluation (EMA weights)
    if "agree" in log:
        ag = np.array(log.pop("agree"))
        log["agree_by_1000"] = [float(ag[i:i + 1000].mean()) for i in range(0, len(ag), 1000)]
    res = dict(arm=arm + a.tag, seed=seed, n=n, steps=a.steps, batch=B, eps=eps, width=a.width, train_minutes=train_min,
               exposure_chi2=float(n * (((exposure / exposure.sum()) - 1 / n) ** 2).sum()), log=log)
    zr = np.random.default_rng(424242)
    z = zr.standard_normal((a.n_gen, D)).astype(np.float32)
    f_real, _ = cl.features_and_probs(xte[:a.n_gen])
    freq = np.bincount(ylab, minlength=10) / n
    with Swap(model, ema) as mm:
        ev = {}
        for nfe in NFES:
            gimg, kappa = generate_curv(mm, pre, z, nfe)
            f, p = cl.features_and_probs(gimg)
            share = np.bincount(p.argmax(1), minlength=10) / len(p)
            pr, rc = precision_recall(f_real, f)
            d1, d2, _ = pm.pairwise_min2(gimg, Y)
            ev[str(nfe)] = dict(fd=e5.fd(*e5.stats(f), tst["mu"], tst["sigma"]), precision=pr, recall=rc,
                                curvature=kappa, class_tv=float(0.5 * np.abs(share - freq).sum()),
                                low_conf=float((p.max(1) < 0.6).mean()),
                                copy_rate=float((d1 / np.maximum(d2, 1e-12) < 1 / 3).mean()),
                                median_nn_dist=float(np.median(d1)))
            if nfe in (1, 4, 50):
                e5.save_grid(gimg[:64], os.path.join(a.out, "grids", f"{arm}{a.tag}_seed{seed}_N{nfe}.png"))
            print(f"  NFE {nfe:>2}: FD {ev[str(nfe)]['fd']:7.1f}  P {pr:.3f} R {rc:.3f}  curv {kappa:.4f}  "
                  f"classTV {ev[str(nfe)]['class_tv']:.3f}", flush=True)
        res["eval"] = ev
        # realizability / fidelity: does the one-step map land on the image the coupling assigns?
        zf = np.random.default_rng(99).standard_normal((2000, D)).astype(np.float32)
        x1h = x1hat(mm, pre, zf, 0.0)
        _, _, nn = pm.pairwise_min2(x1h, Y)
        geo_assign = pm.sd_probs(zf, Yf, yy, g_geo, eps).argmax(1)
        res["fidelity_geo"] = float((nn == geo_assign).mean())
        res["fidelity_own"] = float((nn == pm.sd_probs(x1h, Yf, yy, g_sac, eps).argmax(1)).mean()) if arm == "SAC" else None
        res["onestep_nn_dist_median"] = float(np.median(np.sqrt(((x1h - Y[nn]) ** 2).sum(1))))
    os.makedirs(os.path.join(a.out, "weights"), exist_ok=True)
    np.savez(os.path.join(a.out, "weights", f"{arm}{a.tag}_seed{seed}.npz"), *ema)
    res["total_minutes"] = (time.time() - t_start) / 60
    json.dump(res, open(path, "w"), indent=1)
    print(f"  saved {path}: fidelity_geo {res['fidelity_geo']:.3f} own {res['fidelity_own']}  "
          f"exposure chi2 {res['exposure_chi2']:.4f}  ({res['total_minutes']:.1f} min)", flush=True)


def sd_tv(fn, Yf, yy, g, eps, nsamp, rng):
    n = len(Yf); probs = np.zeros(n); floor = np.zeros(n)
    for s in range(0, nsamp, 2000):
        x0 = rng.standard_normal((2000, D)).astype(np.float32)
        probs += pm.sd_probs(fn(x0), Yf, yy, g, eps).sum(0)
        floor += np.bincount(rng.integers(0, n, 2000), minlength=n)
    return float(0.5 * np.abs(probs / probs.sum() - 1 / n).sum()), float(0.5 * np.abs(floor / floor.sum() - 1 / n).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist", default="data/mnist.npz")
    ap.add_argument("--out", default="results/mnist/mlp")
    ap.add_argument("--arm", default="SAC")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eps", type=float, default=0.001)
    ap.add_argument("--warmup", type=int, default=2500)
    ap.add_argument("--refit_every", type=int, default=2500)
    ap.add_argument("--refit_iters", type=int, default=250)
    ap.add_argument("--mac_k", type=float, default=0.3)
    ap.add_argument("--mac_lambda", type=float, default=1.0)
    ap.add_argument("--n_gen", type=int, default=2000)
    ap.add_argument("--mix", type=float, default=0.3)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--keff", type=float, default=16)
    ap.add_argument("--beta_max", type=float, default=0.5)
    ap.add_argument("--gfile", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--init", default="")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "grids"), exist_ok=True)
    run(a)


if __name__ == "__main__":
    main()
