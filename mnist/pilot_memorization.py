"""Pilot: does the noise-data coupling change what a flow-matching model memorizes? (CPU, NumPy only)

Couplings (all with the correct data marginal, up to the fitting error reported):
  IND         independent pairing
  MBOT        exact minibatch OT inside each batch (Hungarian, k = B)
  SD-e0.01    entropic semidiscrete coupling to the whole training subset, eps = 0.01
  SD-e0.001   same with eps = 0.001 (close to the hard semidiscrete OT map: one noise region per image)
Semidiscrete coupling: pi(j | x0) = softmax_j((g_j - c(x0, y_j)) / eps), c = ||x0 - y||^2 / (2d), with the
potentials g fitted by stochastic semi-dual ascent so that every training image is used equally often.

Stage 0 (no training): exact closed-form posterior over training images along the path, for each coupling.
For x_t = (1-t) x0 + t y_i, the posterior weight of image i is
    w_i(x_t) ~ phi(x0_i) * pi(i | x0_i),   x0_i = (x_t - t y_i) / (1 - t)
(the Jacobian (1-t)^-d is the same for every i). We report its entropy and the mass on the true image.

Stage 1 (training): the Exp5 NumPy MLP (precond parameterisation) trained on MNIST subsets of size n;
copy rate (nearest / second-nearest training distance < 1/3), distance to train vs to an equal-size
holdout, FD on the Exp5 classifier features, and a loss-based membership-inference AUC at t = 0.5.

    python mnist/pilot_memorization.py --potentials
    python mnist/pilot_memorization.py --stage0
    python mnist/pilot_memorization.py --train --arm SD-e0.001 --n 1000 --seed 0
    python mnist/pilot_memorization.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(__file__))
import exp5_mnist_training as e5  # noqa: E402

D = 784
ARMS = ["IND", "MBOT", "SD-e0.01", "SD-e0.001"]
NS = [200, 1000, 5000]
EXP5_OUT = "assets/fd_classifier"


def lse(z, axis):
    m = z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)


# --------------------------------------------------------------------------- data
def subsets(mnist, n):
    xtr, ytr, xte, yte = e5.load_mnist(mnist)
    perm = np.random.default_rng(2026).permutation(len(xtr))
    tr = perm[:n]
    ho = perm[10000:10000 + n]            # equal-size holdout from the training split, never used
    return xtr[tr], ytr[tr], xtr[ho], xte, yte


# --------------------------------------------------------------------------- semidiscrete potentials
def fit_potentials(Y, eps, iters, batch, seed, log=print):
    """Stochastic semi-dual ascent (Adam) for entropic semidiscrete OT, uniform data weights.
    Score s_ij = (g_j + x0_i . y_j / d - |y_j|^2 / (2d)) / eps  (the |x0|^2 term cancels)."""
    rng = np.random.default_rng(seed)
    n = len(Y)
    Yf = Y.astype(np.float32)
    yy = (Y.astype(np.float64) ** 2).sum(1) / (2 * D)
    g = np.zeros(n)
    m = np.zeros(n); v = np.zeros(n)
    gbar = np.zeros(n); nbar = 0
    lr0 = 0.05 * max(eps, 0.006)   # Adam step in units of g (cost-gap scale)
    for it in range(iters):
        x0 = rng.standard_normal((batch, D)).astype(np.float32)
        s = (g[None, :] + (x0 @ Yf.T).astype(np.float64) / D - yy[None, :]) / eps
        s -= s.max(1, keepdims=True)
        p = np.exp(s); p /= p.sum(1, keepdims=True)
        grad = 1.0 / n - p.mean(0)              # ascent direction
        lr = lr0 * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * it / iters)))
        m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
        g += lr * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v / (1 - 0.999 ** (it + 1))) + 1e-12)
        if it >= iters // 2:
            gbar += g; nbar += 1
        if (it + 1) % max(1, iters // 5) == 0:
            log(f"    iter {it+1}: max|grad|*n {np.abs(grad).max()*n:.3f}")
    return gbar / nbar


def sd_probs(x0, Y, yy, g, eps):
    s = (g[None, :] + (x0 @ Y.T).astype(np.float64) / D - yy[None, :]) / eps
    s -= s.max(1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(1, keepdims=True)


def marginal_tv(Y, g, eps, nsamp, seed):
    """TV between the coupling's data marginal (Monte Carlo) and uniform, and the MC floor for uniform."""
    rng = np.random.default_rng(seed)
    n = len(Y); Yf = Y.astype(np.float32); yy = (Y.astype(np.float64) ** 2).sum(1) / (2 * D)
    counts = np.zeros(n); probs = np.zeros(n); floor = np.zeros(n)
    for s in range(0, nsamp, 2000):
        x0 = rng.standard_normal((2000, D)).astype(np.float32)
        p = sd_probs(x0, Yf, yy, g, eps)
        probs += p.sum(0)
        floor += np.bincount(rng.integers(0, n, 2000), minlength=n)
    tv = 0.5 * np.abs(probs / probs.sum() - 1.0 / n).sum()
    tv_floor = 0.5 * np.abs(floor / floor.sum() - 1.0 / n).sum()
    return float(tv), float(tv_floor)


def potentials(a):
    out = os.path.join(a.out, "potentials"); os.makedirs(out, exist_ok=True)
    info = {}
    for n in NS:
        Y = subsets(a.mnist, n)[0]
        for eps in (0.01, 0.001):
            t0 = time.time()
            iters = {200: 1000, 1000: 1000, 5000: 400}[n]
            print(f"[potentials] n={n} eps={eps} ({iters} iters)", flush=True)
            g = fit_potentials(Y, eps, iters, 2048, seed=n)
            tv, floor = marginal_tv(Y, g, eps, 40000, seed=7)
            np.save(os.path.join(out, f"g_n{n}_eps{eps}.npy"), g)
            info[f"n{n}_eps{eps}"] = dict(tv=tv, tv_mc_floor=floor, seconds=time.time() - t0,
                                          g_range=float(g.max() - g.min()))
            print(f"  TV to uniform {tv:.4f} (MC floor for exact uniform {floor:.4f}), {time.time()-t0:.0f}s", flush=True)
    json.dump(info, open(os.path.join(out, "potentials.json"), "w"), indent=1)


def load_g(a, n, eps):
    return np.load(os.path.join(a.out, "potentials", f"g_n{n}_eps{eps}.npy"))


# --------------------------------------------------------------------------- stage 0: closed-form posterior
def posterior_logw(xt, t, Y, G, yy2, g, eps):
    """log posterior weights over training images at points xt (m, d) and time t (scalar).
    g=None means independent coupling."""
    xy = (xt @ Y.T).astype(np.float64)                         # (m, n)  x_t . y_j
    xx = (xt.astype(np.float64) ** 2).sum(1)                   # (m,)
    nx0 = (xx[:, None] - 2 * t * xy + t * t * yy2[None, :]) / (1 - t) ** 2   # |x0_i|^2, (m, n)
    logw = -0.5 * nx0
    if g is None:
        return logw
    # x0_i . y_j = (xy_j - t G_ij) / (1 - t);  score_ij = (g_j + x0_i.y_j / d - |y_j|^2/(2d)) / eps
    out = np.empty_like(logw)
    for r in range(len(xt)):
        dot = (xy[r][None, :] - t * G) / (1 - t)                # (n_i, n_j)
        sc = (g[None, :] + dot / D - yy2[None, :] / (2 * D)) / eps
        logpi = np.diag(sc) - lse(sc, 1)
        out[r] = logw[r] + logpi
    return out


def stage0(a):
    out = os.path.join(a.out, "stage0"); os.makedirs(out, exist_ok=True)
    ts = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    res = {}
    for n in NS:
        Y = subsets(a.mnist, n)[0].astype(np.float32)
        Y64 = Y.astype(np.float64)
        G = Y64 @ Y64.T
        yy2 = (Y64 ** 2).sum(1)
        M = {200: 300, 1000: 150, 5000: 12}[n]
        for arm in ["IND", "SD-e0.01", "SD-e0.001"]:
            t0 = time.time()
            eps = None if arm == "IND" else float(arm.split("e")[-1])
            g = None if eps is None else load_g(a, n, eps)
            rng = np.random.default_rng(11)
            x0 = rng.standard_normal((M, D)).astype(np.float32)
            if g is None:
                idx = rng.integers(0, n, M)
            else:
                p = sd_probs(x0, Y, yy2 / (2 * D), g, eps)
                idx = np.array([rng.choice(n, p=pi) for pi in p])
            ent, mass = [], []
            for t in ts:
                xt = ((1 - t) * x0 + t * Y[idx]).astype(np.float32)
                lw = posterior_logw(xt, t, Y, G, yy2, g, eps)
                lw -= lse(lw, 1)[:, None]
                w = np.exp(lw)
                ent.append(float((-(w * np.where(w > 0, lw, 0)).sum(1)).mean() / np.log(n)))
                mass.append(float(w[np.arange(M), idx].mean()))
            res[f"n{n}_{arm}"] = dict(t=ts.tolist(), norm_entropy=ent, mass_on_true=mass, M=M,
                                      seconds=time.time() - t0)
            print(f"[stage0] n={n} {arm}: entropy/log n {np.round(ent, 3).tolist()}  ({time.time()-t0:.0f}s)", flush=True)
            json.dump(res, open(os.path.join(out, "stage0.json"), "w"), indent=1)


# --------------------------------------------------------------------------- stage 1: training
def make_coupler(arm, Y, a, n):
    Yf = Y.astype(np.float32)
    yy = (Y.astype(np.float64) ** 2).sum(1) / (2 * D)
    if arm.startswith("SD"):
        eps = float(arm.split("e")[-1])
        g = load_g(a, n, eps)

        def f(rng, B):
            x0 = rng.standard_normal((B, D)).astype(np.float32)
            p = sd_probs(x0, Yf, yy, g, eps)
            cdf = np.cumsum(p, 1)
            u = rng.random(B)[:, None] * cdf[:, -1:]
            j = np.minimum((cdf < u).sum(1), n - 1)
            return x0, j
        return f

    def f(rng, B):
        idx = rng.choice(n, B, replace=False)
        x0 = rng.standard_normal((B, D)).astype(np.float32)
        if arm == "MBOT":
            _, col = linear_sum_assignment(e5.cost(x0, Yf[idx]))
            return x0, idx[col]
        return x0, idx
    return f


def pairwise_min2(G, R, chunk=500):
    """Nearest and second-nearest L2 distance from rows of G to rows of R, and nearest index."""
    rr = (R.astype(np.float64) ** 2).sum(1)
    d1 = np.empty(len(G)); d2 = np.empty(len(G)); i1 = np.empty(len(G), int)
    for s in range(0, len(G), chunk):
        x = G[s:s + chunk].astype(np.float64)
        d = (x ** 2).sum(1)[:, None] + rr[None, :] - 2 * x @ R.T.astype(np.float64)
        d = np.sqrt(np.maximum(d, 0))
        part = np.partition(d, 1, axis=1)
        d1[s:s + chunk], d2[s:s + chunk] = part[:, 0], part[:, 1]
        i1[s:s + chunk] = d.argmin(1)
    return d1, d2, i1


def memo_metrics(gen, Ytr, Yho):
    d1, d2, i1 = pairwise_min2(gen, Ytr)
    h1, _, _ = pairwise_min2(gen, Yho)
    copy = d1 / np.maximum(d2, 1e-12) < 1.0 / 3.0
    return dict(copy_rate=float(copy.mean()), median_ratio_d1_d2=float(np.median(d1 / np.maximum(d2, 1e-12))),
                copy_rate_half=float((d1 / np.maximum(d2, 1e-12) < 0.5).mean()),
                distinct_copied=int(len(np.unique(i1[copy]))),
                median_d_train=float(np.median(d1)), median_d_holdout=float(np.median(h1)),
                closer_to_train_frac=float((d1 < h1).mean())), i1, copy


def mia_auc(model, pre, members, nonmembers, rng, t=0.5, draws=8):
    def loss(X):
        L = np.zeros(len(X))
        for _ in range(draws):
            z = rng.standard_normal(X.shape).astype(np.float32)
            tt = np.full(len(X), t, np.float32)
            xt = (1 - t) * z + t * X
            sk, c = pre.skip(xt, tt)
            x1hat = sk + c * model.forward(xt, tt)
            L += ((x1hat - X) ** 2).mean(1)
        return L / draws
    lm, ln = loss(members), loss(nonmembers)
    # AUC that a member has lower loss than a non-member
    allv = np.concatenate([lm, ln]); ranks = allv.argsort().argsort() + 1
    auc = 1 - (ranks[:len(lm)].sum() - len(lm) * (len(lm) + 1) / 2) / (len(lm) * len(ln))
    return float(auc), float(lm.mean()), float(ln.mean())


def train(a):
    arm, n, seed = a.arm, a.n, a.seed
    path = os.path.join(a.out, "runs", f"{arm}_n{n}_seed{seed}.json")
    if os.path.exists(path):
        print("done already", path); return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Y, ylab, Yho, xte, yte = subsets(a.mnist, n)
    cl = e5.load_classifier(EXP5_OUT)
    tst = np.load(os.path.join(EXP5_OUT, "test_feature_stats.npz"))
    e5.FREQS = np.geomspace(1.0, 16.0, 32)
    rng = np.random.default_rng(5000 + seed)
    pre = e5.Precond(Y)
    model = e5.MLP(a.width, rng)
    ema = [p.copy() for p in model.params()]
    opt = e5.Adam(model.params())
    coupler = make_coupler(arm, Y, a, n)
    B = a.batch
    exposure = np.zeros(n)
    ckpts = sorted(set(a.ckpts + [a.steps]))
    evals = []
    zfix = np.random.default_rng(424242).standard_normal((a.n_gen, D)).astype(np.float32)
    t_start = time.time(); losses = []

    def evaluate(step, final=False):
        W, b = model.W, model.b
        live = [p.copy() for p in model.params()]
        nW = len(model.W)
        model.W, model.b = [e.copy() for e in ema[:nW]], [e.copy() for e in ema[nW:]]
        gen = e5.generate(model, zfix if final else zfix[:1000], 50, "precond", pre)
        mm, i1, copy = memo_metrics(gen, Y, Yho)
        f, _ = cl.features_and_probs(gen)
        mm["fd"] = e5.fd(*e5.stats(f), tst["mu"], tst["sigma"])
        mm["step"] = step
        if final:
            mrng = np.random.default_rng(99)
            k = min(n, 1000)
            auc, lm, ln = mia_auc(model, pre, Y[:k], Yho[:k], mrng)
            mm.update(mia_auc_t05=auc, loss_members=lm, loss_nonmembers=ln)
            e5.save_grid(gen[:64], os.path.join(a.out, "grids", f"{arm}_n{n}_seed{seed}.png"))
            os.makedirs(os.path.join(a.out, "samples"), exist_ok=True)
            np.save(os.path.join(a.out, "samples", f"{arm}_n{n}_seed{seed}.npy"), gen.astype(np.float16))
            # does exposure predict being copied? (only meaningful for non-uniform exposure)
            cnt = np.bincount(i1[copy], minlength=n)
            mm["exposure_copy_corr"] = float(np.corrcoef(exposure, cnt)[0, 1]) if cnt.std() > 0 and exposure.std() > 0 else None
            mm["exposure_cv"] = float(exposure.std() / exposure.mean())
        model.W, model.b = live[:nW], live[nW:]
        evals.append(mm)
        print(f"  [eval step {step}] copy {mm['copy_rate']:.3f}  closer-to-train {mm['closer_to_train_frac']:.3f}  "
              f"d_tr {mm['median_d_train']:.2f} d_ho {mm['median_d_holdout']:.2f}  FD {mm['fd']:.1f}"
              + (f"  MIA-AUC {mm['mia_auc_t05']:.3f}" if final else ""), flush=True)

    print(f"[{arm} n={n} seed={seed}] {a.steps} steps, B={B}", flush=True)
    for s in range(a.steps):
        x0, j = coupler(rng, B)
        x1 = Y[j]
        np.add.at(exposure, j, 1)
        t = rng.random(B).astype(np.float32)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        sk, c = pre.skip(xt, t)
        loss, gr = model.grads(xt, t, (x1 - sk) / c)
        lr = a.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * s / a.steps)))
        opt.step(model.params(), gr, lr)
        for e_, p in zip(ema, model.params()):
            e_ *= 0.999; e_ += 0.001 * p
        losses.append(loss)
        if s == 199:
            per = (time.time() - t_start) / 200
            print(f"  {per*1e3:.1f} ms/step -> projected {per*a.steps/60:.1f} min", flush=True)
        if (s + 1) in ckpts:
            evaluate(s + 1, final=(s + 1 == a.steps))
    res = dict(arm=arm, n=n, seed=seed, steps=a.steps, batch=B, width=a.width, lr=a.lr,
               train_minutes=(time.time() - t_start) / 60, final_loss=float(np.mean(losses[-500:])),
               evals=evals)
    json.dump(res, open(path, "w"), indent=1)
    print(f"  saved {path} ({res['train_minutes']:.1f} min)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist", default="data/mnist.npz")
    ap.add_argument("--out", default="results/pilot_memorization")
    ap.add_argument("--potentials", action="store_true")
    ap.add_argument("--stage0", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--arm", default="IND")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--n_gen", type=int, default=2000)
    ap.add_argument("--ckpts", type=int, nargs="*", default=[1000, 2500, 5000, 7500, 10000])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.potentials:
        potentials(a)
    if a.stage0:
        stage0(a)
    if a.train:
        train(a)


if __name__ == "__main__":
    main()
