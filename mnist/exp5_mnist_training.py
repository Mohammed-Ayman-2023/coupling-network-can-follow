"""Experiment 5: does a flow model trained on MNIST inherit the class tilt of truncated Sinkhorn?

NumPy/SciPy/scikit-learn only (no PyTorch), CPU. One run = one (arm, seed).

    python mnist/prepare_mnist.py --src <folder with the 4 MNIST .gz files> --out data/mnist.npz
    python mnist/exp5_mnist_training.py --setup                      # tests, classifier, references
    python mnist/exp5_mnist_training.py --arm SK-5 --seed 0          # one run
    python mnist/exp5_mnist_training.py --all --seeds 0 1            # every arm
    python mnist/exp5_mnist_training.py --analyze                    # tables and figures

Coupling (each step): k = B images and k noise points, cost C = ||x - y||^2 / (2d), absolute eps.
Sinkhorn in the log domain from g = 0; one target per source drawn from its row of the plan
(Chen & Levine, Algorithm 1, with B = k). Rows of the plan are exact; columns are exact only when
Sinkhorn has converged. Rounding follows Altschuler, Weed & Rigollet (2017, Algorithm 2).

Differences from the written specification (because this machine has no PyTorch and 2 CPU cores):
  * velocity MLP width is a flag (default 512 instead of 1024) and steps a flag (default 10,000);
  * the network output is preconditioned (class Precond, flag --param precond, default): it predicts
    a correction to a closed-form per-pixel Gaussian estimate of the clean image, and
    v = (x1_hat - x_t)/(1 - t). This has the same population minimiser as velocity prediction, so
    the flow and the predicted tilt are unchanged. With this MLP, predicting v directly (--param v,
    the original specification) left speckle noise in every sample, with FD near the clipped-noise
    baseline; plain clean-image prediction (--param x1) gave blurry average digits;
  * time-embedding frequencies run from 1 to 16 instead of 1 to 1000 (flag --fmax); no difference
    was seen at 2,000 steps, and 16 was used for the longer check runs;
  * the frozen classifier is scikit-learn's MLPClassifier instead of a CNN
    (784-512-128-10); its 128-d hidden layer gives the features for the Frechet distance (FD).
Everything else (data scaling, noise, eps, arms, time embedding, EMA, lr schedule, clipping,
evaluation) follows the specification.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
from scipy.linalg import sqrtm
from scipy.optimize import linear_sum_assignment

D = 784
ARMS = {
    "IND": dict(kind="ind"),
    "LP": dict(kind="lp"),
    "SK-5": dict(kind="sk", L=5),
    "SK-10": dict(kind="sk", L=10),
    "SK-20": dict(kind="sk", L=20),
    "SK-CONV": dict(kind="conv"),
    "SK-5-ROUND": dict(kind="sk", L=5, round=True),
}
EVAL_N = [1, 2, 4, 10, 50]


# --------------------------------------------------------------------------- data
def load_mnist(path):
    z = np.load(path)
    def prep(x):
        return (x.reshape(len(x), -1).astype(np.float32) / 127.5) - 1.0
    return prep(z["x_train"]), z["y_train"].astype(np.int64), prep(z["x_test"]), z["y_test"].astype(np.int64)


# --------------------------------------------------------------------------- optimal transport
def cost(x, y):
    """C = ||x - y||^2 / (2d), float64."""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    return ((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2.0 * x @ y.T) / (2.0 * x.shape[1])


def _lse(z, axis):
    m = z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)


class Sinkhorn:
    """Log-domain Sinkhorn with uniform marginals, potentials scaled by 1/eps, started from g = 0."""

    def __init__(self, C, eps):
        self.k = C.shape[0]
        self.Ce = C / eps
        self.logk = np.log(self.k)
        self.b = np.zeros(self.k)   # g / eps
        self.a = np.zeros(self.k)   # f / eps
        self.iters = 0

    def step(self, n=1):
        for _ in range(n):
            self.a = -(_lse(self.b[None, :] - self.Ce, 1) - self.logk)
            self.b = -(_lse(self.a[:, None] - self.Ce, 0) - self.logk)
        self.iters += n

    def rows(self):
        """Row-conditional plan r[i, j] = softmax_j(b_j - Ce_ij); the plan is P = r / k."""
        z = self.b[None, :] - self.Ce
        z = z - z.max(1, keepdims=True)
        r = np.exp(z)
        return r / r.sum(1, keepdims=True)


def violation(P):
    k = P.shape[0]
    return 0.5 * np.abs(P.sum(0) - 1.0 / k).sum()


def chi2(P):
    """chi^2 divergence of the plan's data marginal from uniform (SD-FM's error measure)."""
    k = P.shape[0]
    c = P.sum(0)
    return float(k * ((c - 1.0 / k) ** 2).sum())


def round_plan(P):
    """Altschuler-Weed-Rigollet rounding to U(1/k, 1/k)."""
    k = P.shape[0]
    a = 1.0 / k
    P = P * np.minimum(1.0, a / P.sum(1))[:, None]
    P = P * np.minimum(1.0, a / P.sum(0))[None, :]
    er = np.maximum(a - P.sum(1), 0.0)   # non-negative in exact arithmetic; clip rounding noise
    ec = np.maximum(a - P.sum(0), 0.0)
    s = er.sum()
    if s > 1e-15:
        P = P + np.outer(er, ec) / s
    return P


def sample_rows(P, rng):
    cdf = np.cumsum(P, 1)
    cdf /= cdf[:, -1:]
    u = rng.random(P.shape[0])
    return np.minimum((cdf < u[:, None]).sum(1), P.shape[0] - 1)


def couple(arm, x, y, eps, rng):
    """Return target index for every source, the plan's violation and chi^2, iterations used."""
    k = x.shape[0]
    spec = ARMS[arm]
    if spec["kind"] == "ind":
        return np.arange(k), 0.0, 0.0, 0
    C = cost(x, y)
    if spec["kind"] == "lp":
        _, j = linear_sum_assignment(C)
        return j, 0.0, 0.0, 0
    sk = Sinkhorn(C, eps)
    if spec["kind"] == "conv":
        while True:
            sk.step(5)
            P = sk.rows() / k
            if violation(P) < 1e-3 or sk.iters >= 500:
                break
    else:
        sk.step(spec["L"])
        P = sk.rows() / k
    d, c2 = violation(P), chi2(P)
    if spec.get("round"):
        P = round_plan(P)
    return sample_rows(P, rng), d, c2, sk.iters


# --------------------------------------------------------------------------- velocity model (NumPy MLP)
FREQS = np.geomspace(1.0, 1000.0, 32)   # replaced in main() from --fmax


def time_embed(t):
    ang = 2.0 * np.pi * t[:, None] * FREQS[None, :]
    return np.concatenate([np.sin(ang), np.cos(ang)], 1).astype(np.float32)


def silu(z):
    s = 1.0 / (1.0 + np.exp(-z))
    return z * s, s * (1.0 + z * (1.0 - s))


class MLP:
    def __init__(self, width, rng):
        sizes = [D + 64, width, width, width, D]
        self.W = [(rng.standard_normal((a, b)) / np.sqrt(a)).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]

    def params(self):
        return self.W + self.b

    def forward(self, x, t, cache=False):
        h = np.concatenate([x, time_embed(t)], 1)
        acts, ders = [h], []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            if i < len(self.W) - 1:
                h, dz = silu(z)
                ders.append(dz)
            else:
                h = z
            acts.append(h)
        return (h, acts, ders) if cache else h

    def grads(self, x, t, target):
        out, acts, ders = self.forward(x, t, cache=True)
        n = x.shape[0]
        diff = out - target
        loss = float((diff ** 2).mean())
        delta = (2.0 / diff.size) * diff
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ delta
            gb[i] = delta.sum(0)
            if i > 0:
                delta = (delta @ self.W[i].T) * ders[i - 1]
        return loss, gW + gb


class Adam:
    def __init__(self, params):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads, lr, clip=1.0):
        norm = np.sqrt(sum(float((g.astype(np.float64) ** 2).sum()) for g in grads))
        scale = min(1.0, clip / (norm + 1e-12))
        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            g = g * scale
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= (lr * (m / c1) / (np.sqrt(v / c2) + 1e-8)).astype(np.float32)
        return norm


class Precond:
    """Preconditioned clean-image prediction (in the spirit of Karras et al., 2022).

    Per pixel, if x1 were N(mu, s2), then E[x1 | x_t] = mu + a(t) (x_t - t mu) with
    a(t) = t s2 / (t^2 s2 + (1-t)^2), and the posterior std is c(t) = sqrt(s2 (1-t)^2 / (t^2 s2 + (1-t)^2)).
    The network F learns the correction: x1_hat = skip + c(t) F(x_t, t), trained on the target
    (x1 - skip) / c(t). Any such parameterisation has the same population minimiser E[x1 | x_t],
    hence the same velocity field v = (E[x1 | x_t] - x_t) / (1 - t)."""

    def __init__(self, xtr):
        self.mu = xtr.mean(0).astype(np.float32)
        self.s2 = np.maximum(xtr.var(0), 1e-3).astype(np.float32)

    def coeffs(self, t):
        t = t[:, None].astype(np.float32)
        den = t * t * self.s2 + (1 - t) ** 2
        skip_a = t * self.s2 / den
        c = np.sqrt(self.s2 * (1 - t) ** 2 / den)
        return skip_a, c

    def skip(self, x, t):
        a, c = self.coeffs(t)
        return self.mu + a * (x - t[:, None] * self.mu), c


def velocity(model, x, t, param, pre=None):
    """Velocity field. 'v': the network outputs v. 'x1': it outputs the clean image.
    'precond': x1_hat = skip + c F (class Precond). For x1 and precond, v = (x1_hat - x_t) / (1 - t);
    Euler never evaluates t = 1, so 1 - t >= 1/N."""
    out = model.forward(x, t)
    if param == "v":
        return out
    if param == "precond":
        sk, c = pre.skip(x, t)
        out = sk + c * out
    return (out - x) / (1.0 - t)[:, None]


def generate(model, z, nfe, param, pre=None, chunk=1000):
    out = np.empty_like(z)
    for s in range(0, len(z), chunk):
        x = z[s:s + chunk].copy()
        for i in range(nfe):
            t = np.full(len(x), i / nfe, np.float32)
            x = x + velocity(model, x, t, param, pre) / nfe
        out[s:s + chunk] = x
    return np.clip(out, -1.0, 1.0)


# --------------------------------------------------------------------------- classifier and FD
class Classifier:
    def __init__(self, coefs, intercepts):
        self.W = [c.astype(np.float32) for c in coefs]
        self.b = [c.astype(np.float32) for c in intercepts]

    def features_and_probs(self, x, chunk=2000):
        feats, probs = [], []
        for s in range(0, len(x), chunk):
            h = x[s:s + chunk]
            for i in range(len(self.W) - 1):
                h = np.maximum(h @ self.W[i] + self.b[i], 0)
            z = h @ self.W[-1] + self.b[-1]
            z = z - z.max(1, keepdims=True)
            p = np.exp(z)
            feats.append(h)
            probs.append(p / p.sum(1, keepdims=True))
        return np.concatenate(feats), np.concatenate(probs)


def stats(f):
    f = f.astype(np.float64)
    return f.mean(0), np.cov(f, rowvar=False)


def fd(mu1, s1, mu2, s2):
    eye = 1e-6 * np.eye(len(mu1))
    covmean = sqrtm((s1 + eye) @ (s2 + eye))
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2.0 * covmean))


# --------------------------------------------------------------------------- setup
def unit_tests(xtr):
    rng = np.random.default_rng(7)
    out = {}
    y = xtr[rng.choice(len(xtr), 256, replace=False)]
    x = rng.standard_normal((256, D)).astype(np.float32)
    C = cost(x, y)
    for eps in (0.001, 0.002):
        sk = Sinkhorn(C, eps)
        rows_ok = True
        for L in (0, 1, 5, 20):
            sk.step(L - sk.iters) if L > sk.iters else None
            P = sk.rows() / 256
            rows_ok &= bool(np.abs(P.sum(1) - 1 / 256).max() < 1e-12)
        sk.step(4000 - sk.iters)
        col = float(np.abs(sk.rows().sum(0) / 256 - 1 / 256).max())
        Pr = round_plan(Sinkhorn_rows(C, eps, 5) / 256)
        out[f"eps={eps}"] = dict(rows_exact=rows_ok, colsum_err_L4000=col,
                                 rounded_row_err=float(np.abs(Pr.sum(1) - 1 / 256).max()),
                                 rounded_col_err=float(np.abs(Pr.sum(0) - 1 / 256).max()),
                                 rounded_min=float(Pr.min()))
    # log-sum-exp implementation agrees with scipy
    from scipy.special import logsumexp
    zz = rng.standard_normal((50, 70)) * 30
    out["lse_matches_scipy"] = bool(np.allclose(_lse(zz, 1), logsumexp(zz, 1)) and np.allclose(_lse(zz, 0), logsumexp(zz, 0)))
    # row sampler matches the plan
    P = np.full((4, 3), 0.0); P[:, 0], P[:, 1], P[:, 2] = 0.2, 0.3, 0.5
    draws = np.stack([sample_rows(P, rng) for _ in range(20000)])
    freq = np.stack([(draws == j).mean() for j in range(3)])
    out["row_sampler_max_err"] = float(np.abs(freq - np.array([0.2, 0.3, 0.5])).max())
    # gradient check of the MLP backprop
    m = MLP(16, np.random.default_rng(1))
    xb = rng.standard_normal((6, D)).astype(np.float32); tb = rng.random(6).astype(np.float32)
    tg = rng.standard_normal((6, D)).astype(np.float32)
    m.W = [w.astype(np.float64) for w in m.W]; m.b = [b.astype(np.float64) for b in m.b]
    _, g = m.grads(xb.astype(np.float64), tb, tg)
    errs = []
    for li in range(4):
        for _ in range(4):
            a_, b_ = rng.integers(m.W[li].shape[0]), rng.integers(m.W[li].shape[1])
            old = m.W[li][a_, b_]
            m.W[li][a_, b_] = old + 1e-6; lp = float(((m.forward(xb, tb) - tg) ** 2).mean())
            m.W[li][a_, b_] = old - 1e-6; lm = float(((m.forward(xb, tb) - tg) ** 2).mean())
            m.W[li][a_, b_] = old
            errs.append(abs((lp - lm) / 2e-6 - g[li][a_, b_]) / (abs(g[li][a_, b_]) + 1e-8))
    out["mlp_gradcheck_max_rel_err"] = float(max(errs))
    ok = (all(v["rows_exact"] and v["colsum_err_L4000"] < 1e-6 and v["rounded_row_err"] < 1e-12
              and v["rounded_col_err"] < 1e-12 and v["rounded_min"] >= 0 for k, v in out.items() if k.startswith("eps"))
          and out["lse_matches_scipy"] and out["row_sampler_max_err"] < 0.01 and out["mlp_gradcheck_max_rel_err"] < 1e-4)
    out["all_pass"] = bool(ok)
    return out


def Sinkhorn_rows(C, eps, L):
    sk = Sinkhorn(C, eps)
    sk.step(L)
    return sk.rows()


def setup(a):
    xtr, ytr, xte, yte = load_mnist(a.mnist)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ut = unit_tests(xtr)
    print("unit tests:", json.dumps(ut, indent=1))
    if not ut["all_pass"]:
        raise SystemExit("unit tests failed")
    from sklearn.neural_network import MLPClassifier
    clf = MLPClassifier(hidden_layer_sizes=(512, 128), activation="relu", solver="adam", alpha=1e-3,
                        batch_size=128, learning_rate_init=1e-3, max_iter=30, random_state=0)
    clf.fit(xtr, ytr)
    acc = float((clf.predict(xte) == yte).mean())
    print(f"classifier test accuracy {acc:.4f}")
    np.savez(os.path.join(a.out, "classifier.npz"), *[c for c in clf.coefs_], *[b for b in clf.intercepts_])
    cl = Classifier(clf.coefs_, clf.intercepts_)
    rng = np.random.default_rng(123)
    f_te, _ = cl.features_and_probs(xte)
    mu_te, s_te = stats(f_te)
    np.savez(os.path.join(a.out, "test_feature_stats.npz"), mu=mu_te, sigma=s_te)
    f_tr, _ = cl.features_and_probs(xtr[rng.choice(len(xtr), 10000, replace=False)])
    fd_real = fd(*stats(f_tr), mu_te, s_te)
    # calibration baselines
    mu_x, cov_x = xtr.mean(0).astype(np.float64), np.cov(xtr[:20000].astype(np.float64), rowvar=False)
    gauss = rng.multivariate_normal(mu_x, cov_x, size=10000, method="eigh").astype(np.float32)
    fd_gauss = fd(*stats(cl.features_and_probs(np.clip(gauss, -1, 1))[0]), mu_te, s_te)
    noise = np.clip(rng.standard_normal((10000, D)), -1, 1).astype(np.float32)
    fd_noise = fd(*stats(cl.features_and_probs(noise)[0]), mu_te, s_te)
    norms = np.linalg.norm(xtr, axis=1)
    ref = dict(classifier_test_acc=acc, fd_train_vs_test=fd_real, fd_gaussian_baseline=fd_gauss,
               fd_clipped_noise=fd_noise, lownorm_threshold=float(np.quantile(norms, 0.25)),
               class_freq=np.bincount(ytr, minlength=10).astype(float).tolist(),
               unit_tests=ut, seconds=time.time() - t0,
               machine=dict(platform=platform.platform(), processor=platform.processor(), cpus=os.cpu_count(),
                            python=sys.version.split()[0], numpy=np.__version__))
    ref["class_freq"] = (np.array(ref["class_freq"]) / len(ytr)).tolist()
    json.dump(ref, open(os.path.join(a.out, "reference.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in ref.items() if k != "unit_tests"}, indent=1))


def load_classifier(out):
    z = np.load(os.path.join(out, "classifier.npz"))
    arrs = [z[f"arr_{i}"] for i in range(len(z.files))]
    n = len(arrs) // 2
    return Classifier(arrs[:n], arrs[n:])


# --------------------------------------------------------------------------- one run
def run(a, arm, seed):
    path = os.path.join(a.out, "runs", f"{arm}_seed{seed}.json")
    if os.path.exists(path):
        print(f"[{arm} seed {seed}] already done, skipping")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    xtr, ytr, xte, yte = load_mnist(a.mnist)
    ref = json.load(open(os.path.join(a.out, "reference.json")))
    cl = load_classifier(a.out)
    tst = np.load(os.path.join(a.out, "test_feature_stats.npz"))
    thr = ref["lownorm_threshold"]
    lownorm = np.linalg.norm(xtr, axis=1) <= thr
    rng = np.random.default_rng(1000 + seed)
    pre = Precond(xtr)
    model = MLP(a.width, rng)
    ema = [p.copy() for p in model.params()]
    opt = Adam(model.params())
    k = a.k
    cls_counts = np.zeros(10)
    low_count, n_targets = 0.0, 0
    deltas, chis, iters, losses = [], [], [], []
    t_couple = t_model = 0.0
    t_start = time.time()
    print(f"[{arm} seed {seed}] {a.steps} steps, width {a.width}, k = B = {k}, eps = {a.eps}", flush=True)
    for s in range(a.steps):
        idx = rng.choice(len(xtr), k, replace=False)
        y, lab = xtr[idx], ytr[idx]
        x0 = rng.standard_normal((k, D)).astype(np.float32)
        tc = time.time()
        j, dlt, c2, it = couple(arm, x0, y, a.eps, rng)
        t_couple += time.time() - tc
        x1 = y[j]
        cls_counts += np.bincount(lab[j], minlength=10)
        low_count += lownorm[idx][j].sum()
        n_targets += k
        deltas.append(dlt); chis.append(c2); iters.append(it)
        tm = time.time()
        t = rng.random(k).astype(np.float32)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        if a.param == "v":
            target = x1 - x0
        elif a.param == "x1":
            target = x1
        else:
            sk, c = pre.skip(xt, t)
            target = (x1 - sk) / c
        loss, g = model.grads(xt, t, target)
        lr = a.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * s / a.steps)))
        opt.step(model.params(), g, lr)
        for e, p in zip(ema, model.params()):
            e *= 0.999; e += 0.001 * p
        t_model += time.time() - tm
        losses.append(loss)
        if s == 199:
            per = (time.time() - t_start) / 200
            print(f"  first 200 steps: {per*1e3:.1f} ms/step -> projected {per*a.steps/60:.1f} min", flush=True)
        if (s + 1) % 1000 == 0:
            print(f"  step {s+1}: loss {np.mean(losses[-1000:]):.4f}, {(time.time()-t_start)/60:.1f} min", flush=True)
    train_time = time.time() - t_start
    # evaluate the EMA model
    nW = len(model.W)
    model.W, model.b = ema[:nW], ema[nW:]
    erng = np.random.default_rng(424242)
    z = erng.standard_normal((a.n_gen, D)).astype(np.float32)
    freq = np.array(ref["class_freq"])
    ev = {}
    te = time.time()
    for nfe in EVAL_N:
        gimg = generate(model, z, nfe, a.param, pre)
        f, p = cl.features_and_probs(gimg)
        pred = p.argmax(1)
        conf = p.max(1) >= 0.6
        share = np.bincount(pred, minlength=10) / len(pred)
        share_conf = np.bincount(pred[conf], minlength=10) / max(conf.sum(), 1)
        ev[nfe] = dict(fd=fd(*stats(f), tst["mu"], tst["sigma"]),
                       class_share=share.tolist(), tilt_pp=(100 * (share - freq)).tolist(),
                       tilt_conf_pp=(100 * (share_conf - freq)).tolist(),
                       low_conf_frac=float(1 - conf.mean()),
                       lownorm_share=float((np.linalg.norm(gimg, axis=1) <= thr).mean()),
                       img_mean=float(gimg.mean()), img_std=float(gimg.std()))
        if nfe == 50:
            save_grid(gimg[:64], os.path.join(a.out, "grids", f"{arm}_seed{seed}_N50.png"))
        del gimg, f, p
    pred_share = cls_counts / cls_counts.sum()
    res = dict(arm=arm, seed=seed, steps=a.steps, width=a.width, k=k, eps=a.eps, lr=a.lr, param=a.param, fmax=a.fmax,
               train_seconds=train_time, eval_seconds=time.time() - te,
               ms_per_step_couple=1e3 * t_couple / a.steps, ms_per_step_model=1e3 * t_model / a.steps,
               final_loss=float(np.mean(losses[-500:])), mean_delta=float(np.mean(deltas)),
               mean_chi2=float(np.mean(chis)), mean_iters=float(np.mean(iters)),
               predicted_class_share=pred_share.tolist(), predicted_tilt_pp=(100 * (pred_share - freq)).tolist(),
               predicted_lownorm_share=float(low_count / n_targets),
               lownorm_share_data=float(lownorm.mean()), eval={str(n): v for n, v in ev.items()})
    json.dump(res, open(path, "w"), indent=1)
    e50 = ev[50]
    print(f"  done: train {train_time/60:.1f} min (couple {res['ms_per_step_couple']:.1f} ms, model "
          f"{res['ms_per_step_model']:.1f} ms per step); FD@50 {e50['fd']:.2f}; low-conf {e50['low_conf_frac']:.3f}; "
          f"tilt@50 digit0 {e50['tilt_pp'][0]:+.2f} digit1 {e50['tilt_pp'][1]:+.2f} pp "
          f"(predicted {res['predicted_tilt_pp'][0]:+.2f}, {res['predicted_tilt_pp'][1]:+.2f})", flush=True)


def save_grid(imgs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = int(np.sqrt(len(imgs)))
    tile = np.ones((n * 29 + 1, n * 29 + 1))
    for i in range(n * n):
        r, c = divmod(i, n)
        tile[1 + r * 29:1 + r * 29 + 28, 1 + c * 29:1 + c * 29 + 28] = (imgs[i].reshape(28, 28) + 1) / 2
    plt.imsave(path, tile, cmap="gray", vmin=0, vmax=1)


# --------------------------------------------------------------------------- analysis
def analyze(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = json.load(open(os.path.join(a.out, "reference.json")))
    runs = [json.load(open(os.path.join(a.out, "runs", f))) for f in sorted(os.listdir(os.path.join(a.out, "runs")))
            if f.endswith(".json")]
    arms = [x for x in ARMS if any(r["arm"] == x for r in runs)]
    lines = ["# Experiment 5 summary", "",
             f"Classifier test accuracy {ref['classifier_test_acc']:.4f}. Reference FD: train vs test "
             f"{ref['fd_train_vs_test']:.3f}; Gaussian baseline {ref['fd_gaussian_baseline']:.2f}; clipped noise "
             f"{ref['fd_clipped_noise']:.2f}.", ""]
    hdr = "| Arm | Seeds | ms/step couple | ms/step model | mean delta | mean chi2 | iters | " + \
          " | ".join(f"FD N={n}" for n in EVAL_N) + " | low-conf N=50 |"
    lines += [hdr, "|" + "---|" * (8 + len(EVAL_N))]
    csv = ["arm,seed,class,predicted_tilt_pp,observed_tilt_pp_N50,observed_tilt_conf_pp_N50"]
    for arm in arms:
        g = [r for r in runs if r["arm"] == arm]
        def ms(f):
            v = np.array([f(r) for r in g]); return f"{v.mean():.2f}" + (f" ± {v.std():.2f}" if len(v) > 1 else "")
        lines.append(f"| {arm} | {len(g)} | {ms(lambda r: r['ms_per_step_couple'])} | {ms(lambda r: r['ms_per_step_model'])} | "
                     f"{ms(lambda r: r['mean_delta'])} | {ms(lambda r: r['mean_chi2'])} | {ms(lambda r: r['mean_iters'])} | " +
                     " | ".join(ms(lambda r, n=n: r['eval'][str(n)]['fd']) for n in EVAL_N) +
                     f" | {ms(lambda r: r['eval']['50']['low_conf_frac'])} |")
        for r in g:
            for q in range(10):
                csv.append(f"{arm},{r['seed']},{q},{r['predicted_tilt_pp'][q]:.4f},{r['eval']['50']['tilt_pp'][q]:.4f},"
                           f"{r['eval']['50']['tilt_conf_pp'][q]:.4f}")
    lines += ["", "## Class tilt at N = 50 (percentage points; predicted from the plans / observed in samples)", "",
              "| Arm | " + " | ".join(f"digit {q}" for q in range(10)) + " | low-norm share pred / obs |",
              "|" + "---|" * 12]
    for arm in arms:
        g = [r for r in runs if r["arm"] == arm]
        pt = np.mean([r["predicted_tilt_pp"] for r in g], 0)
        ot = np.mean([r["eval"]["50"]["tilt_pp"] for r in g], 0)
        lp = np.mean([r["predicted_lownorm_share"] for r in g]); lo = np.mean([r["eval"]["50"]["lownorm_share"] for r in g])
        lines.append(f"| {arm} | " + " | ".join(f"{p:+.1f} / {o:+.1f}" for p, o in zip(pt, ot)) + f" | {lp:.3f} / {lo:.3f} |")
    # slope / R^2 of observed vs predicted tilt (through the origin), over all arms, classes, seeds
    P = np.array([r["predicted_tilt_pp"] for r in runs]).ravel()
    O = np.array([r["eval"]["50"]["tilt_pp"] for r in runs]).ravel()
    slope = float((P * O).sum() / (P * P).sum())
    r2 = float(1 - ((O - slope * P) ** 2).sum() / ((O - O.mean()) ** 2).sum())
    lines += ["", f"Observed vs predicted tilt (N = 50), least squares through the origin: slope {slope:.3f}, R^2 {r2:.3f} "
              f"over {len(P)} (arm, seed, class) points.", ""]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(a.out, "tilt.csv"), "w").write("\n".join(csv) + "\n")
    print("\n".join(lines))
    # figures
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    cols = {"IND": "#8a8984", "LP": "#52514e", "SK-5": "#eb6834", "SK-10": "#eda100", "SK-20": "#e87ba4",
            "SK-CONV": "#2a78d6", "SK-5-ROUND": "#1baf7a"}
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    lim = max(np.abs(P).max(), np.abs(O).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color="#c3c2b7", lw=1)
    for arm in arms:
        g = [r for r in runs if r["arm"] == arm]
        ax.scatter(np.ravel([r["predicted_tilt_pp"] for r in g]), np.ravel([r["eval"]["50"]["tilt_pp"] for r in g]),
                   s=16, color=cols[arm], label=arm, alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Predicted class tilt from the plans (points)")
    ax.set_ylabel("Observed class tilt in samples, N = 50 (points)")
    ax.set_title(f"Slope {slope:.2f}, R² {r2:.2f}", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(os.path.join(a.out, "figures", "tilt_predicted_vs_observed.png"), dpi=160, bbox_inches="tight")
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.set_yscale("log")
    for arm in arms:
        g = [r for r in runs if r["arm"] == arm]
        ax.plot(range(len(EVAL_N)), [np.mean([r["eval"][str(n)]["fd"] for r in g]) for n in EVAL_N],
                marker="o", color=cols[arm], label=arm, lw=2)
    ax.axhline(ref["fd_train_vs_test"], color="#52514e", ls=":", lw=1)
    ax.set_xticks(range(len(EVAL_N))); ax.set_xticklabels([str(n) for n in EVAL_N])
    ax.set_xlabel("Euler steps N"); ax.set_ylabel("FD on classifier features (log)")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(os.path.join(a.out, "figures", "fd_vs_steps.png"), dpi=160, bbox_inches="tight")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mnist", default="data/mnist.npz")
    ap.add_argument("--out", default="results/exp5")
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--eps", type=float, default=0.001)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--param", choices=["precond", "x1", "v"], default="precond",
                    help="precond (default): preconditioned clean-image prediction; x1: plain clean-image "
                         "prediction; v: the network predicts the velocity (original specification)")
    ap.add_argument("--n-gen", type=int, default=10000)
    ap.add_argument("--fmax", type=float, default=16.0,
                    help="highest time-embedding frequency (32 frequencies, geometric from 1 to fmax)")
    a = ap.parse_args()
    global FREQS
    FREQS = np.geomspace(1.0, a.fmax, 32)
    if a.setup:
        setup(a)
    if a.arm is not None:
        if a.seed is None:
            ap.error("--arm needs --seed")
        run(a, a.arm, a.seed)
    if a.all:
        for seed in a.seeds:
            for arm in ARMS:
                run(a, arm, seed)
    if a.analyze:
        analyze(a)
    if not (a.setup or a.arm or a.all or a.analyze):
        ap.print_help()


if __name__ == "__main__":
    main()
