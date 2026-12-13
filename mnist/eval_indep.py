"""Independent MNIST evaluator: a classifier trained on the first half of the MNIST *test* set (never seen by any
generative model, and not trained on training images); FD and KID are computed against features of the second half."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import cfg  # noqa: E402
import exp5_mnist_training as e5
import pilot_memorization as pm
P = os.path.join(cfg.RES, "eval_indep")


def get():
    os.makedirs(P, exist_ok=True)
    xtr, ytr, xte, yte = e5.load_mnist(cfg.DATA)
    bundled = os.path.join("assets", "eval_indep", cfg.NAME, "clf.npz")   # the classifier used in the paper
    if os.path.exists(bundled) and not os.path.exists(f"{P}/clf.npz"):
        import shutil; shutil.copy(bundled, f"{P}/clf.npz")
    if not os.path.exists(f"{P}/clf.npz"):
        from sklearn.neural_network import MLPClassifier
        clf = MLPClassifier(hidden_layer_sizes=(512, 128), activation="relu", solver="adam", alpha=1e-3, batch_size=128,
                            learning_rate_init=1e-3, max_iter=60, random_state=0).fit(xte[:5000], yte[:5000])
        np.savez(f"{P}/clf.npz", *clf.coefs_, *clf.intercepts_)
        print("indep classifier acc on test[5000:]", (clf.predict(xte[5000:]) == yte[5000:]).mean())
    z = np.load(f"{P}/clf.npz"); arrs = [z[f"arr_{i}"] for i in range(len(z.files))]; h = len(arrs) // 2
    cl = e5.Classifier(arrs[:h], arrs[h:])
    fref = cl.features_and_probs(np.asarray(xte[5000:], np.float32))[0]
    return cl, fref


def kid(f1, f2, n_sub=10, m=1000, seed=0):
    rng = np.random.default_rng(seed); d = f1.shape[1]; vals = []
    for _ in range(n_sub):
        a = f1[rng.choice(len(f1), min(m, len(f1)), replace=False)]; b = f2[rng.choice(len(f2), min(m, len(f2)), replace=False)]
        k = lambda x, y: (x @ y.T / d + 1) ** 3
        kaa, kbb, kab = k(a, a), k(b, b), k(a, b); na, nb = len(a), len(b)
        vals.append((kaa.sum() - np.trace(kaa)) / (na * (na - 1)) + (kbb.sum() - np.trace(kbb)) / (nb * (nb - 1)) - 2 * kab.mean())
    return float(np.mean(vals))


_C = {}
def evaluate(x):
    """x: (n, 784) in [-1, 1]. Returns FD and KID (x1000) in the independent feature space, and the memorisation ratio."""
    if "cl" not in _C:
        _C["cl"], _C["fref"] = get(); _C["mu"], _C["sig"] = e5.stats(_C["fref"])
        _C["Y"] = pm.subsets(cfg.DATA, 5000)[0].astype(np.float32)
    f, prob = _C["cl"].features_and_probs(np.asarray(x, np.float32))
    m_, s_ = 0.0, float(np.sqrt((_C["fref"] ** 2).mean()))
    Y = _C["Y"]; xs = np.asarray(x[:1000], np.float32)
    d = np.sqrt(np.maximum((xs ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None] - 2 * xs @ Y.T, 0)); d.sort(1)
    return dict(fd_indep=float(e5.fd(*e5.stats(f), _C["mu"], _C["sig"])), kid_indep=1000 * kid((f - m_) / s_, (_C["fref"] - m_) / s_),
                nn_ratio=float(np.median(d[:, 0] / d[:, 1])), nn_dist=float(np.median(d[:, 0])),
                **coverage(f, prob))


def precision_recall(fr, fg, k=3):
    """Improved precision / recall (Kynkaanniemi et al., 2019) in the evaluator's feature space."""
    fr = fr.astype(np.float64); fg = fg.astype(np.float64)
    def radii(F):
        d = np.sqrt(np.maximum((F ** 2).sum(1)[:, None] + (F ** 2).sum(1)[None] - 2 * F @ F.T, 0)); return np.sort(d, 1)[:, k]
    rr, rg = radii(fr), radii(fg)
    dgr = np.sqrt(np.maximum((fg ** 2).sum(1)[:, None] + (fr ** 2).sum(1)[None] - 2 * fg @ fr.T, 0))
    return float((dgr <= rr[None]).any(1).mean()), float((dgr.T <= rg[None]).any(1).mean())


def coverage(f, prob, n=2000):
    """Precision, recall (k=3, 2,000 generated vs 2,000 held-out real) and class balance (normalised entropy of the
    evaluator's predicted classes; 1 = uniform over the 10 classes)."""
    p, r = precision_recall(_C["fref"][:n], f[:n])
    h = np.bincount(prob.argmax(1), minlength=prob.shape[1]) / len(prob)
    return dict(precision=p, recall=r, class_balance=float(-(h[h > 0] * np.log(h[h > 0])).sum() / np.log(prob.shape[1])))


if __name__ == "__main__":
    xtr, ytr, xte, yte = e5.load_mnist(cfg.DATA)
    Y, _, Yho, _, _ = pm.subsets(cfg.DATA, 5000)
    print("train subset", evaluate(Y[:2000])); print("held-out train", evaluate(Yho[:2000])); print("test[:2000] (classifier's own half)", evaluate(xte[:2000]))
