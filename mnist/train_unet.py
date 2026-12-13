"""Train and evaluate one flow-matching U-Net on MNIST or Fashion-MNIST (5,000 training images, 28x28; small U-Net,
base width 16, 0.14M parameters, velocity prediction) with one noise-image coupling, then score it at 1, 2, 4, 10 and 50
Euler steps. One call = one (arm, seed). Every row of the paper's MNIST benchmark table is one --arm with its options;
docs/REPRODUCE.md lists the exact command for each row.

    python mnist/train_unet.py --arm FSAC --k 16 --seed 0          # F-SAC_16, the paper's main method
    python mnist/train_unet.py --arm SD --seed 0                   # semidiscrete OT
    CFM_DATA=data/fashion_mnist.npz python mnist/train_unet.py --arm PSOT --k 16 --seed 0

Writes results/<dataset>/unet/runs/<name>.json (all metrics) and results/<dataset>/unet/weights/<name>.pt (EMA weights).
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(__file__))
import cfg  # noqa: E402
from unet_small import UNet  # noqa: E402
import exp5_mnist_training as e5  # noqa: E402
import pilot_memorization as pm  # noqa: E402

D = 784
NFES = [1, 2, 4, 10, 50]
OUT = os.environ.get("CFM_UNET_OUT", os.path.join(cfg.RES, "unet"))


def sd_probs(x0f, Yf, yy, g, eps):
    s = (g[None, :] + (x0f @ Yf.T).astype(np.float64) / D - yy[None, :]) / eps
    s -= s.max(1, keepdims=True); p = np.exp(s)
    return p / p.sum(1, keepdims=True)


@torch.no_grad()
def generate(model, z, nfe, chunk=500):
    out = []
    for s in range(0, len(z), chunk):
        x = z[s:s + chunk].clone()
        for i in range(nfe):
            x = x + model(x, torch.full((len(x),), i / nfe)) / nfe
        out.append(x.clamp(-1, 1))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="FSAC"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10000); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--ch", type=int, default=16); ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eps", type=float, default=1e-3); ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--refit", type=int, default=2000); ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--beta_max", type=float, default=0.5)
    ap.add_argument("--mac_k", type=float, default=0.3); ap.add_argument("--mac_lambda", type=float, default=4.0)
    ap.add_argument("--mac_official", type=int, default=0, help="1: MAC 'select' as in the official code: EMA (0.999) selector, errors at t=0 and t=1, kept share warms up 1.0 -> mac_k over --mac_warm steps, weight 1 + lambda, batch mean")
    ap.add_argument("--mac_warm", type=int, default=4100, help="official warm-up is 20k of 48,750 steps (41%%); 4,100 is the same fraction of 10k steps")
    ap.add_argument("--mac_paper", type=int, default=0, help="1: MAC exactly as published (CVPR Findings 2026): endpoint errors at t=0 and t=1, loss (1/B) sum w L, applied from step 0; use with --mac_k 0.5 --mac_lambda 1")
    ap.add_argument("--gamma", type=float, default=0.01)   # RCJ: Jacobian-penalty weight
    ap.add_argument("--pairs", default=""); ap.add_argument("--init", default="")  # REFLOW
    ap.add_argument("--tag", default=""); ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--sigc", type=float, default=0.05); ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--down", type=int, default=4)
    ap.add_argument("--basis", default="pca"); ap.add_argument("--noise", default="clean"); ap.add_argument("--acode", type=float, default=0.5)
    ap.add_argument("--K", type=int, default=64); ap.add_argument("--tau", default="auto"); ap.add_argument("--within", default="psot")
    ap.add_argument("--rc_B", type=int, default=2048); ap.add_argument("--rc_R", type=int, default=32)
    ap.add_argument("--rc_eta", type=float, default=0.25, help="ReCouple-AS initial penalty-to-CFM loss ratio")
    ap.add_argument("--dp_basis", default="pca", help="DP leakage control: pca | random (random orthonormal k-dim subspace)")
    ap.add_argument("--sn_L", type=float, default=0.0, help="E12: >0 = certified-Lipschitz U-Net (no GroupNorm, every x-path conv projected to a common operator-norm cap chosen so the certified bound of v(., t) equals sn_L)")
    ap.add_argument("--fresh_log", type=int, default=1, help="F-SAC: 1 = also log balance on 16,384 fresh noises after each refit. These draws use the global torch generator, so 0 reproduces the random stream of the runs in the paper's main MNIST table, which were made before this logging existed")
    ap.add_argument("--fsac_pool", type=int, default=8192, help="F-SAC: noises per refit pool (and initial fit); balance is also logged on 16,384 held-out fresh noises")
    ap.add_argument("--sn_mlp", type=int, default=0, help="E12: 1 = use the certified 3-layer MLP (width 1024) instead of the U-Net; sn_L = 0 means unconstrained MLP")
    ap.add_argument("--dp_codes", default="own", help="DP leakage control: own | shuffled (train each image with another image's code)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    name = f"{a.arm}" + (f"_k{a.k}" if a.arm in ("PSOT", "FSAC", "DP", "DPOT") else "") + (f"_{a.basis}{a.k}_{a.noise}_a{a.acode:g}" if a.arm == "SPLIT" else "") + (f"_lam{a.mac_lambda:g}" + (f"_k{a.mac_k:g}_paper" if a.mac_paper else "") + (f"_k{a.mac_k:g}_official_w{a.mac_warm}" if a.mac_official else "") if a.arm == "MAC" else "") + (f"_w{a.mac_warm}" if a.arm == "MACFULL" else "") \
        + (f"_g{a.gamma:g}" if a.arm == "RCJ" else "") + (f"_K{a.K}_tau{a.tau}_{a.within}" if a.arm == "ISD" else "") + (f"_sc{a.sigc:g}" if a.arm == "DP" and a.sigc != 0.05 else "") \
        + (f"_a{a.alpha:g}_f{a.down}" if a.arm == "TA" else "") + (f"_B{a.rc_B}_R{a.rc_R}" if a.arm in ("RCP", "RCPAS") else "") + ("_FT" if a.init and a.arm != "REFLOW" else "") + ("_t" + os.path.basename(a.pairs).split("pairs_")[1].rsplit("_seed", 1)[0] if a.arm == "REFLOW" and "pairs_" in a.pairs and "pairs_IND" not in a.pairs else "") \
        + (f"_{a.dp_basis}" if a.arm == "DP" and a.dp_basis != "pca" else "") \
        + (f"_{a.dp_codes}" if a.arm == "DP" and a.dp_codes != "own" else "") + (f"_w{a.warmup}_r{a.refit}_b{a.beta_max:g}" if a.arm == "FSAC" and (a.warmup, a.refit, a.beta_max) != (2000, 2000, 0.5) else "") + (f"_N{a.n}" if a.n != 5000 else "") + (f"_pool{a.fsac_pool}" if a.fsac_pool != 8192 else "") + ("_mlp" if a.sn_mlp else "") + (f"_snL{a.sn_L:g}" if a.sn_L > 0 else "") + a.tag + f"_seed{a.seed}"
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    path = f"{OUT}/runs/{name}.json"
    if os.path.exists(path):
        print("exists", path); return
    Y, ylab, Yho, xte, yte = pm.subsets(cfg.DATA, a.n)
    Yf = Y.astype(np.float32); n = len(Yf); yy = (Yf.astype(np.float64) ** 2).sum(1) / (2 * D)
    Yt = torch.from_numpy(Yf).reshape(n, 1, 28, 28)
    rng = np.random.default_rng(9000 + a.seed); torch.manual_seed(a.seed)
    log = {}
    g = None
    if a.arm in ("SD", "RCJ"):
        gp = os.environ.get("CFM_SD_POTENTIALS", f"assets/sd_potentials/g_geo_n5000_eps{a.eps}.npy")
        if cfg.NAME == "mnist" and a.n == 5000 and os.path.exists(gp):
            g = np.load(gp)                         # the exact potentials used in the paper
        else:                                       # any other dataset / N: fit full-space SD (= PSOT with k = d)
            from psot import PSOT
            sdp = PSOT(Yf, D, eps=a.eps); log["sd"] = dict(max_share=sdp.max_share)
    if a.arm == "PSOT":
        from psot import PSOT
        psot = PSOT(Yf, a.k); log["psot"] = dict(max_share=psot.max_share)
    if a.arm == "FSAC":
        from fsac import FSAC, init_fit, beta_at
        fs = FSAC(Yf, a.k); beta_cur = 0.0
        log["fsac_init"] = init_fit(fs, np.random.default_rng(1).standard_normal((a.fsac_pool, D)).astype(np.float32)); log["refits"] = []
    if a.arm == "DP":
        # Designed-prior baseline in the spirit of Malnick et al. (2026): identity coupling between an image and a prior
        # sample that keeps the image's top-k PCA (low-frequency) content plus Gaussian noise elsewhere; a lightweight
        # prior generator (64-component full-covariance GMM on the k PCA coefficients) supplies that content at sampling.
        from sklearn.mixture import GaussianMixture
        mu = Yf.mean(0); Uk = np.linalg.svd(Yf - mu, full_matrices=False)[2][:a.k].astype(np.float32)
        if a.dp_basis == "random":   # leakage control: same code size, random orthonormal directions
            Uk = np.linalg.qr(np.random.default_rng(77 + a.seed).standard_normal((D, a.k)))[0].T.astype(np.float32)
        log["dp"] = dict(basis=a.dp_basis, codes=a.dp_codes, var_kept=float((((Yf - mu) @ Uk.T) ** 2).sum() / ((Yf - mu) ** 2).sum()))
        C = (Yf - mu) @ Uk.T; gmm = GaussianMixture(max(4, round(64 * n / 5000)), covariance_type="full", random_state=a.seed, reg_covar=1e-3).fit(C)
        def dp_prior(c, xi):
            return mu + c @ Uk + xi - (xi @ Uk.T) @ Uk
    if a.arm == "ISD":
        # Isoperimetric source design: the sampler supplies the discrete choice (cluster k ~ n_k/N), the source is
        # x0 = mu_k + tau z, and inside each cluster z is coupled to the cluster's images by principal-subspace OT
        # in the cluster's own PCA basis, of size k_w = round(2 ln n_k) (or independently, --within ind).
        from sklearn.cluster import KMeans
        from psot import PSOT
        km = KMeans(a.K, n_init=3, random_state=a.seed).fit(Yf)
        lab = km.labels_; mus = np.stack([Yf[lab == c].mean(0) for c in range(a.K)]).astype(np.float32)
        members = [np.where(lab == c)[0] for c in range(a.K)]; wts = np.array([len(m) for m in members]) / n
        cd = np.sqrt(((mus[:, None] - mus[None]) ** 2).sum(-1)); np.fill_diagonal(cd, np.inf)
        tau_ml = float(np.sqrt(np.mean([((Yf[m] - mus[c]) ** 2).sum(1).mean() for c, m in enumerate(members)]) / D))
        tau_iso = float(np.median(cd.min(1)) / 4)   # largest tau with nearest components still ~95% separable
        tau = {"auto": tau_iso, "ml": tau_ml}.get(a.tau) or float(a.tau)
        log["isd"] = dict(tau=tau, tau_ml=tau_ml, tau_iso=tau_iso, sizes=[len(m) for m in members])
        print(f"  ISD K={a.K} tau={tau:.3f} (ml {tau_ml:.3f}, iso {tau_iso:.3f})", flush=True)
        wps = []
        if a.within == "psot":
            for c, m in enumerate(members):
                if len(m) < 2:
                    wps.append(None); continue
                kw = int(max(1, min(round(2 * np.log(len(m))), len(m) - 1)))
                wps.append(PSOT((Yf[m] - mus[c]) / tau, kw, seed=c))
        mus_t = torch.from_numpy(mus)
        def isd_draw(z, rng_):
            ks = rng_.choice(a.K, len(z), p=wts); j = np.empty(len(z), int)
            for c in np.unique(ks):
                idx = np.where(ks == c)[0]; m = members[c]
                if a.within == "psot" and wps[c] is not None:
                    j[idx] = m[wps[c].sample(z[idx], rng_)]
                else:
                    j[idx] = m[rng_.integers(0, len(m), len(idx))]
            return ks, j
    if a.arm == "SPLIT":
        # Factorial study of the source x0 = ybar + a P(x1 - ybar) + sc P eps + sr (I - P) eps with an exact orthogonal
        # projection P onto k directions (basis: top-k PCA, or the lowest-frequency sqrt(k) x sqrt(k) block of the
        # orthonormal 2-D DCT). Total noise energy k sc^2 + (d - k) sr^2 is matched to the Tel Aviv setting
        # (a = 0.5, sc = sr = 0.5, i.e. d / 4) and only its placement changes:
        #   global: sc = sr = 0.5 | partial: sc = 0.25 | clean: sc = 0.
        # Codes c = U (x1 - ybar) come from a 64-component GMM at sampling time (same generator for both bases).
        from sklearn.mixture import GaussianMixture
        mu = Yf.mean(0)
        if a.basis == "pca":
            Uk = np.linalg.svd(Yf - mu, full_matrices=False)[2][:a.k].astype(np.float32)
        else:
            from scipy.fft import dct
            Dm = dct(np.eye(28), norm="ortho", axis=0)          # rows: 1-D orthonormal DCT basis vectors
            m_ = int(round(np.sqrt(a.k))); assert m_ * m_ == a.k
            Uk = np.stack([np.outer(Dm[i], Dm[j]).ravel() for i in range(m_) for j in range(m_)]).astype(np.float32)
        E = D * 0.25
        sc = {"global": 0.5, "partial": 0.25, "clean": 0.0}[a.noise]
        sr = float(np.sqrt((E - a.k * sc ** 2) / (D - a.k)))
        Cc = (Yf - mu) @ Uk.T; gmm = GaussianMixture(64, covariance_type="full", random_state=a.seed, reg_covar=1e-3).fit(Cc)
        snr = float(a.acode ** 2 * (Cc ** 2).sum(1).mean() / max(a.k * sc ** 2, 1e-12))
        log["split"] = dict(basis=a.basis, k=a.k, a=a.acode, sc=sc, sr=sr, noise_energy=a.k * sc ** 2 + (D - a.k) * sr ** 2,
                            code_snr=snr, recon_frac=float((Cc ** 2).sum() / ((Yf - mu) ** 2).sum()))
        print("  SPLIT", log["split"], flush=True)
        def split_prior(c, eps):
            pe = eps @ Uk.T
            return mu + a.acode * (c @ Uk) + sc * (pe @ Uk) + sr * (eps - pe @ Uk)
    if a.arm == "DPOT":
        # Generator-aware coupling: stage-1 codes c are drawn from the code generator (GMM) also during training, and
        # paired with images by entropic semidiscrete OT in the k-dim code space (cost |c - c_j|^2, uniform image
        # marginal). Stage 2 thus trains on the same code distribution it sees at sampling time.
        from sklearn.mixture import GaussianMixture
        from psot import _probs
        mu = Yf.mean(0); Uk = np.linalg.svd(Yf - mu, full_matrices=False)[2][:a.k].astype(np.float32)
        C = ((Yf - mu) @ Uk.T).astype(np.float64); gmm = GaussianMixture(64, covariance_type="full", random_state=a.seed, reg_covar=1e-3).fit(C)
        cc = (C ** 2).sum(1) / (2 * D); gpot = np.zeros(n); m_ = np.zeros(n); v_ = np.zeros(n); tt = 0
        bank = gmm.sample(200000)[0]; rb = np.random.default_rng(3)
        for e_, iters, lr in ((0.01, 300, 2e-3), (0.003, 300, 1e-3), (0.001, 600, 5e-4)):
            for it in range(iters):
                Zs = bank[rb.integers(0, len(bank), 2048)]
                grad = 1.0 / n - _probs(Zs, C, cc, gpot, e_, D).mean(0); tt += 1
                m_ = 0.9 * m_ + 0.1 * grad; v_ = 0.999 * v_ + 0.001 * grad ** 2
                gpot += lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * it / iters))) * (m_ / (1 - 0.9 ** tt)) / (np.sqrt(v_ / (1 - 0.999 ** tt)) + 1e-12)
        def dp_prior(c, xi):
            return mu + c @ Uk + xi - (xi @ Uk.T) @ Uk
    if a.arm == "TA":
        # Tel Aviv "OT flow by design" (Malnick et al. 2026), exact recipe at MNIST scale: T(x) = U(D(x)) with bicubic
        # down/up-sampling by a.down, prior x0 = (1 - alpha) T(x1) + alpha eps, identity coupling. Prior generator for
        # D(x): 64-component full-covariance GMM on the (28/down)^2 low-resolution pixels.
        import torch.nn.functional as Fnn
        from sklearn.mixture import GaussianMixture
        lo = 28 // a.down
        Dn = lambda x: Fnn.interpolate(x, size=(lo, lo), mode="bicubic", antialias=True, align_corners=False)
        Up = lambda x: Fnn.interpolate(x, size=(28, 28), mode="bicubic", align_corners=False)
        with torch.no_grad():
            Ylo = Dn(Yt)
        gmm_ta = GaussianMixture(64, covariance_type="full", random_state=a.seed, reg_covar=1e-3).fit(Ylo.reshape(n, -1).numpy())
    if a.arm in ("RCP", "RCPAS"):
        # ReCouple / ReCouple-AS (Lim et al., 2026), re-implemented from the paper: one fixed (noise, image) pair bank
        from recouple import build_bank, as_penalty_weight
        bank_path = f"{OUT}/recouple_bank_N{n}_B{a.rc_B}_R{a.rc_R}_seed{a.seed}.npz"
        if os.path.exists(bank_path):
            zb = np.load(bank_path); Zb, rperm = zb["Z"], zb["perm"]; log["recouple"] = json.loads(str(zb["info"]))
        else:
            Zb, rperm, info = build_bank(Yf, a.rc_B, a.rc_R, seed=a.seed); log["recouple"] = info
            os.makedirs(OUT, exist_ok=True); np.savez(bank_path, Z=Zb, perm=rperm, info=json.dumps(info))
        print("  ReCouple bank:", log["recouple"], flush=True)
        rc_sigma = 0.05 * float(np.sqrt(Yf.var(0).mean())); rc_lam0 = None
    if a.arm == "REFLOW":
        P = np.load(a.pairs); P0, P1 = P["x0"].astype(np.float32), P["x1"].astype(np.float32); log["pairs"] = a.pairs
    model = UNet(a.ch, cin=1); ema = UNet(a.ch, cin=1); proj = None
    if a.sn_mlp:
        import lipschitz_unet as lu
        torch.manual_seed(a.seed); model = lu.LipMLP(); ema = lu.LipMLP()
        if a.sn_L > 0:
            proj = lu.MLPProjector(model, lu.mlp_cap(a.sn_L), seed=a.seed)
            for _ in range(20):
                proj.project(iters=20)
            log["sn"] = dict(target_L=a.sn_L, cap=lu.mlp_cap(a.sn_L), arch="mlp")
        else:
            log["sn"] = dict(target_L=None, arch="mlp")
    elif a.sn_L > 0:
        import lipschitz_unet as lu
        lo_, hi_ = 0.05, 3.0
        for _ in range(60):                                  # common cap c with certified_bound(c, ..., c) = sn_L
            mid_ = 0.5 * (lo_ + hi_)
            lo_, hi_ = (mid_, hi_) if lu.certified_bound({p_: mid_ for p_, _ in lu.conv_specs(a.ch)}) < a.sn_L else (lo_, mid_)
        torch.manual_seed(a.seed)
        model = lu.make_lipschitz_unet(a.ch); ema = lu.make_lipschitz_unet(a.ch)
        proj = lu.Projector(model, a.ch, lo_, seed=a.seed)
        for _ in range(20):
            proj.project(iters=5)
        log["sn"] = dict(target_L=a.sn_L, cap=lo_)
    if a.init:
        model.load_state_dict(torch.load(a.init)); log["init"] = a.init
    ema.load_state_dict(model.state_dict()); ema.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    B = a.batch; t0 = time.time(); losses = []
    # resume after an interrupted session: full training state every 500 steps (bit-exact continuation of the RNGs)
    RES_P = f"{OUT}/resume/{name}.pt"; start, t_prev = 0, 0.0; os.makedirs(f"{OUT}/resume", exist_ok=True)
    _extra = ("beta_cur", "fs", "rc_lam0")
    if os.path.exists(RES_P):
        st = torch.load(RES_P, weights_only=False)
        model.load_state_dict(st["model"]); ema.load_state_dict(st["ema"]); opt.load_state_dict(st["opt"])
        start, t_prev, losses, log, rng = st["step"], st["t"], st["losses"], st["log"], st["rng"]
        torch.set_rng_state(st["torch_rng"])
        beta_cur = st["extra"].get("beta_cur", locals().get("beta_cur")); fs = st["extra"].get("fs", locals().get("fs"))
        rc_lam0 = st["extra"].get("rc_lam0", locals().get("rc_lam0"))
        print(f"[{name}] resumed at step {start}", flush=True)
    for s in range(start, a.steps):
        x0 = torch.randn(B, 1, 28, 28); x0f = x0.reshape(B, -1).numpy()
        if a.arm in ("IND", "MAC", "DP", "TA", "SPLIT"):
            j = rng.integers(0, n, B)
        elif a.arm == "MACFULL":
            # official MAC-full (get_ot_pair): Sinkhorn on the EMA model's aligned cost, reg 2.0 -> 0.2 over the warm-up
            j0 = rng.integers(0, n, B); x1c = Yt[j0]
            with torch.no_grad():
                v0 = ema(x0, torch.zeros(B)).reshape(B, -1); v1 = ema(x1c, torch.ones(B)).reshape(B, -1)
            x0q, x1q = x0.reshape(B, -1), x1c.reshape(B, -1)
            msr = lambda v_: (((v_ + x0q) ** 2).sum(1)[:, None] - 2 * (v_ + x0q) @ x1q.T + (x1q ** 2).sum(1)[None]) / x0q.shape[1]
            Mc = 0.5 * (msr(v0) + msr(v1)); Mc = Mc / Mc.max(); Mc = (Mc - Mc.mean()) / Mc.std().clamp_min(1e-12)
            import ot as _ot
            reg = max(0.2, 2.0 - s * 1.8 / a.mac_warm)
            gam = _ot.sinkhorn(np.ones(B) / B, np.ones(B) / B, Mc.double().numpy(), reg=reg)
            if not np.all(np.isfinite(gam)): gam = np.ones_like(gam) / gam.size
            ri, ci = linear_sum_assignment(-gam)
            x0 = x0[torch.as_tensor(ri)]; x0f = x0.reshape(B, -1).numpy(); j = j0[ci]
        elif a.arm in ("RCP", "RCPAS"):
            j = rng.integers(0, n, B); x0 = torch.from_numpy(Zb[rperm[j]]).reshape(B, 1, 28, 28)
        elif a.arm == "RCJ" and g is None:
            j = sdp.sample(x0f, rng)
        elif a.arm == "RCJ":
            p = sd_probs(x0f, Yf, yy, g, a.eps)
            cdf = np.cumsum(p, 1); u = rng.random(B)[:, None] * cdf[:, -1:]; j = np.minimum((cdf < u).sum(1), n - 1)
        elif a.arm == "REFLOW":
            pi = rng.integers(0, len(P0), B); j = None
        elif a.arm == "DPOT":
            cb = bank[rng.integers(0, len(bank), B)]
            p_ = _probs(cb, C, cc, gpot, a.eps, D); cdf = np.cumsum(p_, 1); u = rng.random(B)[:, None] * cdf[:, -1:]
            j = np.minimum((cdf < u).sum(1), n - 1)
            x0 = torch.from_numpy(dp_prior(cb.astype(np.float32), x0f).astype(np.float32)).reshape(B, 1, 28, 28)
        elif a.arm == "ISD":
            ks, j = isd_draw(x0f, rng)
            x0 = (mus_t[ks] + tau * torch.from_numpy(x0f)).reshape(B, 1, 28, 28)
        elif a.arm == "MBOT":
            idx = rng.choice(n, B, replace=False)
            _, col = linear_sum_assignment(((x0f[:, None] - Yf[idx][None]) ** 2).sum(-1)); j = idx[col]
        elif a.arm == "SD" and g is None:
            j = sdp.sample(x0f, rng)
        elif a.arm == "SD":
            p = sd_probs(x0f, Yf, yy, g, a.eps)
            cdf = np.cumsum(p, 1); u = rng.random(B)[:, None] * cdf[:, -1:]; j = np.minimum((cdf < u).sum(1), n - 1)
        elif a.arm == "PSOT":
            j = psot.sample(x0f, rng)
        elif a.arm == "FSAC":
            if s >= a.warmup and (s - a.warmup) % a.refit == 0:
                beta_cur = beta_at(s + 1, a.warmup, a.steps, a.beta_max)
                if beta_cur > 0:
                    npool = a.fsac_pool
                    with torch.no_grad():
                        zp = torch.randn(npool, 1, 28, 28)
                        pool = torch.cat([zp[i:i + 512] + ema(zp[i:i + 512], torch.zeros(len(zp[i:i + 512]))) for i in range(0, npool, 512)])
                    rec = fs.refit(zp.reshape(npool, -1).numpy(), pool.reshape(npool, -1).numpy(), beta_cur)
                    del zp, pool
                    from fsac import probs as _fprobs
                    if a.fresh_log:
                        with torch.no_grad():                    # balance as training sees it: 16,384 held-out fresh noises
                            zv = torch.randn(16384, 1, 28, 28); half = [np.zeros(n), np.zeros(n)]
                            for b_, i in enumerate(range(0, 16384, 1024)):
                                z_ = zv[i:i + 1024]; xh_ = (z_ + ema(z_, torch.zeros(len(z_)))).reshape(len(z_), -1).numpy()
                                half[b_ % 2] += _fprobs(fs.features(z_.reshape(len(z_), -1).numpy(), xh_, beta_cur), fs.Yk, fs.yy, fs.g, fs.eps, fs.d).sum(0)
                        tot = half[0] + half[1]; pv = tot / tot.sum(); pa, pb = half[0] / half[0].sum(), half[1] / half[1].sum()
                        rec.update(fresh_max_share=float(pv.max() * n), fresh_tv=float(0.5 * np.abs(pv - 1 / n).sum()),
                                    fresh_tv_noise=float(0.25 * np.abs(pa - pb).sum()))   # TV floor from sampling noise alone
                    with torch.no_grad():                    # stability: assignment churn and feature drift on fixed probe noises
                        zpr = torch.randn(4096, 1, 28, 28, generator=torch.Generator().manual_seed(4242))
                        xpr = (zpr + ema(zpr, torch.zeros(4096))).reshape(4096, -1).numpy()
                    Hpr = fs.features(zpr.reshape(4096, -1).numpy(), xpr, beta_cur)
                    Ppr = _fprobs(Hpr, fs.Yk, fs.yy, fs.g, fs.eps, fs.d); apr = Ppr.argmax(1)
                    rec.update(mean_pmax=float(Ppr.max(1).mean()), share_pmax_gt_0p9=float((Ppr.max(1) > 0.9).mean()))
                    if "_probe" in log:
                        rec.update(churn=float((apr != np.array(log["_probe"]["a"])).mean()),
                                   feature_drift=float(np.linalg.norm(Hpr - np.array(log["_probe"]["H"]), axis=1).mean()
                                                       / np.linalg.norm(np.array(log["_probe"]["H"]), axis=1).mean()))
                    log["_probe"] = dict(a=apr.tolist(), H=Hpr.tolist())
                    rec.update(step=s); log["refits"].append(rec)
                    print(f"  [refit @ {s}] churn {rec.get('churn', float('nan')):.3f} drift {rec.get('feature_drift', float('nan')):.3f} pmax {rec['mean_pmax']:.3f}", flush=True)
                    print(f"  [refit @ {s}] beta {beta_cur:.2f} max share {rec['max_share']:.2f}" + (f" (fresh {rec['fresh_max_share']:.2f}, TV {rec['fresh_tv']:.3f}, noise floor {rec['fresh_tv_noise']:.3f})" if a.fresh_log else ""), flush=True)
            if beta_cur > 0:
                with torch.no_grad():
                    xh = (x0 + ema(x0, torch.zeros(B))).reshape(B, -1).numpy()
                j = fs.sample(x0f, xh, beta_cur, rng)
            else:
                j = fs.sample(x0f, None, 0.0, rng)
        if a.arm == "REFLOW":
            x0 = torch.from_numpy(P0[pi]).reshape(B, 1, 28, 28); x1 = torch.from_numpy(P1[pi]).reshape(B, 1, 28, 28)
        else:
            x1 = Yt[j]
        if a.arm == "SPLIT":
            x0 = torch.from_numpy(split_prior(Cc[j], x0f).astype(np.float32)).reshape(B, 1, 28, 28)
        if a.arm == "TA":
            with torch.no_grad():
                x0 = (1 - a.alpha) * Up(Ylo[j]) + a.alpha * x0
        if a.arm == "DP":
            jc = rng.integers(0, n, B) if a.dp_codes == "shuffled" else j
            c = (Yf[jc] - mu) @ Uk.T + a.sigc * rng.standard_normal((B, a.k)).astype(np.float32)
            x0 = torch.from_numpy(dp_prior(c, x0f).astype(np.float32)).reshape(B, 1, 28, 28)
        t = torch.rand(B)
        xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * x1
        w = torch.ones(B)
        if a.arm == "MAC" and a.mac_official:
            # official select_low_loss_indices: EMA selector (our EMA decay is 0.999, as the official), mean error over
            # t = 0 (input x0) and t = 1 (input x1); kept share int(B * p), p = 1 - s (1 - k) / warm, then k
            pcur = 1.0 - s * (1.0 - a.mac_k) / a.mac_warm if s < a.mac_warm else a.mac_k
            with torch.no_grad():
                e0 = ((ema(x0, torch.zeros(B)) - (x1 - x0)) ** 2).mean((1, 2, 3))
                e1 = ((ema(x1, torch.ones(B)) - (x1 - x0)) ** 2).mean((1, 2, 3))
            w[torch.topk(e0 + e1, int(B * pcur), largest=False).indices] += a.mac_lambda
        elif a.arm == "MAC" and a.mac_paper:
            # MAC as published (Lin et al., CVPR Findings 2026, Eq. 6 and 8): endpoint error at t = 0 and t = 1, top-k
            # lowest-error pairs get weight 1 + lambda, loss averaged over the batch, from the first step
            with torch.no_grad():
                e0 = ((model(x0, torch.zeros(B)) - (x1 - x0)) ** 2).mean((1, 2, 3))
                e1 = ((model(x1, torch.ones(B)) - (x1 - x0)) ** 2).mean((1, 2, 3))
            w[torch.argsort(e0 + e1)[: int(a.mac_k * B)]] += a.mac_lambda
        elif a.arm == "MAC" and s >= a.warmup:
            # MAC (Lin et al., 2025): pairs with the lowest current error (at t = 0 and t = 0.9) get weight 1 + lambda
            with torch.no_grad():
                e0 = ((model(x0, torch.zeros(B)) - (x1 - x0)) ** 2).mean((1, 2, 3))
                e1 = ((model(0.1 * x0 + 0.9 * x1, torch.full((B,), 0.9)) - (x1 - x0)) ** 2).mean((1, 2, 3))
            w[torch.argsort(e0 + e1)[: int(a.mac_k * B)]] += a.mac_lambda
        vpred = model(xt, t)
        loss = (w * ((vpred - (x1 - x0)) ** 2).mean((1, 2, 3))).sum() / (B if (a.arm == "MAC" and (a.mac_paper or a.mac_official)) or a.arm == "MACFULL" else w.sum())
        if a.arm == "RCPAS":
            # Algorithm 5: R_sigma = |v(x_t + sigma xi) - v(x_t)|^2 / (2 sigma^2), weight calibrated to eta x CFM loss, annealed
            rs = ((model(xt + rc_sigma * torch.randn_like(xt), t) - vpred) ** 2).mean((1, 2, 3)).mean() / (2 * rc_sigma ** 2)
            if rc_lam0 is None:
                rc_lam0 = a.rc_eta * float(loss) / max(float(rs), 1e-12); log["recouple"]["lambda0"] = rc_lam0
            lam = as_penalty_weight(s, a.steps, rc_lam0)
            if lam > 0: loss = loss + lam * rs
        if a.arm == "RCJ":
            # Jacobian-penalty baseline in the spirit of ReCouple (Lim et al., 2026): penalise the directional derivative of
            # the velocity at a random unit direction (finite difference), discouraging the steep maps sharp couplings need
            r = torch.randn_like(xt); r = r / r.flatten(1).norm(dim=1)[:, None, None, None]; h = 0.5
            jv = (model(xt + h * r, t) - vpred) / h
            loss = loss + a.gamma * (jv ** 2).sum((1, 2, 3)).mean()
        for gp in opt.param_groups:
            gp["lr"] = a.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * s / a.steps)))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if proj is not None:
            proj.project(iters=1)
        with torch.no_grad():
            for pe, pm_ in zip(ema.parameters(), model.parameters()):
                pe.mul_(0.999).add_(pm_, alpha=0.001)
        losses.append(float(loss))
        if (s + 1) % 500 == 0 and s + 1 < a.steps:
            ex = {k_: v_ for k_, v_ in locals().items() if k_ in _extra}
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=s + 1,
                            t=t_prev + time.time() - t0, losses=losses, log=log, rng=rng, torch_rng=torch.get_rng_state(),
                            extra=ex), RES_P + ".tmp")
            os.replace(RES_P + ".tmp", RES_P)
        if s == 99:
            print(f"[{name}] {(time.time()-t0)/100:.3f} s/step", flush=True)
    train_min = (t_prev + time.time() - t0) / 60
    os.makedirs(f"{OUT}/weights", exist_ok=True); torch.save(ema.state_dict(), f"{OUT}/weights/{name}.pt")
    if a.sn_mlp:
        log["sn"].update(certified_L_ema=lu.mlp_certified(ema))
        print(f"  [{name}] certified Lipschitz bound of v(., t): {log['sn']['certified_L_ema']:.2f}", flush=True)
    elif proj is not None:   # certificate of the network actually evaluated (the EMA), from accurate per-layer norms
        nrm = lu.exact_norms(ema, a.ch, iters=300)
        log["sn"].update(certified_L_ema=lu.certified_bound(nrm), max_layer_norm=max(nrm.values()), norms=nrm)
        print(f"  [{name}] certified Lipschitz bound of v(., t): {log['sn']['certified_L_ema']:.2f} (target {a.sn_L:g})", flush=True)
    cl = None   # the paper's original MNIST evaluator, if present; every dataset gets the independent evaluator
    if cfg.NAME == "mnist" and os.path.exists("assets/fd_classifier/classifier.npz"):
        cl = e5.load_classifier("assets/fd_classifier"); tst = np.load("assets/fd_classifier/test_feature_stats.npz")
    import eval_indep as ei
    if a.arm in ("DP",):   # codes decoded without the flow: how much quality the code generator alone provides
        log["codes_only"] = ei.evaluate((mu + gmm.sample(2000)[0].astype(np.float32) @ Uk).clip(-1, 1))
    z = torch.from_numpy(np.random.default_rng(424242).standard_normal((2000, 1, 28, 28)).astype(np.float32))
    if a.arm == "TA":
        lz = torch.from_numpy(gmm_ta.sample(2000)[0].astype(np.float32)[np.random.default_rng(5).permutation(2000)]).reshape(2000, 1, lo, lo)
        with torch.no_grad():
            z = (1 - a.alpha) * Up(lz) + a.alpha * z
    if a.arm == "ISD":
        kz = np.random.default_rng(5).choice(a.K, 2000, p=wts)
        z = (mus_t[kz] + tau * z.reshape(2000, -1)).reshape(2000, 1, 28, 28)
    if a.arm == "SPLIT":
        cz = gmm.sample(2000)[0].astype(np.float32)[np.random.default_rng(5).permutation(2000)]
        z = torch.from_numpy(split_prior(cz, z.reshape(2000, -1).numpy()).astype(np.float32)).reshape(2000, 1, 28, 28)
    if a.arm == "DPOT":
        cz = gmm.sample(2000)[0].astype(np.float32)[np.random.default_rng(5).permutation(2000)]
        z = torch.from_numpy(dp_prior(cz, z.reshape(2000, -1).numpy()).astype(np.float32)).reshape(2000, 1, 28, 28)
    if a.arm == "DP":
        cz = gmm.sample(2000)[0].astype(np.float32)[np.random.default_rng(5).permutation(2000)]
        z = torch.from_numpy(dp_prior(cz, z.reshape(2000, -1).numpy()).astype(np.float32)).reshape(2000, 1, 28, 28)
    ev = {}
    for nfe in NFES:
        x = generate(ema, z, nfe).reshape(2000, -1).numpy()
        im = x.reshape(-1, 28, 28)
        extra = ei.evaluate(x)
        if a.arm == "SPLIT":
            extra["code_err"] = float((((x - mu) @ Uk.T - cz) ** 2).sum(1).mean() / max((cz ** 2).sum(1).mean(), 1e-12))
        fd_orig = float(e5.fd(*e5.stats(cl.features_and_probs(x.astype(np.float32))[0]), tst["mu"], tst["sigma"])) if cl else None
        ev[str(nfe)] = dict(**extra, fd=fd_orig,
                            speckle=float((np.abs(im - median_filter(im, size=(1, 3, 3))) > 0.5).mean()))
        print(f"  [{name}] NFE {nfe}: FD {ev[str(nfe)]['fd'] or float('nan'):.1f} FDind {ev[str(nfe)]['fd_indep']:.1f} nn {ev[str(nfe)]['nn_ratio']:.3f} speckle {ev[str(nfe)]['speckle']:.3f} P {extra['precision']:.2f} R {extra['recall']:.2f}", flush=True)
        if nfe in (1, 50):
            np.save(f"{OUT}/weights/{name}_samples_N{nfe}.npy", x[:64].astype(np.float16))
    log.pop("_probe", None)
    json.dump(dict(name=name, args=vars(a), eval=ev, train_minutes=train_min, final_loss=float(np.mean(losses[-500:])), log=log),
              open(path, "w"), indent=1)
    print("saved", path, f"({train_min:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
