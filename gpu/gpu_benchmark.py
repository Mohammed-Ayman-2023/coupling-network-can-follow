# %% [markdown]
# # Couplings vs. designed sources for few-step flow matching — GPU benchmark (CIFAR-10 32×32, CelebA 64×64; U-Net or SiT)
#
# **Select what to run with environment variables (set them in the first cell):**
# * `BENCH_DATASET` = `cifar10` (default) or `celeba64` (needs `CELEBA_NPZ`, see `prepare_celeba64.py`)
# * `BENCH_ARCH` = `unet` (default) or `sit` (small SiT/DiT transformer, adaLN-Zero)
# * `BENCH_RUNS` = comma list `ARM:SEED`, e.g. `IND:0,SD:0,FSAC_k24:0` (default: the full list for the dataset)
# * `BENCH_STEPS` (override training steps, e.g. for compute-matched runs), `BENCH_TAG` (suffix for run names),
#   `BENCH_BETA_MAX` (F-SAC self-alignment weight; 0 = whitening and refits only, the ablation)
# * `BENCH_DIAG` = `1` (default): after evaluation, SD / PSOT / F-SAC runs also get the realizability diagnostics
#   (verified-neighbour bound, ideal-map sharpness, realized temperature).
#
# Trains every method on the **full CIFAR-10 training set (50,000 images, 32×32)** with the **same U-Net, optimizer,
# step budget and evaluation**, then reports **FID (10k samples)** at 1, 2, 4 and 10 Euler steps, **KID**,
# **precision / recall**, and a **memorization** check (nearest-training-image distance ratio).
#
# **Couplings of a Gaussian source**
# * `IND` independent pairing · `MBOT` minibatch OT · `SD` semidiscrete OT · `PSOT_k{k}` · `FSAC_k{k}` (ours)
# * `QC` one-sided quantile coupling, QC-FM-Mixture (Kim et al. 2026): k = 16 random orthonormal directions redrawn
#   every step, anchor ratio p = 0.2 (their CIFAR-10 setting); the remainder is plain independent pairing
# * `MACSEL` MAC, standard variant, ported line by line from the official code (Lin et al., CVPR Findings 2026):
#   a selector EMA (decay 0.999) scores each pair by its error at t = 0 and t = 1; the lowest-error share of the batch
#   gets weight 1 + 1.0, and that share warms up linearly from 100% to 50% over 20k steps
# * `MACFULL` MAC-full, official variant: batch OT on the selector's model-aligned cost, Sinkhorn with regularization
#   annealed 2.0 -> 0.2 over 20k steps, hard assignment from the plan (POT `ot.sinkhorn`, as in the official code)
# * `SINK` large-batch Sinkhorn coupling in the spirit of Zhang et al. (NeurIPS 2025), our re-implementation:
#   4,096 noises x 4,096 images per mega-batch, eps = 0.01 x s.d. of the cost (98% of the exact-OT cost reduction in a CPU check), pairs drawn from the plan rows
# * `REFLOW` one round of reflow (Liu et al. 2023): 50,000 pairs (noise, IND sample at 50 Euler steps), then the IND
#   model of the same seed is fine-tuned on them for `post_steps` (needs `IND` of the same seed first)
#
# **Methods that change the source**
# * `GMMSRC_K{K}` Gaussian-mixture source with posterior component coupling (Ducotterd et al. 2026), from scratch
# * `COT_K{K}` cluster-wise sources from an inverted pretrained IND model + within-cluster minibatch OT (Chiang et al. 2026)
# * `TA` "OT flow matching by design" (Malnick et al. 2026): bicubic ×4 low-pass prior, α = 0.5, learned prior generator
# * `ISD_K{K}` ours: Gaussian-mixture source + within-cluster semidiscrete OT in each cluster's PCA subspace (k_w = 2 ln n_k)
# * `OSP_k{k}` ours: orthogonal-split prior (clean k-dim PCA code + Gaussian complement) with a small code generator
# * `OSPGA_k{k}` ours: same prior, but trained on *generated* codes paired with images by OT in code space
#
# **Order matters:** `TAGEN` (Tel Aviv prior generator) must run before `TA`, `OSPGEN_k{k}` before `OSP_k{k}`, and
# `IND` (same seed) before `COT`. The default `RUNS` list respects this.
#
# **Arms in the paper:** `IND`, `MBOT`, `MACSEL`, `SD`, `PSOT_k24`, `PSOT_k128`, `FSAC_k24`, `FSAC_k128` (CIFAR-10, U-Net) and
# `IND`, `SD`, `FSAC_k128` (CIFAR-10, SiT-S/2). The other arms are implemented but not reported in the paper.
#
# **How to use:** in Colab, Runtime → GPU (L4 or A100 recommended), set the variables in the first cell, run all cells.
# Results and checkpoints are saved to Google Drive (or `BENCH_OUT` elsewhere) and resume after a disconnect;
# every finished run is a record in `results.json` in that folder.

# %%
# ---------------------------------------------------------------- setup
import os, sys, json, math, time, glob
IN_COLAB = "google.colab" in sys.modules
DATASET = os.environ.get("BENCH_DATASET", "cifar10"); ARCH = os.environ.get("BENCH_ARCH", "unet")
TAG = os.environ.get("BENCH_TAG", "")
if IN_COLAB:
    os.system("pip -q install pytorch-fid scipy pot")
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = os.environ.get("BENCH_OUT", f"/content/drive/MyDrive/coupling_bench_{DATASET}_{ARCH}")
else:
    OUT = os.environ.get("BENCH_OUT", f"./bench_out_{DATASET}_{ARCH}")
os.makedirs(f"{OUT}/ckpt", exist_ok=True); os.makedirs(f"{OUT}/grids", exist_ok=True)

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
torch.backends.cudnn.benchmark = True

# %%
# ---------------------------------------------------------------- configuration (edit here)
CFG = dict(
    N=50000,            # training images (full CIFAR-10 train set)
    steps=60000,        # training steps per run (same for every method)
    batch=128,
    lr=2e-4,            # Adam, linear warm-up then cosine decay to 5%
    ch=64,              # U-Net base channels (64 -> about 9M parameters)
    ema=0.9999,
    eps=1e-3,           # coupling temperature for SD / PSOT / F-SAC / ISD
    pot_batch=4096,
    pot_iters=(300, 300, 900),
    fsac_warmup=6000, refit_every=6000, refit_iters=600, pool=2 ** 17, pool_check=2 ** 16, beta_max=0.5,
    qc_k=16, qc_p=0.2,                 # QC-FM-Mixture as in Kim et al. 2026 (CIFAR-10: k = 16, anchor ratio p = 0.2)
    K=256,                             # clusters for GMMSRC / ISD
    cot_K=16, cot_steps=30000, cot_inv_nfe=20,   # COT-FM: clusters, fine-tuning steps from IND, inversion steps
    ta_alpha=0.5, ta_down=4, gen_steps=40000, gen_ch=64, gen_nfe=8,   # Tel Aviv prior + its generator
    osp_sigc=1.0,                      # OSP: noise on the code coordinates (set from the MNIST sweep)
    code_steps=40000, code_nfe=50,     # OSP code generator (small MLP flow in k dimensions)
    n_fid=10000, nfes=[1, 2, 4, 10], n_pr=10000,
    ckpt_every=5000, lr_warmup=1000,
)
# Order = priority. Dependencies: TAGEN before TA, OSPGEN_k before OSP_k, IND (same seed) before COT.
# 2 ln N = 21.6 for N = 50,000, so k = 24 is the theory's learnability peak.
CFG.update(sit_hidden=384, sit_depth=12, sit_heads=6, sit_patch=2, diag_noises=1000,
           rc_B=2048, rc_R=32, rc_eta=0.25,   # ReCouple (Lim et al. 2026) defaults from their App. E.2
           mac_percent=0.5, mac_add_weight=1.0, mac_warmup=20000, mac_ema=0.999,   # official MAC defaults (CIFAR script)
           mac_reg_hi=2.0, mac_reg_lo=0.2, mac_reg_warmup=20000,
           sink_n=4096, sink_eps_rel=0.01, sink_iters=300, reflow_nfe=50,
           post_steps=50000)                  # post-training budget for "FT-<arm>" runs (ReCouple protocol: 50k updates)
if DATASET == "celeba64":
    CFG.update(batch=64, steps=60000, sit_patch=4, n_fid=10000)
if "BENCH_STEPS" in os.environ: CFG["steps"] = int(os.environ["BENCH_STEPS"])
if "BENCH_BETA_MAX" in os.environ: CFG["beta_max"] = float(os.environ["BENCH_BETA_MAX"])   # F-SAC ablation: 0 = no self-alignment
if "BENCH_POOL" in os.environ: CFG["pool"] = int(os.environ["BENCH_POOL"])   # F-SAC refit pool size (paper: 2**17 for the U-Net, 2**13 for SiT)
SHP = (3, 64, 64) if DATASET == "celeba64" else (3, 32, 32)
# Default run lists (every arm x 3 seeds); select a subset with BENCH_RUNS.
_COMP = ["IND", "MBOT", "SINK", "SD", "PSOT_k128", "FSAC_k128", "MACSEL", "MACFULL", "QC", "RCP", "RCPAS", "REFLOW"]
_ARMS = {("cifar10", "unet"): _COMP + ["GMMSRC_K256", "ISD_K256", "TAGEN", "TA", "OSPGEN_k24", "OSP_k24"],
         ("celeba64", "unet"): ["IND", "MBOT", "SD", "PSOT_k128", "FSAC_k128", "MACSEL", "MACFULL"],
         ("cifar10", "sit"): ["IND", "MBOT", "SD", "PSOT_k128", "FSAC_k128", "MACSEL", "MACFULL"],
         ("celeba64", "sit"): ["IND", "SD", "FSAC_k128", "MACSEL"]}
# Post-training comparison in ReCouple's own protocol (fine-tune the IND checkpoint, same budget for every coupling):
_FT = ["FT-IND", "FT-MBOT", "FT-SD", "FT-FSAC_k128", "FT-RCP", "FT-RCPAS"]
_ARMS[("cifar10", "unet")] += _FT
_SEEDS = 3
RUNS = [(arm, sd) for sd in range(_SEEDS) for arm in _ARMS[(DATASET, ARCH)]]
if os.environ.get("BENCH_RUNS"):
    RUNS = [(r.split(":")[0], int(r.split(":")[1])) for r in os.environ["BENCH_RUNS"].split(",") if r.strip()]
EVAL_ONLY = os.environ.get("BENCH_EVAL_ONLY") == "1"   # evaluate existing checkpoints, never train
TINY = os.environ.get("BENCH_TINY") == "1"   # quick CPU smoke test; ignore on Colab
if TINY:
    CFG.update(N=600, steps=30, batch=16, ch=16, pot_batch=256, pot_iters=(10, 10, 10), fsac_warmup=10, refit_every=15,
               refit_iters=5, pool=256, pool_check=256, n_fid=64, n_pr=64, nfes=[1, 2], ckpt_every=20, ema=0.9, lr_warmup=5, K=8, cot_K=4,
               cot_steps=20, cot_inv_nfe=2, gen_steps=20, gen_ch=16, gen_nfe=2, code_steps=20, code_nfe=2,
               sit_hidden=64, sit_depth=2, sit_heads=2, diag_noises=32, rc_B=128, rc_R=2, post_steps=20,
               mac_warmup=10, mac_reg_warmup=10, sink_n=64, sink_iters=50, reflow_nfe=2)
    RUNS = [("IND", 0), ("SD", 0), ("PSOT_k8", 0), ("TAGEN", 0), ("TA", 0), ("OSPGEN_k8", 0), ("OSP_k8", 0), ("ISD_K8", 0), ("FSAC_k8", 0)]
    if os.environ.get("BENCH_RUNS"):
        RUNS = [(r.split(":")[0], int(r.split(":")[1])) for r in os.environ["BENCH_RUNS"].split(",") if r.strip()]
json.dump(dict(CFG=CFG, RUNS=RUNS, DATASET=DATASET, ARCH=ARCH), open(f"{OUT}/config.json", "w"), indent=1)

# %%
# ---------------------------------------------------------------- data (no augmentation: targets are fixed images)
def load_cifar():
    local = os.environ.get("CIFAR_NPZ")
    if local:
        d = np.load(local); x = d["x_train"]
    else:
        import torchvision
        ds = torchvision.datasets.CIFAR10("/content/data" if IN_COLAB else "./data", train=True, download=True)
        x = ds.data.transpose(0, 3, 1, 2)                       # N,3,32,32 uint8
    return x
def load_celeba64():
    p = os.environ.get("CELEBA_NPZ", "/content/drive/MyDrive/celeba64.npz" if IN_COLAB else "data/celeba64.npz")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} not found: run prepare_celeba64.py first (see README) and set CELEBA_NPZ")
    return np.load(p)["x_train"]
X_u8 = (load_celeba64() if DATASET == "celeba64" else load_cifar())[:CFG["N"]]
Y = torch.from_numpy(X_u8).float().div(127.5).sub(1.0).to(DEV)  # in [-1, 1]
N, D = Y.shape[0], Y[0].numel()
Yf = Y.reshape(N, D)
Ysq = (Yf ** 2).sum(1)
print("data:", tuple(Y.shape), "d =", D)

# %%
# ---------------------------------------------------------------- U-Net (DDPM-style, smaller)
def temb(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    a = (t[:, None] * 1000.0) * f[None]
    return torch.cat([a.sin(), a.cos()], 1)

class Res(nn.Module):
    def __init__(s, cin, cout, tdim, drop=0.1):
        super().__init__()
        s.n1 = nn.GroupNorm(32 if cin % 32 == 0 else 8, cin); s.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        s.t = nn.Linear(tdim, cout)
        s.n2 = nn.GroupNorm(32 if cout % 32 == 0 else 8, cout); s.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        s.drop = nn.Dropout(drop)
        s.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(s, x, te):
        h = s.c1(F.silu(s.n1(x))) + s.t(te)[:, :, None, None]
        h = s.c2(s.drop(F.silu(s.n2(h))))
        return h + s.skip(x)

class Attn(nn.Module):
    def __init__(s, c):
        super().__init__(); s.n = nn.GroupNorm(32 if c % 32 == 0 else 8, c); s.qkv = nn.Conv2d(c, 3 * c, 1); s.o = nn.Conv2d(c, c, 1)
    def forward(s, x):
        B, C, H, W = x.shape
        q, k, v = s.qkv(s.n(x)).reshape(B, 3, C, H * W).unbind(1)
        a = torch.softmax(q.transpose(1, 2) @ k / math.sqrt(C), -1)
        return x + s.o((v @ a.transpose(1, 2)).reshape(B, C, H, W))

class UNet(nn.Module):
    """Predicts the velocity v(x, t). Resolutions 32-16-8-4, attention at 16x16."""
    def __init__(s, ch=64, mult=(1, 2, 2, 2), nres=2):
        super().__init__()
        s.tdim = ch * 4
        s.tmlp = nn.Sequential(nn.Linear(ch, s.tdim), nn.SiLU(), nn.Linear(s.tdim, s.tdim))
        s.inc = nn.Conv2d(SHP[0], ch, 3, padding=1)
        s.down, chans, c = nn.ModuleList(), [ch], ch
        for i, m in enumerate(mult):
            for _ in range(nres):
                blk = nn.ModuleList([Res(c, ch * m, s.tdim)]); c = ch * m
                if i == 1: blk.append(Attn(c))
                s.down.append(blk); chans.append(c)
            if i < len(mult) - 1:
                s.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)])); chans.append(c)
        s.mid = nn.ModuleList([Res(c, c, s.tdim), Attn(c), Res(c, c, s.tdim)])
        s.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mult))):
            for _ in range(nres + 1):
                blk = nn.ModuleList([Res(c + chans.pop(), ch * m, s.tdim)]); c = ch * m
                if i == 1: blk.append(Attn(c))
                s.up.append(blk)
            if i > 0:
                s.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1)]))
        s.out = nn.Sequential(nn.GroupNorm(32 if c % 32 == 0 else 8, c), nn.SiLU(), nn.Conv2d(c, SHP[0], 3, padding=1))
    def forward(s, x, t):
        te = s.tmlp(temb(t, s.tmlp[0].in_features))
        h = s.inc(x); hs = [h]
        for blk in s.down:
            if isinstance(blk[0], Res):
                h = blk[0](h, te)
                if len(blk) > 1: h = blk[1](h)
            else:
                h = blk[0](h)
            hs.append(h)
        h = s.mid[2](s.mid[1](s.mid[0](h, te)), te)
        for blk in s.up:
            if isinstance(blk[0], Res):
                h = blk[0](torch.cat([h, hs.pop()], 1), te)
                if len(blk) > 1: h = blk[1](h)
            else:
                h = blk[1](blk[0](h))
        return s.out(h)


class SiTBlock(nn.Module):
    """Transformer block with adaLN-Zero conditioning on t (Peebles & Xie, 2023, DiT; Ma et al., 2024, SiT)."""
    def __init__(s, h, heads):
        super().__init__()
        s.n1 = nn.LayerNorm(h, elementwise_affine=False, eps=1e-6); s.attn = nn.MultiheadAttention(h, heads, batch_first=True)
        s.n2 = nn.LayerNorm(h, elementwise_affine=False, eps=1e-6)
        s.mlp = nn.Sequential(nn.Linear(h, 4 * h), nn.GELU(approximate="tanh"), nn.Linear(4 * h, h))
        s.ada = nn.Sequential(nn.SiLU(), nn.Linear(h, 6 * h)); nn.init.zeros_(s.ada[1].weight); nn.init.zeros_(s.ada[1].bias)
    def forward(s, x, c):
        sh1, sc1, g1, sh2, sc2, g2 = s.ada(c)[:, None].chunk(6, -1)
        h = s.n1(x) * (1 + sc1) + sh1
        x = x + g1 * s.attn(h, h, h, need_weights=False)[0]
        return x + g2 * s.mlp(s.n2(x) * (1 + sc2) + sh2)

class SiT(nn.Module):
    """Small SiT/DiT velocity network: patchify -> transformer with adaLN-Zero -> unpatchify (fixed 2-D sin-cos positions)."""
    def __init__(s, hidden=384, depth=12, heads=6, patch=2):
        super().__init__()
        C, H, W = SHP; s.p = patch; s.gh, s.gw = H // patch, W // patch
        s.emb = nn.Conv2d(C, hidden, patch, stride=patch)
        s.register_buffer("pos", s._pos(hidden, s.gh, s.gw), persistent=False)
        s.tmlp = nn.Sequential(nn.Linear(256, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        s.blocks = nn.ModuleList([SiTBlock(hidden, heads) for _ in range(depth)])
        s.nf = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        s.adaf = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden)); nn.init.zeros_(s.adaf[1].weight); nn.init.zeros_(s.adaf[1].bias)
        s.out = nn.Linear(hidden, patch * patch * C); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    @staticmethod
    def _pos(h, gh, gw):
        def one(n, dim):
            om = 1.0 / 10000 ** (torch.arange(dim // 2, dtype=torch.float64) / (dim / 2)); a = torch.arange(n, dtype=torch.float64)[:, None] * om[None]
            return torch.cat([a.sin(), a.cos()], 1)
        ey, ex = one(gh, h // 2), one(gw, h // 2)
        return torch.cat([ey[:, None].expand(gh, gw, -1), ex[None].expand(gh, gw, -1)], -1).reshape(1, gh * gw, h).float()
    def forward(s, x, t):
        B = x.shape[0]; c = s.tmlp(temb(t, 256))
        h = s.emb(x).flatten(2).transpose(1, 2) + s.pos
        for b in s.blocks: h = b(h, c)
        sh, sc = s.adaf(c)[:, None].chunk(2, -1)
        h = s.out(s.nf(h) * (1 + sc) + sh)                                  # B, L, p*p*C
        C = SHP[0]; h = h.reshape(B, s.gh, s.gw, s.p, s.p, C).permute(0, 5, 1, 3, 2, 4)
        return h.reshape(B, C, s.gh * s.p, s.gw * s.p)

def make_model():
    if ARCH == "sit":
        return SiT(CFG["sit_hidden"], CFG["sit_depth"], CFG["sit_heads"], CFG["sit_patch"])
    return UNet(CFG["ch"])

print(f"{ARCH} parameters: %.2fM" % (sum(p.numel() for p in make_model().parameters()) / 1e6))

# %%
# ---------------------------------------------------------------- couplings
def gumbel_argmax(logits, gen):
    u = torch.rand(logits.shape, device=logits.device, generator=gen).clamp_(1e-20, 1.0)
    return (logits - torch.log(-torch.log(u))).argmax(1)

class Semidiscrete:
    """Entropic semidiscrete OT between N(0, I_k)-like features h and data coefficients Z (rows), with scores
    s_j(h) = g_j + <h, z_j>/D - |z_j|^2/(2D)  (D = full pixel dimension, as in the paper).
    k = D with Z = Y gives full semidiscrete OT (SD); k < D with Z = U_k(Y - ybar) gives PSOT / F-SAC."""
    def __init__(s, Z, eps):
        s.Z, s.eps = Z, eps
        s.zz = (Z ** 2).sum(1) / (2 * D)
        s.g = torch.zeros(Z.shape[0], device=Z.device)
    def scores(s, h):
        return s.g[None] + h @ s.Z.T / D - s.zz[None]
    def fit(s, sampler, schedule, batch, gen, average_last=True):
        """Adam ascent on the semi-dual; gradient = 1/N - mean softmax. sampler(n) returns n feature rows."""
        n = s.Z.shape[0]; m = torch.zeros_like(s.g); v = torch.zeros_like(s.g); it_all = 0
        for si, (e, iters, lr) in enumerate(schedule):
            gavg, cnt = torch.zeros_like(s.g), 0
            for it in range(iters):
                h = sampler(batch)
                p = torch.softmax(s.scores(h) / e, 1).mean(0)
                grad = 1.0 / n - p
                it_all += 1
                m.mul_(0.9).add_(0.1 * grad); v.mul_(0.999).add_(0.001 * grad * grad)
                step = lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / iters)))
                s.g += step * (m / (1 - 0.9 ** it_all)) / (torch.sqrt(v / (1 - 0.999 ** it_all)) + 1e-12)
                if average_last and si == len(schedule) - 1 and it >= iters // 2:
                    gavg += s.g; cnt += 1
            if average_last and si == len(schedule) - 1 and cnt:
                s.g = gavg / cnt
    @torch.no_grad()
    def check(s, sampler, n=2 ** 20, batch=4096):
        """Balance of the coupling on n noises, for BOTH marginals 
        soft = mean of pi_eps(j | h) (the entropic coupling training samples from),
        hard = share of argmax_j pi_eps(j | h) (the eps -> 0 limit that Theorem 1 is about).
        Each comes with its split-half noise floor (TV between the two halves' estimates, scaled to the full sample):
        a marginal is balanced to within sampling noise when tv is close to tv_noise. Also: mean top probability and the
        share of noises with top probability > 0.9 (how close the entropic coupling is to the hard one)."""
        acc = [torch.zeros_like(s.g), torch.zeros_like(s.g)]; hc = [torch.zeros_like(s.g), torch.zeros_like(s.g)]
        Q = torch.zeros_like(s.g, dtype=torch.float64); pm_sum, pm_hi, cnt = 0.0, 0.0, 0
        for i in range(n // batch):
            p = torch.softmax(s.scores(sampler(batch)) / s.eps, 1)
            acc[i % 2] += p.sum(0); Q += (p.double() ** 2).sum(0)
            pm, am = p.max(1); hc[i % 2] += torch.bincount(am, minlength=len(s.g)).to(hc[0].dtype)
            pm_sum += float(pm.sum()); pm_hi += float((pm > 0.9).sum()); cnt += len(pm)
        N_ = len(s.g)
        def tvs(a):
            tot = a[0] + a[1]; share = tot / tot.sum(); h0, h1 = a[0] / a[0].sum(), a[1] / a[1].sum()
            return share, float(0.5 * (share - 1 / N_).abs().sum()), float(0.5 * (h0 - h1).abs().sum() / 2)
        share, tv, tvn = tvs(acc); hshare, htv, htvn = tvs(hc)
        m = (n // batch) * batch; S = (acc[0] + acc[1]).double()
        chi2 = float(N_ * (S ** 2 - Q).sum() / (m * (m - 1)) - 1)   # unbiased chi^2(marginal || uniform), SD-FM criterion < 0.05
        return dict(max_share=float(share.max() * N_), tv=tv, tv_noise=tvn, chi2=chi2,
                    hard_max_share=float(hshare.max() * N_), hard_min_share=float(hshare.min() * N_), hard_tv=htv, hard_tv_noise=htvn,
                    mean_pmax=pm_sum / max(cnt, 1), share_pmax_gt_0p9=pm_hi / max(cnt, 1), n=n)
    @torch.no_grad()
    def sample(s, h, gen):
        return gumbel_argmax(s.scores(h) / s.eps, gen)
    @torch.no_grad()
    def hard(s, h):
        return s.scores(h).argmax(1)

def pot_schedule():
    a, b, c = CFG["pot_iters"]
    return ((1e-2, a, 2e-3), (3e-3, b, 1e-3), (1e-3, c, 5e-4))

_PCA = {}
def pca(k):
    if "U" not in _PCA:
        Yc = Yf - Yf.mean(0, keepdim=True)
        C = (Yc.T @ Yc) / N
        evals, evecs = torch.linalg.eigh(C.double())
        _PCA["U"] = evecs.flip(1).T.float().contiguous()          # rows = principal directions, descending
        _PCA["ybar"] = Yf.mean(0)
    return _PCA["U"][:k], _PCA["ybar"]

# %%
# ---------------------------------------------------------------- source-changing methods and new couplings
def kmeans(X, K, iters=40, seed=0):
    """Lloyd's k-means on GPU (k-means++ seeding). Returns labels and centroids."""
    g = torch.Generator(device=X.device); g.manual_seed(seed)
    C = X[torch.randint(0, len(X), (1,), device=X.device, generator=g)]
    for _ in range(1, K):
        d = torch.cdist(X, C).min(1).values ** 2
        C = torch.cat([C, X[torch.multinomial(d / d.sum(), 1, generator=g)]])
    for _ in range(iters):
        lab = torch.cat([torch.cdist(X[i:i + 4096], C).argmin(1) for i in range(0, len(X), 4096)])
        C = torch.stack([X[lab == c].mean(0) if (lab == c).any() else C[c] for c in range(K)])
    return lab, C

class Clusters:
    """Cluster structure shared by GMMSRC and ISD: labels, centroids mu_k, weights w_k, members."""
    def __init__(s, K, seed):
        s.lab, s.mu = kmeans(Yf, K, seed=seed)
        s.K = K; s.n = torch.bincount(s.lab, minlength=K); s.w = s.n.float() / N
        cd = torch.cdist(s.mu, s.mu); cd.fill_diagonal_(float("inf"))
        s.tau_ml = float(torch.sqrt(((Yf - s.mu[s.lab]) ** 2).sum(1).mean() / D))        # Ducotterd: ML isotropic scale
        s.tau_iso = float(cd.min(1).values.median() / 4)                                    # ours: pairwise-bound rule
        nmax = int(s.n.max()); s.members = torch.full((K, nmax), -1, dtype=torch.long, device=DEV)
        for c in range(K):
            m = torch.where(s.lab == c)[0]; s.members[c, :len(m)] = m
        s.mask = s.members >= 0

class WithinPSOT:
    """ISD within-cluster coupling: entropic semidiscrete OT between z ~ N(0, I) (projected on each cluster's top-k_w
    PCA basis, k_w = round(2 ln n_k)) and the cluster's images, scaled by 1/tau. Vectorized over clusters."""
    def __init__(s, cl, tau, gen):
        s.cl, s.tau = cl, tau
        kws = [int(max(1, min(round(2 * math.log(max(int(n), 2))), int(n) - 1))) for n in cl.n]; s.kw = max(kws)
        nmax = cl.members.shape[1]
        s.U = torch.zeros(cl.K, s.kw, D, device=DEV); s.Z = torch.zeros(cl.K, nmax, s.kw, device=DEV)
        for c in range(cl.K):
            m = cl.members[c][cl.mask[c]]; R = (Yf[m] - cl.mu[c]) / tau
            if len(m) >= 2:
                _, _, Vh = torch.linalg.svd(R - R.mean(0), full_matrices=False); kc = kws[c]
                s.U[c, :kc] = Vh[:kc]; s.Z[c, :len(m), :kc] = R @ Vh[:kc].T
        s.zz = (s.Z ** 2).sum(-1) / (2 * D)
        s.g = torch.zeros(cl.K, nmax, device=DEV)
        nf = cl.n.float().clamp_min(1)
        m_, v_ = torch.zeros_like(s.g), torch.zeros_like(s.g); t = 0; reps = max(1, CFG["pot_batch"] // cl.K)
        for e, iters, lr in pot_schedule():
            for it in range(iters):
                h = torch.randn(cl.K, reps, s.kw, device=DEV, generator=gen)
                sc = (s.g[:, None] + torch.einsum("crk,cnk->crn", h, s.Z) / D - s.zz[:, None]) / e
                sc = sc.masked_fill(~cl.mask[:, None], -1e30)
                grad = (cl.mask.float() / nf[:, None]) - torch.softmax(sc, -1).mean(1); t += 1
                m_.mul_(0.9).add_(0.1 * grad); v_.mul_(0.999).add_(0.001 * grad * grad)
                step = lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / iters)))
                s.g += step * (m_ / (1 - 0.9 ** t)) / (torch.sqrt(v_ / (1 - 0.999 ** t)) + 1e-12)
    @torch.no_grad()
    def sample(s, ks, z, gen):
        h = torch.einsum("bd,bkd->bk", z, s.U[ks])
        sc = (s.g[ks] + torch.einsum("bk,bnk->bn", h, s.Z[ks]) / D - s.zz[ks]) / CFG["eps"]
        sc = sc.masked_fill(~s.cl.mask[ks], -1e30)
        return s.cl.members[ks, gumbel_argmax(sc, gen)]

def qc_source(x1flat, gen):
    """QC-FM one-sided quantile coupling: along k random orthonormal directions, the data ranks in the batch are mapped
    to Gaussian quantiles; the orthogonal complement is filled with Gaussian noise. A share 1 - p of the batch keeps
    plain Gaussian sources (anchor hybrid)."""
    B = x1flat.shape[0]; k = CFG["qc_k"]
    Q, _ = torch.linalg.qr(torch.randn(D, k, device=DEV, generator=gen))
    xi = torch.randn(B, D, device=DEV, generator=gen)
    sel = torch.zeros(B, dtype=torch.bool, device=DEV)                    # exactly M = floor(pB) anchors, as in the paper
    sel[torch.randperm(B, device=DEV, generator=gen)[: int(CFG["qc_p"] * B)]] = True; nb = int(sel.sum())
    if nb >= 2:
        p = x1flat[sel] @ Q
        r = p.argsort(0).argsort(0).float()
        q = torch.special.ndtri((r + 0.5) / nb)
        xs = xi[sel]; xi[sel] = q @ Q.T + xs - (xs @ Q) @ Q.T
    return xi

_TA = {}
def ta_ops():
    lo = SHP[1] // CFG["ta_down"]
    Dn = lambda x: F.interpolate(x, size=(lo, lo), mode="bicubic", antialias=True, align_corners=False)
    Up = lambda x: F.interpolate(x, size=SHP[1:], mode="bicubic", align_corners=False)
    return lo, Dn, Up

_OSP = {}
def osp_basis(k):
    U, ybar = pca(k)
    return U, ybar

class CodeMLP(nn.Module):
    """Small flow-matching velocity net for k-dimensional codes (OSP code generator)."""
    def __init__(s, k, h=512):
        super().__init__(); s.f = nn.Sequential(nn.Linear(k + 32, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                                nn.Linear(h, h), nn.SiLU(), nn.Linear(h, k))
    def forward(s, x, t):
        fr = torch.arange(16, device=x.device) + 1.0
        return s.f(torch.cat([x, torch.sin(t[:, None] * fr * math.pi), torch.cos(t[:, None] * fr * math.pi)], 1))

def train_code_generator(k, seed):
    """OSPGEN: minibatch-OT flow matching in the k-dim PCA code space; sampled with code_nfe Euler steps."""
    path = f"{OUT}/ckpt/OSPGEN_k{k}_seed{seed}.pt"
    U, ybar = osp_basis(k); C = (Yf - ybar) @ U.T; sc = float(C.std())
    if os.path.exists(path): return path
    g = torch.Generator(device=DEV); g.manual_seed(77 + seed); torch.manual_seed(seed)
    m = CodeMLP(k).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3); S = CFG["code_steps"]
    for it in range(S):
        x1 = C[torch.randint(0, N, (512,), device=DEV, generator=g)] / sc; x0 = torch.randn(512, k, device=DEV, generator=g)
        _, col = linear_sum_assignment((torch.cdist(x0, x1) ** 2).cpu().numpy()); x1 = x1[torch.as_tensor(col, device=DEV)]
        t = torch.rand(512, device=DEV, generator=g); xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        loss = ((m(xt, t) - (x1 - x0)) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        for gp in opt.param_groups: gp["lr"] = 1e-3 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / S)))
    torch.save(dict(model=m.state_dict(), scale=sc), path); return path

@torch.no_grad()
def sample_codes(k, seed, n, gen):
    st = torch.load(f"{OUT}/ckpt/OSPGEN_k{k}_seed{seed}.pt", map_location=DEV); m = CodeMLP(k).to(DEV); m.load_state_dict(st["model"])
    x = torch.randn(n, k, device=DEV, generator=gen); T = CFG["code_nfe"]
    for i in range(T): x = x + m(x, torch.full((n,), i / T, device=DEV)) / T
    return x * st["scale"]

def osp_prior(c, xi, k):
    U, ybar = osp_basis(k)
    xf = xi.reshape(len(xi), -1)
    return (ybar + c @ U + xf - (xf @ U.T) @ U).reshape(-1, *SHP)

def train_ta_generator(seed):
    """TAGEN: the Tel Aviv prior generator G_phi, an independent-coupling flow model on the bicubic x4 low-res images."""
    path = f"{OUT}/ckpt/TAGEN_seed{seed}.pt"
    if os.path.exists(path): return path
    lo, Dn, Up = ta_ops(); g = torch.Generator(device=DEV); g.manual_seed(55 + seed); torch.manual_seed(seed)
    with torch.no_grad(): Ylo = torch.cat([Dn(Y[i:i + 2048]) for i in range(0, N, 2048)])
    m = UNet(CFG["gen_ch"], mult=(1, 2)).to(DEV); e = UNet(CFG["gen_ch"], mult=(1, 2)).to(DEV); e.load_state_dict(m.state_dict())
    opt = torch.optim.Adam(m.parameters(), 2e-4); S = CFG["gen_steps"]
    for it in range(S):
        x1 = Ylo[torch.randint(0, N, (256,), device=DEV, generator=g)]; x0 = torch.randn_like(x1)
        t = torch.rand(256, device=DEV, generator=g); xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
        loss = ((m(xt, t) - (x1 - x0)) ** 2).mean(); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        for gp in opt.param_groups: gp["lr"] = 2e-4 * min(1, (it + 1) / 1000) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / S)))
        with torch.no_grad():
            for pe, pm in zip(e.parameters(), m.parameters()): pe.mul_(0.9995).add_(pm, alpha=0.0005)
    torch.save(dict(model=e.state_dict()), path); return path

@torch.no_grad()
def ta_prior_samples(seed, n, gen):
    lo, Dn, Up = ta_ops()
    m = UNet(CFG["gen_ch"], mult=(1, 2)).to(DEV); m.load_state_dict(torch.load(f"{OUT}/ckpt/TAGEN_seed{seed}.pt", map_location=DEV)["model"])
    out = []
    for i in range(0, n, 1000):
        b = min(1000, n - i); x = torch.randn(b, 3, lo, lo, device=DEV, generator=gen); T = CFG["gen_nfe"]
        for j in range(T): x = x + m(x, torch.full((b,), j / T, device=DEV)) / T
        out.append(x)
    return torch.cat(out)

@torch.no_grad()
def cot_sources(seed, K, gen):
    """COT-FM stage 1: invert every training image with the IND model (reverse Euler), cluster, and keep per-cluster
    mean and per-pixel std of the inverted noises."""
    ind = make_model().to(DEV); ind.load_state_dict(torch.load(f"{OUT}/ckpt/IND_seed{seed}.pt", map_location=DEV)["ema"]); ind.eval()
    T = CFG["cot_inv_nfe"]; inv = []
    for i in range(0, N, 500):
        x = Y[i:i + 500].clone()
        for j in range(T, 0, -1):
            t = torch.full((len(x),), j / T, device=DEV)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                v = ind(x, t)
            x = x - v.float() / T
        inv.append(x)
    inv = torch.cat(inv).reshape(N, -1)
    lab, _ = kmeans(Yf, K, seed=seed)
    mu0 = torch.stack([inv[lab == c].mean(0) for c in range(K)]); sd0 = torch.stack([inv[lab == c].std(0) for c in range(K)])
    members = [torch.where(lab == c)[0] for c in range(K)]
    return lab, mu0, sd0, members

# %%
# ---------------------------------------------------------------- training / sampling / evaluation helpers
@torch.no_grad()
def one_step(model, x0):
    with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        v = model(x0, torch.zeros(x0.shape[0], device=DEV))
    return x0 + v.float()

@torch.no_grad()
def euler(model, x0, nfe):
    x = x0.clone()
    for i in range(nfe):
        t = torch.full((x.shape[0],), i / nfe, device=DEV)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
            v = model(x, t)
        x = x + v.float() / nfe
    return x.clamp(-1, 1)

def beta_at(s):
    w, S, bm = CFG["fsac_warmup"], CFG["steps"], CFG["beta_max"]
    if s < w: return 0.0
    return float(min(bm, bm * (s - w) / max(1, 0.6 * S - w)))

_INC = {}
def inception():
    if "m" not in _INC:
        from pytorch_fid.inception import InceptionV3
        _INC["m"] = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(DEV).eval()
    return _INC["m"]

@torch.no_grad()
def acts(x_m11, bs=250 if torch.cuda.is_available() else 25):   # small batches on CPU: Inception is memory-hungry
    out = []
    for i in range(0, len(x_m11), bs):
        xb = ((x_m11[i:i + bs].to(DEV) + 1) / 2).clamp(0, 1)
        out.append(inception()(xb)[0].squeeze(-1).squeeze(-1).double().cpu())
    return torch.cat(out).numpy()

def ref_stats():
    p = f"{OUT}/ref_stats_train{N}.npz"
    if os.path.exists(p):
        z = np.load(p); return z["mu"], z["sig"]
    a = acts(Y); mu, sig = a.mean(0), np.cov(a, rowvar=False)
    np.savez(p, mu=mu, sig=sig); return mu, sig

def fid(a, mu2, s2):
    """Frechet distance between N(mu1, s1) and N(mu2, s2) (Heusel et al. 2017); robust to scipy versions."""
    from scipy import linalg
    mu1, s1 = a.mean(0), np.cov(a, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if isinstance(covmean, tuple): covmean = covmean[0]
    if not np.isfinite(covmean).all():
        off = np.eye(len(s1)) * 1e-6
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
        if isinstance(covmean, tuple): covmean = covmean[0]
    covmean = covmean.real
    d = mu1 - mu2
    return float(d @ d + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))

def save_grid(x, path, nrow=10):
    import PIL.Image
    x = ((x[:nrow * 4].clamp(-1, 1) + 1) * 127.5).byte().cpu().numpy().transpose(0, 2, 3, 1)
    rows = [np.concatenate(list(x[r * nrow:(r + 1) * nrow]), 1) for r in range(len(x) // nrow)]
    PIL.Image.fromarray(np.concatenate(rows, 0)).resize((nrow * 64, len(rows) * 64), PIL.Image.NEAREST).save(path)

RES_PATH = f"{OUT}/results.json"
def load_results(): return json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {}
def save_results(r): json.dump(r, open(RES_PATH + ".tmp", "w"), indent=1); os.replace(RES_PATH + ".tmp", RES_PATH)

# %%
# ---------------------------------------------------------------- extra metrics
def kid(a, b, n_sub=20, m=1000, seed=0):
    rng = np.random.default_rng(seed); d = a.shape[1]; vals = []; m = min(m, len(a), len(b))
    for _ in range(n_sub):
        x = a[rng.choice(len(a), m, replace=False)]; y = b[rng.choice(len(b), m, replace=False)]
        k = lambda p, q: (p @ q.T / d + 1) ** 3
        kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals))

def prec_rec(real, fake, k=3):
    """Improved precision / recall (Kynkaanniemi et al. 2019) in Inception space."""
    r = torch.from_numpy(real).float().to(DEV); f = torch.from_numpy(fake).float().to(DEV)
    def radii(X):
        return torch.cat([torch.cdist(X[i:i + 1000], X).kthvalue(k + 1, 1).values for i in range(0, len(X), 1000)])
    rr, rf = radii(r), radii(f)
    prec = torch.cat([(torch.cdist(f[i:i + 1000], r) <= rr[None]).any(1) for i in range(0, len(f), 1000)]).float().mean()
    rec = torch.cat([(torch.cdist(r[i:i + 1000], f) <= rf[None]).any(1) for i in range(0, len(r), 1000)]).float().mean()
    return float(prec), float(rec)

_REF = {}
def ref_acts(n):
    if "a" not in _REF:
        p = f"{OUT}/ref_acts_train{N}.npy"
        if os.path.exists(p): _REF["a"] = np.load(p)
        else: _REF["a"] = acts(Y); np.save(p, _REF["a"])
    a = _REF["a"]; return a[np.random.default_rng(0).choice(len(a), min(n, len(a)), replace=False)]

@torch.no_grad()
def memorization(xs, n=1000):
    n = min(n, len(xs)); x = xs[:n].reshape(n, -1)
    d = torch.cat([torch.cdist(x[i:i + 250], Yf).topk(2, largest=False).values for i in range(0, n, 250)])
    return float((d[:, 0] / d[:, 1]).median()), float(d[:, 0].median())

# %%
# ---------------------------------------------------------------- ReCouple (Lim et al. 2026), re-implemented from the paper
def recouple_bank(seed):
    """Algorithm 3: fixed noise bank Z (N x D); R random 1-D projections; within sorted rank blocks of size B solve the
    exact squared-distance assignment; keep the cheapest proposal (identity included). Cached on Drive."""
    from scipy.optimize import linear_sum_assignment as lsa
    p = f"{OUT}/recouple_bank_B{CFG['rc_B']}_R{CFG['rc_R']}_seed{seed}.pt"
    if os.path.exists(p): return torch.load(p, map_location=DEV)
    g = torch.Generator(device=DEV); g.manual_seed(7000 + seed)
    Z = torch.randn(N, D, device=DEV, generator=g)
    best = torch.arange(N, device=DEV); best_cost = float(((Yf - Z) ** 2).sum(1).mean()); info = dict(identity_cost=best_cost)
    for r in range(CFG["rc_R"]):
        th = torch.randn(D, device=DEV, generator=g); th /= th.norm()
        sy, sz = torch.argsort(Yf @ th), torch.argsort(Z @ th); perm = torch.empty(N, dtype=torch.long, device=DEV)
        for b0 in range(0, N, CFG["rc_B"]):
            iy, iz = sy[b0:b0 + CFG["rc_B"]], sz[b0:b0 + CFG["rc_B"]]
            rows, cols = lsa((torch.cdist(Yf[iy], Z[iz]) ** 2).cpu().numpy())
            perm[iy[torch.as_tensor(rows, device=DEV)]] = iz[torch.as_tensor(cols, device=DEV)]
        cost = float(((Yf - Z[perm]) ** 2).sum(1).mean())
        if cost < best_cost: best, best_cost = perm, cost
        print(f"  ReCouple proposal {r + 1}/{CFG['rc_R']}: cost {cost:.1f} (best {best_cost:.1f})")
    out = dict(Z=Z, perm=best, info=dict(info, cost=best_cost)); torch.save(out, p); return out

# %%
# ---------------------------------------------------------------- MAC (official code, ported), large-batch Sinkhorn, reflow
def mac_percentile(step):
    """Official get_current_percentile(step, warmup_steps=20000, start_val=1.0, end_val=percent)."""
    w, p = CFG["mac_warmup"], CFG["mac_percent"]
    return 1.0 - step * (1.0 - p) / w if step < w else p

@torch.no_grad()
def mac_select_weights(sel, x0, x1, step):
    """Official select_low_loss_indices + create_targets: error of the selector at t = 0 (input x0) and t = 1 (input x1)
    against the pair's velocity x1 - x0, averaged over both endpoints and all pixels; the k = int(B * percentile)
    lowest-error pairs get weight 1 + add_weight, the others weight 1."""
    B_ = len(x0); u = (x1 - x0).float()
    with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        v0 = sel(x0, torch.zeros(B_, device=DEV)); v1 = sel(x1, torch.ones(B_, device=DEV))
    err = 0.5 * (((v0.float() - u) ** 2).mean((1, 2, 3)) + ((v1.float() - u) ** 2).mean((1, 2, 3)))
    k_ = int(B_ * mac_percentile(step))
    w = torch.ones(B_, device=DEV)
    if CFG["mac_add_weight"] > 0 and k_ > 0:
        w[torch.topk(err, k_, largest=False).indices] = 1 + CFG["mac_add_weight"]
    return w

@torch.no_grad()
def mac_full_pairs(sel, x0, x1, step):
    """Official get_ot_pair (ot_method='sinkhorn', reg=None, sinkhorn_sample=False), reproduced as released, including
    its indexing: M[i, j] = 0.5 * (mse(v(x0_i, 0), x1_j - x0_i) + mse(v(x1_i, 1), x1_j - x0_i)); M / max, standardized;
    Sinkhorn with reg = max(0.2, 2.0 - step * 1.8 / 20000); hard assignment = argmax matching of the plan."""
    import ot
    B_ = len(x0)
    with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        v0 = sel(x0, torch.zeros(B_, device=DEV)).float().reshape(B_, -1)
        v1 = sel(x1, torch.ones(B_, device=DEV)).float().reshape(B_, -1)
    x0f, x1f = x0.reshape(B_, -1).float(), x1.reshape(B_, -1).float()
    Dd = x0f.shape[1]
    # ||a_i - (x1_j - x0_i)||^2 / D expanded without the B x B x D tensor: |c_i|^2 - 2 c_i.x1_j + |x1_j|^2, c_i = a_i + x0_i
    def mse_rows(a):
        c = a + x0f
        return ((c ** 2).sum(1)[:, None] - 2 * c @ x1f.T + (x1f ** 2).sum(1)[None]) / Dd
    M = 0.5 * (mse_rows(v0) + mse_rows(v1))
    M = M / M.max(); M = (M - M.mean()) / M.std().clamp_min(1e-12)
    reg = max(CFG["mac_reg_lo"], CFG["mac_reg_hi"] - step * (CFG["mac_reg_hi"] - CFG["mac_reg_lo"]) / CFG["mac_reg_warmup"])
    a = np.ones(B_) / B_
    gamma = ot.sinkhorn(a, a, M.double().cpu().numpy(), reg=reg)
    if not np.all(np.isfinite(gamma)): gamma = np.ones_like(gamma) / gamma.size
    r, c = linear_sum_assignment(-gamma)
    r, c = torch.as_tensor(r, device=DEV), torch.as_tensor(c, device=DEV)
    return x0[r], x1[c]

@torch.no_grad()
def sinkhorn_megabatch(gen):
    """Large-batch entropic OT (log-domain Sinkhorn, uniform marginals) between sink_n noises and sink_n images;
    each noise draws its image from its row of the plan. Returns a list of (x0, x1) training batches."""
    M_ = CFG["sink_n"]; B_ = CFG["batch"]
    z = torch.randn(M_, D, device=DEV, generator=gen); j = torch.randint(0, N, (M_,), device=DEV, generator=gen)
    C = torch.cdist(z, Yf[j]) ** 2 / D
    e = CFG["sink_eps_rel"] * float(C.std()); f = torch.zeros(M_, device=DEV); g = torch.zeros(M_, device=DEV)
    lm = -math.log(M_)
    for _ in range(CFG["sink_iters"]):
        f = -e * torch.logsumexp((g[None] - C) / e + lm, 1)
        g = -e * torch.logsumexp((f[:, None] - C) / e + lm, 0)
    col = gumbel_argmax((g[None] - C) / e, gen)
    x0, x1 = z.reshape(M_, *SHP), Y[j[col]]
    return [(x0[i:i + B_], x1[i:i + B_]) for i in range(0, M_ - B_ + 1, B_)]

@torch.no_grad()
def reflow_pairs(seed):
    """N (noise, sample) pairs from the IND model of the same seed, Euler with reflow_nfe steps. Cached on Drive."""
    p = f"{OUT}/reflow_pairs_IND_seed{seed}_nfe{CFG['reflow_nfe']}.pt"
    if os.path.exists(p):
        d = torch.load(p, map_location=DEV); return dict(z=d["z"].float(), x=d["x"].float())
    teacher = make_model().to(DEV)
    teacher.load_state_dict(torch.load(f"{OUT}/ckpt/IND_seed{seed}.pt", map_location=DEV)["ema"]); teacher.eval()
    g = torch.Generator(device=DEV); g.manual_seed(9000 + seed)
    z = torch.randn(N, *SHP, device=DEV, generator=g)
    x = torch.cat([euler(teacher, z[i:i + 500], CFG["reflow_nfe"]) for i in range(0, N, 500)])
    torch.save(dict(z=z.half(), x=x.half()), p + ".tmp"); os.replace(p + ".tmp", p)
    return dict(z=z, x=x)

# %%
# ---------------------------------------------------------------- realizability diagnostics (E1 at scale)
def _sched_to(e):
    a, b, c = CFG["pot_iters"]
    st = tuple(x for x in ((1e-2, a, 2e-3), (3e-3, b, 1e-3), (1e-3, c, 5e-4)) if x[0] >= e)
    return st if st and st[-1][0] == e else st + ((e, c, 5e-4),)

@torch.no_grad()
def diagnostics(ema, kind, cp, Uk):
    """Verified-neighbour bound, ideal-map sharpness and realized temperature for a trained SD / PSOT / F-SAC model.
    F-SAC is measured in the geometry of its beta = 0 coupling (PSOT_k), fitted afresh here."""
    n = CFG["diag_noises"]; gz = torch.Generator(device=DEV); gz.manual_seed(31)
    kk = D if kind == "SD" else Uk.shape[0]
    feat = (lambda x: x) if kind == "SD" else (lambda x: x @ Uk.T)
    gauss_k = lambda m: torch.randn(m, kk, device=DEV, generator=gz)
    if kind == "FSAC":
        cp = Semidiscrete(Yf @ Uk.T, CFG["eps"]); cp.fit(gauss_k, pot_schedule(), CFG["pot_batch"], gz)
    Zd = cp.Z; rows = torch.arange(n, device=DEV)
    X = torch.randn(n, D, device=DEV, generator=gz)
    def f(x):
        out = []
        for i in range(0, len(x), 250):
            xb = x[i:i + 250].reshape(-1, *SHP); out.append((xb + ema(xb, torch.zeros(len(xb), device=DEV))).reshape(len(xb), -1))
        return torch.cat(out)
    S = cp.scores(feat(X)); T = S.argmax(1); sk = (Zd ** 2).sum(1)
    dk = (sk[T][:, None] + sk[None] - 2 * Zd[T] @ Zd.T).clamp_min(1e-18).sqrt()
    R = (S[rows, T][:, None] - S) * D / dk; R[rows, T] = float("inf"); rho, js = R.min(1)
    dirk = Zd[js] - Zd[T]; dirk = dirk / dirk.norm(dim=1, keepdim=True)
    slope = dirk @ Zd.T / D; ds = slope - slope[rows, js][:, None]; gS = S[rows, js][:, None] - S
    msk = ds > 1e-12; msk[rows, js] = False
    tau = torch.where(msk, gS / ds.clamp_min(1e-12), torch.full_like(ds, float("inf"))).min(1).values
    eta = torch.minimum(rho, 0.5 * (tau - rho)).clamp_min(0); seg = rho + eta   # x' strictly inside C_{j*} (rho + eta < tau_exit)
    u = dirk if kind == "SD" else dirk @ Uk
    del R, slope, ds, gS, msk, dk
    sq = (Yf ** 2).sum(1)
    nnd = torch.cat([torch.cdist(Yf[i:i + 500], Yf).kthvalue(2, 1).values for i in range(0, 1000, 500)])
    GAP = float(nnd.median()); delta = 0.25 * GAP
    fx = f(X); xp = X + seg[:, None] * u; fxp = f(xp)
    in_cell = float((cp.scores(feat(xp)).argmax(1) == js).float().mean())
    gap_ij = (Yf[T] - Yf[js]).norm(dim=1); err = (fx - Yf[T]).norm(dim=1)
    dmax = torch.zeros(n, device=DEV); h = 1e-3
    for a_ in torch.linspace(0, 1, 9).tolist():
        p0 = X + (a_ * seg)[:, None] * u
        dmax = torch.maximum(dmax, (f(p0 + h * u) - f(p0 - h * u)).norm(dim=1) / (2 * h))
    Lst = (gap_ij - 2 * delta).clamp_min(0) / seg.clamp_min(1e-12)
    acc = err <= delta; both = acc & ((fxp - Yf[js]).norm(dim=1) <= delta)
    secant = (fx - fxp).norm(dim=1) / seg.clamp_min(1e-12)
    nn_ = torch.cat([(sq[None] - 2 * fx[i:i + 250] @ Yf.T).argmin(1) for i in range(0, n, 250)])
    W = torch.softmax(S / CFG["eps"], 1); m = W @ Yf; err_i = (m - Yf[T]).norm(dim=1)
    nn_i = torch.cat([(sq[None] - 2 * m[i:i + 250] @ Yf.T).argmin(1) for i in range(0, n, 250)])
    q = lambda v, p: float(torch.quantile(v.float(), p))
    out = dict(geometry="PSOT_k (beta=0)" if kind == "FSAC" else kind, GAP=GAP, partner_in_cell=in_cell,
               median_rho=float(rho.median()), median_gap=float(gap_ij.median()), median_Lstar=float(Lst.median()),
               gain_of="f(x) = x + v(x, 0), the one-step map (G_seg of the pair lemma)",
               gain=dict(median=q(dmax, .5), p99=q(dmax, .99), max=float(dmax.max())),
               allowed_p99=float((Lst <= q(dmax, .99)).float().mean()), observed=float(acc.float().mean()),
               lemma_violations=int((both & (secant < Lst - 1e-6)).sum()), nn_fidelity=float((nn_ == T).float().mean()),
               ideal=dict(delta_acc=float((err_i <= delta).float().mean()), nn_fidelity=float((nn_i == T).float().mean()),
                          median_max_weight=float(W.max(1).values.median())))
    mse = {str(CFG["eps"]): float(((fx - m) ** 2).sum(1).mean() / D)}
    for e in (3e-3, 1e-2, 3e-2, 1e-1):
        ce = Semidiscrete(Zd, e); ce.fit(gauss_k, _sched_to(e), CFG["pot_batch"], gz)
        mse[str(e)] = float(((fx - torch.softmax(ce.scores(feat(X)) / e, 1) @ Yf) ** 2).sum(1).mean() / D)
    mse["inf"] = float(((fx - Yf.mean(0)) ** 2).sum(1).mean() / D)
    out["realized_temperature"] = dict(mse=mse, eps_eff=min(mse, key=mse.get))
    print("[diag]", {k: v for k, v in out.items() if k != "realized_temperature"}, "eps_eff", out["realized_temperature"]["eps_eff"])
    return out

# %%
# ---------------------------------------------------------------- one run
def run(arm, seed):
    name = f"{arm}{TAG}_seed{seed}"
    R = load_results()
    if name in R and R[name].get("done"):
        print("skip (done):", name); return
    post = arm.startswith("FT-"); base = arm[3:] if post else arm
    kind = base.split("_")[0]
    k = int(base.split("_k")[1]) if "_k" in base else None
    Kc = int(base.split("_K")[1]) if "_K" in base else None
    if kind == "TAGEN":
        t0 = time.time(); train_ta_generator(seed)
        R = load_results(); R[name] = dict(done=True, hours=(time.time() - t0) / 3600); save_results(R); return
    if kind == "OSPGEN":
        t0 = time.time(); train_code_generator(k, seed)
        R = load_results(); R[name] = dict(done=True, hours=(time.time() - t0) / 3600); save_results(R); return
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(1000 + seed)
    model = make_model().to(DEV); ema = make_model().to(DEV)
    if post:                # ReCouple protocol: fine-tune the EMA weights of the IND model of the same seed
        model.load_state_dict(torch.load(f"{OUT}/ckpt/IND_seed{seed}.pt", map_location=DEV)["ema"])
    if kind == "REFLOW":    # reflow fine-tunes the IND model of the same seed on its own (noise, sample) pairs
        model.load_state_dict(torch.load(f"{OUT}/ckpt/IND_seed{seed}.pt", map_location=DEV)["ema"])
    if kind == "COT":       # COT-FM fine-tunes the pretrained IND model
        st0 = torch.load(f"{OUT}/ckpt/IND_seed{seed}.pt", map_location=DEV); model.load_state_dict(st0["ema"])
    ema.load_state_dict(model.state_dict()); ema.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda"))
    B = CFG["batch"]; S = CFG["cot_steps"] if kind == "COT" else (CFG["post_steps"] if (post or kind == "REFLOW") else CFG["steps"])
    if EVAL_ONLY:
        ck0 = f"{OUT}/ckpt/{name}.pt"
        if not os.path.exists(ck0): print("EVAL_ONLY: no checkpoint, skipping", name); return
        S = int(torch.load(ck0, map_location="cpu")["step"]); print(f"EVAL_ONLY: {name} evaluated at its saved step {S}")
    sel = None
    if kind in ("MACSEL", "MACFULL"):   # official MAC keeps its own EMA (decay 0.999) as the selector
        sel = make_model().to(DEV); sel.load_state_dict(model.state_dict()); sel.requires_grad_(False); sel.eval()
    log = dict(arm=arm, seed=seed, cfg=CFG, refits=[])

    # ---- coupling / source objects
    cp, Uk, ybar, A, mpool, beta = None, None, None, None, None, 0.0
    st_probe = {}   # last refit's probe assignments and features (churn / drift)
    gauss = lambda n, kk: torch.randn(n, kk, device=DEV, generator=gen)
    if kind == "SD":
        cp = Semidiscrete(Yf, CFG["eps"])
    elif kind in ("PSOT", "FSAC"):
        Uk, ybar = pca(k)
        Z = (Yf - ybar) @ Uk.T if kind == "FSAC" else Yf @ Uk.T
        cp = Semidiscrete(Z, CFG["eps"])
        A, mpool = torch.eye(k, device=DEV), torch.zeros(k, device=DEV)
    if kind in ("GMMSRC", "ISD"):
        cl = Clusters(Kc, seed); tau = cl.tau_ml   # MNIST: the ML scale beat the isoperimetric rule for both GMMSRC and ISD
        log["clusters"] = dict(tau=tau, tau_ml=cl.tau_ml, tau_iso=cl.tau_iso)
        print(f"[{name}] tau = {tau:.3f} (ML {cl.tau_ml:.3f}, isoperimetric rule {cl.tau_iso:.3f})")
        if kind == "ISD":
            t0 = time.time(); wp = WithinPSOT(cl, tau, gen); log["within_fit_s"] = time.time() - t0
    if kind == "TA":
        lo, Dn, Up = ta_ops()
        with torch.no_grad(): Ylo = torch.cat([Dn(Y[i:i + 2048]) for i in range(0, N, 2048)])
    if kind in ("OSP", "OSPGA"):
        Uo, yb = osp_basis(k); Co = (Yf - yb) @ Uo.T
    if kind == "OSPGA":   # generator-aware coupling: generated codes paired with images by semidiscrete OT in code space
        bank = sample_codes(k, seed, 200000, gen); cpc = Semidiscrete(Co, CFG["eps"])
        bsamp = lambda n: bank[torch.randint(0, len(bank), (n,), device=DEV, generator=gen)]
        cpc.fit(bsamp, pot_schedule(), CFG["pot_batch"], gen); log["code_ot"] = cpc.check(bsamp)
    if kind in ("RCP", "RCPAS"):
        rb = recouple_bank(seed); log["recouple"] = rb["info"]
        rc_sigma = 0.05 * float(Yf.var(0).mean().sqrt()); rc_lam0 = [None]
    if kind == "COT":
        cot_lab, cot_mu, cot_sd, cot_mem = cot_sources(seed, Kc, gen); cot_w = torch.tensor([len(m) for m in cot_mem], device=DEV).float()
    if kind == "REFLOW":
        rf = reflow_pairs(seed); log["reflow"] = dict(n=len(rf["z"]), nfe=CFG["reflow_nfe"])
    sink_q = []   # queue of (x0, x1) pairs from the current Sinkhorn mega-batch

    # ---- resume
    ck = f"{OUT}/ckpt/{name}.pt"; start = 0
    if os.path.exists(ck):
        st = torch.load(ck, map_location=DEV)
        model.load_state_dict(st["model"]); ema.load_state_dict(st["ema"]); opt.load_state_dict(st["opt"])
        start = st["step"]; log = st["log"]
        if cp is not None: cp.g = st["g"].to(DEV)
        if A is not None: A, mpool, beta = st["A"].to(DEV), st["m"].to(DEV), st["beta"]
        if sel is not None and "sel" in st: sel.load_state_dict(st["sel"])
        print(f"resumed {name} at step {start}")
    elif cp is not None:
        t0 = time.time()
        sampler = (lambda n: gauss(n, D)) if kind == "SD" else (lambda n: gauss(n, k))
        cp.fit(sampler, pot_schedule(), CFG["pot_batch"], gen)
        log["potentials"] = dict(cp.check(sampler), seconds=time.time() - t0)
        print(f"[{name}] potentials:", log["potentials"])

    def save_ckpt(step):
        st = dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, log=log)
        if cp is not None: st["g"] = cp.g
        if A is not None: st.update(A=A, m=mpool, beta=beta)
        if sel is not None: st["sel"] = sel.state_dict()
        torch.save(st, ck + ".tmp"); os.replace(ck + ".tmp", ck)

    def features(x0flat, xh=None, b=0.0):
        h = x0flat @ Uk.T
        if kind == "FSAC" and b > 0:
            h = (1 - b) * h + b * ((xh.reshape(len(xh), -1) - ybar) @ Uk.T)
            h = (h - mpool) @ A
        return h

    def draw_pairs(s):
        """Returns (x0, x1) for one training step."""
        nonlocal beta, A, mpool
        x0 = torch.randn(B, *SHP, device=DEV, generator=gen)
        if kind in ("RCP", "RCPAS"):
            j = torch.randint(0, N, (B,), device=DEV, generator=gen)
            return rb["Z"][rb["perm"][j]].reshape(B, *SHP), Y[j]
        if kind == "REFLOW":
            j = torch.randint(0, len(rf["z"]), (B,), device=DEV, generator=gen)
            return rf["z"][j], rf["x"][j]
        if kind == "MACFULL":
            j = torch.randint(0, N, (B,), device=DEV, generator=gen)
            return mac_full_pairs(sel, x0, Y[j], s)
        if kind == "SINK":
            if not sink_q: sink_q.extend(sinkhorn_megabatch(gen))
            return sink_q.pop()
        if kind in ("IND", "TA", "OSP", "QC", "GMMSRC", "MACSEL"):
            j = torch.randint(0, N, (B,), device=DEV, generator=gen); x1 = Y[j]
            if kind == "QC":
                x0 = qc_source(x1.reshape(B, -1), gen).reshape(B, *SHP)
            elif kind == "TA":
                x0 = (1 - CFG["ta_alpha"]) * Up(Ylo[j]) + CFG["ta_alpha"] * x0
            elif kind == "OSP":
                c = Co[j] + CFG["osp_sigc"] * gauss(B, k); x0 = osp_prior(c, x0, k)
            elif kind == "GMMSRC":   # posterior responsibility of each component for the drawn image (Ducotterd et al.)
                logit = torch.log(cl.w)[None] - torch.cdist(x1.reshape(B, -1), cl.mu) ** 2 / (2 * tau ** 2)
                kk = gumbel_argmax(logit, gen); x0 = cl.mu[kk].reshape(B, *SHP) + tau * x0
            return x0, x1
        if kind == "OSPGA":
            cb = bank[torch.randint(0, len(bank), (B,), device=DEV, generator=gen)]
            return osp_prior(cb, x0, k), Y[cpc.sample(cb, gen)]
        if kind == "ISD":
            ks = torch.multinomial(cl.w, B, replacement=True, generator=gen)
            j = wp.sample(ks, x0.reshape(B, -1), gen)
            return cl.mu[ks].reshape(B, *SHP) + tau * x0, Y[j]
        if kind == "COT":
            c = int(torch.multinomial(cot_w, 1, generator=gen)); mem = cot_mem[c]
            j = mem[torch.randint(0, len(mem), (B,), device=DEV, generator=gen)]
            x0 = (cot_mu[c] + cot_sd[c] * x0.reshape(B, -1)).reshape(B, *SHP)
            Cm = torch.cdist(x0.reshape(B, -1), Yf[j]) ** 2
            _, col = linear_sum_assignment(Cm.cpu().numpy()); return x0, Y[j[torch.as_tensor(col, device=DEV)]]
        if kind == "MBOT":
            idx = torch.randperm(N, device=DEV, generator=gen)[:B]
            Cm = torch.cdist(x0.reshape(B, -1), Yf[idx]) ** 2
            _, col = linear_sum_assignment(Cm.cpu().numpy()); return x0, Y[idx[torch.as_tensor(col, device=DEV)]]
        if kind == "SD":
            return x0, Y[cp.sample(x0.reshape(B, -1), gen)]
        if kind == "PSOT":
            return x0, Y[cp.sample(x0.reshape(B, -1) @ Uk.T, gen)]
        # FSAC
        if s >= CFG["fsac_warmup"] and (s - CFG["fsac_warmup"]) % CFG["refit_every"] == 0:
            beta = beta_at(s + 1); t0 = time.time(); ema.eval()
            def raw_feats(n):   # features of n fresh noises, in chunks (the images themselves are never all stored)
                out = []
                for i in range(0, n, 512):
                    z = torch.randn(min(512, n - i), *SHP, device=DEV, generator=gen); xh_ = one_step(ema, z)
                    out.append((1 - beta) * (z.reshape(len(z), -1) @ Uk.T) + beta * ((xh_.reshape(len(xh_), -1) - ybar) @ Uk.T))
                return torch.cat(out)
            hr = raw_feats(CFG["pool"])                       # fit pool: 2^17 noises (N = 50,000 potentials need >> N points)
            mpool = hr.mean(0); Sm = torch.cov(hr.T)
            ev_, U_ = torch.linalg.eigh(Sm.double())
            A = (U_ @ torch.diag(ev_.clamp_min(1e-8) ** -0.5) @ U_.T).float()
            hp = (hr - mpool) @ A; del hr
            pool_sampler = lambda n: hp[torch.randint(0, len(hp), (n,), device=DEV, generator=gen)]
            cp.fit(pool_sampler, ((CFG["eps"], CFG["refit_iters"], 5e-4),), CFG["pot_batch"], gen)
            hv = (raw_feats(CFG["pool_check"]) - mpool) @ A   # held-out fresh noises: balance as training sees it
            held = lambda n: hv[torch.randint(0, len(hv), (n,), device=DEV, generator=gen)]
            rec = dict(step=s, beta=beta, seconds=time.time() - t0, **cp.check(held, n=CFG["pool_check"], batch=min(4096, CFG["pool_check"])),
                       in_sample_max_share=cp.check(pool_sampler, n=2 ** 16, batch=min(4096, CFG["pool"]))["max_share"]); del hv
            # stability of self-alignment on 4,096 fixed probe noises (same noises at every refit)
            gpr = torch.Generator(device=DEV); gpr.manual_seed(4242)
            zpr = torch.randn(4096, *SHP, device=DEV, generator=gpr)
            Hpr = torch.cat([features(zpr[i:i + 512].reshape(len(zpr[i:i + 512]), -1), one_step(ema, zpr[i:i + 512]), beta)
                             for i in range(0, 4096, 512)]) if beta > 0 else (zpr.reshape(4096, -1) @ Uk.T - mpool) @ A
            apr = cp.hard(Hpr)
            if "probe" in st_probe:
                rec["churn"] = float((apr != st_probe["probe"]["a"]).float().mean())
                rec["feature_drift"] = float((Hpr - st_probe["probe"]["H"]).norm(dim=1).mean() / st_probe["probe"]["H"].norm(dim=1).mean())
            st_probe["probe"] = dict(a=apr, H=Hpr); del zpr, Hpr
            log["refits"].append(rec); print(f"  [refit @ {s}]", rec)
        if beta > 0:
            ema.eval(); xh = one_step(ema, x0)
            return x0, Y[cp.sample(features(x0.reshape(B, -1), xh, beta), gen)]
        if log.get("refits"):   # beta_max = 0 ablation: potentials were refitted on whitened noise features, sample with them
            return x0, Y[cp.sample((x0.reshape(B, -1) @ Uk.T - mpool) @ A, gen)]
        return x0, Y[cp.sample(x0.reshape(B, -1) @ Uk.T, gen)]

    t_start, last = time.time(), time.time(); n_trained = S - start
    if DEV == "cuda": torch.cuda.reset_peak_memory_stats()
    for s in range(start, S):
        model.train()
        x0, x1 = draw_pairs(s)
        t = torch.rand(B, device=DEV, generator=gen)
        xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
        lr = CFG["lr"] * min(1.0, (s + 1) / CFG["lr_warmup"]) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / S)))
        for gp in opt.param_groups: gp["lr"] = lr
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
            pred = model(xt, t)
        if kind == "MACSEL":   # official: per-sample loss x weight (1, or 1 + add_weight for the kept share), batch mean
            w = mac_select_weights(sel, x0, x1, s)
            loss = (((pred.float() - (x1 - x0)) ** 2).mean((1, 2, 3)) * w).mean()
        else:
            loss = ((pred.float() - (x1 - x0)) ** 2).mean()
        if kind == "RCPAS":   # Algorithm 5: annealed spatial Jacobian penalty, weight calibrated to eta x the CFM loss
            with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                pn = model(xt + rc_sigma * torch.randn(xt.shape, device=DEV, generator=gen), t)
            rs = ((pn.float() - pred.float()) ** 2).mean() / (2 * rc_sigma ** 2)
            if rc_lam0[0] is None: rc_lam0[0] = CFG["rc_eta"] * float(loss) / max(float(rs), 1e-12); log["recouple"]["lambda0"] = rc_lam0[0]
            jas = max(2, round(0.7 * S)); lam = 0.5 * rc_lam0[0] * (1 + math.cos(math.pi * s / jas)) if s < jas else 0.0
            if lam > 0: loss = loss + lam * rs
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(CFG["ema"]).add_(pm.detach(), alpha=1 - CFG["ema"])
            if sel is not None:
                for pe, pm in zip(sel.parameters(), model.parameters()):
                    pe.mul_(CFG["mac_ema"]).add_(pm.detach(), alpha=1 - CFG["mac_ema"])
        if s == start + 200:
            rate = (time.time() - t_start) / 200
            print(f"[{name}] {rate * 1000:.0f} ms/step -> about {rate * (S - s) / 3600:.2f} h left")
        if time.time() - last > 300 or s % 5000 == 0:
            print(f"[{name}] step {s}/{S} loss {loss.item():.4f}"); last = time.time()
        if (s + 1) % CFG["ckpt_every"] == 0:
            save_ckpt(s + 1)
    save_ckpt(S)
    train_only_hours = (time.time() - t_start) / 3600

    # ---- evaluation: the same fixed Gaussian noise for every method, pushed through each method's own sampler
    ema.eval(); mu2, s2 = ref_stats()
    ev = torch.Generator(device=DEV); ev.manual_seed(424242)
    n = CFG["n_fid"]; z = torch.randn(n, *SHP, device=DEV, generator=ev); extra_nfe = 0.0
    with torch.no_grad():
        if kind == "TA":
            lowres = ta_prior_samples(seed, n, ev); z = (1 - CFG["ta_alpha"]) * Up(lowres) + CFG["ta_alpha"] * z
            extra_nfe = CFG["gen_nfe"] * 0.09            # Malnick et al. report one G_phi step ~ 0.09 main steps
        elif kind in ("OSP", "OSPGA"):
            cz = sample_codes(k, seed, n, ev); z = osp_prior(cz, z, k); extra_nfe = 0.0   # MLP in k dims: negligible
            res_codes = osp_prior(cz, torch.zeros_like(z), k).clamp(-1, 1)   # codes decoded without the flow (E4 control)
        elif kind in ("GMMSRC", "ISD"):
            ks = torch.multinomial(cl.w, n, replacement=True, generator=ev); z = cl.mu[ks].reshape(n, *SHP) + tau * z
        elif kind == "COT":
            cs = torch.multinomial(cot_w, n, replacement=True, generator=ev)
            z = (cot_mu[cs] + cot_sd[cs] * z.reshape(n, -1)).reshape(n, *SHP)
    res = dict(extra_nfe=extra_nfe)
    if kind in ("OSP", "OSPGA"):
        res["fid_codes_only"] = fid(acts(res_codes), mu2, s2); print(f"[{name}] codes only (no flow): FID {res['fid_codes_only']:.2f}")
    real = ref_acts(CFG["n_pr"])
    for nfe in CFG["nfes"]:
        xs = torch.cat([euler(ema, z[i:i + 500], nfe) for i in range(0, len(z), 500)])
        a = acts(xs)
        res[f"fid_nfe{nfe}"] = fid(a, mu2, s2)
        if nfe in (1, CFG["nfes"][-1]):
            res[f"kid_nfe{nfe}"] = kid(a, real)
            res[f"prec_nfe{nfe}"], res[f"rec_nfe{nfe}"] = prec_rec(real, a[:CFG["n_pr"]])
            res[f"memo_ratio_nfe{nfe}"], res[f"nn_dist_nfe{nfe}"] = memorization(xs)
        save_grid(xs, f"{OUT}/grids/{name}_nfe{nfe}.png")
        print(f"[{name}] NFE {nfe}: FID {res[f'fid_nfe{nfe}']:.2f}")
    if cp is not None and kind in ("SD", "PSOT", "FSAC"):
        zf = z[:2000]; xh = torch.cat([one_step(ema, zf[i:i + 500]) for i in range(0, len(zf), 500)]).reshape(len(zf), -1)
        if kind == "SD": T = cp.hard(zf.reshape(len(zf), -1))
        elif kind == "PSOT" or beta == 0: T = cp.hard(zf.reshape(len(zf), -1) @ Uk.T)
        else: T = cp.hard(features(zf.reshape(len(zf), -1), xh, beta))
        nn_ = torch.cat([(Ysq[None] - 2 * xh[i:i + 250] @ Yf.T).argmin(1) for i in range(0, len(xh), 250)])
        res["fidelity"] = float((nn_ == T).float().mean())
        # final balance of the trained coupling on 2^16 fresh held-out noises, soft and hard marginals
        gb = torch.Generator(device=DEV); gb.manual_seed(777)
        def _fresh_feats(m):
            zb = torch.randn(m, *SHP, device=DEV, generator=gb); zf_ = zb.reshape(m, -1)
            if kind == "SD": return zf_
            if kind == "PSOT" or beta == 0: return zf_ @ Uk.T if not log.get("refits") else (zf_ @ Uk.T - mpool) @ A
            return torch.cat([features(zf_[i:i + 512], one_step(ema, zb[i:i + 512]), beta) for i in range(0, m, 512)])
        hb = _fresh_feats(2 ** 16)
        _pos = [0]
        def _seq(m_):   # each held-out noise used exactly once
            out_ = hb[_pos[0]:_pos[0] + m_]; _pos[0] += m_; return out_
        res["final_balance"] = cp.check(_seq, n=2 ** 16, batch=4096); del hb
        print(f"[{name}] final balance:", res["final_balance"])
        if os.environ.get("BENCH_DIAG", "1") == "1":
            ema.float(); res["diagnostics"] = diagnostics(ema, kind, cp, Uk)
    if DEV == "cuda": res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    res["eval_only"] = EVAL_ONLY; res["steps"] = S; res["train_only_hours"] = train_only_hours; res["sec_per_step"] = train_only_hours * 3600 / max(1, n_trained) if n_trained else None
    R = load_results(); R[name] = dict(done=True, **res, log=log, train_hours=(time.time() - t_start) / 3600, steps_this_session=n_trained)
    save_results(R)

# %%
# ---------------------------------------------------------------- run everything (rerun this cell after a disconnect)
for arm, seed in RUNS:
    run(arm, seed)

# %%
# ---------------------------------------------------------------- summary table
R = load_results()
rows = sorted({k.rsplit("_seed", 1)[0] for k in R if "GEN" not in k})
print(f"{'arm':12s} {'seeds':>5s} " + " ".join(f"{'NFE'+str(n):>14s}" for n in CFG["nfes"]) + "  extra metrics at NFE 1")
for a in rows:
    rs = [R[k] for k in R if k.rsplit("_seed", 1)[0] == a and R[k].get("done")]
    cells = []
    for n in CFG["nfes"]:
        v = np.array([r[f"fid_nfe{n}"] for r in rs])
        cells.append(f"{v.mean():8.2f}±{v.std(ddof=1) if len(v) > 1 else 0:4.2f}")
    if not rs or "fid_nfe1" not in rs[0]: continue
    ex = lambda key: np.mean([r[key] for r in rs if key in r]) if any(key in r for r in rs) else float("nan")
    print(f"{a:12s} {len(rs):5d} " + " ".join(f"{c:>14s}" for c in cells)
          + f"  KID1 {ex('kid_nfe1'):.4f} P/R1 {ex('prec_nfe1'):.2f}/{ex('rec_nfe1'):.2f} memo {ex('memo_ratio_nfe1'):.2f} +NFE {ex('extra_nfe'):.2f}")
print("\nAll results are in", os.path.join(OUT, "results.json"))
