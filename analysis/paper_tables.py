"""Recompute the paper's result tables and statistical tests from the run records in paper_results/.

    python analysis/paper_tables.py                      # every table, printed
    python analysis/paper_tables.py --root results       # the MNIST / Fashion-MNIST tables from your own runs

Needs only numpy and scipy (no data, no GPU). Statistics as in the paper: the training seed is the unit; seeds share
data and evaluation noise across arms, so comparisons are paired t-tests on matching seeds, with t 95% confidence
intervals for the mean paired difference, and Holm's correction where the paper names a family.
"""
import argparse, glob, json, os
import numpy as np
from scipy import stats

NFE_MAIN = ["1", "2", "4", "50"]


# ------------------------------------------------------------------------------------------------ helpers
def holm(p):
    """Holm-adjusted p-values, in input order."""
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def paired(a, b):
    """Mean of a - b over matching seeds, t 95% CI, paired t-test p."""
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d)
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return d.mean(), (d.mean() - half, d.mean() + half), stats.ttest_rel(a, b).pvalue


def ms(v, dec=0):
    v = np.asarray(v, float)
    return f"{v.mean():.{dec}f}" if len(v) == 1 else f"{v.mean():.{dec}f} ± {v.std(ddof=1):.{dec}f}"


class Runs:
    """Per-seed run records of one folder of <name>_seed<s>.json files."""
    def __init__(self, folder):
        self.f = folder

    def seeds(self, name):
        out = {}
        for p in glob.glob(os.path.join(self.f, f"{name}_seed*.json")):
            s = p.rsplit("_seed", 1)[1][:-5]
            if s.isdigit():
                out[int(s)] = json.load(open(p))
        return dict(sorted(out.items()))

    def metric(self, name, nfe, key="fd", seeds=None):
        R = self.seeds(name)
        ss = [s for s in R if seeds is None or s in seeds]
        return ss, np.array([R[s]["eval"][nfe][key] for s in ss], float)

    def pair(self, a, b, nfe, key="fd", seeds=None):
        sa, va = self.metric(a, nfe, key, seeds); sb, vb = self.metric(b, nfe, key, seeds)
        common = sorted(set(sa) & set(sb))
        return common, va[[sa.index(s) for s in common]], vb[[sb.index(s) for s in common]]


def show_test(label, a, b, dec=0):
    m, ci, p = paired(a, b)
    print(f"  {label:58s} diff {m:+.{dec}f}  95% CI [{ci[0]:.{dec}f}, {ci[1]:.{dec}f}]  p = {p:.2g}  (n = {len(a)})")
    return p


# ------------------------------------------------------------------------------------------------ MNIST
MNIST_BENCH = [("Independent", "IND"), ("MAC (official rules, ported)", "MAC_lam1_k0.5_official_w4100"),
               ("MAC-full (ported)", "MACFULL_w4100"), ("Minibatch OT", "MBOT"), ("Semidiscrete OT (SD)", "SD"),
               ("  SD, eps = 1e-2", "SD_eps0.01"), ("  SD, 16k steps", "SD_cm16k"), ("ReCouple (re-impl.)", "RCP_B2048_R32"),
               ("ReCouple-AS (re-impl.)", "RCPAS_B2048_R32"), ("PSOT_16", "PSOT_k16"),
               ("F-SAC_16, beta = 0", "FSAC_k16_w2000_r2000_b0"), ("F-SAC_16", "FSAC_k16"),
               ("Reflow of independent", "REFLOW"), ("Reflow of F-SAC", "REFLOW_tFSAC_k16")]


def mnist_bench(R):
    print("\n== MNIST U-Net benchmark (paper Table 'Gaussian-source methods on MNIST'): FD, mean ± s.d. over seeds")
    print(f"  {'method':32s} {'n':>2s} " + " ".join(f"{'NFE ' + n:>13s}" for n in NFE_MAIN) + "   P / R (NFE 1)")
    for lab, nm in MNIST_BENCH:
        Rn = R.seeds(nm)
        if not Rn:
            print(f"  {lab:32s}  (no runs)"); continue
        cells = [ms(R.metric(nm, n)[1]) for n in NFE_MAIN]
        P = np.mean([r["eval"]["1"]["precision"] for r in Rn.values()]); Rc = np.mean([r["eval"]["1"]["recall"] for r in Rn.values()])
        pr = f"-- / {Rc:.2f}" if Rc == 0 and P == 1 else f"{P:.2f} / {Rc:.2f}"   # '--': outputs collapsed to the mean
        print(f"  {lab:32s} {len(Rn):2d} " + " ".join(f"{c:>13s}" for c in cells) + f"   {pr}")

    print("\n  Holm family of the 15 main comparisons (F-SAC_16, PSOT_16, SD pairwise; NFE 1, 2, 4, 10, 50; 5 seeds):")
    ps, labs = [], []
    for a, b in (("FSAC_k16", "PSOT_k16"), ("FSAC_k16", "SD"), ("PSOT_k16", "SD")):
        for n in ("1", "2", "4", "10", "50"):
            _, va, vb = R.pair(a, b, n); ps.append(paired(va, vb)[2]); labs.append(f"{a} vs {b} @ NFE {n}")
    adj = holm(ps)
    print(f"  largest Holm-adjusted p = {adj.max():.1g}; all 15 orderings hold in every seed: "
          f"{all(np.all(R.pair(a, b, n)[1] < R.pair(a, b, n)[2]) for a, b in (('FSAC_k16', 'PSOT_k16'), ('FSAC_k16', 'SD'), ('PSOT_k16', 'SD')) for n in ('1', '2', '4', '10', '50'))}")

    print("\n  Paired one-step comparisons quoted in the text:")
    show_test("F-SAC_16 vs SD", *R.pair("FSAC_k16", "SD", "1")[1:])
    show_test("F-SAC_16 vs PSOT_16", *R.pair("FSAC_k16", "PSOT_k16", "1")[1:])
    show_test("SD at 16k steps vs F-SAC_16 (seeds 0-2)", *R.pair("SD_cm16k", "FSAC_k16", "1")[1:])
    show_test("F-SAC_16 beta=0 vs PSOT_16 (seeds 0-2)", *R.pair("FSAC_k16_w2000_r2000_b0", "PSOT_k16", "1")[1:])
    show_test("F-SAC_16 beta=0 vs F-SAC_16 (seeds 0-2)", *R.pair("FSAC_k16_w2000_r2000_b0", "FSAC_k16", "1")[1:])
    for ch, (f, s) in {8: ("FSAC_k16_ch8", "SD_ch8"), 16: ("FSAC_k16", "SD"), 32: ("FSAC_k16_ch32", "SD_ch32")}.items():
        show_test(f"width {ch}: F-SAC_16 vs SD", *R.pair(f, s, "1", seeds={0, 1, 2} if ch != 16 else None)[1:])
    show_test("SD eps=1e-2 vs SD (seeds 0-2)", *R.pair("SD_eps0.01", "SD", "1")[1:])
    show_test("SD eps=1e-2 vs SD at NFE 50 (seeds 0-2)", *R.pair("SD_eps0.01", "SD", "50")[1:])
    show_test("MAC vs independent", *R.pair("MAC_lam1_k0.5_official_w4100", "IND", "1")[1:], dec=1)
    show_test("MAC-full vs independent", *R.pair("MACFULL_w4100", "IND", "1")[1:], dec=1)
    show_test("ReCouple vs SD", *R.pair("RCP_B2048_R32", "SD", "1")[1:], dec=1)
    show_test("F-SAC_16 vs ReCouple", *R.pair("FSAC_k16", "RCP_B2048_R32", "1")[1:])
    for n in ("1", "2", "4"):
        show_test(f"reflow of F-SAC vs reflow of independent @ NFE {n}", *R.pair("REFLOW_tFSAC_k16", "REFLOW", n)[1:])
        show_test(f"reflow of F-SAC vs F-SAC_16 @ NFE {n}", *R.pair("REFLOW_tFSAC_k16", "FSAC_k16", n)[1:])
    show_test("F-SAC_16, n_p = 2^17 vs n_p = 2^13", *R.pair("FSAC_k16_pool131072", "FSAC_k16", "1")[1:])
    t = [R.seeds("FSAC_k16")[s]["train_minutes"] / R.seeds("SD")[s]["train_minutes"] for s in R.seeds("FSAC_k16")]
    print(f"  wall-clock training time F-SAC / SD per seed: median {np.median(t):.2f}, range {min(t):.2f}-{max(t):.2f}")


def mnist_sources(R):
    print("\n== Structured sources on MNIST (paper Table 'Structured sources'): FD, mean ± s.d.")
    rows = [("Gaussian + F-SAC_16", "FSAC_k16"), ("Mixture, independent in component", "ISD_K64_tauml_ind"),
            ("Mixture + WC-PSOT", "ISD_K64_tauml_psot"), ("Low-frequency prior (re-impl.)", "TA_a0.5_f4"),
            ("PCA-code source, k = 16", "DP_k16"), ("  PCA codes in a random basis", "DP_k16_random"),
            ("  shuffled PCA codes", "DP_k16_shuffled")]
    for lab, nm in rows:
        n_ = len(R.seeds(nm))
        print(f"  {lab:36s} {n_:2d} " + " ".join(f"{ms(R.metric(nm, n)[1]):>13s}" for n in NFE_MAIN))
    show_test("WC-PSOT vs independent mixture (seeds 0-2)", *R.pair("ISD_K64_tauml_psot", "ISD_K64_tauml_ind", "1")[1:])


def mnist_certified(R):
    print("\n== Certified velocity gain, MLP (paper Table 'certified gain'): one-step FD / 50-step FD")
    cols = [("2", "_mlp_snL2"), ("8", "_mlp_snL8"), ("32", "_mlp_snL32"), ("128", "_mlp_snL128"), ("free", "_mlp")]
    print("  seed 0 (as in the paper's table):")
    for lab, arm in (("F-SAC_16", "FSAC_k16"), ("SD", "SD"), ("Independent", "IND")):
        cells = []
        for c, suf in cols:
            r = R.seeds(arm + suf).get(0)
            cells.append(f"G_v<={c}: " if c != "free" else "free: ")
            cells[-1] += f"{r['eval']['1']['fd']:.0f}/{r['eval']['50']['fd']:.0f}" if r else "--"
        print(f"    {lab:12s} " + "  ".join(cells))
    print("  one-step FD, mean ± s.d. over seeds 0-2:")
    for lab, arm in (("F-SAC_16", "FSAC_k16"), ("SD", "SD")):
        print(f"    {lab:12s} " + "  ".join(f"G_v<={L}: {ms(R.metric(arm + '_mlp_snL' + L, '1')[1])}" for L in ("8", "32", "128")))
    ps = []
    for L in ("8", "32", "128"):
        _, a, b = R.pair(f"FSAC_k16_mlp_snL{L}", f"SD_mlp_snL{L}", "1")
        ps.append(show_test(f"G_v<={L}: F-SAC_16 vs SD (better in {int((a < b).sum())}/{len(a)} seeds)", a, b))
    print(f"  Holm over the three gains: largest adjusted p = {holm(ps).max():.3f}")


def mnist_mlp(root):
    f = os.path.join(root, "mnist", "mlp_runs")
    if not os.path.isdir(f):
        return
    print("\n== MNIST, 4-layer MLP (paper: 'and with the MLP'): one-step FD, mean over seeds 0-2")
    for lab, nm in (("F-SAC_16", "FSAC_k16_b0.5"), ("PSOT_16", "PSOT_k16"), ("SD", "SD")):
        v = [json.load(open(os.path.join(f, f"{nm}_seed{s}.json")))["eval"]["1"]["fd"] for s in range(3)]
        print(f"  {lab:10s} {np.mean(v):.0f}")


def endpoint_risk(root):
    p = os.path.join(root, "mnist", "checks", "e11_network.json")
    if not os.path.exists(p):
        return
    E = json.load(open(p)); B = json.load(open(os.path.join(root, "mnist", "checks", "balance_and_fsac_endpoint.json")))
    print("\n== One-step endpoint risk on MNIST (paper Table 'endpoint risk'): seed means")
    import re
    rows = [("Independent", "IND", r"^IND_seed\d+$"), ("SD, eps = 1e-2", "SD_eps0.01", r"^SD_eps0.01_seed\d+$"),
            ("SD", "SD_eps0.001", r"^SD_seed\d+$"), ("F-SAC_16, beta = 0", "FSAC_k16_beta0", r"^FSAC_k16_w2000_r2000_b0_seed\d+$"),
            ("PSOT_16", "PSOT_k16", r"^PSOT_k16_seed\d+$")]
    for lab, key, pat in rows:
        rec = E[key]; nets = [r for n, r in rec["networks"].items() if re.match(pat, n) and "e0" in r]
        e0 = np.mean([r["e0"] for r in nets]); fd = np.mean([r["fd1"] for r in nets])
        print(f"  {lab:22s} ({len(nets)})  V0 {rec['V0']:.3f}  e0 {e0:.3f}  e0+V0 {rec['V0'] + e0:.3f}  FD1 {fd:.0f}")
    F = [v for k, v in B.items() if k.startswith("FSAC_k16_seed")]
    print(f"  {'F-SAC_16, beta = 0.5*':22s} ({len(F)})  V0 {np.mean([r['V0'] for r in F]):.3f}  e0 {np.mean([r['e0'] for r in F]):.3f}"
          f"  e0+V0 {np.mean([r['total'] for r in F]):.3f}  FD1 {np.mean([r['fd1'] for r in F]):.0f}   (*rebuilt by one refit)")


def fashion(R):
    print("\n== Fashion-MNIST (independent evaluator): FD, mean ± s.d. over seeds 0-2")
    arms = [("Independent", "IND"), ("Minibatch OT", "MBOT"), ("SD", "SD"), ("PSOT_16", "PSOT_k16"), ("F-SAC_16", "FSAC_k16")]
    for lab, nm in arms:
        print(f"  {lab:14s} " + " ".join(f"{ms(R.metric(nm, n, 'fd_indep')[1], 1):>15s}" for n in ("1", "2", "4", "50")))
    print("  Holm family of 6 tests (F-SAC_16 vs SD and vs PSOT_16 at NFE 1, 4, 50):")
    labs, ps = [], []
    for b in ("SD", "PSOT_k16"):
        for n in ("1", "4", "50"):
            labs.append(f"F-SAC_16 vs {b} @ NFE {n}")
            ps.append(show_test(labs[-1], *R.pair("FSAC_k16", b, n, "fd_indep")[1:], dec=1))
    for lab, q in zip(labs, holm(ps)):
        print(f"    Holm-adjusted p {q:.3f}  {lab}")


# ------------------------------------------------------------------------------------------------ CIFAR-10
def cifar(root):
    p = os.path.join(root, "cifar10", "unet_runs.json")
    if not os.path.exists(p):
        return
    C = json.load(open(p)); nfes = ("1", "2", "4", "10")
    get = lambda arm: {int(k.rsplit("_seed", 1)[1]): v for k, v in C.items() if k.rsplit("_seed", 1)[0] == arm and v.get("done")}
    print("\n== CIFAR-10, U-Net (paper Table 'CIFAR-10'): FID (10k samples), mean ± s.d. over seeds; fidelity")
    for lab, arm in (("Independent", "IND"), ("Minibatch OT", "MBOT"), ("MAC (ported)", "MACSEL"), ("Semidiscrete OT", "SD"),
                     ("PSOT_24", "PSOT_k24"), ("PSOT_128", "PSOT_k128"), ("F-SAC_24", "FSAC_k24"), ("F-SAC_128", "FSAC_k128")):
        G = get(arm)
        cells = [ms([g[f"fid_nfe{n}"] for g in G.values()], 1) for n in nfes]
        fid = [g["fidelity"] for g in G.values() if "fidelity" in g]
        fd = "--" if not fid else f"{100 * np.mean([f if not isinstance(f, dict) else f.get('network', np.nan) for f in fid]):.2f}%"
        print(f"  {lab:16s} ({len(G)}) " + " ".join(f"{c:>14s}" for c in cells) + f"   {fd}")

    def pair(a, b, n):
        A, B = get(a), get(b); s = sorted(set(A) & set(B))
        return np.array([A[i][f"fid_nfe{n}"] for i in s]), np.array([B[i][f"fid_nfe{n}"] for i in s])
    for a, b, lab in (("FSAC_k128", "SD", "F-SAC_128 vs SD"), ("FSAC_k128", "PSOT_k128", "F-SAC_128 vs PSOT_128"),
                      ("PSOT_k128", "SD", "PSOT_128 vs SD"), ("MACSEL", "IND", "MAC vs independent")):
        print(f"  {lab}:")
        ps = [show_test(f"    NFE {n}", *pair(a, b, n), dec=1) for n in nfes]
        print(f"    Holm over the four step counts: {', '.join(f'{x:.2g}' for x in holm(ps))}")
    old = os.path.join(root, "cifar10", "unet_runs_pool8192_earlier.json")
    if os.path.exists(old):
        O = json.load(open(old)); v = [O[f"FSAC_k128_seed{s}"]["fid_nfe1"] for s in range(3)]
        print(f"  earlier batch, F-SAC_128 refitted on 8,192 noises: one-step FID {np.mean(v):.1f} (seeds 0-2)")


def sit(root):
    p = os.path.join(root, "cifar10", "sit_runs.json")
    if not os.path.exists(p):
        return
    S = json.load(open(p)); nfes = ("1", "2", "4", "10")
    get = lambda arm: {int(k.rsplit("_seed", 1)[1]): v for k, v in S.items() if k.rsplit("_seed", 1)[0] == arm and v.get("done")}
    print("\n== CIFAR-10, SiT-S/2 (F-SAC refitted on 2^13 noises): FID, mean ± s.d. over seeds")
    for lab, arm in (("Independent", "IND"), ("Semidiscrete OT", "SD"), ("F-SAC_128", "FSAC_k128")):
        G = get(arm)
        print(f"  {lab:16s} ({len(G)}) " + " ".join(f"{ms([g[f'fid_nfe{n}'] for g in G.values()], 1):>14s}" for n in nfes))
    A, B = get("FSAC_k128"), get("SD"); s_ = sorted(set(A) & set(B))
    if len(s_) < 2:
        return
    print("  F-SAC_128 vs SD (paired by seed):")
    ps = [show_test(f"    NFE {n} (per seed: " + ", ".join(f"{A[i][f'fid_nfe{n}'] - B[i][f'fid_nfe{n}']:+.1f}" for i in s_) + ")",
                    np.array([A[i][f"fid_nfe{n}"] for i in s_]), np.array([B[i][f"fid_nfe{n}"] for i in s_]), dec=1) for n in nfes]
    print(f"    Holm over the four step counts: {', '.join(f'{x:.2g}' for x in holm(ps))}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="paper_results"); a = ap.parse_args()
    sub = lambda ds: next((p for p in (os.path.join(a.root, ds, "unet_runs"), os.path.join(a.root, ds, "unet", "runs"))
                           if os.path.isdir(p)), os.path.join(a.root, ds, "unet_runs"))
    M = Runs(sub("mnist"))
    if M.seeds("FSAC_k16"):
        mnist_bench(M); mnist_certified(M); mnist_sources(M)
    mnist_mlp(a.root); endpoint_risk(a.root)
    Fm = Runs(sub("fashion_mnist"))
    if Fm.seeds("FSAC_k16"):
        fashion(Fm)
    cifar(a.root); sit(a.root)
