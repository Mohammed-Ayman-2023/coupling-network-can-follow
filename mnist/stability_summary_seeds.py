"""F-SAC stability over seeds 0-2: per-setting FD (mean +- s.d.), churn and feature drift per refit (mean over seeds),
mean top probability, fresh-noise balance. Writes results/mnist/stability_summary_seeds.json and prints LaTeX rows."""
import json, os, sys
import numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else "results/mnist/unet/runs"
SET = [("$\\beta_{\\max}=0.5$, $R=2000$", "FSAC_k16_churn"), ("$\\beta_{\\max}=0.25$", "FSAC_k16_w2000_r2000_b0.25"),
       ("$\\beta_{\\max}=0.75$", "FSAC_k16_w2000_r2000_b0.75"), ("$R=1000$", "FSAC_k16_w2000_r1000_b0.5"),
       ("$R=4000$", "FSAC_k16_w2000_r4000_b0.5")]
out, rows = {}, []
for lab, stem in SET:
    runs = []
    for s in range(3):
        p = f"{R}/{stem}_seed{s}.json"
        if os.path.exists(p):
            runs.append(json.load(open(p)))
    if not runs:
        continue
    fd = {k: np.array([r["eval"][k]["fd"] for r in runs]) for k in ("1", "4", "50")}
    ch = [[x["churn"] for x in r["log"]["refits"] if "churn" in x] for r in runs]
    dr = [[x["feature_drift"] for x in r["log"]["refits"] if "feature_drift" in x] for r in runs]
    pm = [np.mean([x["mean_pmax"] for x in r["log"]["refits"]]) for r in runs]
    tv = [[x.get("fresh_tv") for x in r["log"]["refits"] if x.get("fresh_tv") is not None] for r in runs]
    L = min(len(c) for c in ch)
    chm = np.mean([c[:L] for c in ch], 0); drm = np.mean([d[:L] for d in dr], 0)
    out[stem] = dict(n=len(runs), fd={k: [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, v.tolist()] for k, v in fd.items()},
                     churn_mean_per_refit=chm.tolist(), drift_mean_per_refit=drm.tolist(), churn_last=[c[-1] for c in ch],
                     mean_pmax=[float(x) for x in pm], fresh_tv_last=[t[-1] if t else None for t in tv])
    f = lambda k: f"${fd[k].mean():.0f}\\pm{fd[k].std(ddof=1):.0f}$"
    cs = ", ".join(f".{int(round(100 * x)):02d}" for x in chm) if L <= 3 else f".{int(round(100*chm.min())):02d}--.{int(round(100*chm.max())):02d} ({L} refits)"
    ds = ", ".join(f".{int(round(100 * x)):02d}" for x in drm) if L <= 3 else f".{int(round(100*drm.min())):02d}--.{int(round(100*drm.max())):02d}"
    rows.append(f"{lab} & {f('1')} & {f('4')} & {f('50')} & {cs} & {ds}\\\\")
    print(stem, len(runs), {k: (round(v.mean(), 1), round(v.std(ddof=1), 1)) for k, v in fd.items()}, "churn", np.round(chm, 3), "drift", np.round(drm, 3),
          "pmax", np.round(pm, 3), "TVlast", out[stem]["fresh_tv_last"])
out["_table_rows"] = rows
os.makedirs("results/mnist", exist_ok=True); json.dump(out, open("results/mnist/stability_summary_seeds.json", "w"), indent=1)
print("\n".join(rows))
