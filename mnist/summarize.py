"""Collect every finished run into one table per dataset (mean +- s.d. over seeds).

    python mnist/summarize.py                     # all datasets under results/
    python mnist/summarize.py --root results/fashion_mnist
Writes <root>/summary.md and <root>/summary.json. Send these files (and the runs/ and diag/ folders) back.
"""
import argparse, glob, json, os, re
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="results"); a = ap.parse_args()
roots = sorted({os.path.dirname(os.path.dirname(p)) for p in glob.glob(f"{a.root}/**/runs/*.json", recursive=True)})
for root in roots:
    runs = [json.load(open(p)) for p in sorted(glob.glob(f"{root}/runs/*.json"))]
    groups = {}
    for r in runs:
        groups.setdefault(re.sub(r"_seed\d+$", "", r["name"]), []).append(r)
    rows, out = [], {}
    nfes = ["1", "2", "4", "10", "50"]
    for g, rs in sorted(groups.items()):
        ms = lambda key, n: [x["eval"][n].get(key) for x in rs if x["eval"].get(n, {}).get(key) is not None]
        cell = lambda v: (f"{np.mean(v):.1f}" + (f"±{np.std(v, ddof=1):.1f}" if len(v) > 1 else "")) if v else "--"
        out[g] = dict(seeds=len(rs), fd_indep={n: ms("fd_indep", n) for n in nfes}, fd={n: ms("fd", n) for n in nfes},
                      recall={n: ms("recall", n) for n in nfes}, precision={n: ms("precision", n) for n in nfes},
                      train_minutes=[x["train_minutes"] for x in rs])
        rec = ms("recall", "1"); pre = ms("precision", "1")
        rows.append(f"| {g} | {len(rs)} | " + " | ".join(cell(ms("fd_indep", n)) for n in nfes)
                    + f" | {np.mean(pre) if pre else float('nan'):.2f} / {np.mean(rec) if rec else float('nan'):.2f} | {np.mean(out[g]['train_minutes']):.0f} |")
    md = (f"# {root}\n\nIndependent-evaluator FD (mean ± s.d. over seeds); P/R at NFE 1.\n\n"
          "| run | seeds | NFE 1 | NFE 2 | NFE 4 | NFE 10 | NFE 50 | P / R @1 | train min |\n|---|---|---|---|---|---|---|---|---|\n"
          + "\n".join(rows) + "\n")
    open(f"{root}/summary.md", "w").write(md); json.dump(out, open(f"{root}/summary.json", "w"), indent=1)
    print(md)
