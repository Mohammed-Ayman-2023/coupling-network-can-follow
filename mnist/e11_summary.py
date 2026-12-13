"""Summarise results/mnist/e11_network.json: one row per coupling / configuration (mean over seeds),
plus the rank agreement between the realizable total e0 + V0 (Theorem 3 upper bound on W2^2) and one-step FD."""
import json, re, sys
import numpy as np
from scipy.stats import spearmanr

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/mnist/e11_network.json"))
trY = d["_data"]["trY"]
rows = []
for key, rec in d.items():
    if key.startswith("_"):
        continue
    groups = {}
    for name, r in rec["networks"].items():
        groups.setdefault(re.sub(r"_seed\d+$", "", name), []).append(r)
    for cfgname, rs in groups.items():
        m = lambda k: float(np.mean([r[k] for r in rs])) if all(r.get(k) is not None for r in rs) else None
        s = lambda k: float(np.std([r[k] for r in rs], ddof=1)) if len(rs) > 1 and all(r.get(k) is not None for r in rs) else None
        row = dict(coupling=key, config=cfgname, seeds=len(rs), V0=rec.get("V0"), Gtar=rec.get("Gtar_median"),
                   e0=m("e0"), trf=m("trf"), Gnet=m("Gnet_median"), fd1=m("fd1"), fd1_sd=s("fd1"))
        row["total"] = row["e0"] + row["V0"] if row["e0"] is not None else None
        row["gelbrich_lb"] = abs(np.sqrt(row["trf"]) - np.sqrt(trY)) ** 2
        rows.append(row)
f = lambda v, p=3: "  -  " if v is None else f"{v:.{p}f}"
print(f"trY (data spread per pixel) = {trY:.4f}")
print(f"{'config':32s} {'n':>2s} {'V0':>6s} {'e0':>6s} {'e0+V0':>6s} {'trf':>6s} {'Gtar':>6s} {'Gnet':>5s} {'FD1':>7s}")
for r in sorted(rows, key=lambda r: (r["total"] is None, r["total"] or 0)):
    print(f"{r['config']:32s} {r['seeds']:2d} {f(r['V0'])} {f(r['e0'])} {f(r['total'])} {f(r['trf'])} "
          f"{f(r['Gtar'],1):>6s} {f(r['Gnet'],2):>5s} {f(r['fd1'],0):>7s}")
ok = [r for r in rows if r["total"] is not None and r["fd1"] is not None]
rho_t = spearmanr([r["total"] for r in ok], [r["fd1"] for r in ok])
rho_v = spearmanr([r["V0"] for r in ok], [r["fd1"] for r in ok])
rho_e = spearmanr([r["e0"] for r in ok], [r["fd1"] for r in ok])
print(f"\nSpearman vs one-step FD over {len(ok)} configurations: e0+V0 rho={rho_t[0]:.2f} (p={rho_t[1]:.3g}); "
      f"V0 alone rho={rho_v[0]:.2f} (p={rho_v[1]:.3g}); e0 alone rho={rho_e[0]:.2f} (p={rho_e[1]:.3g})")
json.dump(dict(rows=rows, spearman=dict(total=rho_t[0], V0=rho_v[0], e0=rho_e[0])),
          open("results/mnist/e11_network_summary.json", "w"), indent=1)
