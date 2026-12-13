"""E12 summary: FD against the certified Lipschitz constant of v(., t), per coupling.
Adds the unconstrained (GroupNorm) networks of the same coupling as reference rows, and, if e11_network.json has
them, the realised local gain and the one-step error e0 of each certified network."""
import glob, json, os, re
import numpy as np

R = "results/mnist/unet/runs"
e11 = json.load(open("results/mnist/e11_network.json")) if os.path.exists("results/mnist/e11_network.json") else {}
net = {n: r for rec in e11.values() if isinstance(rec, dict) and "networks" in rec for n, r in rec["networks"].items()}
rows = []
for p in sorted(glob.glob(f"{R}/*_snL*_seed*.json")):
    d = json.load(open(p)); name = d["name"]
    arm, L = re.match(r"(.*)_snL([\d.]+)_seed\d+", name).groups()
    sn = d.get("log", {}).get("sn", {})
    rows.append(dict(arm=arm, L=float(L), cert=sn.get("certified_L_ema"), cap=sn.get("cap"),
                     fd={k: v["fd"] for k, v in d["eval"].items()}, Gnet=net.get(name, {}).get("Gnet_median"),
                     e0=net.get(name, {}).get("e0"), trf=net.get(name, {}).get("trf")))
ref = {}
for arm in sorted({r["arm"] for r in rows}):
    fs = [json.load(open(p)) for p in glob.glob(f"{R}/{arm}_seed[0-9].json")]
    if fs:
        ref[arm] = {k: float(np.mean([f["eval"][k]["fd"] for f in fs])) for k in fs[0]["eval"]}
print(f"{'arm':10s} {'target L':>8s} {'certified':>9s} {'local gain':>10s} {'e0':>6s} {'trf':>6s} {'FD1':>7s} {'FD4':>7s} {'FD50':>7s}")
for r in sorted(rows, key=lambda r: (r["arm"], r["L"])):
    f = lambda v, p=2: "   -  " if v is None else f"{v:.{p}f}"
    print(f"{r['arm']:10s} {r['L']:8g} {f(r['cert']):>9s} {f(r['Gnet']):>10s} {f(r['e0'],3):>6s} {f(r['trf'],3):>6s} "
          f"{r['fd'].get('1', np.nan):7.0f} {r['fd'].get('4', np.nan):7.0f} {r['fd'].get('50', np.nan):7.0f}")
for arm, e in ref.items():
    print(f"{arm:10s} {'unconstrained (same arch, mean of seeds)':>40s} {e.get('1'):7.0f} {e.get('4'):7.0f} {e.get('50'):7.0f}")
json.dump(dict(rows=rows, unconstrained=ref), open("results/mnist/e12_summary.json", "w"), indent=1)
