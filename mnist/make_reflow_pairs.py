"""Reflow pairs for the MNIST U-Net (Liu et al. 2023, one round): 20,000 noises pushed through the independent-coupling
model of the same seed (--teacher IND, or FSAC_k16 for reflow on top of F-SAC) with 50 Euler steps. Output: results/mnist/reflow/pairs_IND_seed{s}.npz with x0 (noise), x1.
    CFM_DATA=data/mnist.npz CFM_RESULTS=results/mnist python mnist/make_reflow_pairs.py --seed 0
"""
import argparse, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import cfg  # noqa: E402
from unet_small import UNet  # noqa: E402
from train_unet import generate  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--nfe", type=int, default=50); ap.add_argument("--teacher", default="IND"); a = ap.parse_args()
torch.set_num_threads(1)
m = UNet(16, cin=1); m.load_state_dict(torch.load(f"{cfg.RES}/unet/weights/{a.teacher}_seed{a.seed}.pt")); m.eval()
z = torch.from_numpy(np.random.default_rng(5000 + a.seed).standard_normal((a.n, 1, 28, 28)).astype(np.float32))
with torch.no_grad():
    x = generate(m, z, a.nfe)
os.makedirs(f"{cfg.RES}/reflow", exist_ok=True)
p = f"{cfg.RES}/reflow/pairs_{a.teacher}_seed{a.seed}.npz"
np.savez(p + ".tmp.npz", x0=z.reshape(a.n, -1).numpy(), x1=x.reshape(a.n, -1).numpy()); os.replace(p + ".tmp.npz", p)
print("saved", p)
