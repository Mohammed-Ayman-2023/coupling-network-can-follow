# Run records behind the paper

Plain JSON, one record per run, as written by the training scripts. `analysis/paper_tables.py` reads them and
prints the paper's tables; `docs/RESULTS_MAP.md` says which record backs which number.

| Folder / file | What | Written by |
|---|---|---|
| `mnist/unet_runs/<name>_seed<s>.json` | MNIST U-Net runs: arguments, training log (loss, F-SAC refits), scores at 1/2/4/10/50 steps (`fd`, `fd_indep`, precision, recall, nearest-neighbour ratio) | `mnist/train_unet.py` |
| `mnist/mlp_runs/` | MNIST 4-layer MLP runs | `mnist/mlp_couplings.py` |
| `mnist/diag/` | per-network diagnostics: required gain L*, segment gains, ideal-map fidelity | `mnist/diag_unet.py` |
| `mnist/checks/` | endpoint risk (`e11_network*.json`), F-SAC endpoint after one refit, coupling checks, pool sweep, stability and certified-gain summaries | scripts in `mnist/` (docs/REPRODUCE.md, section 4) |
| `fashion_mnist/unet_runs/`, `fashion_mnist/diag/`, `fashion_mnist/e11_network.json` | the same for Fashion-MNIST | same |
| `cifar10/unet_runs.json` | CIFAR-10 U-Net, one entry per (arm, seed): FID at 1/2/4/10 steps, precision/recall, diagnostics, settings | `gpu/gpu_benchmark.py` |
| `cifar10/unet_runs_pool8192_earlier.json` | earlier CIFAR-10 batch with F-SAC refitted on 8,192 noises (quoted once in the paper) | earlier revision of `gpu/gpu_benchmark.py` |
| `cifar10/sit_runs.json` | CIFAR-10 SiT-S/2: IND, SD and F-SAC₁₂₈, seeds 0–2 (60k steps, F-SAC refit pool 2¹³). F-SAC seed 1 was resumed from its finished checkpoint and only evaluated in the recorded session, so its `train_hours` is not its training time | `gpu/provenance/gpu_benchmark_sit_revision.py` |

Notes

* Names follow `train_unet.py`: arm, then the options that differ from the defaults (e.g. `FSAC_k16_w2000_r2000_b0`
  is F-SAC with β_max = 0; `_mlp_snL8` a certified MLP with velocity gain ≤ 8; `_cm16k` 16k training steps).
* `mnist/unet_runs/` also keeps the exploratory runs made along the way that are not in the paper's tables (the MAC
  hyper-parameter search, PSOT sweeps over k and N, constrained U-Nets `*_snL*`, `MAC_lam1_k0.5_paper`). They are
  listed, commented out, at the end of `scripts/reproduce_mnist.sh`.
* `TA_a0.5_f4_seed0.json` was produced by an earlier revision of `train_unet.py` with the same training setup.
* Records contain no paths outside the repository and no personal data.
