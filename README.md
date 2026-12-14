# The Coupling a Network Can Follow

**Ceilings, Floors and Model-Aligned Pairing for Few-Step Flow Matching**

Code, run records and analysis scripts for the paper by Mohammed A. Elboghdadi, Ahmed Abbas, Abdelrahman Taha,
Amr Yassir, Amir Elsamahy, Ahmed Abdelaal and Ahmed S. Abdelsamea (Zewail City of Science and Technology,
Brownian Labs, University of Waterloo, Cairo University).

> Status: Submitted. The paper link and BibTeX entry will be added here when the preprint is public.

## What the paper shows

Flow matching learns a velocity field from pairs (noise, image). Which noise is paired with which image (the
*coupling*) decides how well a network can do with one or a few integration steps. The paper:

1. **Splits one-step error into two parts.** The one-step loss at t = 0 equals `e0 + V0`: `V0` is the coupling's
   conditional variance (fixed by the coupling) and `e0` is how far the trained network is from the coupling's ideal
   one-step map. `e0 + V0` ranks trained MNIST networks by one-step FD with Spearman ρ = 1.00 over nine
   configurations (0.98 over 33 networks); `V0` alone gives 0.52.
2. **Bounds what any coupling can achieve** (Theorem 1, an isoperimetric ceiling): a one-step map with Lipschitz
   constant `L_f` can place only a limited share of noise near its assigned image, whatever the coupling.
3. **Proposes F-SAC** (Feature-space Self-Aligned Coupling): each noise is paired with an image by semidiscrete OT in
   a k-dimensional feature that mixes the noise's principal-subspace projection with that of the EMA model's own
   one-step prediction (weight β); the feature statistics and OT potentials are refitted on a fresh pool of noises
   every R training steps.

On MNIST (U-Net, 5 paired seeds) F-SAC₁₆ halves one-step FD against semidiscrete OT (771 → 392; paired difference
−379, 95% CI [−396, −362]) and beats PSOT₁₆ by 137; all 15 pairwise comparisons of F-SAC, PSOT and SD at 1–50 steps
survive Holm correction (p ≤ 6·10⁻⁴). F-SAC is also best at one step on Fashion-MNIST. On CIFAR-10 (U-Net, 3 seeds)
its gain over semidiscrete OT is small (one-step FID 202.1 vs 205.1, not significant after Holm correction;
significant at 2 and 10 steps), while it beats PSOT₁₂₈ at every step count. On a transformer (SiT-S/2, 3 seeds) F-SAC₁₂₈ has lower one-step
FID than semidiscrete OT in every seed (172.8 vs 179.3; −6.5, 95% CI [−16.4, 3.3]), not significant after Holm correction.
The exact numbers, with the commands that produce them, are in [docs/RESULTS_MAP.md](docs/RESULTS_MAP.md).

## Repository layout

```
mnist/            CPU code: MNIST and Fashion-MNIST (couplings, U-Net/MLP training, evaluation, diagnostics)
  fsac.py           F-SAC coupling (semidiscrete OT in a model-aligned feature space, with refits)
  psot.py           PSOT: semidiscrete OT in a PCA subspace
  recouple.py       ReCouple / ReCouple-AS (our re-implementation)
  train_unet.py     train + evaluate one (coupling, seed); every MNIST table row is one call
  mlp_couplings.py  the same for the 4-layer MLP
gpu/              GPU code: CIFAR-10 benchmark (U-Net and SiT-S/2), Colab notebooks
analysis/         recompute the paper's tables, tests and theory numbers
paper_results/    the run records (JSON) behind every table and figure of the paper
assets/           the evaluators and SD potentials used in the paper (small, needed for exact scores)
scripts/          reproduce_mnist.sh (exact command of every MNIST run), smoke_test.sh
tools/            generators for scripts/reproduce_mnist.sh and the notebooks
docs/             REPRODUCE.md (step by step), RESULTS_MAP.md (paper item -> command -> file)
```

## Quick start

```bash
pip install -r requirements.txt                 # Python >= 3.10; CPU is enough for everything under mnist/

# 1. Recompute every table of the paper from the shipped run records (seconds, no data needed)
python analysis/paper_tables.py

# 2. Prepare MNIST and Fashion-MNIST (see docs/REPRODUCE.md, "Data")
python mnist/prepare_mnist.py --src <folder with the four MNIST .gz files> --out data/mnist.npz
python mnist/prepare_fashion_mnist.py

# 3. Check the installation end to end (about 20-25 min on a 2-core CPU; tiny step counts)
bash scripts/smoke_test.sh

# 4. Train and score one run, e.g. F-SAC_16 on MNIST, seed 0
python mnist/train_unet.py --arm FSAC --k 16 --seed 0
```

CIFAR-10 runs need a GPU: open `gpu/notebooks/cifar10_unet.ipynb` (or `cifar10_sit.ipynb`) in Colab and run all
cells, or run `gpu/gpu_benchmark.py` with the `BENCH_*` environment variables described in its header.

## Reproducing the paper

* **Tables from the run records:** `python analysis/paper_tables.py`. Output matches the paper's tables and the
  paired tests quoted in the text.
* **Theory numbers:** `analysis/theorem1_ceiling.py` (Theorem 1 on MNIST), `analysis/clustered_floor.py` (appendix
  table), `analysis/endpoint_ranking.py` (e0 + V0 ranking).
* **Rerunning the experiments:** `scripts/reproduce_mnist.sh` lists the exact command of every MNIST and Fashion-MNIST
  run, rebuilt from the arguments stored in its record. See [docs/REPRODUCE.md](docs/REPRODUCE.md) for compute time,
  evaluators and what is and is not bit-identical.

## Methods compared

| Name in code | Method | Source |
|---|---|---|
| `IND` | independent pairing | Lipman et al., 2023 |
| `MBOT` | minibatch OT | Tong et al., 2024; Pooladian et al., 2023 |
| `SD` | entropic semidiscrete OT (ε = 10⁻³), potentials fitted by stochastic semi-dual ascent | Genevay et al., 2016; Peyré and Cuturi, 2019 |
| `PSOT` | semidiscrete OT in a k-dim. PCA subspace | ours |
| `FSAC` | F-SAC: semidiscrete OT in a model-aligned feature space | **this paper** |
| `MAC`, `MACFULL` / `MACSEL` | Model-Aligned Coupling | Lin, Yao, Zhou and Liu, CVPR Findings 2026; selection rules ported from the authors' code, [tmllab/2026_CVPR_MAC](https://github.com/tmllab/2026_CVPR_MAC) |
| `RCP`, `RCPAS` | ReCouple, ReCouple-AS | our re-implementation |
| `REFLOW` | one round of reflow | Liu et al., 2023 |
| `ISD`, `DP`, `TA` | structured sources (mixture with WC-PSOT, PCA-code source, low-frequency prior) | ours / re-implementation |

## Citation

If you use this code, please cite the paper (see [CITATION.cff](CITATION.cff); BibTeX will be added on publication).

## License

MIT License (see [LICENSE](LICENSE)). The evaluator weights in `assets/` are released under the same license.
MNIST and Fashion-MNIST are not redistributed here.
