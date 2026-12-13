# Reproducing the paper

All commands run from the repository root. Everything under `mnist/` and `analysis/` runs on a CPU; `gpu/` needs a
CUDA GPU (the paper used Colab L4 / A100 GPUs).

## 0. Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # CPU experiments and analysis
pip install -r requirements-gpu.txt      # only for gpu/ (adds pytorch-fid)
```

The paper's CPU runs used Python 3.13 with torch 2.x, numpy 2.x, scipy 1.1x, scikit-learn 1.x and POT 0.9; the exact
versions of a run are not stored in its record. Each run uses one CPU thread (`torch.set_num_threads(1)`), so several
runs can share a machine.

## 1. Data

The 5,000-image training subsets are drawn inside the code with a fixed seed (`mnist/pilot_memorization.py`,
`subsets`), so you only need the standard datasets as `.npz` files:

```bash
# MNIST: get the four original .gz files (train/t10k images and labels). torchvision keeps them after download:
python -c "import torchvision; torchvision.datasets.MNIST('raw', train=True, download=True)"
python mnist/prepare_mnist.py --src raw/MNIST/raw --out data/mnist.npz        # checks the MD5 sums

# Fashion-MNIST
python mnist/prepare_fashion_mnist.py        # downloads from the Fashion-MNIST GitHub repository; --src <folder> for local .gz files
```

`mnist/cfg.py` reads `CFM_DATA` (default `data/mnist.npz`) and writes under `CFM_RESULTS` (default
`results/<dataset>`). For Fashion-MNIST, prefix a command with `CFM_DATA=data/fashion_mnist.npz`.

## 2. Evaluators (bundled)

Scores depend on the evaluator, so the exact ones used in the paper are in `assets/`:

| File | Used for |
|---|---|
| `assets/fd_classifier/classifier.npz`, `test_feature_stats.npz` | MNIST FD (Fréchet distance in the features of an MLP classifier trained on the MNIST training set; reference statistics from the test set) |
| `assets/eval_indep/mnist/clf.npz` | the independent evaluator (classifier trained on half of the test set): `FDind`, improved precision / recall, k = 3 |
| `assets/eval_indep/fashion_mnist/clf.npz` | the same for Fashion-MNIST (the paper's Fashion-MNIST numbers use this evaluator) |
| `assets/sd_potentials/g_geo_n5000_eps*.npy` | the semidiscrete-OT potentials of the SD arms (ε = 10⁻³, 10⁻², 10⁻¹) |

The code loads them automatically. If one is deleted it is retrained or refitted, which gives slightly different
scores. CIFAR-10 uses `pytorch-fid` (Inception-v3, 10,000 samples against the training set) and improved precision /
recall (k = 3) in the same Inception features.

## 3. MNIST and Fashion-MNIST runs

```bash
bash scripts/reproduce_mnist.sh            # every U-Net run in paper_results/, in table order
python mnist/train_unet.py --arm FSAC --k 16 --seed 0   # or any single line of it
```

* One call trains one (coupling, seed) for 10,000 steps (batch 64, Adam 5·10⁻⁴, EMA), then scores the EMA model
  at 1, 2, 4, 10 and 50 Euler steps on 2,000 samples drawn from fixed evaluation noise (seed 424242), shared by all
  arms. Output: `results/<dataset>/unet/runs/<name>.json` and `.../weights/<name>.pt`.
* Runs resume from checkpoints, and a finished run is skipped.
* A 10k-step U-Net run took 0.5–1.5 h on a shared 2-core CPU; a certified MLP run about 15 min. The full MNIST
  set is about 150 runs.
* Reflow first makes 20,000 pairs with the teacher of the same seed (`mnist/make_reflow_pairs.py`, noise seed
  5000 + s, disjoint from the evaluation noise); `reproduce_mnist.sh` does this in order.
* The 4-layer MLP results (one-step FD 363 / 418 / 665 for F-SAC₁₆ / PSOT₁₆ / SD, seeds 0–2) come from
  `mnist/mlp_couplings.py` (15,000 steps, batch 128, width 512):

  ```bash
  for s in 0 1 2; do
    python mnist/mlp_couplings.py --arm FSAC --k 16 --tag _k16_b0.5 --seed $s
    python mnist/mlp_couplings.py --arm PSOT --k 16 --tag _k16 --seed $s
    python mnist/mlp_couplings.py --arm SD --seed $s
  done
  ```
  Their records (with exploratory MLP arms not reported in the paper) are in `paper_results/mnist/mlp_runs/`.

**What is and is not identical.** Non-F-SAC arms follow the same random stream as the paper's runs. The F-SAC runs of
the main table were made before `train_unet.py` logged balance on fresh noise after each refit; those draws use the
global torch generator, so `scripts/reproduce_mnist.sh` passes `--fresh_log 0` for exactly those runs to keep their
random stream. Floating-point summation order (BLAS, thread count, library versions) still differs between machines,
so expect statistically equivalent results, not bit-identical ones. The paired comparisons in the paper are far larger
than the seed-to-seed spread.

## 4. Diagnostics and checks (MNIST)

Run after the corresponding training runs exist (they read `results/mnist/unet/weights/`):

| Paper item | Command | Output |
|---|---|---|
| required vs. measured gains, ideal-map fidelity (figures `gains`, `pred_vs_meas`) | `python mnist/diag_unet.py --weights results/mnist/unet/weights/<name>.pt --arm <SD\|PSOT\|FSAC> --k 16` | `results/mnist/diag/<name>.json` |
| endpoint risk e0, V0, output spread for every network | `python mnist/e11_network.py` then `python mnist/e11_summary.py` | `results/mnist/e11_network*.json` |
| F-SAC's endpoint risk after one refit, fresh-noise balance | `python mnist/balance_and_fsac_endpoint.py` | `results/mnist/balance_and_fsac_e11.json` |
| assignment stability and balance of the couplings | `python mnist/coupling_checks.py` | `results/mnist/coupling_checks.json` |
| refit-pool size sweep | `python mnist/pool_sweep.py <0\|1\|2>` (seed) | `results/mnist/pool_sweep_seed<s>.json` |
| F-SAC stability table (appendix) | `python mnist/stability_summary_seeds.py` | `results/mnist/stability_summary_seeds.json` |
| certified-gain summary | `python mnist/e12_summary.py` | `results/mnist/e12_summary.json` |
| isoperimetric ceiling over cluster thresholds | `python mnist/isoperimetric_ceiling.py` | `results/mnist/isoperimetric_ceiling.json` |

Their outputs for the paper's networks are in `paper_results/mnist/checks/` and `paper_results/mnist/diag/`.

## 5. Theory numbers and tables

```bash
python analysis/paper_tables.py          # all result tables and paired tests (from paper_results/)
python analysis/paper_tables.py --root results   # the same from your own runs
python analysis/endpoint_ranking.py      # e0 + V0 ranking (rho = 1.00 / 0.98), leave-one-out, bootstrap
python analysis/theorem1_ceiling.py      # Theorem 1 on MNIST: 4,171 clusters at Delta = 8; 41% at L_f = 5, 62% at 10
python analysis/clustered_floor.py       # appendix clustered-floor table (prints LaTeX rows)
```

## 6. CIFAR-10 (GPU)

`gpu/gpu_benchmark.py` trains and scores the CIFAR-10 U-Net (and SiT-S/2) for every coupling. It is also split into
Colab notebooks (`gpu/notebooks/`, regenerated by `python tools/make_notebooks.py`):

* `cifar10_unet.ipynb`: the paper's CIFAR-10 table (IND, MBOT, MAC, SD, PSOT₁₂₈, F-SAC₁₂₈ × 3 seeds; PSOT₂₄ and
  F-SAC₂₄ seed 0). F-SAC is refitted on 2¹⁷ noises.
* `cifar10_sit.ipynb`: SiT-S/2 (IND, SD, F-SAC₁₂₈; F-SAC refitted on 2¹³ noises).

Outside Colab, set the variables yourself, e.g.

```bash
BENCH_DATASET=cifar10 BENCH_ARCH=unet BENCH_RUNS="FSAC_k128:0,SD:0" BENCH_OUT=out/cifar python gpu/gpu_benchmark.py
```

Each finished run is a record in `<BENCH_OUT>/results.json`; checkpoints let an interrupted run resume. The CIFAR-10
records of the paper are in `paper_results/cifar10/`.

**Provenance.** The CIFAR-10 U-Net runs were made with this `gpu_benchmark.py` (the only later change is the
`BENCH_POOL` variable, whose default, 2¹⁷, is the value used). The SiT runs were made with an earlier revision, kept
verbatim as `gpu/provenance/gpu_benchmark_sit_revision.py`; it differs in logging and diagnostics and in how the
F-SAC pool is drawn, so rerunning SiT with the current file gives statistically equivalent, not identical, numbers.
