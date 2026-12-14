# Paper item → code → record

Every number in the paper's result tables can be recomputed from `paper_results/` with the script in the last column.
"Runs" are the records in `paper_results/<dataset>/unet_runs/<name>_seed<s>.json`; the command that made each one is
in `scripts/reproduce_mnist.sh`.

## MNIST (U-Net, 5,000 images, 10k steps; FD in classifier features, 2,000 samples)

| Paper item | Runs / file | Recompute with |
|---|---|---|
| Benchmark table: IND, MAC, MAC-full, MBOT, SD (ε = 10⁻³, 10⁻², 16k steps), ReCouple(-AS), PSOT₁₆, F-SAC₁₆ (β = 0 and 0.5), reflow | `IND`, `MAC_lam1_k0.5_official_w4100`, `MACFULL_w4100`, `MBOT`, `SD`, `SD_eps0.01`, `SD_cm16k`, `RCP_B2048_R32`, `RCPAS_B2048_R32`, `PSOT_k16`, `FSAC_k16_w2000_r2000_b0`, `FSAC_k16`, `REFLOW`, `REFLOW_tFSAC_k16` | `analysis/paper_tables.py` |
| 15-comparison Holm family (p ≤ 6·10⁻⁴), paired differences quoted in the text | same | `analysis/paper_tables.py` |
| Width ablation (−312 / −379 / −370 at 8 / 16 / 32 channels) | `SD_ch8`, `SD_ch32`, `FSAC_k16_ch8`, `FSAC_k16_ch32` | `analysis/paper_tables.py` |
| Refit pool 2¹⁷ vs 2¹³ | `FSAC_k16_pool131072` | `analysis/paper_tables.py` |
| Training time ratio F-SAC / SD (median 1.39) | `train_minutes` in `FSAC_k16`, `SD` | `analysis/paper_tables.py` |
| 4-layer MLP (363 / 418 / 665) | `paper_results/mnist/mlp_runs/{FSAC_k16_b0.5,PSOT_k16,SD}_seed*.json` | `analysis/paper_tables.py` |
| Certified-gain table (G_v ≤ 2, 8, 32, 128, free; seed 0 shown; Holm p ≤ 0.016 over seeds 0–2) | `*_mlp_snL{2,8,32,128}`, `*_mlp` | `analysis/paper_tables.py` |
| Structured sources table (mixture ± WC-PSOT, low-frequency prior, PCA-code source and controls) | `ISD_K64_tauml_{ind,psot}`, `TA_a0.5_f4`, `DP_k16{,_random,_shuffled}` | `analysis/paper_tables.py` |
| Endpoint-risk table (V0, e0, e0 + V0) | `paper_results/mnist/checks/e11_network.json`, `balance_and_fsac_endpoint.json` | `analysis/paper_tables.py` |
| e0 + V0 ranks one-step FD (ρ = 1.00 over 9 configurations, 0.52 for V0; 0.98 over 33 networks) | `paper_results/mnist/checks/e11_network.json` | `analysis/endpoint_ranking.py` |
| Required vs. measured gains, ideal-map fidelity (figures `gains`, `pred_vs_meas`) | `paper_results/mnist/diag/*.json` | `mnist/diag_unet.py` (per network) |
| Theorem 1 on MNIST (4,171 clusters at Δ = 8, largest 11.1%; ceiling 41% at L_f = 5, 62% at 10; δ = 2.555, Δ₀ = 2.36) | needs `data/mnist.npz` | `analysis/theorem1_ceiling.py` |
| Appendix clustered-floor table | needs `data/mnist.npz` | `analysis/clustered_floor.py` |
| Appendix F-SAC stability table (refit interval, β_max; churn, drift) | `FSAC_k16_churn`, `FSAC_k16_w2000_r{1000,4000}_b0.5`, `FSAC_k16_w2000_r2000_b{0.25,0.75}`; `checks/stability_summary_seeds.json` | `mnist/stability_summary_seeds.py paper_results/mnist/unet_runs` |
| Assignment stability, balance and pool-size checks | `checks/coupling_checks.json`, `checks/pool_sweep_seed{0,1,2}.json` | `mnist/coupling_checks.py`, `mnist/pool_sweep.py` |

## Fashion-MNIST (U-Net, 3 seeds; independent evaluator)

| Paper item | Runs | Recompute with |
|---|---|---|
| Ranking IND > MBOT > SD > PSOT₁₆ > F-SAC₁₆; Holm over 6 tests (F-SAC vs SD / PSOT at 1, 4, 50 steps; p ≤ 0.038 for three of them) | `paper_results/fashion_mnist/unet_runs/*` | `analysis/paper_tables.py` |

## CIFAR-10 (GPU; FID with pytorch-fid on 10,000 samples)

| Paper item | File | Recompute with |
|---|---|---|
| CIFAR-10 table (U-Net; IND, MBOT, MAC, SD, PSOT₂₄/₁₂₈, F-SAC₂₄/₁₂₈), paired tests, fidelity | `paper_results/cifar10/unet_runs.json` | `analysis/paper_tables.py` |
| "earlier batch" F-SAC₁₂₈ refitted on 8,192 noises (one-step FID 196.9) | `paper_results/cifar10/unet_runs_pool8192_earlier.json` | `analysis/paper_tables.py` |
| SiT-S/2, 3 paired seeds (one-step FID 403.6 / 179.3 / 172.8 for IND / SD / F-SAC; F-SAC − SD −6.5, 95% CI [−16.4, 3.3]; no step count Holm-significant) | `paper_results/cifar10/sit_runs.json` | `analysis/paper_tables.py` |

Each CIFAR-10 record also holds the run's settings, training time, improved precision / recall, and the coupling
diagnostics (required gain L*, segment gains, F-SAC balance), as written by `gpu/gpu_benchmark.py`.
