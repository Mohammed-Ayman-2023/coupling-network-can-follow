# Provenance

`gpu_benchmark_sit_revision.py` is the earlier revision of `gpu/gpu_benchmark.py` that produced the SiT-S/2 records in
`paper_results/cifar10/sit_runs.json` (run with `BENCH_ARCH=sit` and the F-SAC pool at its then default, 2¹³ = 8,192
noises). It is kept verbatim, including its original comments, so that those runs can be repeated exactly.

Compared with the current `gpu_benchmark.py` it draws the F-SAC refit pool in one call instead of in chunks, logs no
balance on held-out noise and no refit stability, and uses a different partner point in the gain diagnostics. Use the
current file for new work; FID results are statistically equivalent.
