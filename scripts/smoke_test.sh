#!/bin/bash
# End-to-end check that the installation works (about 20-25 min on a 2-core CPU, mostly evaluation at 1-50 steps);
# tiny step counts, so the numbers mean nothing.
# Run from the repository root after preparing data/mnist.npz. Writes only to results/_smoke/.
set -e
export CFM_RESULTS=results/_smoke
python mnist/train_unet.py --arm SD --steps 30 --tag _smoke --seed 0
python mnist/train_unet.py --arm FSAC --k 16 --steps 40 --warmup 10 --refit 10 --tag _smoke --seed 0
python mnist/train_unet.py --arm PSOT --k 16 --steps 30 --tag _smoke --seed 0
python mnist/make_reflow_pairs.py --teacher SD_smoke --n 200 --nfe 2 --seed 0
python mnist/diag_unet.py --weights results/_smoke/unet/weights/PSOT_k16_smoke_seed0.pt --arm PSOT --k 16 --noises 20 --eps_grid ""
python analysis/paper_tables.py --root results/_smoke > /dev/null
python analysis/paper_tables.py > /dev/null
echo "SMOKE TEST OK"
