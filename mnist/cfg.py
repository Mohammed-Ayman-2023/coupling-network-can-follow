"""Dataset switch shared by every CPU script.
    CFM_DATA     path to the dataset .npz (default data/mnist.npz; data/fashion_mnist.npz for Fashion-MNIST)
    CFM_RESULTS  results folder (default results/<dataset name>)
"""
import os
DATA = os.environ.get("CFM_DATA", "data/mnist.npz")
NAME = os.path.splitext(os.path.basename(DATA))[0]
RES = os.environ.get("CFM_RESULTS", os.path.join("results", NAME))
os.makedirs(RES, exist_ok=True)
if not os.path.exists(DATA):
    raise SystemExit(f"\n{DATA} not found. Create it first (run from the repository root):\n"
                     f"  python mnist/prepare_mnist.py --src <folder with the four MNIST .gz files> --out data/mnist.npz\n"
                     f"  python mnist/prepare_fashion_mnist.py\n(see docs/REPRODUCE.md, section 'Data').\n")
