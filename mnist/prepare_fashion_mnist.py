"""Download Fashion-MNIST (Xiao et al., 2017) and save it in the same format as data/mnist.npz.

    python mnist/prepare_fashion_mnist.py            # -> data/fashion_mnist.npz
If the download is blocked, download the four .gz files from https://github.com/zalandoresearch/fashion-mnist
(folder data/fashion) and run:  python mnist/prepare_fashion_mnist.py --src <folder>
"""
import argparse, gzip, os, urllib.request
import numpy as np

BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]


def read_idx(path):
    with gzip.open(path, "rb") as fh:
        data = fh.read()
    ndim = int.from_bytes(data[0:4], "big") & 0xFF
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


ap = argparse.ArgumentParser(); ap.add_argument("--src", default="data/fashion_raw"); ap.add_argument("--out", default="data/fashion_mnist.npz")
a = ap.parse_args(); os.makedirs(a.src, exist_ok=True); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
for fn in FILES:
    p = os.path.join(a.src, fn)
    if not os.path.exists(p):
        print("downloading", fn); urllib.request.urlretrieve(BASE + fn, p)
x_tr, y_tr, x_te, y_te = (read_idx(os.path.join(a.src, fn)) for fn in FILES)
assert x_tr.shape == (60000, 28, 28) and x_te.shape == (10000, 28, 28)
np.savez_compressed(a.out, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)
print("saved", a.out, x_tr.shape, x_te.shape)
