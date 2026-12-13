"""Convert the four original MNIST .gz files into one mnist.npz.

    python mnist/prepare_mnist.py --src path/to/folder_with_gz --out data/mnist.npz

The folder must contain train-images-idx3-ubyte.gz, train-labels-idx1-ubyte.gz,
t10k-images-idx3-ubyte.gz and t10k-labels-idx1-ubyte.gz. MD5 checksums are verified.
Output arrays: x_train (60000, 28, 28) uint8, y_train (60000,), x_test (10000, 28, 28), y_test (10000,).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import os

import numpy as np

FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def read_idx(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        data = fh.read()
    magic = int.from_bytes(data[0:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    arr = np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim)
    return arr.reshape(dims)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/mnist.npz")
    a = ap.parse_args()
    for name, md5 in FILES.items():
        got = hashlib.md5(open(os.path.join(a.src, name), "rb").read()).hexdigest()
        if got != md5:
            raise SystemExit(f"checksum mismatch for {name}: {got} != {md5}")
    out = dict(
        x_train=read_idx(os.path.join(a.src, "train-images-idx3-ubyte.gz")),
        y_train=read_idx(os.path.join(a.src, "train-labels-idx1-ubyte.gz")),
        x_test=read_idx(os.path.join(a.src, "t10k-images-idx3-ubyte.gz")),
        y_test=read_idx(os.path.join(a.src, "t10k-labels-idx1-ubyte.gz")),
    )
    assert out["x_train"].shape == (60000, 28, 28) and out["x_test"].shape == (10000, 28, 28)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **out)
    print("wrote", a.out, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
