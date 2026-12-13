"""Prepare CelebA at 64x64 (standard protocol: center crop 140x140 of the 178x218 aligned faces, resize to 64x64) and
save it as an .npz of uint8 images (N, 3, 64, 64) for gpu_benchmark.py (BENCH_DATASET=celeba64, CELEBA_NPZ=...).

Option A (simplest): download "img_align_celeba.zip" (Kaggle: jessicali9530/celeba-dataset, or the official
  Google Drive link on mmlab.ie.cuhk.edu.hk/projects/CelebA.html), then
      python prepare_celeba64.py --src img_align_celeba.zip --out celeba64.npz
  (--src may also be the unzipped folder of .jpg files)
Option B: python prepare_celeba64.py --torchvision   (official download; often fails with a Drive quota error)
--n limits the number of images (default 60000: the first 50,000 are used for training, the rest for checks).
"""
import argparse, io, os, zipfile
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--src"); ap.add_argument("--out", default="celeba64.npz"); ap.add_argument("--n", type=int, default=60000)
ap.add_argument("--torchvision", action="store_true")
a = ap.parse_args()


def prep(img):
    img = img.convert("RGB"); w, h = img.size; c = 140
    img = img.crop(((w - c) // 2, (h - c) // 2, (w + c) // 2, (h + c) // 2)).resize((64, 64), Image.BICUBIC)
    return np.asarray(img, np.uint8).transpose(2, 0, 1)


out = []
if a.torchvision:
    import torchvision
    ds = torchvision.datasets.CelebA("./celeba_tv", split="train", download=True)
    for i in range(min(a.n, len(ds))): out.append(prep(ds[i][0]))
elif a.src and a.src.endswith(".zip"):
    with zipfile.ZipFile(a.src) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith(".jpg"))[:a.n]
        for i, nme in enumerate(names):
            out.append(prep(Image.open(io.BytesIO(z.read(nme)))))
            if i % 10000 == 0: print(i, "/", len(names))
elif a.src:
    names = sorted(f for f in os.listdir(a.src) if f.lower().endswith(".jpg"))[:a.n]
    for i, nme in enumerate(names):
        out.append(prep(Image.open(os.path.join(a.src, nme))))
        if i % 10000 == 0: print(i, "/", len(names))
else:
    raise SystemExit("give --src <zip or folder> or --torchvision")
x = np.stack(out); np.savez(a.out, x_train=x)
print("saved", a.out, x.shape)
