"""Build the two Colab notebooks in gpu/notebooks/ from gpu/gpu_benchmark.py (cells split at '# %%' markers), each
with its own first cell that selects the paper's runs. Run from the repository root:  python tools/make_notebooks.py
"""
import json, os

SRC = "gpu/gpu_benchmark.py"
CONFIGS = {
    "cifar10_unet.ipynb": ("CIFAR-10, U-Net (the paper's CIFAR-10 table)", '''import os
os.environ["BENCH_DATASET"] = "cifar10"
os.environ["BENCH_ARCH"] = "unet"
os.environ["BENCH_POOL"] = str(2 ** 17)   # F-SAC refit pool used in the paper (also the code default)
# Rows of the paper's CIFAR-10 table: 3 paired seeds; PSOT_k24 and FSAC_k24 were run with seed 0 only.
os.environ["BENCH_RUNS"] = ",".join(f"{a}:{s}" for s in range(3) for a in ("IND", "MBOT", "MACSEL", "SD", "PSOT_k128", "FSAC_k128")) \\
    + ",PSOT_k24:0,FSAC_k24:0"
# os.environ["BENCH_OUT"] = "/path/to/output"   # outside Colab (default in Colab: a folder in your Google Drive)
'''),
    "cifar10_sit.ipynb": ("CIFAR-10, SiT-S/2 transformer (the paper's SiT sentence)", '''import os
os.environ["BENCH_DATASET"] = "cifar10"
os.environ["BENCH_ARCH"] = "sit"            # SiT-S/2: hidden 384, depth 12, 6 heads, patch 2, adaLN-Zero
os.environ["BENCH_POOL"] = str(2 ** 13)    # F-SAC refit pool used for the SiT runs in the paper
os.environ["BENCH_RUNS"] = ",".join(f"{a}:{s}" for s in range(3) for a in ("IND", "SD", "FSAC_k128"))
# os.environ["BENCH_OUT"] = "/path/to/output"
'''),
}


def cells_from(path):
    text = open(path).read().split("\n")
    cells, cur, kind = [], [], None
    for line in text:
        if line.startswith("# %%"):
            if kind is not None:
                cells.append((kind, cur))
            kind, cur = ("markdown" if "[markdown]" in line else "code"), []
            continue
        cur.append(line)
    cells.append((kind, cur))
    out = []
    for kind, lines in cells:
        while lines and not lines[-1].strip():
            lines.pop()
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        out.append((kind, "\n".join(lines)))
    return out


def nb(cells):
    def cell(kind, src):
        c = dict(cell_type=kind, metadata={}, source=src.splitlines(keepends=True))
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        return c
    return dict(nbformat=4, nbformat_minor=5, cells=[cell(k, s) for k, s in cells],
                metadata=dict(accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                              language_info=dict(name="python")))


if __name__ == "__main__":
    body = cells_from(SRC)
    os.makedirs("gpu/notebooks", exist_ok=True)
    for name, (title, cfg) in CONFIGS.items():
        intro = (f"# {title}\n\nGenerated from `gpu/gpu_benchmark.py` by `tools/make_notebooks.py`; the code cells are that file, "
                 "unchanged. Runtime → GPU, then Run all. Finished runs are skipped and an interrupted run resumes from its "
                 "last checkpoint when you run all again.")
        json.dump(nb([("markdown", intro), ("code", cfg)] + body), open(f"gpu/notebooks/{name}", "w"), indent=1)
        print("wrote", f"gpu/notebooks/{name}")
