"""Write five aligned, processed synthetic assays and a separate domain annotation file."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def generate(folder, seed=7):
    root = Path(folder)
    root.mkdir(exist_ok=True, parents=True)
    if any(root.iterdir()):
        raise FileExistsError("Choose an empty directory for simulated assays")
    rng = np.random.default_rng(seed)
    row, col = np.mgrid[0:12, 0:12]
    xy = np.column_stack((col.ravel(), row.ravel())).astype("float32")
    n = len(xy)
    ids = np.array([f"spot-{i:03d}" for i in range(n)])
    tissue = np.floor((xy[:, 0] + 1.25 * np.sin(xy[:, 1] / 2)) / 4).astype(int).clip(0, 2)
    state = np.column_stack((np.eye(3)[tissue], (xy - 5.5) / 6))
    for i, (name, d) in enumerate(
        [("RNA", 16), ("ADT", 9), ("ATAC", 12), ("H3K27ac", 8), ("H3K27me3", 7)]
    ):
        noise = rng.normal(size=(n, d)) * (0.2 + 0.05 * i)
        x = state @ rng.normal(size=(5, d)) + noise
        x = ((x - x.mean(axis=0)) / x.std(axis=0)).astype("float32")
        order = rng.permutation(n) if i else np.arange(n)
        matrix = sparse.csr_matrix(x[order]) if name == "ATAC" else x[order]
        a = ad.AnnData(
            X=matrix,
            obs=pd.DataFrame(index=ids[order]),
            var=pd.DataFrame(index=[f"{name}_{j}" for j in range(d)]),
        )
        a.obsm["spatial"] = xy[order]
        a.write_h5ad(root / f"{name}.h5ad", compression="gzip")
    pd.DataFrame({"spot_id": ids, "label": tissue}).to_csv(
        root / "labels.tsv", sep="\t", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    generate(args.output, args.seed)
