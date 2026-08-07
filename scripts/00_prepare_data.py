#!/usr/bin/env python3
"""Build an AnnData object from the GEO 10X triplet and attach sample metadata.

Source: GSE149689 (Lee et al. 2020, Science Immunology 5:eabd1554) -- PBMC
from COVID-19 patients, influenza patients and healthy controls.

The full matrix is 33,538 genes x 85,144 cells. This script subsamples to a
fixed number of cells per sample so the analysis runs on a laptop; the
subsample is stratified by donor and seeded, so it is reproducible and keeps
every donor represented rather than over-weighting the deeply sequenced ones.

    python scripts/00_prepare_data.py --data-dir data --cells-per-sample 800
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.io import mmread
from scipy.sparse import csr_matrix

# From GSE149689 series matrix; index = barcode suffix.
SAMPLE_META = {
    1:  ("nCoV 1",   "COVID-19",  "severe", 63, "M"),
    2:  ("nCoV 2",   "COVID-19",  "mild",   82, "F"),
    3:  ("Flu 1",    "Influenza", "severe", 68, "M"),
    4:  ("Flu 2",    "Influenza", "severe", 75, "F"),
    5:  ("Normal 1", "Healthy",   "healthy", 63, "F"),
    6:  ("Flu 3",    "Influenza", "severe", 70, "M"),
    7:  ("Flu 4",    "Influenza", "severe", 56, "F"),
    8:  ("Flu 5",    "Influenza", "severe", 78, "M"),
    9:  ("nCoV 3",   "COVID-19",  "severe", 67, "F"),
    10: ("nCoV 4",   "COVID-19",  "severe", 67, "F"),
    11: ("nCoV 5",   "COVID-19",  "mild",   46, "M"),
    12: ("nCoV 6",   "COVID-19",  "mild",   38, "F"),
    13: ("Normal 2", "Healthy",   "healthy", 54, "F"),
    14: ("Normal 3", "Healthy",   "healthy", 67, "F"),
    15: ("nCoV 7",   "COVID-19",  "severe", 73, "F"),
    16: ("nCoV 8",   "COVID-19",  "severe", 73, "F"),
    17: ("nCoV 9",   "COVID-19",  "mild",   61, "M"),
    18: ("nCoV 10",  "COVID-19",  "mild",   61, "M"),
    19: ("Normal 4", "Healthy",   "healthy", 62, "M"),
    20: ("nCoV 11",  "COVID-19",  "severe", 62, "F"),
}


def load_10x_triplet(data_dir: Path) -> sc.AnnData:
    """Read matrix.mtx.gz / features.tsv.gz / barcodes.tsv.gz into AnnData."""
    with gzip.open(data_dir / "matrix.mtx.gz", "rb") as fh:
        mat = mmread(fh)                      # genes x cells
    features = pd.read_csv(data_dir / "features.tsv.gz", sep="\t", header=None,
                           names=["ensembl", "symbol", "type"])
    barcodes = pd.read_csv(data_dir / "barcodes.tsv.gz", sep="\t", header=None,
                           names=["barcode"])

    adata = sc.AnnData(csr_matrix(mat.T.astype(np.float32)))   # cells x genes
    adata.var_names = features["symbol"].astype(str).values
    adata.var["ensembl"] = features["ensembl"].values
    adata.obs_names = barcodes["barcode"].astype(str).values
    adata.var_names_make_unique()
    return adata


def attach_metadata(adata: sc.AnnData) -> sc.AnnData:
    idx = adata.obs_names.str.rsplit("-", n=1).str[-1].astype(int)
    meta = pd.DataFrame(
        [SAMPLE_META[i] for i in idx],
        columns=["sample", "condition", "severity", "age", "sex"],
        index=adata.obs_names,
    )
    for col in meta:
        adata.obs[col] = pd.Categorical(meta[col]) if meta[col].dtype == object \
            else meta[col]
    return adata


def stratified_subsample(adata: sc.AnnData, per_sample: int,
                         seed: int = 0) -> sc.AnnData:
    """Take up to ``per_sample`` cells from each donor, seeded."""
    rng = np.random.default_rng(seed)
    keep = []
    for s in adata.obs["sample"].cat.categories:
        idx = np.flatnonzero(adata.obs["sample"] == s)
        keep.append(idx if len(idx) <= per_sample
                    else rng.choice(idx, per_sample, replace=False))
    return adata[np.sort(np.concatenate(keep))].copy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/pbmc_raw.h5ad"))
    ap.add_argument("--cells-per-sample", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    adata = attach_metadata(load_10x_triplet(args.data_dir))
    print(f"full matrix: {adata.n_obs:,} cells x {adata.n_vars:,} genes")

    adata = stratified_subsample(adata, args.cells_per_sample, args.seed)
    print(f"subsampled : {adata.n_obs:,} cells "
          f"({args.cells_per_sample}/donor, seed={args.seed})")
    print(adata.obs["condition"].value_counts().to_string())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(args.out, compression="gzip")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
