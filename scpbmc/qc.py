"""Quality control for droplet-based single-cell data.

Three signals separate real cells from debris and doublets:

* **counts per cell** - very low means an empty droplet that caught ambient
  RNA; very high suggests two cells captured together.
* **genes per cell** - same logic, less sensitive to sequencing depth.
* **mitochondrial fraction** - stressed or lysed cells leak cytoplasmic mRNA
  while mitochondria stay trapped in the droplet, so the mitochondrial share
  rises. A high fraction marks a dying cell, not a cell type.

Thresholds are data-driven rather than copied from a tutorial: the default
mitochondrial cutoff comes from the distribution of the sample itself.
"""
from __future__ import annotations

import numpy as np
import scanpy as sc
from anndata import AnnData


def annotate_qc_metrics(adata: AnnData, mito_prefix: str = "MT-") -> AnnData:
    """Add per-cell QC columns in place and return the object.

    Adds ``n_genes``, ``total_counts`` and ``pct_counts_mt`` to ``adata.obs``.
    """
    adata.var["mt"] = adata.var_names.str.upper().str.startswith(mito_prefix)
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
    )
    adata.obs["n_genes"] = adata.obs["n_genes_by_counts"]
    return adata


def suggest_mito_threshold(adata: AnnData, n_mads: float = 3.0,
                           floor: float = 5.0, ceiling: float = 25.0) -> float:
    """Median + n_mads * MAD of the mitochondrial percentage, clipped.

    The median absolute deviation is used instead of the standard deviation
    because the dying-cell tail is exactly the thing being detected -- it would
    inflate an SD-based threshold and let the worst cells through.

    The result is clipped to ``[floor, ceiling]`` so a very clean sample does
    not get an implausibly tight cutoff and a very poor one does not get a
    permissive one.
    """
    pct = np.asarray(adata.obs["pct_counts_mt"], dtype=float)
    med = float(np.median(pct))
    mad = float(np.median(np.abs(pct - med)))
    # 1.4826 rescales MAD to be a consistent estimator of sigma for normal data.
    thr = med + n_mads * 1.4826 * mad
    return float(np.clip(thr, floor, ceiling))


def filter_cells(adata: AnnData, min_genes: int = 200,
                 max_genes: int | None = None,
                 max_pct_mt: float | None = None) -> tuple[AnnData, dict]:
    """Drop low-quality cells. Returns the filtered object and a count report.

    ``max_genes`` defaults to the 98th percentile of the observed distribution,
    which removes the extreme upper tail (likely doublets) without hard-coding
    a number that only suits one chemistry or tissue.
    """
    if "pct_counts_mt" not in adata.obs:
        raise ValueError("run annotate_qc_metrics() first")

    n0 = adata.n_obs
    if max_genes is None:
        max_genes = int(np.percentile(adata.obs["n_genes"], 98))
    if max_pct_mt is None:
        max_pct_mt = suggest_mito_threshold(adata)

    low  = adata.obs["n_genes"] < min_genes
    high = adata.obs["n_genes"] > max_genes
    mito = adata.obs["pct_counts_mt"] > max_pct_mt

    keep = ~(low | high | mito)
    report = {
        "cells_before": int(n0),
        "removed_few_genes": int(low.sum()),
        "removed_many_genes": int(high.sum()),
        "removed_high_mito": int(mito.sum()),
        "cells_after": int(keep.sum()),
        "min_genes": int(min_genes),
        "max_genes": int(max_genes),
        "max_pct_mt": round(float(max_pct_mt), 2),
    }
    return adata[keep].copy(), report


def filter_genes(adata: AnnData, min_cells: int = 3) -> tuple[AnnData, dict]:
    """Drop genes seen in fewer than ``min_cells`` cells."""
    n0 = adata.n_vars
    sc.pp.filter_genes(adata, min_cells=min_cells)
    return adata, {"genes_before": int(n0), "genes_after": int(adata.n_vars),
                   "min_cells": int(min_cells)}
