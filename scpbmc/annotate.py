"""Marker-based cell type annotation for PBMC.

Clusters are numbers until they are named. Labels here come from canonical
surface and lineage markers used routinely in the PBMC literature, scored per
cluster; nothing is assigned by cluster order or size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

#: Canonical PBMC lineage markers.
PBMC_MARKERS: dict[str, list[str]] = {
    "CD4 T":          ["IL7R", "CD3D", "CD3E", "CCR7", "LTB"],
    "CD8 T":          ["CD8A", "CD8B", "CD3D", "GZMK", "CCL5"],
    "NK":             ["GNLY", "NKG7", "KLRD1", "NCAM1", "PRF1"],
    "B":              ["MS4A1", "CD79A", "CD79B", "TCL1A", "BANK1"],
    "Plasma":         ["JCHAIN", "MZB1", "IGHG1", "DERL3"],
    "CD14 Monocyte":  ["CD14", "LYZ", "S100A8", "S100A9", "VCAN"],
    "CD16 Monocyte":  ["FCGR3A", "MS4A7", "CDKN1C", "LST1"],
    "Dendritic":      ["FCER1A", "CST3", "CLEC10A", "CD1C"],
    "pDC":            ["LILRA4", "PLD4", "IRF7", "SCT", "ITM2C"],
    "Platelet":       ["PPBP", "PF4", "TUBB1", "ITGA2B"],
    # Erythroid and proliferating populations are not classical PBMCs, but both
    # appear in real 10x blood data: residual red cells survive density-gradient
    # separation, and plasmablasts/activated lymphocytes cycle during infection.
    # Without entries for them their clusters are forced onto whichever
    # unrelated type happens to score highest, which is how a haemoglobin-high
    # cluster ends up mislabelled.
    "Erythroid":      ["HBB", "HBA1", "HBA2", "ALAS2", "SLC4A1"],
    "Proliferating":  ["MKI67", "STMN1", "TUBA1B", "TYMS", "TOP2A"],
}


def score_cell_types(adata: AnnData, groupby: str = "leiden",
                     markers: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Mean z-scored expression of each marker set, per cluster.

    Scoring uses ``sc.tl.score_genes``, which subtracts the mean of a
    control set matched for expression level. Without that correction a set of
    highly expressed markers would score high in every cluster simply because
    its genes are abundant.

    Returns a cluster x cell-type score matrix.
    """
    markers = markers or PBMC_MARKERS
    present = {
        ct: [g for g in genes if g in adata.raw.var_names]
        for ct, genes in markers.items()
    }
    missing = [ct for ct, genes in present.items() if not genes]
    if missing:
        raise ValueError(f"no markers present in data for: {missing}")

    scores = {}
    for ct, genes in present.items():
        key = f"_score_{ct}"
        sc.tl.score_genes(adata, genes, score_name=key, use_raw=True)
        scores[ct] = adata.obs.groupby(groupby, observed=True)[key].mean()
        del adata.obs[key]

    return pd.DataFrame(scores)


def assign_labels(score_matrix: pd.DataFrame,
                  min_margin: float = 0.0) -> dict[str, str]:
    """Map each cluster to its best-scoring cell type.

    ``min_margin`` requires the winner to beat the runner-up by at least that
    much; clusters that do not clear it are labelled ``"Unassigned"`` rather
    than being given a confident-looking name they do not support.
    """
    labels = {}
    for cluster, row in score_matrix.iterrows():
        ordered = row.sort_values(ascending=False)
        best, second = ordered.index[0], ordered.iloc[1]
        margin = ordered.iloc[0] - second
        labels[str(cluster)] = best if margin >= min_margin else "Unassigned"
    return labels
