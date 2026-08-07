"""Normalisation, feature selection and dimensionality reduction."""
from __future__ import annotations

import scanpy as sc
from anndata import AnnData


def normalise(adata: AnnData, target_sum: float = 1e4) -> AnnData:
    """Library-size normalise, log-transform, and stash the raw counts.

    Counts per cell vary several-fold for purely technical reasons (droplet
    capture efficiency, sequencing depth), so raw counts are not comparable
    across cells. Scaling every cell to the same total and taking log1p makes
    them comparable and stabilises the mean-variance relationship.

    The pre-normalisation counts are kept in ``adata.layers["counts"]`` because
    differential-expression methods need them.
    """
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    adata.raw = adata
    return adata


def select_hvgs(adata: AnnData, n_top_genes: int = 2000) -> AnnData:
    """Flag highly variable genes.

    Most genes carry no information about cell identity; restricting downstream
    steps to variable genes improves signal and cuts compute. Selection uses
    the Seurat flavour, which bins genes by mean expression before ranking
    dispersion, so highly expressed genes do not dominate purely because
    variance scales with the mean.
    """
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor="seurat")
    return adata


def reduce_dimensions(adata: AnnData, n_pcs: int = 30, n_neighbors: int = 15,
                      random_state: int = 0) -> AnnData:
    """Scale, PCA, neighbour graph, UMAP.

    Regressing out total counts and mitochondrial percentage before scaling
    removes residual technical variation that would otherwise show up as
    structure in the embedding.
    """
    sc.pp.regress_out(adata, ["total_counts", "pct_counts_mt"])
    # Clipping guards against a handful of extreme values dominating the PCA.
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, svd_solver="arpack", n_comps=n_pcs,
              random_state=random_state)
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs,
                    random_state=random_state)
    sc.tl.umap(adata, random_state=random_state)
    return adata
