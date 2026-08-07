"""Graph-based clustering and marker gene detection."""
from __future__ import annotations

import pandas as pd
import scanpy as sc
from anndata import AnnData


def cluster_cells(adata: AnnData, resolution: float = 0.5,
                  key: str = "leiden", random_state: int = 0) -> AnnData:
    """Leiden community detection on the neighbour graph.

    Leiden rather than Louvain: Louvain can return communities that are
    internally disconnected, which for cell data means a "cluster" that is not
    one population. Leiden guarantees connected communities.

    ``resolution`` sets granularity -- higher splits more. It is a choice, not
    a fact about the data, so the value used is recorded alongside results.
    """
    sc.tl.leiden(adata, resolution=resolution, key_added=key,
                 random_state=random_state, flavor="igraph", n_iterations=2,
                 directed=False)
    return adata


def rank_markers(adata: AnnData, groupby: str = "leiden",
                 method: str = "wilcoxon", n_genes: int = 25) -> pd.DataFrame:
    """One-vs-rest marker test per cluster, returned as a tidy frame.

    Wilcoxon rank-sum rather than a t-test: single-cell expression is
    zero-inflated and far from normal, so a rank-based test is better
    calibrated. These p-values are descriptive -- the clusters were defined
    from the same data being tested, which inflates significance -- so markers
    are used for labelling, not as evidence of differential expression.
    """
    sc.tl.rank_genes_groups(adata, groupby=groupby, method=method)
    res = adata.uns["rank_genes_groups"]
    frames = []
    for cl in res["names"].dtype.names:
        frames.append(pd.DataFrame({
            "cluster": cl,
            "gene": res["names"][cl][:n_genes],
            "score": res["scores"][cl][:n_genes],
            "log2fc": res["logfoldchanges"][cl][:n_genes],
            "pval_adj": res["pvals_adj"][cl][:n_genes],
        }))
    return pd.concat(frames, ignore_index=True)
