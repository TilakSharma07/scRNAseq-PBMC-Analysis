"""scpbmc - reusable steps for a 10X PBMC single-cell analysis.

The analysis logic lives here as plain functions over AnnData objects so it can
be unit-tested and reused from a notebook; scripts/ only sequences them.
"""

__version__ = "1.0.0"

from scpbmc.qc import (
    annotate_qc_metrics,
    filter_cells,
    filter_genes,
    suggest_mito_threshold,
)
from scpbmc.preprocess import normalise, select_hvgs, reduce_dimensions
from scpbmc.cluster import cluster_cells, rank_markers
from scpbmc.annotate import PBMC_MARKERS, score_cell_types, assign_labels

__all__ = [
    "annotate_qc_metrics", "filter_cells", "filter_genes",
    "suggest_mito_threshold", "normalise", "select_hvgs", "reduce_dimensions",
    "cluster_cells", "rank_markers", "PBMC_MARKERS", "score_cell_types",
    "assign_labels",
]
