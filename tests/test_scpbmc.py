"""Unit tests for scpbmc.

Synthetic data with known structure is used so assertions test behaviour, not
whatever the real dataset happens to contain.
"""
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy.sparse import csr_matrix

from scpbmc.qc import (annotate_qc_metrics, filter_cells, filter_genes,
                       suggest_mito_threshold)
from scpbmc.preprocess import normalise, select_hvgs
from scpbmc.annotate import assign_labels, PBMC_MARKERS


@pytest.fixture
def toy():
    """300 cells x 60 genes; genes 0-2 are mitochondrial.

    Cells 0-9 are given a deliberately high mitochondrial load so QC has
    something unambiguous to remove.
    """
    rng = np.random.default_rng(0)
    X = rng.poisson(2.0, size=(300, 60)).astype(np.float32)
    X[:10, :3] *= 50                      # dying cells: MT-heavy
    adata = sc.AnnData(csr_matrix(X))
    adata.var_names = [f"MT-{i}" if i < 3 else f"GENE{i}" for i in range(60)]
    adata.obs_names = [f"cell{i}" for i in range(300)]
    return adata


class TestQCMetrics:
    def test_metrics_added(self, toy):
        a = annotate_qc_metrics(toy)
        for col in ("n_genes", "total_counts", "pct_counts_mt"):
            assert col in a.obs
        assert a.var["mt"].sum() == 3

    def test_mito_percent_is_a_percentage(self, toy):
        a = annotate_qc_metrics(toy)
        assert (a.obs["pct_counts_mt"] >= 0).all()
        assert (a.obs["pct_counts_mt"] <= 100).all()

    def test_dying_cells_have_highest_mito(self, toy):
        a = annotate_qc_metrics(toy)
        assert a.obs["pct_counts_mt"][:10].min() > a.obs["pct_counts_mt"][10:].max()


class TestMitoThreshold:
    def test_threshold_separates_the_spiked_cells(self, toy):
        a = annotate_qc_metrics(toy)
        thr = suggest_mito_threshold(a)
        assert (a.obs["pct_counts_mt"][:10] > thr).all()

    def test_threshold_is_clipped(self, toy):
        a = annotate_qc_metrics(toy)
        assert 5.0 <= suggest_mito_threshold(a) <= 25.0

    def test_mad_resists_the_outlier_tail(self):
        """An SD-based cutoff is dragged up by outliers; MAD is not."""
        pct = np.concatenate([np.full(90, 5.0), np.full(10, 90.0)])
        a = sc.AnnData(csr_matrix(np.ones((100, 2), dtype=np.float32)))
        a.obs["pct_counts_mt"] = pct
        mad_thr = suggest_mito_threshold(a, ceiling=100.0)
        sd_thr = pct.mean() + 3 * pct.std()
        assert mad_thr < sd_thr


class TestFiltering:
    def test_report_accounting_adds_up(self, toy):
        a = annotate_qc_metrics(toy)
        out, rep = filter_cells(a)
        assert rep["cells_after"] == out.n_obs
        assert rep["cells_after"] <= rep["cells_before"]

    def test_high_mito_cells_removed(self, toy):
        a = annotate_qc_metrics(toy)
        out, rep = filter_cells(a)
        assert rep["removed_high_mito"] >= 10
        assert not any(n.startswith("cell") and int(n[4:]) < 10
                       for n in out.obs_names)

    def test_requires_metrics_first(self, toy):
        with pytest.raises(ValueError, match="annotate_qc_metrics"):
            filter_cells(toy)

    def test_gene_filter_drops_all_zero_genes(self):
        X = np.zeros((50, 10), dtype=np.float32)
        X[:, :5] = 3
        a = sc.AnnData(csr_matrix(X))
        a.var_names = [f"G{i}" for i in range(10)]
        out, rep = filter_genes(a, min_cells=3)
        assert rep["genes_after"] == 5


class TestNormalise:
    def test_counts_layer_preserved(self, toy):
        a = normalise(annotate_qc_metrics(toy))
        assert "counts" in a.layers
        # layer must still be integer counts, not the log values
        assert a.layers["counts"].max() > a.X.max()

    def test_totals_equalised_before_log(self):
        X = np.array([[1, 1, 2], [10, 10, 20]], dtype=np.float32)
        a = sc.AnnData(csr_matrix(X))
        a.var_names = ["A", "B", "C"]
        out = normalise(a, target_sum=1e4)
        # after expm1 the row sums should match target_sum
        rows = np.expm1(out.X.toarray()).sum(axis=1)
        assert np.allclose(rows, 1e4, rtol=1e-3)

    def test_hvg_flag_count(self, toy):
        a = select_hvgs(normalise(annotate_qc_metrics(toy)), n_top_genes=20)
        assert a.var["highly_variable"].sum() == 20


class TestAnnotation:
    def test_marker_panel_is_sane(self):
        assert len(PBMC_MARKERS) >= 8
        for ct, genes in PBMC_MARKERS.items():
            assert len(genes) >= 3, ct
            assert all(g.isupper() for g in genes), ct

    def test_argmax_label(self):
        m = pd.DataFrame({"B": [0.1, 0.9], "NK": [0.8, 0.2]}, index=["0", "1"])
        assert assign_labels(m) == {"0": "NK", "1": "B"}

    def test_margin_forces_unassigned(self):
        m = pd.DataFrame({"B": [0.50], "NK": [0.49]}, index=["0"])
        assert assign_labels(m, min_margin=0.2) == {"0": "Unassigned"}
        assert assign_labels(m, min_margin=0.0) == {"0": "B"}
