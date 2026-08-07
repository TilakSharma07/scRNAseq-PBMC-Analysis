#!/usr/bin/env python3
"""Full analysis: QC -> normalise -> cluster -> annotate -> composition test.

    python scripts/01_analyse.py

Writes figures to results/figures/, tables to results/tables/, and a run log
to results/run_log.json so every published number is traceable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

from scpbmc import (annotate_qc_metrics, filter_cells, filter_genes,
                    normalise, select_hvgs, reduce_dimensions,
                    cluster_cells, rank_markers, score_cell_types,
                    assign_labels, PBMC_MARKERS)

FIG = Path("results/figures")
TAB = Path("results/tables")
for d in (FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

sc.settings.verbosity = 1
sc.settings.figdir = str(FIG)

COND_COLOURS = {"Healthy": "#4C72B0", "Influenza": "#DD8452", "COVID-19": "#C44E52"}

# Minimum gap between the best and second-best cell-type score for a cluster to
# receive a label.
#
# Deliberately loose. The margin cannot be read as a confidence score, because
# score_genes values are not comparable across panels: closely related types
# share markers (CD4 T and CD8 T both carry CD3D/CD3E), so a real CD4 T cluster
# scores only slightly above CD8 T no matter how clean it is. A strict threshold
# therefore rejects exactly the well-defined lineages whose neighbours overlap,
# while doing nothing about a cluster whose true identity is missing from the
# panel entirely — that one scores low against everything and still "wins"
# somewhere. Missing populations are fixed by extending PBMC_MARKERS, not by
# raising this number; the guard is here only to catch genuine near-ties.
MIN_LABEL_MARGIN = 0.10


def qc_figure(adata, thresholds: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    axes[0].hist(adata.obs["n_genes"], bins=80, color="#4C72B0")
    axes[0].axvline(thresholds["min_genes"], color="#C44E52", ls="--", lw=1.2)
    axes[0].axvline(thresholds["max_genes"], color="#C44E52", ls="--", lw=1.2)
    axes[0].set(xlabel="Genes per cell", ylabel="Cells", title="Gene counts")

    # Log-spaced bins: linear bins on a log axis render as a few huge blocks
    # at the low end and hide the actual shape of the distribution.
    counts = np.asarray(adata.obs["total_counts"], dtype=float)
    counts = counts[counts > 0]
    axes[1].hist(counts, bins=np.logspace(np.log10(counts.min()),
                                          np.log10(counts.max()), 80),
                 color="#55A868")
    axes[1].set(xlabel="UMIs per cell", ylabel="Cells", title="Library size")
    axes[1].set_xscale("log")

    axes[2].scatter(adata.obs["total_counts"], adata.obs["pct_counts_mt"],
                    s=1.5, alpha=0.25, c="#4C72B0", rasterized=True)
    axes[2].axhline(thresholds["max_pct_mt"], color="#C44E52", ls="--", lw=1.2,
                    label=f"MAD threshold = {thresholds['max_pct_mt']:.1f}%")
    axes[2].set(xlabel="UMIs per cell", ylabel="Mitochondrial %",
                title="Mitochondrial content")
    axes[2].set_xscale("log")
    axes[2].legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Quality control: dashed lines are the applied cutoffs",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "01_qc_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def composition_figure(adata) -> pd.DataFrame:
    """Cell type proportion per donor, grouped by condition."""
    comp = (adata.obs.groupby(["sample", "cell_type"], observed=True)
            .size().unstack(fill_value=0))
    comp = comp.div(comp.sum(axis=1), axis=0) * 100
    cond = (adata.obs.groupby("sample", observed=True)["condition"]
            .first().reindex(comp.index))

    order = ["Healthy", "Influenza", "COVID-19"]
    comp = comp.loc[cond.sort_values(key=lambda s:
                    s.map({c: i for i, c in enumerate(order)})).index]
    cond = cond.reindex(comp.index)

    fig, ax = plt.subplots(figsize=(11, 5))
    bottom = np.zeros(len(comp))
    cmap = plt.get_cmap("tab20")
    for i, ct in enumerate(comp.columns):
        ax.bar(range(len(comp)), comp[ct], bottom=bottom, label=ct,
               color=cmap(i % 20), width=0.8)
        bottom += comp[ct].values
    ax.set_xticks(range(len(comp)))
    ax.set_xticklabels([f"{s}\n({c})" for s, c in zip(comp.index, cond)],
                       rotation=90, fontsize=7)
    ax.set(ylabel="% of cells", ylim=(0, 100),
           title="Cell type composition per donor")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False,
              fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "05_composition.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return comp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=Path("results/pbmc_raw.h5ad"))
    ap.add_argument("--resolution", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    log: dict = {"resolution": args.resolution, "seed": args.seed}

    adata = sc.read_h5ad(args.input)
    log["input_cells"], log["input_genes"] = int(adata.n_obs), int(adata.n_vars)

    # ---- QC ----------------------------------------------------------------
    adata = annotate_qc_metrics(adata)
    max_genes = int(np.percentile(adata.obs["n_genes"], 98))
    from scpbmc.qc import suggest_mito_threshold
    thresholds = {"min_genes": 200, "max_genes": max_genes,
                  "max_pct_mt": suggest_mito_threshold(adata)}
    qc_figure(adata, thresholds)

    adata, cell_report = filter_cells(adata)
    adata, gene_report = filter_genes(adata)
    log["qc"] = {**cell_report, **gene_report}
    print(json.dumps(log["qc"], indent=2))

    # ---- normalise, cluster ------------------------------------------------
    adata = normalise(adata)
    adata = select_hvgs(adata)
    # Subsetting to HVGs carries .raw across unchanged, so the full
    # normalised matrix stays available for marker scoring and plotting.
    hvg = adata[:, adata.var["highly_variable"]].copy()
    assert hvg.raw is not None and hvg.raw.n_vars == adata.n_vars
    hvg = reduce_dimensions(hvg, random_state=args.seed)
    hvg = cluster_cells(hvg, resolution=args.resolution,
                        random_state=args.seed)
    log["n_clusters"] = int(hvg.obs["leiden"].nunique())

    # ---- annotate ----------------------------------------------------------
    scores = score_cell_types(hvg)
    # Require the winning cell type to beat the runner-up by a real margin.
    # With min_margin=0 a cluster scoring 0.06 vs 0.03 is labelled as confidently
    # as one scoring 3.40 vs 0.33, and the resulting UMAP looks far more certain
    # than the data supports. Clusters below the threshold are shown as
    # "Unassigned", which is the honest answer for a population this panel does
    # not describe.
    labels = assign_labels(scores, min_margin=MIN_LABEL_MARGIN)
    hvg.obs["cell_type"] = pd.Categorical(
        [labels[c] for c in hvg.obs["leiden"].astype(str)])
    scores.to_csv(TAB / "cluster_celltype_scores.tsv", sep="\t")
    # Report the evidence behind each label, not just the verdict: the winning
    # score and its margin over the runner-up let a reader see which clusters
    # are solid and which are borderline, instead of taking the threshold on
    # trust. Ordering by margin puts the assignments worth checking at the top.
    # Sort each row's scores descending as a plain array. Doing this with
    # `apply(lambda r: r.nlargest(2), axis=1)` looks equivalent but is not:
    # each row returns a Series keyed by cell type, and pandas aligns those
    # into columns by name, so column 1 is the alphabetically-second cell type
    # rather than the second-highest score.
    srt = np.sort(scores.to_numpy(), axis=1)[:, ::-1]
    label_table = pd.DataFrame({
        "cluster": [str(c) for c in scores.index],
        "cell_type": [labels[str(c)] for c in scores.index],
        "best_match": scores.idxmax(axis=1).values,
        "score": srt[:, 0].round(3),
        "margin": (srt[:, 0] - srt[:, 1]).round(3),
        "n_cells": [int((hvg.obs["leiden"].astype(str) == str(c)).sum())
                    for c in scores.index],
    }).sort_values("margin")
    label_table.to_csv(TAB / "cluster_labels.tsv", sep="\t", index=False)
    log["cell_types"] = hvg.obs["cell_type"].value_counts().to_dict()

    markers = rank_markers(hvg, groupby="leiden")
    markers.to_csv(TAB / "cluster_markers.tsv", sep="\t", index=False)

    # ---- figures -----------------------------------------------------------
    for colour, name, kwargs in [
        ("leiden",     "02_umap_clusters",  dict(legend_loc="on data")),
        ("cell_type",  "03_umap_celltypes", dict(legend_loc="right margin")),
        ("condition",  "04_umap_condition",
         dict(legend_loc="right margin", palette=COND_COLOURS)),
    ]:
        fig = sc.pl.umap(hvg, color=colour, show=False, return_fig=True,
                         title=colour.replace("_", " ").title(),
                         frameon=False, **kwargs)
        fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    marker_genes = {ct: [g for g in gs if g in hvg.raw.var_names][:3]
                    for ct, gs in PBMC_MARKERS.items()}
    fig = sc.pl.dotplot(hvg, marker_genes, groupby="cell_type", use_raw=True,
                        show=False, return_fig=True, standard_scale="var")
    fig.savefig(FIG / "06_marker_dotplot.png", dpi=300, bbox_inches="tight")
    plt.close("all")

    comp = composition_figure(hvg)
    comp.to_csv(TAB / "composition_per_donor.tsv", sep="\t")

    # ---- composition test --------------------------------------------------
    # Proportions are compared per donor, not per cell: cells from one donor
    # are not independent observations, so a cell-level test would be
    # pseudoreplication and would return implausibly small p-values.
    from scipy.stats import mannwhitneyu
    cond = (hvg.obs.groupby("sample", observed=True)["condition"]
            .first().reindex(comp.index))
    rows = []
    for ct in comp.columns:
        cov = comp.loc[cond == "COVID-19", ct]
        hea = comp.loc[cond == "Healthy", ct]
        if len(cov) >= 3 and len(hea) >= 3:
            u, p = mannwhitneyu(cov, hea, alternative="two-sided")
            rows.append({"cell_type": ct,
                         "median_covid_pct": round(float(cov.median()), 2),
                         "median_healthy_pct": round(float(hea.median()), 2),
                         "n_covid": len(cov), "n_healthy": len(hea),
                         "u_statistic": float(u), "pvalue": float(p)})
    stats = pd.DataFrame(rows).sort_values("pvalue")
    if len(stats):
        # Benjamini-Hochberg across the cell types tested.
        m = len(stats)
        stats["padj"] = np.minimum.accumulate(
            (stats["pvalue"] * m / np.arange(1, m + 1))[::-1])[::-1].clip(0, 1)
    stats.to_csv(TAB / "composition_covid_vs_healthy.tsv", sep="\t", index=False)
    log["composition_test"] = stats.to_dict("records")

    hvg.write_h5ad("results/pbmc_analysed.h5ad", compression="gzip")
    Path("results/run_log.json").write_text(json.dumps(log, indent=2,
                                                       default=str))
    print(f"\n{log['n_clusters']} clusters; "
          f"{hvg.obs['cell_type'].nunique()} cell types assigned")
    print(stats.to_string(index=False) if len(stats) else "no composition test")


if __name__ == "__main__":
    main()
