# Single-Cell PBMC Atlas of COVID-19 and Influenza

[![CI](https://github.com/TilakSharma07/scRNAseq-PBMC-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/TilakSharma07/scRNAseq-PBMC-Analysis/actions/workflows/ci.yml)

Single-cell RNA-seq analysis of peripheral blood mononuclear cells from
COVID-19 patients, influenza patients, and healthy donors. Runs end-to-end from
the public 10x matrix through QC, clustering, marker-based cell-type
annotation, and a donor-level composition test.

**Dataset** — [GSE149689](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE149689)
(Lee et al., *Science Immunology* 2020): 20 donors — 11 COVID-19, 5 influenza,
4 healthy — pooled into a single 33,538 × 85,144 matrix. The pipeline
subsamples to at most 800 cells per donor before analysis, so no single deeply
sequenced donor dominates the clustering; this is a documented parameter
(`--cells-per-sample`), not a fixed choice.

## Quality control

15,738 cells in, **11,114 retained**.

| Filter | Cells removed |
|---|---:|
| Fewer than 200 genes | 2,271 |
| More than 3,998 genes (doublet-like) | 315 |
| Mitochondrial fraction > 21.83% | 2,971 |

![QC](results/figures/01_qc_metrics.png)

The mitochondrial cutoff is derived from the data (median + 3 MAD), not
hardcoded at the customary 5% or 10%. The scatter shows why that matters here:
the cells separate into two clear populations, and the MAD threshold lands
between them at 21.83%. A fixed 5% cutoff would have discarded a
large block of intact cells; a fixed 20% would have kept several hundred dying
ones. Genes detected in fewer than 3 cells are dropped, leaving
19,386 of 33,538.

## Clusters and cell types

Leiden clustering at resolution 0.5 gives **16
clusters**, annotated with `score_genes` against a panel of canonical markers.

![Cell types](results/figures/03_umap_celltypes.png)

| Cell type | Cells | Share |
|---|---:|---:|
| CD14 Monocyte | 3,687 | 33.2% |
| NK | 2,693 | 24.2% |
| CD4 T | 1,742 | 15.7% |
| B | 1,307 | 11.8% |
| Platelet | 840 | 7.6% |
| CD16 Monocyte | 402 | 3.6% |
| Erythroid | 250 | 2.2% |
| Proliferating | 181 | 1.6% |
| pDC | 12 | 0.1% |

Every label is checked against the marker panel rather than asserted:

![Markers](results/figures/06_marker_dotplot.png)

`results/tables/cluster_labels.tsv` reports each cluster's winning score, its
margin over the runner-up, and its size, sorted so the borderline assignments
come first. Two points a reader should know rather than discover:

- **Eight of 16 clusters map to CD14 monocytes.** Resolution
  0.5 splits the monocyte compartment further than this marker
  panel can name. Those are real subpopulations — activation states within
  monocytes — but distinguishing them needs a panel built for that question,
  so they are reported honestly as one type rather than given invented labels.
- **Thin margins:** Proliferating (margin 0.17), CD4 T (margin 0.25). CD4 T is thin because CD4 and CD8 panels share
  CD3D/CD3E, so a genuine CD4 cluster scores only slightly above CD8 no matter
  how clean it is. The margin measures panel overlap, not label quality.

## Composition shifts

Cell-type proportions were computed per donor, then compared between COVID-19
and healthy donors with a Mann-Whitney U test (BH-corrected across cell types).
Testing at the donor level rather than the cell level is the point: with ~11,000
cells and 15 donors, a cell-level test would treat every cell as an independent
observation and return implausibly small p-values for any difference at all.

| Cell type | COVID-19 (median) | Healthy (median) | padj |
|---|---:|---:|---:|
| Platelet | 7.65% | 1.27% | 0.040 |
| pDC | 0.00% | 0.26% | 0.040 |
| CD16 Monocyte | 0.39% | 6.11% | 0.079 |
| NK | 17.34% | 35.85% | 0.089 |
| CD4 T | 14.93% | 24.24% | 0.406 |
| Proliferating | 2.01% | 0.92% | 0.420 |
| CD14 Monocyte | 29.82% | 26.22% | 0.529 |
| Erythroid | 0.14% | 0.17% | 0.753 |
| B | 10.83% | 9.75% | 0.753 |

![Composition](results/figures/05_composition.png)

Two shifts are significant at padj < 0.05, and they differ in how much weight
they carry:

**Platelets are elevated** — 7.7% of cells
in COVID donors against 1.3% in healthy,
and the per-donor plot shows the effect is broad rather than driven by one
outlier. Platelet contamination of PBMC preparations tracks circulating platelet
activation, consistent with the coagulopathy of severe COVID-19.

**pDCs are depleted**, and this one needs a caveat stated up front: the entire
pDC compartment is 12 cells. The pattern is clean — all 4 healthy
donors have pDCs, 8 of 11 COVID donors have none — and pDC depletion in acute
COVID-19 is a well-replicated finding. But a test on 12 cells detects
presence/absence, not magnitude, and this dataset cannot support a quantitative
claim about how much pDCs fall.

CD16 monocyte and NK depletion both trend in the direction reported for this
cohort but do not survive multiple-testing correction with n = 4 healthy donors.

## Why the annotation panel matters

The first version of this panel omitted pDC, erythroid, and proliferating
entries. Both findings above were invisible or wrong as a result: the pDC
cluster was labelled "Plasma", and a haemoglobin-high cluster was called
"Platelet" on a 0.03 margin. Adding the missing types moved that cluster to
Erythroid with a 5.42 margin and made the pDC depletion visible.

The lesson is in the code as a comment: a cluster whose true identity is absent
from the panel does not score low and get flagged — it scores low against
everything and still wins somewhere. Missing populations are fixed by extending
the panel, not by raising a confidence threshold.

## Reproducing

```bash
conda env create -f envs/environment.yml && conda activate scrna
bash scripts/download_data.sh          # ~450 MB from GEO
python scripts/00_prepare_data.py      # build AnnData, subsample per donor
python scripts/01_analyse.py           # QC -> clustering -> annotation -> tests
pytest tests/                          # 16 tests
```

Both scripts take `--seed` and write it to `results/run_log.json`; clustering
and UMAP are seeded, so a rerun reproduces the figures exactly. Every number
quoted above is written to that log by the step that computed it, so this
README is regenerated from a run rather than typed by hand.

## Layout

```
scpbmc/qc.py                 MAD-based thresholds, cell and gene filtering
scpbmc/preprocess.py         normalisation, HVG selection, PCA/neighbours/UMAP
scpbmc/cluster.py            Leiden clustering, marker ranking
scpbmc/annotate.py           marker panel, score-based label assignment
scripts/download_data.sh     fetch the 10x triplet from GEO
scripts/00_prepare_data.py   10x matrix + donor metadata -> AnnData
scripts/01_analyse.py        full analysis, writes figures/tables/run_log
tests/                       unit tests for QC and annotation logic
```
