#!/usr/bin/env bash
# Fetch the GSE149689 10x triplet from GEO into data/.
#
# Lee et al. 2020, Science Immunology 5:eabd1554 -- PBMC from COVID-19,
# influenza and healthy donors. ~450 MB total.
#
# GEO prefixes supplementary files with the accession, but scanpy's read_10x_mtx
# expects the bare CoreNames (matrix.mtx.gz / features.tsv.gz / barcodes.tsv.gz),
# so each file is renamed on arrival.
set -euo pipefail

DATA_DIR="${1:-data}"
BASE="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE149nnn/GSE149689/suppl"

mkdir -p "$DATA_DIR"

for name in matrix.mtx.gz features.tsv.gz barcodes.tsv.gz; do
    dest="$DATA_DIR/$name"
    if [ -s "$dest" ]; then
        echo "  $name already present, skipping"
        continue
    fi
    echo "  fetching $name ..."
    # --fail so an HTML error page is never silently saved as a .gz; download to
    # a temp name and move only on success, so an interrupted run cannot leave a
    # truncated file that looks complete to the next one.
    curl -sSL --fail --retry 3 -o "$dest.part" "$BASE/GSE149689_$name"
    mv "$dest.part" "$dest"
done

echo
echo "Verifying gzip integrity:"
for name in matrix.mtx.gz features.tsv.gz barcodes.tsv.gz; do
    gzip -t "$DATA_DIR/$name" && echo "  $name OK ($(du -h "$DATA_DIR/$name" | cut -f1))"
done

echo
echo "Done. Next: python scripts/00_prepare_data.py --data-dir $DATA_DIR"
