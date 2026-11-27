#!/usr/bin/env bash
# Download the processed 10x matrices for GSE228421 (~2.5 GB tar of MTX/TSV per sample).
# Raw FASTQs are NOT on GEO (the submitters routed them to dbGaP), so these
# CellRanger-style matrices are our starting point.
#
# Usage:  bash scripts/01_download_gse228421.sh            # uses $PSO_DATA_ROOT or ./data
# On PSC run this from a login/data-transfer node, not inside a compute job.
set -euo pipefail

ROOT="${PSO_DATA_ROOT:-$(cd "$(dirname "$0")/.." && pwd)/data}"
DEST="$ROOT/raw/GSE228421"
mkdir -p "$DEST"
cd "$DEST"

URL="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE228nnn/GSE228421/suppl/GSE228421_RAW.tar"
if [ ! -f GSE228421_RAW.tar ]; then
  echo "Downloading $URL"
  wget -c "$URL" -O GSE228421_RAW.tar
fi

echo "Extracting..."
tar -xf GSE228421_RAW.tar
ls -lh | head -40
echo
echo "Files per sample (expect matrix/barcodes/features for each of 20 GSMs):"
ls | grep -oE '^GSM[0-9]+' | sort | uniq -c

# Series matrix carries the per-sample characteristics; handy to cross-check src/config.py
wget -c "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE228nnn/GSE228421/matrix/GSE228421_series_matrix.txt.gz" \
  -O GSE228421_series_matrix.txt.gz || echo "(series matrix download failed; not essential)"
echo "Done -> $DEST"
echo "Once 02_load_qc.py has run successfully you can delete GSE228421_RAW.tar (2.5 GB) to save shared class storage."
