"""Load every GSE228421 sample, attach metadata, run QC + doublet detection.

Output:  data/processed/gse228421_qc.h5ad   (raw counts in .X and .layers['counts'])
         results/qc/qc_summary_per_sample.csv
         results/qc/qc_violins_pre.png, qc_violins_post.png

Usage:   python scripts/02_load_qc.py [--raw-dir DIR] [--max-pct-mt 20]
"""
import argparse
import re
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="Variable names are not unique")
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _group_files(raw_dir: Path) -> dict:
    """Group GEO supplementary files by GSM id -> {'matrix':..., 'barcodes':..., 'features':..., 'h5':...}."""
    groups = {}
    for f in sorted(raw_dir.iterdir()):
        m = re.match(r"(GSM\d+)", f.name)
        if not m:
            continue
        g = groups.setdefault(m.group(1), {})
        name = f.name.lower()
        if name.endswith(".h5"):
            g["h5"] = f
        elif "matrix" in name and ".mtx" in name:
            g["matrix"] = f
        elif "barcode" in name:
            g["barcodes"] = f
        elif "feature" in name or "genes" in name:
            g["features"] = f
    return groups


def _read_sample(files: dict) -> ad.AnnData:
    if "h5" in files:
        a = sc.read_10x_h5(files["h5"])
        a.var_names_make_unique()
        return a
    missing = {"matrix", "barcodes", "features"} - files.keys()
    if missing:
        raise FileNotFoundError(f"missing {missing} in {files}")
    X = sp.csr_matrix(scipy.io.mmread(files["matrix"])).T.tocsr()  # genes x cells -> cells x genes
    bc = pd.read_csv(files["barcodes"], header=None, sep="\t")[0].astype(str).values
    feat = pd.read_csv(files["features"], header=None, sep="\t")
    gene_ids = feat[0].astype(str).values
    symbols = feat[1].astype(str).values if feat.shape[1] > 1 else gene_ids
    if X.shape != (len(bc), len(symbols)):
        raise ValueError(f"shape mismatch {X.shape} vs {len(bc)} barcodes x {len(symbols)} genes")
    a = ad.AnnData(X=X.astype(np.float32), obs=pd.DataFrame(index=bc),
                   var=pd.DataFrame({"gene_ids": gene_ids}, index=symbols))
    if feat.shape[1] > 2:  # 10x v3 features.tsv has a feature_type column; keep gene expression only
        keep = feat[2].astype(str).values == "Gene Expression"
        if keep.any():
            a = a[:, keep].copy()
    a.var_names_make_unique()
    return a


def _parse_label(gsm: str, filename: str):
    """Prefer the GEO table in config; fall back to parsing e.g. 'P1-V1_Non_Lesional'."""
    if gsm in C.GSE228421_SAMPLES:
        return C.GSE228421_SAMPLES[gsm]
    p = re.search(r"P(\d+)", filename)
    v = re.search(r"V(\d)", filename)
    site = "NL" if re.search(r"non", filename, re.I) else "L"
    if not (p and v):
        raise ValueError(f"cannot parse patient/visit from {filename}")
    return f"P{p.group(1)}", f"V{v.group(1)}", site


def load_all(raw_dir: Path) -> ad.AnnData:
    groups = _group_files(raw_dir)
    if not groups:
        raise SystemExit(f"No GSM* files found in {raw_dir}. Run scripts/01_download_gse228421.sh first.")
    adatas = {}
    for gsm, files in groups.items():
        patient, visit, site = _parse_label(gsm, next(iter(files.values())).name)
        a = _read_sample(files)
        n_raw = a.n_obs
        # GEO ships UNFILTERED 10x matrices here (millions of barcodes, almost all empty droplets).
        # Drop barcodes with fewer than min_genes detected genes before anything else, or QC
        # tries to process millions of empty droplets and appears to hang.
        n_genes = np.asarray((a.X > 0).sum(axis=1)).ravel()
        a = a[n_genes >= C.QC["min_genes"]].copy()
        day = C.VISIT_TO_DAY[visit]
        a.obs["gsm"] = gsm
        a.obs["patient"] = patient
        a.obs["visit"] = visit
        a.obs["day"] = day
        a.obs["site"] = site                                    # L = lesional, NL = non-lesional
        a.obs["condition"] = f"D{day}_{site}"                   # D0_NL, D0_L, D3_L, D14_L
        a.obs["sample"] = f"{patient}_D{day}_{site}"
        adatas[a.obs["sample"].iloc[0]] = a
        print(f"  {gsm}  {patient} {visit} (day {day}) {site:>2}: {n_raw:9d} barcodes -> "
              f"{a.n_obs:6d} cells with >= {C.QC['min_genes']} genes", flush=True)
    # inner join keeps genes present in every sample (should be identical for CellRanger output)
    adata = ad.concat(adatas, join="inner", label="sample_key", index_unique="-")
    adata.obs.drop(columns="sample_key", inplace=True)
    for col in ["gsm", "patient", "visit", "site", "condition", "sample"]:
        adata.obs[col] = adata.obs[col].astype("category")
    return adata


# ---------------------------------------------------------------------------
# QC
# ---------------------------------------------------------------------------
def _mad_outlier(x: pd.Series, nmads: float) -> pd.Series:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return (x < med - nmads * mad) | (x > med + nmads * mad)


def gene_floor(n_genes: np.ndarray, lo=250, hi=1200, default=500, seed=0) -> int:
    """Per-sample minimum-genes cutoff.

    The GEO matrices are unfiltered, so after the 200-gene pre-filter many samples still show
    a second, low mode (~200-600 genes) of ambient-RNA / damaged-cell barcodes below the real
    cells. Find the dip between the two modes on log10(genes); if there is no clear dip, use
    `default`. Returns an integer number of genes.
    """
    from scipy.stats import gaussian_kde
    x = np.log10(np.asarray(n_genes, dtype=float))
    x = x[np.isfinite(x)]
    if len(x) < 200:
        return default
    rng = np.random.default_rng(seed)
    if len(x) > 20000:
        x = rng.choice(x, 20000, replace=False)
    grid = np.linspace(x.min(), x.max(), 512)
    dens = gaussian_kde(x, bw_method=0.15)(grid)
    win = np.where((grid >= np.log10(lo)) & (grid <= np.log10(hi)))[0]
    if len(win) == 0:
        return default
    v = win[np.argmin(dens[win])]
    left, right = dens[:v].max() if v > 0 else 0, dens[v + 1:].max() if v < len(grid) - 1 else 0
    # a real valley between two real bumps (the low bump must be substantial, not tail noise)
    if left >= 0.1 * right and dens[v] < 0.7 * min(left, right):
        return int(round(10 ** grid[v]))
    return default


def qc(adata: ad.AnnData, args) -> ad.AnnData:
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    adata.var["ribo"] = adata.var_names.str.upper().str.match(r"^RP[SL]")
    adata.var["hb"] = adata.var_names.str.upper().str.match(r"^HB(?!P)")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"], inplace=True, log1p=True, percent_top=None)

    adata.obs["outlier"] = False
    adata.obs["gene_floor"] = 0
    for s, idx in adata.obs.groupby("sample", observed=True).groups.items():
        o = adata.obs.loc[idx]
        floor = args.min_genes if args.min_genes else gene_floor(o["n_genes_by_counts"].values)
        low = o["n_genes_by_counts"] < floor
        # MAD filters are computed on the cells above the floor; otherwise a big low-quality
        # mode drags the median down and the MAD filter can't see it.
        k = o[~low]
        out = np.ones(len(o), dtype=bool)
        out[~low.values] = (_mad_outlier(k["log1p_total_counts"], C.QC["nmads_counts"])
                     | _mad_outlier(k["log1p_n_genes_by_counts"], C.QC["nmads_counts"])
                     | (_mad_outlier(k["pct_counts_mt"], C.QC["nmads_mt"]) & (k["pct_counts_mt"] > k["pct_counts_mt"].median()))
                     | (k["pct_counts_mt"] > args.max_pct_mt)).to_numpy(dtype=bool)
        adata.obs.loc[idx, "outlier"] = out
        adata.obs.loc[idx, "gene_floor"] = floor
    # keep these as real bool / int columns: an object-dtype bool column turns `~col`
    # into -1/-2 integers instead of True/False, which broke the cell filter.
    adata.obs["outlier"] = adata.obs["outlier"].astype(bool)
    adata.obs["gene_floor"] = adata.obs["gene_floor"].astype(int)
    return adata


def doublets(adata: ad.AnnData) -> ad.AnnData:
    # scanpy >= 1.10 ships scrublet; run it per sample since doublets form within a 10x lane.
    # Some scanpy/anndata/scipy combinations break scrublet on sparse *arrays* (csr_array),
    # so hand it a classic csr_matrix. If scrublet still fails, stop the job: silently keeping
    # every doublet would contaminate all downstream results.
    adata.X = sp.csr_matrix(adata.X)
    sc.pp.scrublet(adata, batch_key="sample", random_state=C.SEED)
    # Scrublet picks its threshold per sample from a bimodal score histogram. When it can't
    # find one it calls nothing, so fall back to a fixed score cutoff for those samples.
    adata.obs["predicted_doublet"] = adata.obs["predicted_doublet"].astype(bool)
    adata.obs["doublet_rule"] = "scrublet_auto"
    for s, idx in adata.obs.groupby("sample", observed=True).groups.items():
        if not adata.obs.loc[idx, "predicted_doublet"].any():
            flag = adata.obs.loc[idx, "doublet_score"] > DOUBLET_SCORE_FALLBACK
            adata.obs.loc[idx, "predicted_doublet"] = flag.values
            adata.obs.loc[idx, "doublet_rule"] = f"score>{DOUBLET_SCORE_FALLBACK}"
            print(f"  [{s}] scrublet called no doublets; using doublet_score > {DOUBLET_SCORE_FALLBACK}"
                  f" -> {int(flag.sum())} doublets", flush=True)
    return adata


DOUBLET_SCORE_FALLBACK = 0.25


def violins(adata, path):
    keys = ["n_genes_by_counts", "total_counts", "pct_counts_mt"]
    fig, axes = plt.subplots(len(keys), 1, figsize=(max(8, 0.5 * adata.obs["sample"].nunique()), 9))
    for ax, k in zip(axes, keys):
        sc.pl.violin(adata, k, groupby="sample", rotation=90, ax=ax, show=False, stripplot=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=C.RAW_DIR / "GSE228421")
    ap.add_argument("--out", type=Path, default=C.PROC_DIR / "gse228421_qc.h5ad")
    ap.add_argument("--max-pct-mt", type=float, default=C.QC["max_pct_mt"])
    ap.add_argument("--reload", action="store_true", help="ignore the cached combined matrix")
    ap.add_argument("--min-genes", type=int, default=None,
                    help="fixed minimum genes per cell for every sample (default: per-sample valley detection)")
    args = ap.parse_args()
    qc_dir = C.RESULTS_DIR / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    cache = args.out.parent / "gse228421_loaded.h5ad"
    if cache.exists() and not args.reload:
        print(f"Using cached load {cache} (pass --reload to re-read the raw files)")
        adata = sc.read_h5ad(cache)
    else:
        print(f"Loading from {args.raw_dir}", flush=True)
        adata = load_all(args.raw_dir)
        adata.write_h5ad(cache)
    print(f"Combined: {adata.n_obs} cells x {adata.n_vars} genes", flush=True)

    print("Computing QC metrics...", flush=True)
    adata = qc(adata, args)
    print("Plotting QC violins...", flush=True)
    violins(adata, qc_dir / "qc_violins_pre.png")
    n_before = adata.obs.groupby("sample", observed=True).size().rename("cells_loaded")

    adata = adata[~adata.obs["outlier"].astype(bool).to_numpy()].copy()
    sc.pp.filter_genes(adata, min_cells=C.QC["min_cells"])
    print(f"Running scrublet on {adata.n_obs} cells (a few minutes)...", flush=True)
    adata = doublets(adata)
    n_dbl = adata.obs.groupby("sample", observed=True)["predicted_doublet"].sum().rename("doublets_removed")
    floors = adata.obs.groupby("sample", observed=True)["gene_floor"].first().rename("gene_floor")
    adata = adata[~adata.obs["predicted_doublet"].astype(bool).to_numpy()].copy()

    summary = pd.concat([
        n_before,
        floors,
        n_dbl,
        adata.obs.groupby("sample", observed=True).size().rename("cells_kept"),
        adata.obs.groupby("sample", observed=True)[["total_counts", "n_genes_by_counts", "pct_counts_mt"]].median()
             .add_prefix("median_"),
    ], axis=1)
    summary["pct_kept"] = (100 * summary["cells_kept"] / summary["cells_loaded"]).round(1)
    summary.to_csv(qc_dir / "qc_summary_per_sample.csv")
    print(summary.to_string())
    violins(adata, qc_dir / "qc_violins_post.png")

    adata.layers["counts"] = adata.X.copy()
    adata.uns["dataset"] = {"geo": "GSE228421", "treatment": C.TREATMENT}
    adata.write_h5ad(args.out, compression="gzip")
    print(f"Wrote {args.out}  ({adata.n_obs} cells x {adata.n_vars} genes)")


if __name__ == "__main__":
    main()
