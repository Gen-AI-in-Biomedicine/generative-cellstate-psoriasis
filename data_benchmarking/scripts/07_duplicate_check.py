"""Are any two GEO samples actually the same library?

Triggered by 06_sanity_checks.py: P2 and P3 day-0 samples (both lesional and non-lesional)
have near-identical keratinocyte pseudobulk profiles, which two different people should not.

Two independent tests:
  1. Cell-barcode overlap. Every 10x lane has its own random set of ~10k cell barcodes out
     of ~6.8 million possible. Two different libraries share almost none (expected ~0.1%).
     The same library sequenced twice shares most of them.
  2. Whole-transcriptome pseudobulk correlation between every pair of samples (all genes,
     log CPM). Different patients: ~0.95-0.98. Same library: ~0.999+.

Also lists any non-gene features (e.g. hashtag "Antibody Capture") in the GEO feature files.

Input:  data/processed/gse228421_loaded.h5ad (cached by 02_load_qc.py, all barcodes >=200 genes)
Output: results/sanity/{barcode_overlap.csv, pseudobulk_correlation.csv}
"""
import gzip
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C


def main():
    out = C.RESULTS_DIR / "sanity"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    # ---- feature types present in the GEO files
    raw = C.RAW_DIR / "GSE228421"
    feats = sorted(raw.glob("*features*")) if raw.exists() else []
    if feats:
        with gzip.open(feats[0], "rt") as f:
            types = pd.Series([l.rstrip("\n").split("\t")[2] if l.count("\t") >= 2 else "?" for l in f]).value_counts()
        print(f"[0] Feature types in {feats[0].name}:\n{types.to_string()}\n")

    adata = sc.read_h5ad(C.PROC_DIR / "gse228421_loaded.h5ad")
    samples = adata.obs["sample"].astype(str)
    names_s = pd.Series(adata.obs_names, index=adata.obs_names)
    # use the 16-nt 10x cell barcode itself, so any sample prefix/suffix added before upload is ignored
    barcode = names_s.str.extract(r"([ACGT]{16})", expand=False).fillna(names_s.str.rsplit("-", n=1).str[0])
    sets = {s: set(barcode[samples == s]) for s in sorted(samples.unique())}

    # ---- 1. barcode overlap
    rows = []
    for a, b in itertools.combinations(sets, 2):
        inter = len(sets[a] & sets[b])
        rows.append({"sample_a": a, "sample_b": b, "n_a": len(sets[a]), "n_b": len(sets[b]),
                     "shared_barcodes": inter, "pct_of_smaller": round(100 * inter / min(len(sets[a]), len(sets[b])), 2)})
    ov = pd.DataFrame(rows).sort_values("pct_of_smaller", ascending=False)
    ov.to_csv(out / "barcode_overlap.csv", index=False)
    print("[1] Cell-barcode overlap, top 10 pairs (different libraries: ~0.1%; same library: most barcodes shared)")
    print(ov.head(10).to_string(index=False))

    # ---- 2. pseudobulk correlation (all genes, log1p CPM)
    X = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    names = list(sets)
    pb = np.vstack([np.asarray(X[(samples == s).to_numpy()].sum(axis=0)).ravel() for s in names])
    pb = np.log1p(pb / pb.sum(1, keepdims=True) * 1e6)
    keep = (pb > np.log1p(1)).any(0)
    corr = pd.DataFrame(np.corrcoef(pb[:, keep]), index=names, columns=names).round(4)
    corr.to_csv(out / "pseudobulk_correlation.csv")
    pairs = [(a, b, corr.loc[a, b]) for a, b in itertools.combinations(names, 2) if a.split("_")[0] != b.split("_")[0]]
    pairs = sorted(pairs, key=lambda x: -x[2])
    print("\n[2] Whole-transcriptome pseudobulk correlation, most similar pairs from DIFFERENT patients")
    print("    (different people are usually <= ~0.98; >0.995 suggests the same library)")
    for a, b, r in pairs[:6]:
        print(f"    {a:10s} vs {b:10s}  r = {r:.4f}")
    same_cond = [(a, b, corr.loc[a, b]) for a, b in itertools.combinations(names, 2)
                 if a.split("_", 1)[1] == b.split("_", 1)[1] and a.split("_")[0] != b.split("_")[0]]
    vals = np.array([r for *_, r in same_cond])
    print(f"    reference: all cross-patient pairs at the same condition: median r = {np.median(vals):.4f}, "
          f"range {vals.min():.4f}-{vals.max():.4f}")

    # ---- 3. per-barcode check for the top pair: same cells at different depth?
    a, b = ov.iloc[0]["sample_a"], ov.iloc[0]["sample_b"]
    shared = sorted(sets[a] & sets[b])
    if len(shared) > 100:
        tot = pd.Series(np.asarray(X.sum(axis=1)).ravel(), index=adata.obs_names)
        ia = pd.Series(barcode[(samples == a).to_numpy()].index, index=barcode[(samples == a).to_numpy()].values)
        ib = pd.Series(barcode[(samples == b).to_numpy()].index, index=barcode[(samples == b).to_numpy()].values)
        ia, ib = ia[~ia.index.duplicated()], ib[~ib.index.duplicated()]
        ta = tot[ia[shared].to_numpy()].to_numpy()
        tb = tot[ib[shared].to_numpy()].to_numpy()
        r = np.corrcoef(np.log1p(ta), np.log1p(tb))[0, 1]
        print(f"\n[3] {a} vs {b}: {len(shared)} shared barcodes; per-cell UMI totals correlate r = {r:.3f} "
              f"(same cells => high r), depth ratio median = {np.median(tb / ta):.2f}")
    print(f"\nWrote {out}/barcode_overlap.csv, pseudobulk_correlation.csv")


if __name__ == "__main__":
    main()
