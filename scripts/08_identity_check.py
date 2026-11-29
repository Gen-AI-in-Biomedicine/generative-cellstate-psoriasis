"""Which patient does the duplicated day-0 library really belong to?

07_duplicate_check.py showed that the P2 and P3 day-0 files (lesional and non-lesional) are the
same cells sequenced at different depths. P2's and P3's day-3 and day-14 samples are distinct,
so they can be used as a genetic fingerprint for each person.

Some genes are switched on or off by a person's DNA, not by disease, so they act as an identity
tag in expression data:
  * sex:            XIST (female) vs RPS4Y1, DDX3Y, KDM5D, UTY, EIF1AY (male, chromosome Y)
  * gene deletions: GSTM1, GSTT1, UGT2B17, LCE3C are fully deleted in many people -> ~0 expression
  * HLA haplotype:  HLA-DRB3 / DRB4 / DRB5 are each present only on some HLA haplotypes
  * ERAP2:          a common variant makes the transcript decay -> ~0 expression in ~25% of people

Each patient's day-3 and day-14 samples should share one pattern. The duplicated day-0 library
belongs to whichever patient's pattern it matches.

Output: results/sanity/identity_markers.csv
"""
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

MARKERS = ["XIST", "RPS4Y1", "DDX3Y", "KDM5D", "UTY", "EIF1AY",
           "GSTM1", "GSTT1", "UGT2B17", "LCE3C", "HLA-DRB3", "HLA-DRB4", "HLA-DRB5", "ERAP2"]
ORDER = {"D0_NL": 0, "D0_L": 1, "D3_L": 2, "D14_L": 3}


def main():
    out = C.RESULTS_DIR / "sanity"
    out.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(C.PROC_DIR / "gse228421_loaded.h5ad")      # all cells, before QC/labels
    genes = [g for g in MARKERS if g in adata.var_names]
    missing = sorted(set(MARKERS) - set(genes))
    if missing:
        print(f"(not in this gene list: {missing})")
    X = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    gidx = [adata.var_names.get_loc(g) for g in genes]
    rows = []
    for s, idx in adata.obs.groupby("sample", observed=True).groups.items():
        r = adata.obs_names.get_indexer(idx)
        sub = X[r]
        tot = float(sub.sum())
        vals = np.asarray(sub[:, gidx].sum(axis=0)).ravel() / tot * 1e6
        o = adata.obs.loc[idx[0]]
        rows.append({"patient": o["patient"], "condition": o["condition"],
                     **{g: round(float(v), 1) for g, v in zip(genes, vals)}})
    df = pd.DataFrame(rows)
    df = df.sort_values(["patient", "condition"],
                        key=lambda c: c.astype(str).map(ORDER) if c.name == "condition" else c.astype(str))
    df.to_csv(out / "identity_markers.csv", index=False)
    pd.set_option("display.width", 250)
    print("Counts per million (all cells). Within a patient, D3_L and D14_L should agree on every marker;")
    print("the duplicated D0 rows belong to the patient whose D3/D14 pattern they match.\n")
    print(df.to_string(index=False))
    print(f"\nWrote {out}/identity_markers.csv")


if __name__ == "__main__":
    main()
