"""Rule out technical explanations for the per-patient treatment response.

Three independent checks, none of which use clustering or gene-set scores:

  1. Sample labels   - does every GSM's patient/visit/site in src/config.py match the tag
                       in its GEO file name (e.g. GSM7120452_P1_V3_L)?
  2. Pseudobulk      - per-sample counts-per-million of hallmark psoriasis genes, summed over
                       keratinocytes only. Raw counts, no scoring, no clusters involved.
  3. Ambient RNA     - S100A8/S100A9 are extremely abundant in lesional skin and can leak into
                       every droplet. If fibroblasts / endothelial / T cells also "express" them
                       in lesional samples, part of the keratinocyte signal is ambient soup.

Output: results/sanity/{label_check.csv, pseudobulk_kc_cpm.csv, ambient_check.csv}
Usage:  python scripts/06_sanity_checks.py
"""
import re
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

PSO_GENES = ["S100A7", "S100A8", "S100A9", "DEFB4A", "KRT16", "KRT17", "SERPINB4", "PI3", "IL36G"]
NORMAL_KC_GENES = ["KRT1", "KRT10", "LOR", "FLG"]          # tend to drop in psoriatic epidermis
AMBIENT_GENES = ["S100A8", "S100A9", "KRT16", "DEFB4A"]
ORDER = {"D0_NL": 0, "D0_L": 1, "D3_L": 2, "D14_L": 3}


def sort_rows(df):
    return df.sort_values(["patient", "condition"],
                          key=lambda c: c.astype(str).map(ORDER) if c.name == "condition" else c.astype(str))


def label_check(out):
    rows = []
    raw = C.RAW_DIR / "GSE228421"
    names = {}
    for f in raw.iterdir() if raw.exists() else []:
        m = re.match(r"(GSM\d+)_(P\d+)_(V\d)_(NL|L)\b", f.name)
        if m:
            names[m.group(1)] = m.group(2, 3, 4)
    for gsm, (p, v, s) in C.GSE228421_SAMPLES.items():
        f = names.get(gsm)
        rows.append({"gsm": gsm, "config": f"{p}_{v}_{s}", "filename": "_".join(f) if f else "not found",
                     "match": bool(f) and f == (p, v, s)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "label_check.csv", index=False)
    bad = df[~df["match"]]
    print(f"\n[1] Sample labels: {int(df['match'].sum())}/{len(df)} GSMs match their file names")
    if len(bad):
        print(bad.to_string(index=False))


def cpm_table(adata, mask, genes, group_cols):
    X = adata.layers["counts"] if "counts" in adata.layers else adata.X
    X = X[mask]
    obs = adata.obs.loc[mask, group_cols].astype(str)
    genes = [g for g in genes if g in adata.var_names]
    gidx = [adata.var_names.get_loc(g) for g in genes]
    out = []
    for key, idx in obs.groupby(group_cols).groups.items():
        rows = obs.index.get_indexer(idx)
        tot = float(X[rows].sum())
        sub = X[rows][:, gidx]
        sums = np.asarray(sub.sum(axis=0)).ravel() if sp.issparse(sub) else sub.sum(axis=0)
        rec = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
        rec["n_cells"] = len(rows)
        rec.update({g: round(float(1e6 * s / tot), 1) for g, s in zip(genes, sums)})
        out.append(rec)
    return pd.DataFrame(out)


def main():
    out = C.RESULTS_DIR / "sanity"
    out.mkdir(parents=True, exist_ok=True)
    label_check(out)

    inp = C.PROC_DIR / "gse228421_labelled.h5ad"
    if not inp.exists():
        inp = C.PROC_DIR / "gse228421_annot.h5ad"
    adata = sc.read_h5ad(inp)
    pd.set_option("display.width", 200)

    kc = (adata.obs["compartment"].astype(str) == "Keratinocyte").to_numpy()
    pb = sort_rows(cpm_table(adata, kc, PSO_GENES + NORMAL_KC_GENES, ["patient", "condition"]))
    pb.to_csv(out / "pseudobulk_kc_cpm.csv", index=False)
    print("\n[2] Keratinocyte pseudobulk, counts per million (raw counts; no clusters or scores used).")
    print("    Psoriasis genes should be high in D0_L and fall in responders; KRT1/KRT10 the opposite.")
    print(pb.to_string(index=False))

    non_kc = adata.obs["celltype"].astype(str).isin(["Fibroblast", "Endothelial", "T_cell"]).to_numpy()
    amb = sort_rows(cpm_table(adata, non_kc, AMBIENT_GENES, ["patient", "condition"]))
    amb.to_csv(out / "ambient_check.csv", index=False)
    print("\n[3] Same genes in fibroblasts + endothelial + T cells, which should NOT make them.")
    print("    Values well above the D0_NL row of the same patient in lesional samples = ambient RNA.")
    print(amb.to_string(index=False))
    print(f"\nWrote {out}/label_check.csv, pseudobulk_kc_cpm.csv, ambient_check.csv")


if __name__ == "__main__":
    main()
