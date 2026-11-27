"""Normalize, embed, cluster and give a first-pass cell-type annotation.

The annotation is marker-score based and meant as a draft: look at
results/annotation/cluster_markers.csv and the dotplot, then fix labels in
results/annotation/cluster_to_celltype.csv and rerun with --labels-csv.

Normalization matches scNODE's preprocess(): total-count to 1e4 then log1p.

Output:  data/processed/gse228421_annot.h5ad
         results/annotation/{umap_*.png, marker_dotplot.png, cluster_markers.csv,
                             cluster_to_celltype.csv, celltype_by_sample.csv}

Usage:   python scripts/03_annotate.py                                   # cluster + draft labels
         python scripts/03_annotate.py --labels-csv labels/cluster_labels_v1.csv
             # after review: reuses the saved clusters, applies the reviewed labels, drops clusters
             # labelled "Exclude", writes data/processed/gse228421_labelled.h5ad
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

# Canonical human skin markers. Psoriatic ("activated") keratinocytes get their own
# program because KRT16/KRT17/S100A7-9/DEFB4A are exactly what IL-23 blockade should switch off.
SKIN_MARKERS = {
    "KC_basal":          ["KRT5", "KRT14", "KRT15", "COL17A1"],
    "KC_differentiated": ["KRT1", "KRT10", "KRTDAP", "DMKN"],
    "KC_inflammatory":   ["KRT16", "KRT17", "S100A7", "S100A8", "S100A9", "DEFB4A", "SERPINB4"],
    "Fibroblast":        ["COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA"],
    "Endothelial":       ["PECAM1", "VWF", "CDH5", "AQP1"],
    "Lymphatic_EC":      ["LYVE1", "PROX1", "CCL21"],
    "Pericyte_SMC":      ["RGS5", "ACTA2", "TAGLN", "MYH11"],
    "Melanocyte":        ["PMEL", "MLANA", "TYRP1", "DCT"],
    "T_cell":            ["CD3D", "CD3E", "CD2", "TRAC"],
    "NK":                ["NKG7", "GNLY", "KLRD1"],
    "Myeloid":           ["CD14", "CD68", "LYZ", "AIF1", "CD1C", "HLA-DRA"],
    "Langerhans":        ["CD207", "CD1A"],
    "Mast":              ["TPSAB1", "CPA3", "KIT"],
    "B_plasma":          ["MS4A1", "CD79A", "JCHAIN"],
    "Sweat_gland":       ["DCD", "SCGB2A2", "SCGB1D2"],
}


COMPARTMENT = {
    "KC_basal": "Keratinocyte", "KC_differentiated": "Keratinocyte", "KC_inflammatory": "Keratinocyte",
    "KC_other": "Keratinocyte",
    "Fibroblast": "Stromal", "Endothelial": "Stromal", "Lymphatic_EC": "Stromal", "Pericyte_SMC": "Stromal",
    "Melanocyte": "Other", "Sweat_gland": "Other",
    "T_cell": "Immune", "NK": "Immune", "Myeloid": "Immune", "Langerhans": "Immune", "Mast": "Immune",
    "B_plasma": "Immune",
}
# Clusters labelled with this are removed (e.g. keratinocyte+fibroblast mixtures = likely doublets/ambient).
EXCLUDE = "Exclude"
# Psoriasis keratinocyte program: what IL-23 blockade should switch off. Scored per cell.
PSO_KC_GENES = ["S100A7", "S100A8", "S100A9", "DEFB4A", "KRT16", "KRT17", "SERPINB4", "SERPINB3", "PI3"]


def drop_excluded_samples(adata):
    bad = adata.obs["gsm"].astype(str).isin(C.EXCLUDE_GSMS).to_numpy()
    if bad.any():
        for g in sorted(set(adata.obs.loc[bad, "gsm"].astype(str))):
            print(f"Excluding {g}: {C.EXCLUDE_GSMS[g]}")
        adata = adata[~bad].copy()
        for col in ["gsm", "patient", "visit", "site", "condition", "sample"]:
            adata.obs[col] = adata.obs[col].astype(str).astype("category")
    return adata


def apply_labels(adata, table):
    adata.obs["celltype"] = adata.obs["leiden"].astype(str).map(
        dict(zip(table["leiden"].astype(str), table["celltype"].astype(str))))
    missing = adata.obs["celltype"].isna()
    if missing.any():
        raise SystemExit(f"{int(missing.sum())} cells are in clusters with no label: "
                         f"{sorted(adata.obs.loc[missing, 'leiden'].astype(str).unique())}")
    n_ex = int((adata.obs["celltype"] == EXCLUDE).sum())
    if n_ex:
        print(f"Removing {n_ex} cells in clusters labelled '{EXCLUDE}'")
        adata = adata[(adata.obs["celltype"] != EXCLUDE).to_numpy()].copy()
    adata.obs["celltype"] = adata.obs["celltype"].astype("category")
    unknown = sorted(set(adata.obs["celltype"].astype(str)) - set(COMPARTMENT))
    if unknown:
        print(f"[warn] no compartment defined for {unknown}; marking them 'Other'")
    adata.obs["compartment"] = adata.obs["celltype"].astype(str).map(COMPARTMENT).fillna("Other").astype("category")
    return adata


def summaries(adata, out_dir, present):
    for key in ["leiden", "celltype", "condition", "patient"]:
        fig = sc.pl.umap(adata, color=key, show=False, return_fig=True,
                         legend_loc="on data" if key == "leiden" else "right margin")
        fig.savefig(out_dir / f"umap_{key}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
    dp = sc.pl.dotplot(adata, present, groupby="leiden", show=False, return_fig=True, layer="lognorm")
    dp.savefig(out_dir / "marker_dotplot.png", dpi=120, bbox_inches="tight")
    plt.close("all")

    comp = pd.crosstab(adata.obs["sample"], adata.obs["celltype"])
    comp.to_csv(out_dir / "celltype_by_sample.csv")
    (comp.div(comp.sum(1), axis=0) * 100).round(1).to_csv(out_dir / "celltype_by_sample_pct.csv")

    # ---- biology sanity check: does the psoriasis keratinocyte program fall after treatment?
    genes = [g for g in PSO_KC_GENES if g in adata.var_names]
    X = adata.X
    adata.X = adata.layers["lognorm"]
    sc.tl.score_genes(adata, genes, score_name="pso_kc_score", random_state=C.SEED)
    adata.X = X
    kc = adata.obs[adata.obs["compartment"] == "Keratinocyte"]
    chk = kc.groupby(["patient", "condition"], observed=True).agg(
        n_KC=("celltype", "size"),
        pct_KC_inflammatory=("celltype", lambda s: round(100 * (s.astype(str) == "KC_inflammatory").mean(), 1)),
        mean_pso_kc_score=("pso_kc_score", lambda s: round(float(s.mean()), 3)),
    ).reset_index()
    order = {"D0_NL": 0, "D0_L": 1, "D3_L": 2, "D14_L": 3}
    chk = chk.sort_values(["patient", "condition"], key=lambda c: c.astype(str).map(order) if c.name == "condition" else c.astype(str))
    chk.to_csv(out_dir / "kc_inflammation_check.csv", index=False)
    print("\nPsoriasis keratinocyte program by patient and condition "
          "(expect D0_L high, then falling at D3 and D14, D0_NL lowest):")
    print(chk.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", type=Path, default=C.PROC_DIR / "gse228421_qc.h5ad")
    ap.add_argument("--out", type=Path, default=C.PROC_DIR / "gse228421_annot.h5ad")
    ap.add_argument("--labelled-out", type=Path, default=C.PROC_DIR / "gse228421_labelled.h5ad",
                    help="where the relabelled (reviewed) dataset goes; downstream scripts prefer this file")
    ap.add_argument("--labels-csv", type=Path, default=None,
                    help="cluster->celltype table (columns: leiden, celltype). Reuses the clustering already "
                         "saved in --out, so cluster numbers stay the same; only labels and summaries change.")
    ap.add_argument("--celltypist-model", default=None,
                    help="optional, e.g. Adult_Human_Skin.pkl (needs `pip install celltypist`)")
    ap.add_argument("--resolution", type=float, default=C.LEIDEN_RES)
    args = ap.parse_args()
    out_dir = C.RESULTS_DIR / "annotation"
    out_dir.mkdir(parents=True, exist_ok=True)
    sc.settings.figdir = str(out_dir)

    if args.labels_csv:
        # ---------------- relabel only: keep embedding + clusters, swap labels
        if not args.out.exists():
            raise SystemExit(f"{args.out} not found; run without --labels-csv first.")
        adata = sc.read_h5ad(args.out)           # full clustered data, never modified by relabelling
        manual = pd.read_csv(args.labels_csv, dtype={"leiden": str}, comment="#")
        manual["leiden"] = manual["leiden"].str.strip()
        manual["celltype"] = manual["celltype"].str.strip()
        table = manual[["leiden", "celltype"]]
        print(f"Using manual labels from {args.labels_csv}")
        print(table.to_string(index=False))
        present = {ct: [g for g in genes if g in adata.var_names] for ct, genes in SKIN_MARKERS.items()}
        present = {ct: g for ct, g in present.items() if len(g) >= 2}
        adata = apply_labels(adata, table)
        adata = drop_excluded_samples(adata)
        summaries(adata, out_dir, present)
        adata.uns["labels_source"] = str(args.labels_csv)
        adata.uns["excluded_gsms"] = dict(C.EXCLUDE_GSMS)
        adata.write_h5ad(args.labelled_out, compression="gzip")
        print(f"Wrote {args.labelled_out}  ({adata.n_obs} cells)")
        return

    adata = sc.read_h5ad(args.inp)
    adata.X = adata.layers["counts"].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.layers["lognorm"] = adata.X.copy()

    # HVGs on raw counts, batch-aware so one patient can't dominate the gene set
    sc.pp.highly_variable_genes(adata, n_top_genes=C.N_HVG, flavor="seurat_v3",
                                layer="counts", batch_key="sample", subset=False)
    sc.pp.pca(adata, n_comps=C.N_PCS, mask_var="highly_variable", random_state=C.SEED)
    sc.pp.neighbors(adata, n_pcs=30, random_state=C.SEED)
    sc.tl.leiden(adata, resolution=args.resolution, key_added="leiden",
                 flavor="igraph", n_iterations=2, directed=False, random_state=C.SEED)
    sc.tl.umap(adata, random_state=C.SEED)

    # ---- marker scores -> draft label per cluster
    present = {ct: [g for g in genes if g in adata.var_names] for ct, genes in SKIN_MARKERS.items()}
    present = {ct: g for ct, g in present.items() if len(g) >= 2}
    for ct, genes in present.items():
        sc.tl.score_genes(adata, genes, score_name=f"score_{ct}", random_state=C.SEED)
    score_cols = [f"score_{ct}" for ct in present]
    cl_scores = adata.obs.groupby("leiden", observed=True)[score_cols].mean()
    draft = cl_scores.idxmax(axis=1).str.replace("score_", "", regex=False)
    margin = cl_scores.apply(lambda r: np.sort(r.values)[-1] - np.sort(r.values)[-2], axis=1)
    table = pd.DataFrame({"leiden": draft.index, "celltype": draft.values,
                          "top_score": cl_scores.max(axis=1).round(3).values,
                          "margin_over_2nd": margin.round(3).values,
                          "n_cells": adata.obs["leiden"].value_counts().reindex(draft.index).values})
    table.to_csv(out_dir / "cluster_to_celltype.csv", index=False)
    print("Draft labels written to cluster_to_celltype.csv. Low margin_over_2nd = check by hand.")
    print(table.to_string(index=False))

    # ---- optional CellTypist cross-check
    if args.celltypist_model:
        try:
            import celltypist
            pred = celltypist.annotate(adata, model=args.celltypist_model, majority_voting=True)
            adata.obs["celltypist"] = pred.predicted_labels["majority_voting"].values
        except Exception as e:
            print(f"[warn] CellTypist skipped: {e}")

    # ---- review material (on all clusters, before any exclusion)
    sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon", layer="lognorm", use_raw=False)
    markers = sc.get.rank_genes_groups_df(adata, group=None)
    markers.groupby("group", observed=True).head(25).to_csv(out_dir / "cluster_markers.csv", index=False)
    del adata.uns["rank_genes_groups"]

    # draft labels never exclude anything; that only happens with a reviewed --labels-csv
    adata = apply_labels(adata, table)
    if "celltypist" in adata.obs:
        pd.crosstab(adata.obs["celltype"], adata.obs["celltypist"]).to_csv(out_dir / "celltype_vs_celltypist.csv")
    summaries(adata, out_dir, present)

    adata.X = adata.layers["counts"].copy()   # keep counts in X; lognorm lives in its own layer
    adata.uns.pop("log1p", None)
    adata.write_h5ad(args.out, compression="gzip")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
