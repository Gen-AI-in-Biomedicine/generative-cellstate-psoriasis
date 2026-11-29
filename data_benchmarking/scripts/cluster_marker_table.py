"""Per-cluster marker-program scores, to map new Leiden clusters to the reviewed cell types."""
import os
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp

root, res = os.environ["PSO_DATA_ROOT"], os.environ["PSO_RESULTS_ROOT"]
a = ad.read_h5ad(f"{root}/processed/gse228421_annot.h5ad")
sets = {  # same markers as the evidence column of labels/cluster_labels_v1.csv
    "basal": ["KRT5", "KRT14", "KRT15", "COL17A1"],
    "diff":  ["KRT1", "KRT10", "KRTDAP", "DMKN"],
    "infl":  ["S100A7", "S100A8", "S100A9", "SERPINB4", "KRT16", "KRT17"],
    "fib":   ["COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA"],
    "peri":  ["RGS5", "ACTA2", "TAGLN", "MYH11"],
    "myel":  ["HLA-DRA", "CD14", "CD68", "AIF1", "LYZ"],
    "DC":    ["CD1C"],
    "mel":   ["PMEL", "MLANA", "TYRP1", "DCT"],
    "endo":  ["PECAM1", "VWF", "CDH5", "AQP1"],
    "lymph": ["CCL21", "PROX1", "LYVE1"],
    "T":     ["CD3D", "CD3E", "CD2", "TRAC"],
    "mast":  ["TPSAB1", "CPA3", "KIT"],
    "sweat": ["DCD", "SCGB2A2", "SCGB1D2"],
}
L = a.layers["lognorm"]
cl = a.obs["leiden"].astype(str).values
cols = {}
for name, genes in sets.items():
    idx = a.var_names.get_indexer([g for g in genes if g in a.var_names])
    m = L[:, idx]
    m = m.toarray() if sp.issparse(m) else np.asarray(m)
    cols[name] = pd.Series(m.mean(1)).groupby(cl).mean()
tab = pd.DataFrame(cols)
tab.insert(0, "n", pd.Series(cl).value_counts())
tab.insert(1, "draft", a.obs["celltype"].astype(str).groupby(cl).agg(lambda s: s.mode().iloc[0]))
tab = tab.loc[sorted(tab.index, key=int)]
tab.to_csv(f"{res}/annotation/cluster_marker_scores.csv")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print(tab.round(1).to_string())
