"""Drop-in loader so rsinghlab/scNODE's benchmark scripts can run on our psoriasis data (week 4).

scNODE's benchmark/1_SingleCell_scNODE.py does:
    ann_data, cell_tps, cell_types, n_genes, n_tps = loadSCData(data_name, split_type)
    train_tps, test_tps = tpSplitInd(data_name, split_type)
Import these two functions instead of theirs. Time points are 0-indexed in tpSplitInd
(scNODE convention) and 1-indexed in obs['tp'].

Note: scNODE indexes time by integer position, so day 0/3/14 become 0/1/2 and the
unequal spacing is lost. Passing real days (0, 3, 14) as `tps` to scNODEPredict is a
cheap, worthwhile variant to test -- flag it as an ablation, not the default baseline.

LOPO is not expressible through tpSplitInd (it splits cells, not time points); use
data/processed/splits.csv to subset cells before building traj_data.
"""
from pathlib import Path

import numpy as np
import scanpy as sc

from src import config as C

_TP_SPLITS = {
    # name: (train_tps, test_tps) on 0-indexed positions of [day0, day3, day14]
    "tp_holdout_d3": ([0, 2], [1]),
    "forecast_d14": ([0, 1], [2]),
}


def loadPsoriasisData(split_type="tp_holdout_d3", path=None):
    ad = sc.read_h5ad(path or C.PROC_DIR / "scnode_input.h5ad")
    ad.X = ad.X.astype(float)
    sc.pp.normalize_total(ad, target_sum=1e4)   # == scNODE preprocess()
    sc.pp.log1p(ad)
    cell_tps = ad.obs["tp"].values
    cell_types = ad.obs["celltype"].astype(str).values if "celltype" in ad.obs else None
    return ad, cell_tps, cell_types, ad.n_vars, len(np.unique(cell_tps))


def tpSplitIndPsoriasis(split_type="tp_holdout_d3"):
    return _TP_SPLITS[split_type]
