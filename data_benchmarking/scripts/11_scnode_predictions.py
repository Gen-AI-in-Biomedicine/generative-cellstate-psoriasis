"""Re-create the predicted cells of every trained scNODE run, for plotting (no training, no scoring).

For one split: rebuilds the split's shared HVG/PCA space (shared_space, same as 05/09/10), loads each
results/scnode/<run>/model_<split>.pt with the architecture in its config.json, and predicts the test
day(s) from the start cells exactly as 10_scnode.py does for evaluation seed 0. Saves, per test day:
  * PCA coordinates (first 10 PCs) of real start / real test / non-lesional 'eval' cells and of each
    run's predicted cells (subsampled to <= 3,000 each, for scatter plots)
  * per-gene mean and variance (2,000 HVGs, log-normalised) of real test cells, start cells and each run's
    predictions -- to see over-smoothing (variance collapse) and which genes each loss moves
  * per-cell spread: mean distance to the centroid in the 50-PC space

Output: $PSO_RESULTS_ROOT/scnode/_predictions/pred_<split>.npz
Usage:  python scripts/11_scnode_predictions.py --splits tp_holdout_d3 forecast_d14 lopo_P1
"""
import argparse
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import torch

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT.parent / "scNODE"))
from src import config as C
from optim.running import constructscNODEModel

_load = lambda name, f: importlib.util.spec_from_file_location(name, ROOT / "scripts" / f)
_s = _load("pca_base", "05_pca_baselines.py"); pb = importlib.util.module_from_spec(_s); _s.loader.exec_module(pb)
_s = _load("scnode_run", "10_scnode.py"); sr = importlib.util.module_from_spec(_s); _s.loader.exec_module(sr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--n-plot", type=int, default=3000)
    args = ap.parse_args()
    adata = sc.read_h5ad(C.PROC_DIR / "gse228421_labelled.h5ad")   # loaded once for all splits
    for split in args.splits:
        run_split(adata, split, args)


def run_split(adata, split, args):
    base = C.RESULTS_DIR / "scnode"
    runs = sorted(d for d in base.iterdir() if d.is_dir() and (d / f"model_{split}.pt").exists())
    print(f"[{split}] runs:", [r.name for r in runs], flush=True)
    roles = pd.read_csv(C.PROC_DIR / "splits.csv", index_col=0).loc[adata.obs_names, split]
    tr = roles.isin(["train", "start"]).to_numpy()
    start = (roles == "start").to_numpy()
    test = (roles == "test").to_numpy()
    ref_nl = (roles == "ref_nl").to_numpy()
    day = adata.obs["day"].astype(int).to_numpy()
    patient = adata.obs["patient"].astype(str).to_numpy()
    nl_part = sr.nl_halves(adata.obs, (adata.obs["site"].astype(str) == "NL").to_numpy())
    nl_eval = ref_nl & (nl_part == "eval")
    if split.startswith("lopo_"):
        nl_eval &= patient == split.split("_", 1)[1]

    hvg, G, pca, Z = pb.shared_space(adata, tr, C.N_PCS)
    G32 = G.astype(np.float32)
    all_days = sorted(np.unique(day[adata.obs["site"].astype(str).to_numpy() == "L"]))
    start_idx = np.where(start)[0]
    start_day = int(np.unique(day[start])[0])

    def spread(z):
        return float(np.linalg.norm(z - z.mean(0), axis=1).mean())

    out = {"hvg": np.asarray(hvg), "runs": np.array([r.name for r in runs]),
           "explained_var": pca.explained_variance_ratio_}
    rng_plot = np.random.default_rng(123)
    sub = lambda idx: idx[rng_plot.choice(len(idx), min(args.n_plot, len(idx)), replace=False)]
    for name, m in [("start", start), ("nl_eval", nl_eval)]:
        idx = sub(np.where(m)[0])
        out[f"pc_{name}"] = Z[idx, :10]
        out[f"mean_{name}"], out[f"var_{name}"] = G[m].mean(0), G[m].var(0)
        out[f"spread_{name}"] = spread(Z[m])

    for target_day in sorted(np.unique(day[test])):
        tgt = test & (day == target_day)
        n = int(tgt.sum())
        if n < 40:
            continue
        k = n // 2
        rng = np.random.default_rng(0)                        # evaluation seed 0, same draws as 10_scnode.py
        rng.permutation(n)
        src = rng.choice(start_idx, k, replace=len(start_idx) < k)
        d = f"d{target_day}"
        idx = sub(np.where(tgt)[0])
        out[f"pc_test_{d}"] = Z[idx, :10]
        out[f"mean_test_{d}"], out[f"var_test_{d}"] = G[tgt].mean(0), G[tgt].var(0)
        out[f"spread_test_{d}"] = spread(Z[tgt])
        for r in runs:
            cfg = json.loads((r / "config.json").read_text())
            tp = {dd: float(i if cfg.get("time", "index") == "index" else dd) for i, dd in enumerate(all_days)}
            model = constructscNODEModel(
                len(hvg), latent_dim=cfg["latent_dim"], enc_latent_list=sr.hidden(cfg["enc"]),
                dec_latent_list=sr.hidden(cfg["dec"]), drift_latent_size=sr.hidden(cfg["drift"]),
                latent_enc_act="none", latent_dec_act=cfg["act"], drift_act=cfg["act"])
            model.load_state_dict(torch.load(r / f"model_{split}.pt", map_location="cpu"))
            torch.manual_seed(0)
            pg = sr.predict(model, G32[src], tp[start_day], tp[target_day])
            zp = pca.transform(pg)
            pi = rng_plot.choice(len(zp), min(args.n_plot, len(zp)), replace=False)
            out[f"pc_pred_{r.name}_{d}"] = zp[pi, :10]
            out[f"mean_pred_{r.name}_{d}"], out[f"var_pred_{r.name}_{d}"] = pg.mean(0), pg.var(0)
            out[f"spread_pred_{r.name}_{d}"] = spread(zp)
            print(f"  {split} {d} {r.name} done", flush=True)

    od = base / "_predictions"
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(od / f"pred_{split}.npz", **out)
    print("wrote", od / f"pred_{split}.npz")


if __name__ == "__main__":
    main()
