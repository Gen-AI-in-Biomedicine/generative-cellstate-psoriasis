"""Week-2 reference baselines in a PCA latent space, scored with the shared metrics.

These are the "does the model beat doing almost nothing?" numbers every learned model
(scVI-latent, scNODE, our flow-matching model) must clear. All baselines are linear
operations on real cells, so they are computed in HVG gene space and projected to PCA
with the same train-fit PCA -> both spaces are exactly consistent.

  copy_start    predict the target with the starting population (day 0): "no change"
  copy_end      (interpolation only) predict with the day-14 population
  mixture       (interpolation only) pool day-0 and day-14 cells in proportion (1-s, s)
  mean_shift    move start cells by s * (mean_end - mean_start)  [LOPO: average shift of training patients]
  ot_interp     (interpolation only) exact OT coupling day0<->day14 in PCA space, then
                McCann displacement interpolation x = (1-s) x0 + s x14, s = 3/14
  noise_floor   real test cells split in two halves, compared to each other: the best any model
                can do given finite sampling. Report it next to every number.

PCA and HVGs are refit on training cells only for each split (no test leakage).

Usage:   python scripts/05_pca_baselines.py --splits tp_holdout_d3 forecast_d14 lopo_all --seeds 3
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.metrics import evaluate

try:
    import ot as pot
except ImportError:
    pot = None


def dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def sample_rows(x, n, rng):
    return x[rng.choice(len(x), n, replace=len(x) < n)]


def shared_space(adata, tr, n_pcs=C.N_PCS):
    """Evaluation space shared by every model: HVGs + PCA fit on training cells only (no test leakage).
    Returns hvg names, log-normalised HVG matrix G (all cells), the fitted PCA, and PCA coords Z."""
    tr_ad = adata[tr].copy()
    sc.pp.highly_variable_genes(tr_ad, n_top_genes=C.N_HVG, flavor="seurat_v3", layer="counts",
                                batch_key="sample" if tr_ad.obs["sample"].nunique() > 1 else None)
    hvg = tr_ad.var_names[tr_ad.var["highly_variable"]]
    G = dense(adata[:, hvg].layers["lognorm"]).astype(np.float64)
    pca = PCA(n_components=n_pcs, random_state=C.SEED).fit(G[tr])
    return hvg, G, pca, pca.transform(G)


def ot_pairs(z0, z1, n, rng, max_cells=3000):
    """Sample n (i, j) index pairs from the exact OT plan between z0 and z1 (squared Euclidean)."""
    i0 = rng.choice(len(z0), min(len(z0), max_cells), replace=False)
    i1 = rng.choice(len(z1), min(len(z1), max_cells), replace=False)
    M = pot.dist(z0[i0], z1[i1], metric="sqeuclidean")
    M /= M.max()
    P = pot.emd(np.full(len(i0), 1 / len(i0)), np.full(len(i1), 1 / len(i1)), M, numItermax=int(1e7))
    flat = P.ravel() / P.sum()
    k = rng.choice(flat.size, n, p=flat)
    return i0[k // P.shape[1]], i1[k % P.shape[1]]


def run_split(adata, split_col, roles, seeds, n_pcs, latent_dir):
    tr = roles.isin(["train", "start"]).values
    day = adata.obs["day"].astype(int).values
    patient = adata.obs["patient"].astype(str).values
    start = (roles == "start").values
    test = (roles == "test").values

    hvg, G, pca, Z = shared_space(adata, tr, n_pcs)
    np.savez_compressed(latent_dir / f"pca_{split_col}.npz", Z=Z.astype(np.float32),
                        obs_names=adata.obs_names.values, hvg=np.asarray(hvg),
                        explained_var=pca.explained_variance_ratio_, train_mask=tr)

    start_day = int(np.unique(day[start])[0])
    rows = []
    if start.sum() < 20:
        print(f"  [{split_col}] only {int(start.sum())} start cells; skipping this split")
        return rows
    for target_day in sorted(np.unique(day[test])):
        tgt = test & (day == target_day)
        true_g = G[tgt]
        n = int(tgt.sum())
        if n < 40:
            print(f"  [{split_col}] day {target_day}: only {n} test cells; skipping")
            continue
        g0 = G[start]
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            # Draw the reference halves FIRST, so they are identical to 09_scvi_baseline.py and to
            # any model scored by the protocol in BASELINE_PARAMETERS.md. Every comparison uses the
            # SAME reference half and equal sample sizes, because empirical W2 shrinks with n.
            perm = rng.permutation(n)
            half_a, half_b = true_g[perm[: n // 2]], true_g[perm[n // 2:]]
            k = len(half_a)
            preds = {"copy_start": sample_rows(g0, n, rng)}

            if split_col.startswith("lopo"):
                # average per-patient shift (day t vs day 0) among training patients
                shifts = []
                for p in np.unique(patient[tr]):
                    a = tr & (patient == p) & (day == start_day)
                    b = tr & (patient == p) & (day == target_day)
                    if a.any() and b.any():
                        shifts.append(G[b].mean(0) - G[a].mean(0))
                preds["mean_shift"] = sample_rows(g0, n, rng) + np.mean(shifts, 0)
            else:
                train_days = sorted(np.unique(day[tr]))
                end_day = max(d for d in train_days if d != start_day)
                g1 = G[tr & (day == end_day) & ~start]
                s = (target_day - start_day) / (end_day - start_day)   # 3/14 for interpolation, 14/3 for forecasting
                preds["mean_shift"] = sample_rows(g0, n, rng) + s * (g1.mean(0) - g0.mean(0))
                if s <= 1:
                    preds["copy_end"] = sample_rows(g1, n, rng)
                    n1 = rng.binomial(n, s)
                    preds["mixture"] = np.vstack([sample_rows(g0, n - n1, rng), sample_rows(g1, n1, rng)])
                    if pot is not None:
                        i, j = ot_pairs(Z[start], Z[tr & (day == end_day) & ~start], n, rng)
                        preds["ot_interp"] = (1 - s) * g0[i] + s * g1[j]
                else:
                    preds["copy_last_train"] = sample_rows(g1, n, rng)

            floor = {**evaluate(pca.transform(half_b), pca.transform(half_a), seed, "pca_"),
                     **evaluate(half_b, half_a, seed, "gene_")}
            rows.append({"split": split_col, "target_day": target_day, "baseline": "noise_floor",
                         "seed": seed, "n_true": len(half_b), **floor})

            for name, pg in preds.items():
                pg = pg[rng.permutation(len(pg))[:k]]
                m = {**evaluate(pca.transform(half_b), pca.transform(pg), seed, "pca_"),
                     **evaluate(half_b, pg, seed, "gene_")}
                rows.append({"split": split_col, "target_day": target_day, "baseline": name,
                             "seed": seed, "n_true": len(half_b), **m})
            print(f"  [{split_col}] day {target_day} seed {seed} done")
    return rows


def main():
    ap = argparse.ArgumentParser()
    default_inp = C.PROC_DIR / "gse228421_labelled.h5ad"
    if not default_inp.exists():
        default_inp = C.PROC_DIR / "gse228421_annot.h5ad"
    ap.add_argument("--inp", type=Path, default=default_inp)
    ap.add_argument("--splits", nargs="+", default=["tp_holdout_d3", "forecast_d14", "lopo_all"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-pcs", type=int, default=C.N_PCS)
    args = ap.parse_args()

    out_dir = C.RESULTS_DIR / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    latent_dir = C.PROC_DIR / "latent"
    latent_dir.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(args.inp)
    splits = pd.read_csv(C.PROC_DIR / "splits.csv", index_col=0).loc[adata.obs_names]
    wanted = []
    for s in args.splits:
        wanted += [c for c in splits.columns if c.startswith("lopo_")] if s == "lopo_all" else [s]

    rows = []
    for col in wanted:
        print(f"Split {col}")
        rows += run_split(adata, col, splits[col], args.seeds, args.n_pcs, latent_dir)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "baseline_metrics_all_seeds.csv", index=False)
    metric_cols = [c for c in df.columns if c.startswith(("pca_", "gene_"))]
    agg = df.groupby(["split", "target_day", "baseline"])[metric_cols].agg(["mean", "std"])
    agg.to_csv(out_dir / "baseline_metrics_summary.csv")

    # compact markdown table: mean +- sd, LOPO folds averaged into one row group
    n_folds = df.loc[df["split"].str.startswith("lopo_"), "split"].nunique()
    df["split_group"] = df["split"].where(~df["split"].str.startswith("lopo_"), f"lopo ({n_folds} folds)")
    show = ["pca_exact_w2", "pca_mmd", "gene_sinkhorn_w2", "gene_mmd"]
    g = df.groupby(["split_group", "target_day", "baseline"])[show]
    tbl = g.mean().round(4).astype(str) + " ± " + g.std().fillna(0).round(4).astype(str)
    (out_dir / "baseline_table.md").write_text(tbl.reset_index().to_markdown(index=False))
    print(tbl.to_string())
    print(f"\nWrote {out_dir}/baseline_table.md")


if __name__ == "__main__":
    main()
