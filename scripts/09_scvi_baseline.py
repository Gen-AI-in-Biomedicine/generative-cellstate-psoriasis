"""Week-3 baseline: the same simple dynamics as 05_pca_baselines.py, but in an scVI latent space.

Per split (fit only on that split's train + start cells, so no test leakage):
  1. Train scVI on raw counts of the split's HVGs, batch_key = patient.
     (NOT sample: every sample is one time point, so correcting for sample would erase the
      treatment effect we are trying to predict. Patient correction keeps within-patient change.)
  2. Move start cells in the latent space:
        scvi_recon_start  decode the start cells unchanged      (reconstruction / "no change")
        scvi_mean_shift   z + s * (mean z_end - mean z_start)   [LOPO: average shift of training patients]
        scvi_ot_interp    exact-OT pairs start<->end in latent, z = (1-s) z0 + s z1  (interpolation only)
  3. Decode by SAMPLING counts from scVI's ZINB likelihood (not the mean), using each source cell's
     own library size and patient. Sampling keeps realistic noise; decoding the mean would give
     over-smoothed cells that look artificially good on gene-space W2 (see README).
  4. Normalise exactly like the real cells and score in the SAME shared PCA / HVG space as the PCA
     baselines (shared_space() from 05), against the same reference half of the test cells.

Output: results/baselines/scvi_metrics_all_seeds.csv, scvi_table.md
        data/processed/latent/scvi_<split>.npz    (latent means for all cells; reusable by the team)
        data/processed/scvi_models/<split>/       (trained model)

Usage:  python scripts/09_scvi_baseline.py --splits tp_holdout_d3          # one split per job is easiest
        python scripts/09_scvi_baseline.py --splits combine                # rebuild scvi_table.md only
"""
import argparse
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C
from src.metrics import evaluate

_spec = importlib.util.spec_from_file_location("pca_base", ROOT / "scripts" / "05_pca_baselines.py")
pb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pb)


def train_scvi(adata_tr, max_epochs, seed):
    import scvi
    scvi.settings.seed = seed
    scvi.model.SCVI.setup_anndata(adata_tr, layer="counts", batch_key="patient")
    model = scvi.model.SCVI(adata_tr, n_latent=30, n_layers=2, gene_likelihood="zinb")
    model.train(max_epochs=max_epochs, early_stopping=True, batch_size=512,
                plan_kwargs={"lr": 1e-3}, enable_progress_bar=False)
    return model


def decode_sample(model, z, src_lib_hvg, src_batch_code, src_total_all, rng_seed):
    """Sample counts for latent points z, then log-normalise like the real data (by full-transcriptome total)."""
    import torch
    torch.manual_seed(rng_seed)
    dev = model.device
    out = []
    for i in range(0, len(z), 4096):
        sl = slice(i, i + 4096)
        with torch.no_grad():
            gen = model.module.generative(
                z=torch.as_tensor(z[sl], dtype=torch.float32, device=dev),
                library=torch.log(torch.as_tensor(src_lib_hvg[sl], dtype=torch.float32, device=dev))[:, None],
                batch_index=torch.as_tensor(src_batch_code[sl], dtype=torch.long, device=dev)[:, None],
            )
            out.append(gen["px"].sample().cpu().numpy())
    counts = np.vstack(out)
    return np.log1p(counts / src_total_all[:, None] * 1e4)


def run_split(adata, split_col, roles, seeds, args, latent_dir, model_dir):
    tr = roles.isin(["train", "start"]).to_numpy()
    start = (roles == "start").to_numpy()
    test = (roles == "test").to_numpy()
    day = adata.obs["day"].astype(int).to_numpy()
    patient = adata.obs["patient"].astype(str).to_numpy()
    if start.sum() < 20:
        print(f"  [{split_col}] too few start cells; skipping")
        return []

    hvg, G, pca, _ = pb.shared_space(adata, tr, args.n_pcs)      # identical to the PCA baselines
    ad = adata[:, hvg].copy()
    ad.obs["patient"] = ad.obs["patient"].astype(str)
    model = train_scvi(ad[tr].copy(), args.max_epochs, C.SEED)
    model.save(model_dir / split_col, overwrite=True)
    Zl = model.get_latent_representation(ad)                     # latent mean, all cells
    np.savez_compressed(latent_dir / f"scvi_{split_col}.npz", Z=Zl.astype(np.float32),
                        obs_names=adata.obs_names.values, hvg=np.asarray(hvg), train_mask=tr)

    cats = list(model.adata_manager.get_state_registry("batch").categorical_mapping)
    bcode = np.array([cats.index(p) for p in patient])
    counts = ad.layers["counts"]
    lib_hvg = np.asarray(counts.sum(axis=1)).ravel() if sp.issparse(counts) else counts.sum(1)
    lib_hvg = np.maximum(lib_hvg, 1.0)
    full = adata.layers["counts"]
    total_all = np.asarray(full.sum(axis=1)).ravel() if sp.issparse(full) else full.sum(1)

    start_idx = np.where(start)[0]
    start_day = int(np.unique(day[start])[0])
    rows = []
    for target_day in sorted(np.unique(day[test])):
        tgt = test & (day == target_day)
        true_g = G[tgt]
        n = int(tgt.sum())
        if n < 40:
            continue
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)
            half_a, half_b = true_g[perm[: n // 2]], true_g[perm[n // 2:]]   # same halves as 05
            k = len(half_a)
            src = rng.choice(start_idx, k, replace=len(start_idx) < k)
            z0 = Zl[src]
            preds = {"scvi_recon_start": z0}

            if split_col.startswith("lopo"):
                shifts = []
                for p in np.unique(patient[tr]):
                    a = tr & (patient == p) & (day == start_day)
                    b = tr & (patient == p) & (day == target_day)
                    if a.any() and b.any():
                        shifts.append(Zl[b].mean(0) - Zl[a].mean(0))
                preds["scvi_mean_shift"] = z0 + np.mean(shifts, 0)
            else:
                end_day = max(d for d in np.unique(day[tr]) if d != start_day)
                endm = tr & (day == end_day) & ~start
                s = (target_day - start_day) / (end_day - start_day)
                preds["scvi_mean_shift"] = z0 + s * (Zl[endm].mean(0) - Zl[start].mean(0))
                if s <= 1 and pb.pot is not None:
                    i, j = pb.ot_pairs(Zl[start], Zl[endm], k, rng)
                    src_ot = start_idx[i]
                    preds["scvi_ot_interp"] = ((1 - s) * Zl[src_ot] + s * Zl[endm][j], src_ot)

            for name, val in preds.items():
                z, s_idx = (val if isinstance(val, tuple) else (val, src))
                pg = decode_sample(model, z, lib_hvg[s_idx], bcode[s_idx], total_all[s_idx], seed)
                m = {**evaluate(pca.transform(half_b), pca.transform(pg), seed, "pca_"),
                     **evaluate(half_b, pg, seed, "gene_")}
                rows.append({"split": split_col, "target_day": target_day, "baseline": name,
                             "seed": seed, "n_true": len(half_b), **m})
            print(f"  [{split_col}] day {target_day} seed {seed} done", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    default_inp = C.PROC_DIR / "gse228421_labelled.h5ad"
    if not default_inp.exists():
        default_inp = C.PROC_DIR / "gse228421_annot.h5ad"
    ap.add_argument("--inp", type=Path, default=default_inp)
    ap.add_argument("--splits", nargs="+", default=["tp_holdout_d3"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--n-pcs", type=int, default=C.N_PCS)
    args = ap.parse_args()

    out_dir = C.RESULTS_DIR / "baselines"
    latent_dir = C.PROC_DIR / "latent"
    model_dir = C.PROC_DIR / "scvi_models"
    for d in (out_dir, latent_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(args.inp)
    splits = pd.read_csv(C.PROC_DIR / "splits.csv", index_col=0).loc[adata.obs_names]
    wanted = []
    for s in args.splits:
        wanted += [c for c in splits.columns if c.startswith("lopo_")] if s == "lopo_all" else [s]
    # "--splits combine" (or any unknown name) just rebuilds the summary table from existing files
    wanted = [w for w in wanted if w in splits.columns]

    for col in wanted:
        print(f"Split {col}", flush=True)
        rows = run_split(adata, col, splits[col], args.seeds, args, latent_dir, model_dir)
        if rows:   # one file per split, so parallel jobs never overwrite each other
            pd.DataFrame(rows).to_csv(out_dir / f"scvi_metrics_{col}.csv", index=False)

    # combine whatever per-split files exist into one table
    files = sorted(f for f in out_dir.glob("scvi_metrics_*.csv") if f.name != "scvi_metrics_all_seeds.csv")
    if files:
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df.to_csv(out_dir / "scvi_metrics_all_seeds.csv", index=False)
        n_folds = df.loc[df["split"].str.startswith("lopo_"), "split"].nunique()
        df["split_group"] = df["split"].where(~df["split"].str.startswith("lopo_"), f"lopo ({n_folds} folds)")
        show = ["pca_exact_w2", "pca_mmd", "gene_sinkhorn_w2", "gene_mmd"]
        g = df.groupby(["split_group", "target_day", "baseline"])[show]
        tbl = g.mean().round(4).astype(str) + " ± " + g.std().fillna(0).round(4).astype(str)
        (out_dir / "scvi_table.md").write_text(tbl.reset_index().to_markdown(index=False))
        print(tbl.to_string())
        print(f"\nWrote {out_dir}/scvi_table.md")


if __name__ == "__main__":
    main()
