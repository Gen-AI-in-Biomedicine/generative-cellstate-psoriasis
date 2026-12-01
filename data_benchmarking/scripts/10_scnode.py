"""scNODE (with the loss ablations from scNODE/optim) scored with the SAME protocol as the baselines.

Everything that defines the comparison is reused from 05_pca_baselines.py / 09_scvi_baseline.py and
BASELINE_PARAMETERS.md, unchanged:
  * cells: splits.csv roles; scNODE is trained only on `train` + `start` cells
  * gene space: the split's 2,000 HVGs + 50-PC PCA from shared_space() (fit on train + start only)
  * reference: for each test day and seed 0..2, perm = default_rng(seed).permutation(n); half_b is the
    reference, half_a gives the noise floor, and exactly k = n//2 predicted cells are scored
  * metrics: src/metrics.py evaluate(), in PCA space (pca_) and HVG gene space (gene_)
  * skip rules: < 20 start cells -> skip split; < 40 test cells -> skip that test day

scNODE settings are scNODE's own defaults (benchmark/1_SingleCell_scNODE.py): 200 pre-training iters at
lr 1e-3, 10 epochs x 100 iters, batch 32, lr 1e-3, beta (latent_coeff) 1.0, relu decoder/drift. Time is
the integer index of the day (0, 1, 2), as in src/scnode_adapter.py; `--time days` uses 0, 3, 14.

Loss ablations (all off by default = plain scNODE):
  --recon-loss nb      Negative Binomial NLL instead of MSE in VAE pre-training
  --blur B             Sinkhorn blur in the training losses (evaluation always uses blur 0.05)
  --align-coeff A      non-lesional alignment loss on the predicted day-14 latents (RQ3)

Non-lesional (ref_nl) cells, option 1: each patient's day-0 non-lesional cells are split in half once
(seed 0). The `align` half is the only one the alignment loss ever sees; the `eval` half is only used
to score RQ3. In LOPO folds the held-out patient's non-lesional cells are never used for alignment.

RQ3 columns (rq3_pca_*): distance from a scored set to the `eval` non-lesional half, in the split's PCA.
For LOPO this is the held-out patient's own non-lesional cells; otherwise all patients'. Lower = closer
to non-lesional skin. Read them against the noise_floor row (real test cells) and copy_start (day 0).

Output (under $PSO_RESULTS_ROOT/scnode/<tag>/):
  scnode_metrics_<split>.csv, scnode_table.md, loss_<split>.npy, model_<split>.pt, config.json

Usage:
  python scripts/10_scnode.py --splits tp_holdout_d3                       # plain scNODE
  python scripts/10_scnode.py --splits forecast_d14 --recon-loss nb
  python scripts/10_scnode.py --splits lopo_all --align-coeff 0.1 --blur 0.01
"""
import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import torch

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
ROOT = Path(__file__).resolve().parents[1]            # data_benchmarking/
SCNODE_DIR = ROOT.parent / "scNODE"
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(SCNODE_DIR))
from src import config as C
from src.metrics import evaluate
from optim.running import constructscNODEModel, scNODETrainWithPreTrain

_spec = importlib.util.spec_from_file_location("pca_base", ROOT / "scripts" / "05_pca_baselines.py")
pb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pb)


def hidden(s):
    """'none' -> None, '50,50' -> [50, 50]."""
    return None if s.lower() == "none" else [int(x) for x in s.split(",")]


def nl_halves(obs, nl_mask, seed=C.SEED):
    """Split each patient's non-lesional cells in half once: 'align' (loss) and 'eval' (RQ3 scoring)."""
    part = np.full(len(obs), "", dtype=object)
    patient = obs["patient"].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    for p in sorted(np.unique(patient[nl_mask])):
        idx = np.where(nl_mask & (patient == p))[0]
        idx = idx[rng.permutation(len(idx))]
        part[idx[: len(idx) // 2]] = "align"
        part[idx[len(idx) // 2:]] = "eval"
    return part


@torch.no_grad()
def predict(model, x0, t0, t1, chunk=4096):
    """Push start cells x0 from time t0 to t1. One prediction per input cell (scNODE's own predict()
    repeats/truncates its input, which drops cells when n_cells == len(x0))."""
    model.eval()
    tps = torch.tensor([t0, t1], dtype=torch.float32)
    out = []
    for i in range(0, len(x0), chunk):
        x = torch.as_tensor(x0[i:i + chunk], dtype=torch.float32)
        mu, std = model.latent_encoder(x)
        z = model._sampleGaussian(mu, std)
        out.append(model.obs_decoder(model.diffeq_decoder(z, tps))[:, -1, :].numpy())
    return np.vstack(out).astype(np.float64)


def run_split(adata, split_col, roles, nl_part, args, out_dir):
    tr = roles.isin(["train", "start"]).to_numpy()
    start = (roles == "start").to_numpy()
    test = (roles == "test").to_numpy()
    ref_nl = (roles == "ref_nl").to_numpy()
    day = adata.obs["day"].astype(int).to_numpy()
    patient = adata.obs["patient"].astype(str).to_numpy()
    if start.sum() < 20:
        print(f"  [{split_col}] only {int(start.sum())} start cells; skipping this split")
        return []

    hvg, G, pca, _ = pb.shared_space(adata, tr, args.n_pcs)      # identical to the PCA / scVI baselines
    G32 = G.astype(np.float32)

    all_days = sorted(np.unique(day[adata.obs["site"].astype(str).to_numpy() == "L"]))
    tp_of = {d: float(i if args.time == "index" else d) for i, d in enumerate(all_days)}
    train_days = sorted(np.unique(day[tr]))
    train_data = [torch.as_tensor(G32[tr & (day == d)]) for d in train_days]
    train_tps = torch.tensor([tp_of[d] for d in train_days], dtype=torch.float32)
    print(f"  [{split_col}] {len(hvg)} HVGs; train days {train_days} -> tps {train_tps.tolist()}; "
          f"cells {[len(x) for x in train_data]}", flush=True)

    # Non-lesional reference for the alignment loss (option 1: 'align' half only; never the held-out patient)
    nl_ref, align_tp = None, None
    if args.align_coeff > 0:
        use = ref_nl & (nl_part == "align")
        if split_col.startswith("lopo_"):
            use &= patient != split_col.split("_", 1)[1]
        nl_ref = torch.as_tensor(G32[use])
        align_tp = tp_of[max(all_days)]                         # end of treatment (day 14)
        print(f"  [{split_col}] alignment: {int(use.sum())} non-lesional cells, target tp {align_tp}", flush=True)

    np.random.seed(args.train_seed)
    torch.manual_seed(args.train_seed)
    model = constructscNODEModel(
        len(hvg), latent_dim=args.latent_dim, enc_latent_list=hidden(args.enc),
        dec_latent_list=hidden(args.dec), drift_latent_size=hidden(args.drift),
        latent_enc_act="none", latent_dec_act=args.act, drift_act=args.act)
    t_start = time.time()
    model, loss_list, *_ = scNODETrainWithPreTrain(
        train_data, train_tps, model, latent_coeff=args.latent_coeff, epochs=args.epochs, iters=args.iters,
        batch_size=args.batch_size, lr=args.lr, pretrain_iters=args.pretrain_iters, pretrain_lr=args.pretrain_lr,
        recon_loss=args.recon_loss, blur=args.blur, nonlesional_ref=nl_ref,
        align_coeff=args.align_coeff, align_tp=align_tp)
    print(f"  [{split_col}] trained in {(time.time() - t_start) / 60:.1f} min", flush=True)
    torch.save(model.state_dict(), out_dir / f"model_{split_col}.pt")
    np.save(out_dir / f"loss_{split_col}.npy", np.asarray(loss_list))

    # RQ3 reference: 'eval' half of non-lesional cells (held-out patient's own in LOPO)
    nl_eval = ref_nl & (nl_part == "eval")
    if split_col.startswith("lopo_"):
        nl_eval &= patient == split_col.split("_", 1)[1]
    Znl = pca.transform(G[nl_eval]) if nl_eval.any() else None

    start_idx = np.where(start)[0]
    start_day = int(np.unique(day[start])[0])
    rows = []
    for target_day in sorted(np.unique(day[test])):
        tgt = test & (day == target_day)
        true_g = G[tgt]
        n = int(tgt.sum())
        if n < 40:
            print(f"  [{split_col}] day {target_day}: only {n} test cells; skipping")
            continue
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)                                      # same halves as 05 / 09
            half_a, half_b = true_g[perm[: n // 2]], true_g[perm[n // 2:]]
            k = len(half_a)
            Zb = pca.transform(half_b)
            src = rng.choice(start_idx, k, replace=len(start_idx) < k)
            torch.manual_seed(seed)
            sets = {
                "noise_floor": half_a,
                "copy_start": G[src],
                args.tag: predict(model, G32[src], tp_of[start_day], tp_of[target_day]),
            }
            nl_rng = np.random.default_rng(10_000 + seed)
            Znl_k = Znl[nl_rng.choice(len(Znl), min(k, len(Znl)), replace=False)] if Znl is not None else None
            for name, pg in sets.items():
                Zp = pca.transform(pg)
                m = {**evaluate(Zb, Zp, seed, "pca_"), **evaluate(half_b, pg, seed, "gene_")}
                if Znl_k is not None:
                    r = evaluate(Znl_k, Zp, seed, "rq3_pca_")
                    m.update({kk: v for kk, v in r.items() if not kk.endswith("sinkhorn_w2")})
                rows.append({"split": split_col, "target_day": target_day, "baseline": name,
                             "seed": seed, "n_true": len(half_b), **m})
            print(f"  [{split_col}] day {target_day} seed {seed} done", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", type=Path, default=C.PROC_DIR / "gse228421_labelled.h5ad")
    ap.add_argument("--splits", nargs="+", default=["tp_holdout_d3"],
                    help="split names from splits.csv, 'lopo_all', or 'combine' to rebuild the table only")
    ap.add_argument("--tag", default=None, help="results subfolder / row name (default: built from the flags)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-pcs", type=int, default=C.N_PCS)
    # loss ablations
    ap.add_argument("--recon-loss", choices=["mse", "nb"], default="mse")
    ap.add_argument("--blur", type=float, default=0.05)
    ap.add_argument("--align-coeff", type=float, default=0.0, help="0 = no non-lesional alignment loss")
    ap.add_argument("--time", choices=["index", "days"], default="index")
    # scNODE training (defaults = scNODE's benchmark/1_SingleCell_scNODE.py)
    ap.add_argument("--train-seed", type=int, default=C.SEED)
    ap.add_argument("--pretrain-iters", type=int, default=200)
    ap.add_argument("--pretrain-lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--latent-coeff", type=float, default=1.0)
    # architecture (scNODE's tuned values for its largest dataset, wot / three_interpolation)
    ap.add_argument("--latent-dim", type=int, default=50)
    ap.add_argument("--enc", default="none")
    ap.add_argument("--dec", default="50,50")
    ap.add_argument("--drift", default="50,50")
    ap.add_argument("--act", default="relu")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    if args.tag is None:
        args.tag = f"scnode_{args.recon_loss}_blur{args.blur:g}_align{args.align_coeff:g}" + \
                   ("_days" if args.time == "days" else "")
    if args.threads:
        torch.set_num_threads(args.threads)
    out_dir = C.RESULTS_DIR / "scnode" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = pd.read_csv(C.PROC_DIR / "splits.csv", index_col=0)
    wanted = []
    for s in args.splits:
        wanted += [c for c in splits.columns if c.startswith("lopo_")] if s == "lopo_all" else [s]
    wanted = [w for w in wanted if w in splits.columns]

    if wanted:
        (out_dir / "config.json").write_text(json.dumps({**vars(args), "inp": str(args.inp)}, indent=2))
        adata = sc.read_h5ad(args.inp)
        splits = splits.loc[adata.obs_names]
        nl_part = nl_halves(adata.obs, (adata.obs["site"].astype(str) == "NL").to_numpy())
        for col in wanted:
            print(f"Split {col}  [{args.tag}]", flush=True)
            rows = run_split(adata, col, splits[col], nl_part, args, out_dir)
            if rows:   # one file per split, so parallel jobs never overwrite each other
                pd.DataFrame(rows).to_csv(out_dir / f"scnode_metrics_{col}.csv", index=False)

    files = sorted(out_dir.glob("scnode_metrics_*.csv"))
    if files:
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        n_folds = df.loc[df["split"].str.startswith("lopo_"), "split"].nunique()
        df["split_group"] = df["split"].where(~df["split"].str.startswith("lopo_"), f"lopo ({n_folds} folds)")
        show = [c for c in ["pca_exact_w2", "pca_mmd", "gene_sinkhorn_w2", "gene_mmd",
                            "rq3_pca_exact_w2", "rq3_pca_mmd"] if c in df.columns]
        g = df.groupby(["split_group", "target_day", "baseline"])[show]
        tbl = g.mean().round(4).astype(str) + " ± " + g.std().fillna(0).round(4).astype(str)
        (out_dir / "scnode_table.md").write_text(tbl.reset_index().to_markdown(index=False))
        print(tbl.to_string())
        print(f"\nWrote {out_dir}/scnode_table.md")


if __name__ == "__main__":
    main()
