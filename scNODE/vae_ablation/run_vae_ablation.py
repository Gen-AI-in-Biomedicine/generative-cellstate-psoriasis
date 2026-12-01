"""
VAE architecture ablations for scNODE on the psoriasis data.

We compare these encoder/decoder setups:
  baseline       the original scNODE encoder (its hidden layers are linear)
  deterministic  the encoder's std is a small constant, so it's a plain autoencoder
  relu_enc       the encoder's hidden layers use ReLU
  dropout        dropout after the hidden layers of the encoder and decoder

and try baseline at several latent sizes. Optional settings for any config:
  --kl-coeff X           add a KL prior on the latent space (a beta-VAE; scNODE's default is 0)
  --center-by-patient    train on each patient's cells minus that patient's day-0 mean, so
                         the ODE learns change from each patient's own baseline; predictions
                         get the patient's day-0 mean added back (implies --dec-output-linear)
  --dec-output-linear    drop the decoder's final ReLU (needed for centered data; also a
                         control on its own)

Each model is also scored with its ODE
step skipped (the "recon" rows: start cells encoded and decoded straight back),
which shows how much of the error comes from the VAE itself. Everything is scored the same way as
the team's PCA / scVI baselines (data_benchmarking/BASELINE_PARAMETERS.md), using
the team's own code for the gene/PCA space and the metrics, so our numbers can go
in the same table.

Usage (from scNODE/):
  python vae_ablation/run_vae_ablation.py inspect                 # check the data
  python vae_ablation/run_vae_ablation.py plan --out-dir DIR      # write the task list
  python vae_ablation/run_vae_ablation.py run --manifest DIR/manifest.json --task-id N

Normally you don't call plan/run yourself: submit.sh does it and starts one SLURM
job per task.
"""
import argparse
import importlib.util
import itertools
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

SCNODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(SCNODE_DIR)
sys.path.insert(0, SCNODE_DIR)

DATA_DIR = "/projects/bjvz/psoriasis-data"
BENCH_DIR = os.path.join(REPO_DIR, "data_benchmarking")
SPLITS = ["tp_holdout_d3", "lopo_P1", "lopo_P2", "lopo_P4", "lopo_P5"]

# Skip rules from BASELINE_PARAMETERS.md
MIN_START_CELLS = 20
MIN_TEST_CELLS = 40

# The settings passed to constructscNODEModel for each config
CONFIGS = {
    "baseline":      {"architecture": "baseline",      "latent_enc_act": "none"},
    "deterministic": {"architecture": "deterministic", "latent_enc_act": "none"},
    "relu_enc":      {"architecture": "baseline",      "latent_enc_act": "relu"},
    "dropout":       {"architecture": "dropout",       "latent_enc_act": "none"},
}


# ---------------------------------------------------------------------------
# Loading the data
# ---------------------------------------------------------------------------

def load_team_code(bench_dir):
    """Import the team's shared_space() and evaluate() from data_benchmarking (mrun branch)."""
    if not os.path.isdir(os.path.join(bench_dir, "src")):
        sys.exit("Can't find data_benchmarking/ at {}. It's on the mrun branch, so run this from a "
                 "branch based on mrun, or pass --bench-dir.".format(bench_dir))
    sys.path.insert(0, bench_dir)
    from src.metrics import evaluate

    # 05_pca_baselines.py starts with a digit, so it can't be imported the normal way
    path = os.path.join(bench_dir, "scripts", "05_pca_baselines.py")
    spec = importlib.util.spec_from_file_location("pca_baselines", path)
    pca_baselines = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pca_baselines)
    return pca_baselines.shared_space, evaluate


def load_data(h5ad_path, splits_path):
    """Read the labelled h5ad and splits.csv, with splits in the same cell order as the h5ad."""
    import anndata
    adata = anndata.read_h5ad(h5ad_path)
    splits = pd.read_csv(splits_path, index_col=0)
    n_missing = (~adata.obs_names.isin(splits.index)).sum()
    if n_missing:
        raise ValueError("{} cells in the h5ad aren't in splits.csv".format(n_missing))
    return adata, splits.loc[adata.obs_names]


def get_split(adata, splits, split_name):
    """Boolean masks over cells for one split, plus each cell's day."""
    if split_name not in splits.columns:
        raise ValueError("No split '{}' in splits.csv. Available: {}".format(
            split_name, list(splits.columns)))
    role = splits[split_name].astype(str).values
    return {
        "train": np.isin(role, ["train", "start"]),   # protocol: train on train + start cells
        "start": role == "start",
        "test": role == "test",
        "day": adata.obs["day"].astype(int).values,
    }


# ---------------------------------------------------------------------------
# Making scNODE run on a GPU
# ---------------------------------------------------------------------------

def patch_scnode_for_gpu():
    """scNODE draws its random noise as CPU tensors, which breaks on a GPU.

    Replace those helpers with versions that draw the noise on the same device as
    the data. The math is the same: mean + N(0, 1) * std.
    """
    import torch
    import model.dynamic_model as dynamic_model
    import optim.running_arch_ablation as running

    def sample_gaussian(mean, std):
        return mean + torch.randn_like(mean) * std

    def vae_reconstruct(self, data):
        device = next(self.parameters()).device
        latents, recons = [], []
        for x in data:
            mu, std = self.latent_encoder(torch.as_tensor(x, dtype=torch.float32, device=device))
            z = sample_gaussian(mu, std)
            latents.append(z)
            recons.append(self.obs_decoder(z))
        return latents, recons

    # scNODE's encoder computes std as abs(...), which is occasionally exactly 0 for a
    # cell in some latent dimension. scNODE builds a torch Normal from it that's never
    # sampled from (sampling uses mean + noise * std, which is fine with 0), but torch's
    # argument check still rejects it and crashes the run. Turning the check off
    # changes no numbers; real NaNs are caught after prediction instead.
    torch.distributions.Distribution.set_default_validate_args(False)

    dynamic_model.scNODE._sampleGaussian = lambda self, mean, std: sample_gaussian(mean, std)
    dynamic_model.scNODE.vaeReconstruct = vae_reconstruct
    running.sampleGaussian = sample_gaussian

    # Time grids stay on the CPU: scNODE's training code turns them into numpy arrays,
    # and torchdiffeq moves them to the GPU itself. Hide its warning about doing that.
    warnings.filterwarnings("ignore", message="t is not on the same device as y0")


# ---------------------------------------------------------------------------
# Training and predicting
# ---------------------------------------------------------------------------

def time_points(days, scale):
    """Map days (0, 3, 14) to the times the ODE uses.

    "index" gives 0, 1, 2 like the original scNODE and the team's adapter.
    "days" keeps the real spacing, scaled to 0-1.
    """
    if scale == "index":
        return {day: float(i) for i, day in enumerate(days)}
    return {day: day / float(max(days)) for day in days}


def train_model(cells_by_day, times, config, latent_dim, model_settings, train_settings, device):
    """Build one scNODE model and train it."""
    import torch
    import torch.nn as nn
    from optim.running_arch_ablation import constructscNODEModel, scNODETrainWithPreTrain

    train_data = [torch.tensor(x, dtype=torch.float32, device=device) for x in cells_by_day]
    train_tps = torch.tensor(times, dtype=torch.float32)

    model = constructscNODEModel(
        n_genes=cells_by_day[0].shape[1],
        latent_dim=latent_dim,
        enc_latent_list=model_settings["enc_hidden"] or None,
        dec_latent_list=model_settings["dec_hidden"] or None,
        drift_latent_size=model_settings["drift_hidden"] or None,
        latent_dec_act=model_settings["dec_act"],
        drift_act=model_settings["drift_act"],
        ode_method="euler",
        fixed_std=model_settings["fixed_std"],
        dropout_p=model_settings.get("dropout_p", 0.1),
        **CONFIGS[config]
    )
    if model_settings.get("dec_output_linear") or model_settings.get("center_by_patient"):
        # The decoder ends Linear -> ReLU, so it can't output negative values, which
        # centered data has. Drop that last ReLU (the hidden layers keep theirs).
        if not isinstance(model.obs_decoder.net[-1], nn.Linear):
            model.obs_decoder.net[-1] = nn.Identity()
    model = model.to(device)

    model, losses, *_ = scNODETrainWithPreTrain(
        train_data, train_tps, model,
        latent_coeff=train_settings["latent_coeff"],
        epochs=train_settings["epochs"],
        iters=train_settings["iters"],
        batch_size=train_settings["batch_size"],
        lr=train_settings["lr"],
        pretrain_iters=train_settings["pretrain_iters"],
        pretrain_lr=train_settings["pretrain_lr"],
        kl_coeff=train_settings.get("kl_coeff", 0.0),
    )
    model.eval()
    return model, losses


def predict(model, start_cells, times, device):
    """Push each start cell forward through the ODE and return the cells at the last time.

    We don't use scNODE's predict(): it repeats the first half of the start cells
    when you ask for as many cells as you give it, and takes the first cells in file
    order (which is grouped by patient) when you ask for fewer.
    """
    import torch
    with torch.no_grad():
        x = torch.tensor(start_cells, dtype=torch.float32, device=device)
        mu, std = model.latent_encoder(x)
        z0 = mu + torch.randn_like(mu) * std
        trajectory = model.obs_decoder(model.diffeq_decoder(z0, torch.tensor(times, dtype=torch.float32)))
    return trajectory[:, -1, :].double().cpu().numpy()


def patient_baselines(expr, patient, day, train, start_day):
    """Each patient's mean expression over their training cells on the start day.

    A patient with no start-day cells (P3 has no day 0) gets the mean over all
    start-day training cells instead.
    """
    on_start_day = train & (day == start_day)
    overall = expr[on_start_day].mean(axis=0)
    baselines = {}
    for p in np.unique(patient[train]):
        rows = on_start_day & (patient == p)
        baselines[p] = expr[rows].mean(axis=0) if rows.any() else overall
    return baselines


def center(cells, patients, baselines):
    """Subtract each cell's patient baseline (float32 copy)."""
    out = np.asarray(cells, dtype=np.float32).copy()
    for p in np.unique(patients):
        out[patients == p] -= baselines[p].astype(np.float32)
    return out


def reconstruct(model, start_cells, device, seed):
    """Encode the start cells and decode them straight back, with no ODE step.

    Scoring this against the target day, like copy_start, shows how much the VAE
    alone changes the cells. It uses its own random generator, so it doesn't
    change any of the other numbers.
    """
    import torch
    generator = torch.Generator(device=device).manual_seed(20000 + seed)
    with torch.no_grad():
        x = torch.tensor(start_cells, dtype=torch.float32, device=device)
        mu, std = model.latent_encoder(x)
        noise = torch.randn(mu.shape, generator=generator, device=device)
        decoded = model.obs_decoder(mu + noise * std)
    return decoded.double().cpu().numpy()


# ---------------------------------------------------------------------------
# inspect: check the data before submitting anything
# ---------------------------------------------------------------------------

def inspect(args):
    adata, splits = load_data(args.h5ad, args.splits)
    print("{} cells x {} genes, layers: {}".format(adata.n_obs, adata.n_vars, list(adata.layers.keys())))
    print("obs columns:", list(adata.obs.columns))
    for col in ["patient", "day", "site", "sample"]:
        if col not in adata.obs:
            print("  missing obs column '{}'".format(col))
    for layer in ["counts", "lognorm"]:
        if layer not in adata.layers:
            print("  missing layer '{}'".format(layer))

    print("\nCells per role in each split:")
    print(splits.apply(lambda col: col.value_counts()).fillna(0).astype(int).T.to_string())

    for name in args.split_names or list(splits.columns):
        s = get_split(adata, splits, name)
        day = s["day"]
        test_counts = {int(d): int((s["test"] & (day == d)).sum()) for d in np.unique(day[s["test"]])}
        line = "\n{}: trains on days {}, starts from {} cells on day {}, test cells per day {}".format(
            name, sorted(np.unique(day[s["train"]]).tolist()), int(s["start"].sum()),
            sorted(np.unique(day[s["start"]]).tolist()), test_counts)
        if s["start"].sum() < MIN_START_CELLS:
            line += "  (skipped: fewer than {} start cells)".format(MIN_START_CELLS)
        print(line)


# ---------------------------------------------------------------------------
# plan: write the list of tasks
# ---------------------------------------------------------------------------

def plan(args):
    for config in args.configs:
        if config not in CONFIGS:
            raise ValueError("Unknown config '{}'. Choose from {}".format(config, list(CONFIGS)))

    if args.design == "full":
        # every config at every latent size
        combos = list(itertools.product(args.configs, args.latent_dims))
    else:
        # reduced: try every latent size on baseline only; the other configs use --main-latent
        if args.main_latent not in args.latent_dims:
            raise ValueError("--main-latent must be one of --latent-dims, so each ablation has a "
                             "baseline to compare with")
        combos = []
        for config in args.configs:
            sizes = args.latent_dims if config == "baseline" else [args.main_latent]
            combos += [(config, size) for size in sizes]

    tasks = [{"split": split, "config": config, "latent_dim": size}
             for split in args.split_names for config, size in combos]

    manifest = {
        "data": {
            "h5ad": os.path.abspath(args.h5ad),
            "splits": os.path.abspath(args.splits),
            "bench_dir": os.path.abspath(args.bench_dir),
        },
        "model": {
            "enc_hidden": args.enc_hidden,
            "dec_hidden": args.dec_hidden,
            "drift_hidden": args.drift_hidden,
            "dec_act": args.dec_act,
            "drift_act": args.drift_act,
            "fixed_std": args.fixed_std,
            "dropout_p": args.dropout_p,
            "time_scale": args.time_scale,
            "center_by_patient": args.center_by_patient,
            "dec_output_linear": args.dec_output_linear,
        },
        "train": {
            "pretrain_iters": args.pretrain_iters,
            "pretrain_lr": args.pretrain_lr,
            "epochs": args.epochs,
            "iters": args.iters,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "latent_coeff": args.latent_coeff,
            "kl_coeff": args.kl_coeff,
        },
        "eval": {"n_pcs": args.n_pcs},
        "seeds": args.seeds,
        "device": args.device,
        "out_dir": os.path.abspath(args.out_dir),
        "tasks": tasks,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "manifest.json")
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)

    sys.stderr.write("Wrote {} tasks ({} seeds each) to {}\n".format(len(tasks), len(args.seeds), path))
    print(len(tasks))   # submit.sh reads this to size the job array


# ---------------------------------------------------------------------------
# run: one task = one split, config and latent size, for every seed
# ---------------------------------------------------------------------------

def run(args):
    import torch

    with open(args.manifest) as f:
        manifest = json.load(f)
    task_id = args.task_id if args.task_id is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    task = manifest["tasks"][task_id]
    name = "{}_d{}__{}".format(task["config"], task["latent_dim"], task["split"])

    results_dir = os.path.join(manifest["out_dir"], "results")
    os.makedirs(results_dir, exist_ok=True)

    def result_path(seed):
        return os.path.join(results_dir, "{}__seed{}.json".format(name, seed))

    # Skip seeds that already have a result, so resubmitting only redoes what failed
    seeds = [s for s in manifest["seeds"] if args.overwrite or not os.path.exists(result_path(s))]
    if not seeds:
        print("All seeds already done for", name)
        return

    if manifest["device"] == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(manifest["device"])
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    patch_scnode_for_gpu()
    shared_space, evaluate = load_team_code(manifest["data"]["bench_dir"])
    started = time.time()
    print("Task {}: {}, seeds {}, on {}".format(task_id, name, seeds, device), flush=True)

    # Load the data and build this split's gene/PCA space, exactly like the baselines do
    adata, splits = load_data(manifest["data"]["h5ad"], manifest["data"]["splits"])
    split = get_split(adata, splits, task["split"])
    train, start, test, day = split["train"], split["start"], split["test"], split["day"]

    if start.sum() < MIN_START_CELLS:
        print("Only {} start cells, so this split is skipped (protocol rule)".format(int(start.sum())))
        for seed in seeds:
            with open(result_path(seed), "w") as f:
                json.dump({"task": dict(task, seed=seed), "task_id": task_id,
                           "skipped": "too few start cells", "metrics": []}, f)
        return

    hvg, expr, pca, _ = shared_space(adata, train, manifest["eval"]["n_pcs"])   # expr: lognorm HVGs
    patient = adata.obs["patient"].astype(str).values
    del adata

    all_days = sorted(np.unique(day[train | test]).tolist())   # 0, 3, 14
    time_of = time_points(all_days, manifest["model"]["time_scale"])
    train_days = sorted(np.unique(day[train]).tolist())
    start_day = int(np.unique(day[start])[0])
    test_days = [d for d in sorted(np.unique(day[test]).tolist())
                 if (test & (day == d)).sum() >= MIN_TEST_CELLS]
    start_cells = expr[start]
    start_patients = patient[start]
    centered = manifest["model"].get("center_by_patient", False)
    if centered:
        baselines = patient_baselines(expr, patient, day, train, start_day)
        cells_by_day = [center(expr[train & (day == d)], patient[train & (day == d)], baselines)
                        for d in train_days]
        model_start_cells = center(start_cells, start_patients, baselines)
        print("Centering by patient: baselines for {}".format(sorted(baselines)), flush=True)
    else:
        cells_by_day = [expr[train & (day == d)] for d in train_days]
        model_start_cells = start_cells

    print("Data ready in {:.0f}s: {} genes, train days {} with {} cells, {} start cells, test days {}".format(
        time.time() - started, expr.shape[1], train_days, [len(x) for x in cells_by_day],
        len(start_cells), test_days), flush=True)

    for seed in seeds:
        seed_started = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)   # scNODE samples its training batches with numpy

        model, losses = train_model(
            cells_by_day, [time_of[d] for d in train_days], task["config"], task["latent_dim"],
            manifest["model"], manifest["train"], device)
        train_minutes = (time.time() - seed_started) / 60

        scores = []
        for target_day in test_days:
            true_cells = expr[test & (day == target_day)]

            # Reference halves, exactly as in the protocol: score against half_b,
            # and half_a vs half_b is the noise floor
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(true_cells))
            half_a = true_cells[order[: len(true_cells) // 2]]
            half_b = true_cells[order[len(true_cells) // 2:]]
            k = len(half_a)

            # Our own random draws use a separate generator, so the halves stay identical
            # to the baselines'
            draw = np.random.default_rng(10000 + seed)
            few_start_cells = len(start_cells) < k
            picked_idx = draw.choice(len(start_cells), k, replace=few_start_cells)
            picked = model_start_cells[picked_idx]
            path_times = [time_of[d] for d in all_days if start_day <= d <= target_day]
            predicted = predict(model, picked, path_times, device)
            recon = reconstruct(model, picked, device, seed)   # same start cells, no ODE step
            if centered:
                # back to each picked cell's own patient scale
                offset = np.stack([baselines[p] for p in start_patients[picked_idx]])
                predicted = predicted + offset
                recon = recon + offset
            if not (np.isfinite(predicted).all() and np.isfinite(recon).all()):
                raise RuntimeError("seed {}: the model produced NaN/inf predictions, so training "
                                   "diverged; nothing was saved for this seed".format(seed))
            copy_start = start_cells[draw.choice(len(start_cells), k, replace=few_start_cells)]

            def score(cells):
                metrics = evaluate(pca.transform(half_b), pca.transform(cells), seed, "pca_")
                metrics.update(evaluate(half_b, cells, seed, "gene_"))
                return metrics

            day_scores = {
                "target_day": int(target_day),
                "n_true": len(half_b),
                "k": k,
                "model": score(predicted),
                "vae_recon_start": score(recon),
                "noise_floor": score(half_a),
                "copy_start": score(copy_start),
            }
            scores.append(day_scores)
            print("  seed {} day {}: pca_exact_w2 {:.3f} (recon {:.3f}, noise floor {:.3f}, copy_start {:.3f}), "
                  "pca_mmd {:.4f}".format(
                      seed, target_day, day_scores["model"]["pca_exact_w2"],
                      day_scores["vae_recon_start"]["pca_exact_w2"],
                      day_scores["noise_floor"]["pca_exact_w2"],
                      day_scores["copy_start"]["pca_exact_w2"], day_scores["model"]["pca_mmd"]),
                  flush=True)

        result = {
            "task": dict(task, seed=seed),
            "task_id": task_id,
            "n_hvg": int(expr.shape[1]),
            "metrics": scores,
            "final_loss": losses[-1] if losses else None,
            "train_minutes": train_minutes,
            "total_minutes": (time.time() - seed_started) / 60,
            "device": str(device),
            "model": manifest["model"],
            "train": manifest["train"],
        }
        with open(result_path(seed), "w") as f:
            json.dump(result, f, indent=2)
        if args.save_model:
            torch.save(model.state_dict(), result_path(seed).replace(".json", ".pt"))
        print("Saved {} ({:.1f} min)".format(result_path(seed), result["total_minutes"]), flush=True)


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")

    def add_data_args(p):
        p.add_argument("--h5ad", default=os.path.join(DATA_DIR, "gse228421_labelled.h5ad"))
        p.add_argument("--splits", default=os.path.join(DATA_DIR, "splits.csv"))
        p.add_argument("--split-names", nargs="+", default=None)

    p = commands.add_parser("inspect", help="check the data and splits")
    add_data_args(p)

    p = commands.add_parser("plan", help="write manifest.json and print the number of tasks")
    add_data_args(p)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--bench-dir", default=BENCH_DIR)
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
    p.add_argument("--latent-dims", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--design", choices=["reduced", "full"], default="reduced",
                   help="reduced (default): every latent size on baseline only, other configs at "
                        "--main-latent. full: every config at every latent size")
    p.add_argument("--main-latent", type=int, default=32)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--time-scale", choices=["index", "days"], default="index",
                   help="index: days 0/3/14 become times 0/1/2 (default). days: real spacing")
    # Model
    p.add_argument("--enc-hidden", nargs="*", type=int, default=[50])
    p.add_argument("--dec-hidden", nargs="*", type=int, default=[50])
    p.add_argument("--drift-hidden", nargs="*", type=int, default=[50, 50])
    p.add_argument("--dec-act", default="relu")
    p.add_argument("--drift-act", default="relu")
    p.add_argument("--fixed-std", type=float, default=1e-3)
    p.add_argument("--dropout-p", type=float, default=0.1, help="dropout probability for the dropout config")
    # Training (scNODE's defaults)
    p.add_argument("--pretrain-iters", type=int, default=200)
    p.add_argument("--pretrain-lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--latent-coeff", type=float, default=0.1)
    p.add_argument("--kl-coeff", type=float, default=0.0, help="KL prior weight (beta-VAE); 0 = scNODE default")
    p.add_argument("--center-by-patient", action="store_true",
                   help="train on cells minus each patient's day-0 mean; add it back to predictions")
    p.add_argument("--dec-output-linear", action="store_true",
                   help="drop the decoder's final ReLU (implied by --center-by-patient)")
    # Evaluation
    p.add_argument("--n-pcs", type=int, default=50)

    p = commands.add_parser("run", help="run one task")
    p.add_argument("--manifest", required=True)
    p.add_argument("--task-id", type=int, default=None, help="defaults to $SLURM_ARRAY_TASK_ID")
    p.add_argument("--overwrite", action="store_true", help="redo seeds that already have results")
    p.add_argument("--save-model", action="store_true", help="also save the trained weights")

    args = parser.parse_args()
    if args.command == "plan" and not args.split_names:
        args.split_names = SPLITS

    if args.command == "inspect":
        inspect(args)
    elif args.command == "plan":
        plan(args)
    elif args.command == "run":
        run(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
