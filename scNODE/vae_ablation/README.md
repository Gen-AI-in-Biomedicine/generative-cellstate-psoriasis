# VAE architecture ablations

Does changing scNODE's VAE change how well it predicts later cell states? We test three things,
each against the original setup (`baseline`):

| Ablation | What's different | Compared with |
|---|---|---|
| Latent size | `baseline` with a latent size of 16, 32 or 64 | each other |
| Deterministic encoder (`deterministic`) | the encoder's std is fixed at 1e-3, so it's a plain autoencoder | `baseline_d32` |
| Nonlinear encoder (`relu_enc`) | ReLU in the encoder's hidden layers (the original's are linear) | `baseline_d32` |
| Dropout (`dropout`) | dropout after the hidden layers of the encoder and decoder (`--dropout-p`, default 0.1) | `baseline_d32` |

Every model also gets a **recon** row: its start cells encoded and decoded straight back, with no ODE
step. Comparing `baseline_d32` with `baseline_d32 recon` shows how much of the error comes from the VAE
itself and how much from the dynamics.

Each one runs on 5 splits (`tp_holdout_d3` and `lopo_P1/P2/P4/P5`) with seeds 0, 1 and 2. That's
25 tasks, each training 3 models, submitted as one SLURM job array. To also run every config at every
latent size (45 tasks), add `--design full`.

## How to run it

You need a branch based on `mrun`, because the scoring code in `data_benchmarking/` lives there.
Activate an env with torch, torchdiffeq, geomloss, POT, scanpy and scikit-misc (ideally the versions in
`data_benchmarking/env/environment.yml`), then from `scNODE/`:

```bash
# 1. Check the data looks right
python vae_ablation/run_vae_ablation.py inspect

# 2. Smoke test: one short task, to check everything works and see how long it takes
./vae_ablation/submit.sh smoke --split-names tp_holdout_d3 --configs baseline --latent-dims 32 \
    --seeds 0 --epochs 1 --iters 10 --pretrain-iters 20

# 3. The real run
./vae_ablation/submit.sh main

# 4. Check on it, then build the tables
squeue -u $USER
python vae_ablation/aggregate.py vae_ablation/runs/main

# 5. Figures (after running aggregate.py on each run)
python vae_ablation/make_figures.py --main vae_ablation/runs/main --long vae_ablation/runs/longtrain
```

Tasks take about 10 minutes at the default training (about 25 at `--epochs 50`), so a short time limit
gets them scheduled much faster on a busy cluster, e.g. `SBATCH_TIMELIMIT=00:30:00 ./vae_ablation/submit.sh main`.

If some tasks fail or run out of time, run the same `submit.sh` command again. It skips anything that
already has results.

## How it's scored

Exactly like the team's PCA and scVI baselines (`data_benchmarking/BASELINE_PARAMETERS.md`), using the
team's own code, so the numbers can go in the same table:

- For each split, the 2,000 genes and 50 PCs are chosen from that split's train + start cells only.
  scNODE is trained on the log-normalised values of those genes, using train + start cells.
- The real test cells are split in half. We predict as many cells as one half and score the prediction
  against the other half. The two halves scored against each other give the **noise floor**, the best
  possible score. Copying the start cells unchanged gives **copy_start**, the "no change" score.
- The main metrics are `pca_exact_w2` and `pca_mmd`. Look at both: a prediction that's too smooth can
  score well on W2 but badly on MMD.
- Days 0, 3 and 14 become times 0, 1 and 2, like the original scNODE (`--time-scale days` keeps the real
  spacing instead).

When the team's new baseline numbers are out, check that our `noise_floor` rows match theirs. If they
do, we're scoring in the same space.

### Two changes from scNODE's own code

- **Predictions.** scNODE's `predict()` repeats the first half of the start cells when you ask for as
  many cells as you give it, and takes the first cells in file order (grouped by patient) when you ask
  for fewer. We pick start cells at random instead and push each one forward once.
- **GPU support.** scNODE draws its random noise on the CPU, which crashes on a GPU. We swap in versions
  that draw it on the GPU. The math is the same.

## Settings

Training uses scNODE's defaults: 200 pretraining iterations, 10 epochs of 100 iterations, batch size 32,
learning rate 1e-3, `latent_coeff` 0.1, and hidden layers of 50 (encoder, decoder) and [50, 50] (ODE).
If the team's scNODE baseline uses something different, pass the same values to `submit.sh`
(e.g. `--latent-coeff 1.0`). Every setting is saved in `runs/<name>/manifest.json`.

Each task gets 1 GPU, 8 CPUs and 64 GB for up to 4 hours on `bjvz-delta-gpu`. Once the smoke test shows
the real time per task, set the `#SBATCH -t` line in `job.sbatch` to about 1.5x that, so the tasks
start sooner.

## Files

| File | What it does |
|---|---|
| `run_vae_ablation.py` | `inspect` checks the data, `plan` writes the task list, `run` trains and scores one task |
| `submit.sh` | writes the task list and submits the job array |
| `job.sbatch` | the SLURM job for one task |
| `aggregate.py` | turns the results into tables |
| `make_figures.py` | the report figures: ablations vs. baseline, and training length vs. "no change" |
| `../optim/layer_arch_ablation.py` | the encoder/decoder variants |
