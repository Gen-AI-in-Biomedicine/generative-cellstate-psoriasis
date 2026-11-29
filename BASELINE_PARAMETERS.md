# Baseline parameters and evaluation protocol

How the PCA and scVI baselines were run, so models and loss ablations can be scored the same way.
Everything lives on NCSA Delta under `/u/mwankhede/psoriasis/` (Bridges-2 is offline for PSC's datacenter move;
the dataset was rebuilt on Delta from the same GEO files with the same code).

## 1. Data

| What | Where / value |
|---|---|
| Main file | `data/processed/gse228421_labelled.h5ad` |
| Cells | 159,113 cells, 18 samples (P3 day-0 duplicate removed; 4 doublet-like clusters removed, see `labels/cluster_labels_delta_v2.csv`) |
| `X` and `layers["counts"]` | raw UMI counts |
| `layers["lognorm"]` | `normalize_total(target_sum=1e4)` then `log1p` (same as scNODE's preprocessing) |
| Useful `obs` columns | `patient` (P1–P5), `day` (0, 3, 14), `site` (L / NL), `sample`, `celltype`, `leiden` |
| Splits | `data/processed/splits.csv`, one column per split |

QC that produced this file: barcodes with ≥200 genes; per-sample gene floor at the dip between low-quality
and real cells (250–1,200, default 500); 5-MAD outliers on log counts and log genes; mito > 20% or 3 MADs
above the sample median removed; genes in < 3 cells dropped; Scrublet per sample (score > 0.25 fallback).

### Splits

Roles in `splits.csv`: `train`, `start` (the population you push forward; also training data), `test`,
`ref_nl` (day-0 non-lesional; never trained on), `unused`. **Train only on `train` + `start` cells.**

| Split | Train on | Predict |
|---|---|---|
| `tp_holdout_d3` | day 0 + day 14 | day 3 (main task) |
| `forecast_d14` | day 0 + day 3 | day 14 |
| `lopo_P1`, `lopo_P2`, `lopo_P4`, `lopo_P5` | other patients, all days | held-out patient's day 3 and day 14, from its day 0 |

P3 has no usable day 0, so it is training data only: never a test target, and no LOPO fold (4 folds, not 5).

## 2. Evaluation protocol (use this unchanged for every model and ablation)

Per split:

1. **Gene space.** 2,000 HVGs, `sc.pp.highly_variable_genes(flavor="seurat_v3", layer="counts", batch_key="sample")`,
   fit on `train` + `start` cells only. Evaluation uses `layers["lognorm"]` restricted to those genes.
2. **PCA space.** 50 components (`sklearn` PCA, `random_state=0`) fit on the same training cells' lognorm HVGs.
   Steps 1–2 are `shared_space(adata, train_mask, 50)` in `scripts/05_pca_baselines.py`. Import it rather than re-implementing.
3. **Reference cells.** For each test day and each seed in 0, 1, 2: `rng = np.random.default_rng(seed)`;
   `perm = rng.permutation(n_test)`; `half_a = test[perm[:n//2]]`, `half_b = test[perm[n//2:]]`.
   `half_b` is the reference every method is scored against.
4. **Prediction size.** Score exactly `k = n//2` predicted cells (subsample or sample to that size), since W2 depends on sample size.
5. **Noise floor.** `half_a` vs `half_b`: the best score any method can get.
6. **Predictions must be in lognorm HVG gene space** (shape `k × 2000`, same gene order), so they can be scored in
   gene space and projected with the split's PCA. A model that outputs counts: `log1p(counts / total_counts_all_genes * 1e4)`.
   A latent-space model: decode to genes first.
7. **Skip rules.** Skip a split with < 20 start cells, and a test day with < 40 test cells.

### Metrics (`src/metrics.py`, `evaluate(true=half_b, pred, seed, prefix)`)

| Metric | Settings |
|---|---|
| `exact_w2` | exact W2 via POT `emd2` (squared Euclidean cost, square-rooted), up to 3,000 cells per side |
| `sinkhorn_w2` | geomloss `SamplesLoss("sinkhorn", p=2, blur=0.05, scaling=0.5, debias=True)`, up to 5,000 cells (scNODE's settings) |
| `mmd` | unbiased MMD², RBF kernel averaged over bandwidths 0.5, 1, 2 × median squared distance, up to 3,000 cells |

Each is computed in PCA space (`pca.transform(...)`, prefix `pca_`) and HVG gene space (prefix `gene_`).

**Headline numbers: `pca_exact_w2` and `pca_mmd`.** Gene-space W2 is secondary because it rewards
over-smoothed predictions (an averaging baseline scored below the noise floor on it).
Report mean ± sd over seeds 0–2, next to the noise floor. For LOPO, give the 4-fold mean and each fold.

## 3. Baselines

### PCA baselines (`scripts/05_pca_baselines.py`): no training

`s = (target_day − start_day) / (end_day − start_day)`, so 3/14 for the day-3 holdout and 14/3 for the forecast.

| Baseline | What it predicts |
|---|---|
| `copy_start` | day-0 cells ("no change") |
| `copy_end` | day-14 cells (interpolation only) |
| `mixture` | day-0 and day-14 cells pooled in proportion (1 − s, s) |
| `mean_shift` | day-0 cells + s × (mean day 14 − mean day 0); LOPO: + average per-patient shift of training patients |
| `ot_interp` | exact OT pairs day 0 ↔ day 14 in PCA space (≤ 3,000 cells per side), then (1 − s)·x₀ + s·x₁₄ |
| `copy_last_train` | (forecast) day-3 cells |
| `noise_floor` | `half_a` vs `half_b` |

### scVI baseline (`scripts/09_scvi_baseline.py`)

| Setting | Value |
|---|---|
| Package | `scvi-tools`, `scvi.model.SCVI` |
| Input | raw counts of the split's 2,000 HVGs; trained on `train` + `start` cells only |
| `batch_key` | `patient` (not `sample`: each sample is one time point, so correcting for it would erase the treatment effect) |
| Architecture | `n_latent=30`, `n_layers=2`, `gene_likelihood="zinb"`; other settings at scvi-tools defaults |
| Training | `max_epochs=60`, `early_stopping=True`, `batch_size=512`, `lr=1e-3`, seed 0 |
| Dynamics | same rules as above, applied in the latent space (`scvi_recon_start`, `scvi_mean_shift`, `scvi_ot_interp`) |
| Decoding | sample counts from the ZINB (not the mean), using each source cell's HVG library size and patient; then `log1p(counts / full_total * 1e4)` |

Compare each scVI row with `scvi_recon_start`, not the PCA `copy_start`: decoding through scVI pulls cells
slightly toward the average, which flatters every scVI row a little.

### Reference halves (fixed)

The Bridges-2 runs of 05 drew the baseline predictions before the reference halves, while 09 drew the
halves first, so PCA and scVI rows were scored against different random halves. 05 now draws the halves
first, like 09 and step 3 above, so every method (baselines and models) is scored against identical cells.

## 4. Environment and compute

| What | Value |
|---|---|
| Python env | `/u/mwankhede/psoriasis/envs/psor` (Python 3.11; see `env/environment.yml` for the version pins) |
| torch | `2.15.0` (CUDA 13.2 build) |
| GPU | `gpuA40x4` / `gpuA100x4`, `--gpus-per-node=1`, account `bjvz-delta-gpu` |
| Seeds | `SEED = 0` (HVGs, PCA, model init); evaluation seeds 0, 1, 2 |

Job pattern (call the env's Python by full path, and set the data and results roots):

```bash
PY=/u/mwankhede/psoriasis/envs/psor/bin/python
ROOTS="PSO_DATA_ROOT=/u/mwankhede/psoriasis/data PSO_RESULTS_ROOT=<your results folder>"
sbatch -A bjvz-delta-gpu -p gpuA40x4,gpuA100x4 --gpus-per-node=1 --cpus-per-task=8 --mem=64g -t 02:00:00 \
  -J scvi_d3 -o logs/scvi_d3-%j.out --wrap "$ROOTS $PY scripts/09_scvi_baseline.py --splits tp_holdout_d3"
```

Point `PSO_RESULTS_ROOT` at your own folder so runs don't overwrite each other's results.
