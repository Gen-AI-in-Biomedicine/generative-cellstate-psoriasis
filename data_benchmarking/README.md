# Psoriasis cell-state transitions: data + benchmarking track (Mrunmayee)

Starter code for weeks 1–2 of the plan: download, QC, annotation, frozen splits, shared
metrics and PCA baselines for **GSE228421**. Everything has been run end-to-end on a
simulated dataset that mimics the GEO file layout; it has **not** yet touched the real data.

## Run order

```bash
bash psc/setup_psc.sh                      # once, on a Bridges-2 login node
bash scripts/01_download_gse228421.sh      # ~2.5 GB, login node
sbatch psc/preprocess.slurm                # or run 02 -> 05 by hand the first time (recommended)
```

| Script | Produces | Week |
|---|---|---|
| `02_load_qc.py` | `gse228421_qc.h5ad`, per-sample QC table + violins | 1 |
| `03_annotate.py` | `gse228421_annot.h5ad`, draft cell-type labels, UMAPs, marker dotplot | 1 |
| `04_make_splits.py` | `splits.csv` (frozen), `scnode_input.h5ad` | 2 |
| `05_pca_baselines.py` | `baseline_table.md`, train-fit PCA latents in `data/processed/latent/` | 2 |
| `src/metrics.py` | Sinkhorn W2 (scNODE settings), exact W2, MMD | shared |
| `src/scnode_adapter.py` | loader so scNODE's benchmark script runs on our data | 4 |

**Allocation:** `cis260266p` (11-781 class). It is GPU-only and both the GPU hours and the
Ocean storage are shared by the whole class, so every job, even CPU-only QC, goes to
`GPU-shared` with a tight time limit.

**Storage:** everything lives in `/ocean/projects/cis260266p/$USER`. Do not use `$PROJECT`:
on this account it points to a different (lab) allocation.

**First run: do it interactively** (`interact -p GPU-shared --gres=gpu:v100-32:1 -t 01:00:00 -A cis260266p` or a Jupyter session) and
look at `results/qc/qc_violins_pre.png` before trusting the default thresholds
(mito cap 20%, 5-MAD on counts/genes, scrublet per sample).

## What the data actually is (checked on GEO)

**GSE228421**: 5 patients with severe psoriasis on **risankizumab (anti-IL-23)**.
20 samples: per patient, day 0 lesional + day 0 non-lesional, day 3 lesional, day 14 lesional.
Processed 10x matrices only (raw reads are in dbGaP). Paper: PMID 38291032.

Consequences for the project:
- **No IL-17A arm here.** The "IL-17A vs IL-23" extension can only come from GSE278330 or another dataset.
- **Non-lesional skin exists only at day 0.** It's the natural "healthy" target for RQ3 and is
  kept out of every training split (`ref_nl` role).
- 5 patients means LOPO = 5 folds of 1 patient each: report per-fold numbers, not just means.

**GSE278330**: I couldn't open the GEO page from here (NCBI blocked the request). Before
week 2, check: which drug(s), skin vs blood, which time points, whether each patient has a
before/after pair, and file format. If it's IL-23 only too, raise it with the team early.


## Data-integrity findings (GSE228421 as deposited on GEO)

1. **Unfiltered matrices.** GEO has raw 10x matrices (~2M barcodes/sample, mostly empty droplets).
   02_load_qc.py drops barcodes with <200 genes, then a per-sample valley cutoff removes the
   remaining low-quality bump.
2. **Duplicated library.** P3 day-0 lesional and non-lesional (GSM7120457/58) are a ~46%-depth
   re-sequencing of P2 day-0 (GSM7120453/54): 100% shared cell barcodes, per-cell UMI r = 1.000,
   pseudobulk r = 0.9997 (07_duplicate_check.py). Genetic markers say the library is P2's
   (GSTM1-null, like P2 day 3/14; P3 day 3/14 express GSTM1) (08_identity_check.py).
   P3's day 0 is therefore missing. Both GSMs are in `EXCLUDE_GSMS` (src/config.py) and are
   removed when labels are finalised. P3 keeps day 3 + day 14 as training data but is never a
   test target, and has no LOPO fold. Authors contacted for the correct files.
3. **Ambient RNA.** S100A8/9 in fibroblasts/endothelial/T cells of lesional samples is ~1-7% of
   the keratinocyte level (06_sanity_checks.py). Present but too small to drive keratinocyte signals.
4. **Design notes from the paper (Francis et al. 2024).** Dermal and epidermal suspensions were
   mixed 1:1, so cell-type proportions are set by design. All 5 patients cleared by week 16
   (responders only). Libraries were sequenced on NextSeq and NovaSeq.

## Splits (frozen in `splits.csv`, one column per split)

Roles: `train`, `start` (initial population, also training data), `test`, `ref_nl`, `unused`.

- `tp_holdout_d3`: train D0 + D14 for all patients, predict D3 (interpolation; the proposal's main task)
- `forecast_d14`: train D0 + D3, predict D14 (extrapolation; harder)
- `lopo_P1..P5`: train on 4 patients at all days; push the held-out patient's D0 forward to D3 and D14

Every model, ours included, should read this file rather than re-splitting.

## Baselines and how to read the numbers

`copy_start`, `copy_end`, `mixture`, `mean_shift`, `ot_interp` (exact-OT displacement
interpolation, the Schiebinger-style reference), and `noise_floor` (two halves of the real test
cells against each other). All metrics are computed against the same half of the real cells,
at equal sample sizes, in a train-fit PCA space and in HVG gene space.

Two things the simulated run already showed:
1. **Raw W2 numbers are meaningless without the noise floor.** Two samples from the same
   distribution in 2000-D gene space have a large W2. Report `model − noise_floor` or the ratio.
2. **Gene-space W2 rewards smoothed predictions.** `ot_interp` averages pairs of cells, which
   denoises them, and it scored *below* the noise floor on gene-space W2 while MMD correctly
   flagged it as worse. A decoder that outputs mean expression will look great on that metric
   too. Lead Table 1 with PCA-space W2 + MMD; treat gene-space W2 as secondary.

## Decisions to raise with Shailja and Nikita

- Metric space for Table 1 (see above), and one shared HVG list vs per-split HVGs (baselines refit per split to avoid leakage).
- scNODE uses integer time indices, so day 0/3/14 becomes 0/1/2. Real-time (0, 3, 14) is a cheap ablation.
- Patient effects: check `umap_patient.png`. If cells cluster by patient, the PCA baselines are a
  weak reference and the scVI latent (week 3, `batch_key="patient"` or `"sample"`) matters more.
- How cell-type-aware modelling should use `obs["celltype"]` / `obs["compartment"]`.

## Week-by-week (your column of the timeline)

- **Week 1** — download, QC, annotation. Fix labels by hand in
  `results/annotation/cluster_to_celltype.csv`, rerun `03_annotate.py --labels-csv ...`.
  Biological sanity check: the `KC_inflammatory` fraction (KRT16/S100A7-9/DEFB4A) should fall from D0 to D14.
- **Week 2** — `04` + `05`; share `splits.csv`, `src/metrics.py`, `baseline_table.md` with the team.
- **Week 3** — scVI baseline: train on `train`+`start` cells, same splits, same metrics; GPU via `psc/gpu_template.slurm`.
- **Week 4** — scNODE baseline via `src/scnode_adapter.py` (clone rsinghlab/scNODE alongside this repo).
- **Week 5–6** — full benchmark on the D3 holdout + LOPO, compare against the baselines.
