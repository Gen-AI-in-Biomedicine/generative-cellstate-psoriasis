# Table 1 (draft): every method on every task

PCA-space Wasserstein-2, lower is better. In brackets: share of the gap between "no change" and the noise floor that the method closes (negative = worse than no change).
Mean over 3 evaluation seeds; new-patient tasks are also averaged over 4 LOPO folds (P1, P2, P4, P5).
Data: Delta rebuild (159,113 cells). Baselines: 05_pca_baselines.py / 09_scvi_baseline.py. scNODE: Shailja's 10_scnode.py runs (shailja branch, all_runs.csv).

| Method | Day-3 holdout | Day-14 forecast | New patient, day 3 | New patient, day 14 |
|---|---|---|---|---|
| Noise floor (best possible) | 6.72 | 6.53 | 6.42 | 6.09 |
| No change (day-0 cells) | 8.07 | 9.67 | 10.25 | 13.38 |
| Copy day-14 cells | 8.71 (-47%) | – | – | – |
| Copy day-3 cells | – | 8.48 (+38%) | – | – |
| Mixture of day 0 + day 14 | 7.80 (+20%) | – | – | – |
| Average shift (PCA) | 8.00 (+5%) | 10.84 (-37%) | 10.56 (-8%) | 14.01 (-9%) |
| OT interpolation (PCA) | 7.67 (+30%) | – | – | – |
| scVI: no change | 7.88 (+14%) | 9.52 (+4%) | 9.92 (+9%) | 13.09 (+4%) |
| scVI: average shift | 7.85 (+16%) | 9.40 (+9%) | 10.09 (+4%) | 13.29 (+1%) |
| scVI: OT interpolation | 7.71 (+27%) | – | – | – |
| scNODE (control) | 8.42 (-26%) | 9.80 (-4%) | 10.24 (+0%) | 13.00 (+5%) |
| scNODE + blur 0.01 | 8.32 (-19%) | 9.69 (-1%) | 10.25 (+0%) | 13.00 (+5%) |
| scNODE + NL alignment 0.1 | 8.42 (-26%) | 9.78 (-4%) | 10.25 (+0%) | 13.07 (+4%) |
| scNODE + NB loss | 8.86 (-58%) | 9.74 (-2%) | 11.08 (-22%)* | 12.50 (+12%)* |

## New-patient tasks, per held-out patient

Same metric; brackets = % of that patient's gap from "no change" to the noise floor closed. Made by `scripts/per_patient_table.py`.

| Held-out patient | Day | Noise floor | No change | Average shift (PCA) | scVI: no change | scVI: average shift | scNODE (control) |
|---|---|---|---|---|---|---|---|
| P1 | 3 | 6.73 | 11.85 | 12.18 (-6%) | 11.46 (+8%) | 11.91 (-1%) | 11.99 (-3%) |
| P1 | 14 | 6.17 | 14.77 | 14.78 (-0%) | 14.48 (+3%) | 14.46 (+4%) | 13.55 (+14%) |
| P2 | 3 | 6.44 | 11.31 | 11.73 (-9%) | 10.91 (+8%) | 11.04 (+6%) | 10.87 (+9%) |
| P2 | 14 | 6.52 | 11.76 | 12.56 (-15%) | 11.32 (+8%) | 11.68 (+2%) | 11.50 (+5%) |
| P4 | 3 | 6.11 | 8.05 | 8.57 (-27%) | 7.77 (+14%) | 7.98 (+4%) | 8.08 (-2%) |
| P4 | 14 | 6.06 | 11.24 | 12.51 (-25%) | 11.07 (+3%) | 11.52 (-5%) | 11.60 (-7%) |
| P5 | 3 | 6.40 | 9.80 | 9.76 (+1%) | 9.53 (+8%) | 9.44 (+11%) | 10.03 (-7%) |
| P5 | 14 | 5.62 | 15.75 | 16.16 (-4%) | 15.47 (+3%) | 15.51 (+2%) | 15.37 (+4%) |

- P1 and P5, the two patients whose keratinocytes resolve by day 14, are the hardest day-14 targets ("no change" 14.8 and 15.8 vs 11.2-11.8): they change the most.
- No method helps every patient. scNODE's gains come mostly from P1 day 14 (+14%); it is worse than "no change" for P4 on both days.
- One average shift applied to a new patient is worse than "no change" for 7 of 8 patient-days.

## PCA-space MMD (lower is better)

| Method | Day-3 holdout | Day-14 forecast | New patient, day 3 | New patient, day 14 |
|---|---|---|---|---|
| Noise floor (best possible) | 0.0000 | -0.0001 | 0.0000 | 0.0000 |
| No change (day-0 cells) | 0.0046 | 0.0182 | 0.0270 | 0.0835 |
| Copy day-14 cells | 0.0106 | – | – | – |
| Copy day-3 cells | – | 0.0113 | – | – |
| Mixture of day 0 + day 14 | 0.0026 | – | – | – |
| Average shift (PCA) | 0.0031 | 0.0528 | 0.0341 | 0.0956 |
| OT interpolation (PCA) | 0.0030 | – | – | – |
| scVI: no change | 0.0035 | 0.0170 | 0.0242 | 0.0804 |
| scVI: average shift | 0.0032 | 0.0180 | 0.0282 | 0.0831 |
| scVI: OT interpolation | 0.0027 | – | – | – |
| scNODE (control) | 0.0139 | 0.0233 | 0.0357 | 0.0869 |
| scNODE + blur 0.01 | 0.0146 | 0.0220 | 0.0365 | 0.0866 |
| scNODE + NL alignment 0.1 | 0.0144 | 0.0226 | 0.0362 | 0.0868 |
| scNODE + NB loss | 0.0180 | 0.0238 | 0.0401* | 0.0649* |

## Notes

- \* = 3 folds only (see below).

- scVI rows decode through scVI, which pulls cells slightly toward the average and flatters every scVI row. Compare scVI methods with "scVI: no change", not with the PCA "no change".
- scNODE + NB loss: new-patient columns average only 3 folds, because the lopo_P5 run failed (encoder std reached 0). P5 is the hardest day-14 fold (scNODE control 15.37 vs 11.5-13.5 for the others), so leaving it out makes this row look better than it is: its new-patient numbers are NOT comparable with the 4-fold rows.
- Fold-to-fold spread on new-patient tasks is large (sd 1.5–2.0 W2 units), so report per-patient numbers alongside these means.
- Our model (architecture track) gets its own row once its runs are scored with the same protocol.
