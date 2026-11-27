"""Freeze the evaluation splits so every model (ours and baselines) is scored on identical cells.

Trajectory cells = lesional cells at day 0, 3, 14. Day-0 non-lesional cells are kept
aside as the "healthy-ish" reference for RQ3 (distance to non-lesional state).

Splits written as one column per split in data/processed/splits.csv, each cell tagged:
    train  : used to fit the model
    start  : the initial population the model is pushed forward from (also seen in training)
    test   : held out, only touched by evaluation
    ref_nl : non-lesional reference (never trained on)
    unused : not part of this split

  tp_holdout_d3      all 5 patients; train on D0 + D14, predict D3        (interpolation)
  forecast_d14       all 5 patients; train on D0 + D3, predict D14        (extrapolation)
  lopo_P{k}          train on the other 4 patients at all days; for the
                     held-out patient, start from its D0 and predict D3 + D14 (new patient)

Also writes data/processed/scnode_input.h5ad: HVG raw counts with obs['tp'] in the
1-indexed integer form scNODE's loaders expect, plus obs['day'] for real-time models.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C


def build_splits(obs: pd.DataFrame) -> pd.DataFrame:
    lesional = obs["site"].astype(str) == "L"
    nl = obs["site"].astype(str) == "NL"
    day = obs["day"].astype(int)
    patient = obs["patient"].astype(str)
    splits = pd.DataFrame(index=obs.index)
    # Patients without a day-0 lesional sample (e.g. P3 after removing the duplicated library)
    # can't be pushed forward from their own start, so their held-out time point is never a
    # test target; it is marked unused there (not train, which would leak the held-out day).
    has_start = patient.isin(set(patient[lesional & (day == 0)]))
    no_start = sorted(set(patient[lesional]) - set(patient[lesional & (day == 0)]))
    if no_start:
        print(f"Patients with no day-0 lesional sample (never test targets): {no_start}")

    def base():
        s = pd.Series("unused", index=obs.index, dtype=object)
        s[nl] = "ref_nl"
        return s

    s = base()
    s[lesional & day.isin([0, 14])] = "train"
    s[lesional & (day == 0)] = "start"
    s[lesional & (day == 3) & has_start] = "test"
    splits["tp_holdout_d3"] = s

    s = base()
    s[lesional & day.isin([0, 3])] = "train"
    s[lesional & (day == 0)] = "start"
    s[lesional & (day == 14) & has_start] = "test"
    splits["forecast_d14"] = s

    for p in sorted(patient.unique()):
        if p in no_start:
            continue
        s = base()
        s[lesional & (patient != p)] = "train"
        s[lesional & (patient == p) & (day == 0)] = "start"
        s[lesional & (patient == p) & day.isin([3, 14])] = "test"
        splits[f"lopo_{p}"] = s
    return splits


def main():
    ap = argparse.ArgumentParser()
    default_inp = C.PROC_DIR / "gse228421_labelled.h5ad"
    if not default_inp.exists():
        default_inp = C.PROC_DIR / "gse228421_annot.h5ad"
    ap.add_argument("--inp", type=Path, default=default_inp)
    args = ap.parse_args()

    adata = sc.read_h5ad(args.inp)
    splits = build_splits(adata.obs)
    splits.to_csv(C.PROC_DIR / "splits.csv")

    summary = {}
    for col in splits:
        summary[col] = {}
        for role in ["train", "start", "test", "ref_nl"]:
            m = splits[col] == role
            summary[col][role] = {
                "n_cells": int(m.sum()),
                "samples": sorted(adata.obs.loc[m, "sample"].astype(str).unique().tolist()),
            }
    with open(C.PROC_DIR / "splits_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(pd.DataFrame({c: {r: v["n_cells"] for r, v in d.items()} for c, d in summary.items()}).T.to_string())

    # ---- scNODE-compatible export (lesional only; their loader turns tp into an index 1..T)
    les = adata[adata.obs["site"].astype(str) == "L"].copy()
    hvg = les.var["highly_variable"].values if "highly_variable" in les.var else slice(None)
    out = les[:, hvg].copy()
    out.X = out.layers["counts"].copy()
    del out.layers
    out.uns.pop("log1p", None)   # X is raw counts again; stops scanpy thinking it's logged
    tp_index = {d: i + 1 for i, d in enumerate(sorted(out.obs["day"].unique()))}
    out.obs["tp"] = out.obs["day"].map(tp_index).astype(float)
    out.uns["tp_to_day"] = {str(v): int(k) for k, v in tp_index.items()}
    out.write_h5ad(C.PROC_DIR / "scnode_input.h5ad", compression="gzip")
    print(f"scNODE input: {out.n_obs} cells x {out.n_vars} HVGs, tp map {tp_index}")


if __name__ == "__main__":
    main()
