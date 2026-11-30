"""
Collect the results of a run into tables.

    python vae_ablation/aggregate.py vae_ablation/runs/main

Writes into the run folder:
  all_results.csv          every metric, one row per split / day / model / seed
  summary.csv              mean and sd over seeds
  summary.md               the headline table for each split and day
  paired_vs_baseline.csv   each ablation minus baseline at the same latent size, matched by seed

The LOPO folds are shown one by one and also averaged as "lopo (4 folds)".
Each model also gets a "<model> recon" row: its start cells encoded and decoded
with no ODE step, so you can see how much of the error comes from the VAE alone.
"""
import glob
import json
import os
import sys

import pandas as pd

REFERENCE_ROWS = ["noise_floor", "copy_start"]   # don't depend on the model
MODEL_ROWS = {"model": "", "vae_recon_start": " recon"}   # one of each per model
HEADLINE = ["pca_exact_w2", "pca_mmd"]


def load_results(run_dir):
    """One row per (split, day, config, latent size, seed, method), plus a report of missing results."""
    with open(os.path.join(run_dir, "manifest.json")) as f:
        manifest = json.load(f)

    rows, finished = [], set()
    for path in sorted(glob.glob(os.path.join(run_dir, "results", "*.json"))):
        with open(path) as f:
            result = json.load(f)
        task = result["task"]
        finished.add((task["split"], task["config"], task["latent_dim"], task["seed"]))
        for day in result["metrics"]:
            for method in list(MODEL_ROWS) + REFERENCE_ROWS:
                if method not in day:   # results from before the recon rows existed
                    continue
                row = {
                    "split": task["split"],
                    "target_day": day["target_day"],
                    "config": task["config"],
                    "latent_dim": task["latent_dim"],
                    "seed": task["seed"],
                    "method": method,
                }
                row.update(day[method])
                rows.append(row)

    expected = [(t["split"], t["config"], t["latent_dim"], seed)
                for t in manifest["tasks"] for seed in manifest["seeds"]]
    missing = [e for e in expected if e not in finished]
    print("{} of {} results are in".format(len(expected) - len(missing), len(expected)))
    for split, config, latent_dim, seed in missing[:20]:
        print("  missing: {} {}_d{} seed {}".format(split, config, latent_dim, seed))
    return pd.DataFrame(rows)


def add_row_labels(df):
    """Label rows as e.g. "baseline_d32" and "baseline_d32 recon", or by name for the reference rows."""
    df = df.copy()
    df["row"] = df["method"]
    for method, suffix in MODEL_ROWS.items():
        rows = df["method"] == method
        df.loc[rows, "row"] = (df.loc[rows, "config"] + "_d" + df.loc[rows, "latent_dim"].astype(str)
                               + suffix)
    return df


def add_lopo_average(df, metrics):
    """Add rows for the LOPO folds averaged together, per seed."""
    lopo = df[df["split"].str.startswith("lopo_")]
    if lopo.empty:
        return df
    n_folds = lopo["split"].nunique()
    averaged = lopo.groupby(["target_day", "row", "seed"], as_index=False)[metrics].mean()
    averaged["split"] = "lopo ({} folds)".format(n_folds)
    return pd.concat([df, averaged], ignore_index=True)


def summarize(df, metrics):
    """Mean and sd over seeds for every split / day / row."""
    grouped = df.groupby(["split", "target_day", "row"])[metrics]
    means = grouped.mean().add_suffix("_mean")
    sds = grouped.std().add_suffix("_sd")
    return means.join(sds).reset_index()


def markdown_tables(summary):
    """One table per split and day: reference rows first, then the models."""
    def fmt(mean, sd, decimals):
        sd = 0.0 if pd.isna(sd) else sd
        return "{:.{d}f} ± {:.{d}f}".format(mean, sd, d=decimals)

    lines = []
    for (split, day), table in summary.groupby(["split", "target_day"]):
        lines.append("")
        lines.append("### {} — day {}".format(split, day))
        lines.append("")
        lines.append("| | pca_exact_w2 | pca_mmd | gene_sinkhorn_w2 |")
        lines.append("|---|---|---|---|")
        models = sorted(r for r in table["row"] if r not in REFERENCE_ROWS)
        for row_name in REFERENCE_ROWS + models:
            r = table[table["row"] == row_name].iloc[0]
            lines.append("| {} | {} | {} | {} |".format(
                row_name,
                fmt(r["pca_exact_w2_mean"], r["pca_exact_w2_sd"], 3),
                fmt(r["pca_mmd_mean"], r["pca_mmd_sd"], 4),
                fmt(r["gene_sinkhorn_w2_mean"], r["gene_sinkhorn_w2_sd"], 3)))
    return "\n".join(lines)


def paired_vs_baseline(df):
    """Each ablation minus baseline at the same split, day, latent size and seed."""
    models = df[df["method"] == "model"]
    keys = ["split", "target_day", "latent_dim", "seed"]
    baseline = models[models["config"] == "baseline"].set_index(keys)[HEADLINE]
    others = models[models["config"] != "baseline"].set_index(keys)
    if baseline.empty or others.empty:
        return None

    diff = others[HEADLINE] - baseline.reindex(others.index)
    diff["config"] = others["config"]
    diff = diff.reset_index()
    return diff.groupby(["config", "latent_dim", "split", "target_day"])[HEADLINE].agg(["mean", "std"])


def main(run_dir):
    df = load_results(run_dir)
    if df.empty:
        return
    df.to_csv(os.path.join(run_dir, "all_results.csv"), index=False)
    metrics = [c for c in df.columns if c.startswith(("pca_", "gene_"))]

    # The reference rows are the same for every model, so keep one copy of each
    df = add_row_labels(df)
    models = df[df["method"].isin(list(MODEL_ROWS))]
    references = df[df["method"].isin(REFERENCE_ROWS)].drop_duplicates(["split", "target_day", "seed", "method"])
    table = add_lopo_average(pd.concat([models, references]), metrics)

    summary = summarize(table, metrics)
    summary.to_csv(os.path.join(run_dir, "summary.csv"), index=False)

    md = markdown_tables(summary)
    with open(os.path.join(run_dir, "summary.md"), "w") as f:
        f.write(md + "\n")
    print(md)

    paired = paired_vs_baseline(df)
    if paired is not None:
        paired.to_csv(os.path.join(run_dir, "paired_vs_baseline.csv"))
        print("\nDifference from baseline (negative = better), mean and sd over seeds:")
        print(paired.to_string(float_format=lambda x: "{:+.4f}".format(x)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
