"""Per-patient results for the new-patient (leave-one-patient-out) tasks.

Table 1 averages the 4 LOPO folds, but patients differ a lot, so this breaks the same numbers out
per held-out patient. It only reads result files that already exist (no data, no GPU):
    results/baselines/baseline_metrics_all_seeds.csv   (05_pca_baselines.py)
    results/baselines/scvi_metrics_all_seeds.csv       (09_scvi_baseline.py)
    optional: scNODE all_runs.csv from 12_plot_scnode.py  (--scnode PATH)

Usage:  PSO_RESULTS_ROOT=... python scripts/per_patient_table.py [--scnode all_runs.csv]
Writes: results/baselines/per_patient_lopo.md and .csv
"""
import argparse
import os
from pathlib import Path

import pandas as pd

METHODS = [  # (column name in the output, source baseline name)
    ("Noise floor", "noise_floor"),
    ("No change", "copy_start"),
    ("Average shift (PCA)", "mean_shift"),
    ("scVI: no change", "scvi_recon_start"),
    ("scVI: average shift", "scvi_mean_shift"),
    ("scNODE (control)", "scNODE control"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path,
                    default=Path(os.environ.get("PSO_RESULTS_ROOT", "results")) / "baselines")
    ap.add_argument("--scnode", type=Path, default=None, help="all_runs.csv from 12_plot_scnode.py")
    ap.add_argument("--metric", default="pca_exact_w2")
    args = ap.parse_args()

    frames = [pd.read_csv(args.results / f) for f in
              ("baseline_metrics_all_seeds.csv", "scvi_metrics_all_seeds.csv")]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["split"].str.startswith("lopo_")]
    per = df.groupby(["split", "target_day", "baseline"])[args.metric].mean().unstack("baseline")

    if args.scnode is not None:
        sc = pd.read_csv(args.scnode)
        sc = sc[(sc["status"] == "COMPLETED") & sc["split"].str.startswith("lopo_")]
        for run, g in sc.groupby("run"):
            per[run] = g.set_index(["split", "target_day"])[args.metric].reindex(per.index).values

    per.index = per.index.set_levels(per.index.levels[0].str.replace("lopo_", ""), level=0)
    per.index.names = ["patient", "day"]
    cols = [(name, src) for name, src in METHODS if src in per.columns]
    floor, nochange = per["noise_floor"], per["copy_start"]

    def cell(src, i):
        v = per.loc[i, src]
        if pd.isna(v):
            return "–"
        if src in ("noise_floor", "copy_start"):
            return f"{v:.2f}"
        gap = 100 * (nochange[i] - v) / (nochange[i] - floor[i])
        return f"{v:.2f} ({gap:+.0f}%)"

    lines = ["| Held-out patient | Day | " + " | ".join(n for n, _ in cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for i in per.index:
        lines.append(f"| {i[0]} | {int(i[1])} | " + " | ".join(cell(s, i) for _, s in cols) + " |")
    md = "\n".join(lines)
    out = args.results / "per_patient_lopo"
    per[[s for _, s in cols]].round(4).to_csv(out.with_suffix(".csv"))
    out.with_suffix(".md").write_text(
        f"# New-patient tasks, per held-out patient ({args.metric}, lower is better)\n\n"
        "Brackets: % of the gap from \"no change\" to the noise floor closed for that patient "
        "(negative = worse than no change). Mean over 3 seeds.\n\n" + md + "\n")
    print(md)
    print(f"\nWrote {out}.md and .csv")


if __name__ == "__main__":
    main()
