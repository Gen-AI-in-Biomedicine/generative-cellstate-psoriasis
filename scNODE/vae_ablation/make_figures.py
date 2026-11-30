"""
Make the report figures from one or two runs.

    python vae_ablation/make_figures.py --main vae_ablation/runs/main2 --long vae_ablation/runs/long2

Run aggregate.py on each run first (it writes the all_results.csv this reads).

Figure 1 (ablations.png): each ablation minus baseline at the reference latent
size, matched by seed, for every split and day, plus the LOPO average.
Below zero = better than baseline. Points are means over seeds, bars are the sd.

Figure 2 (training_budget.png, needs --long): scNODE minus copy_start ("no change"),
matched by seed, for the default and the longer training. Below zero = better than
predicting no change at all.

Figure 3 (vae_vs_ode.png): for baseline scNODE, the VAE round trip alone (start
cells encoded and decoded, no ODE step) and the full model, each minus copy_start.
Where the full model sits above the round trip, the ODE step made predictions worse.

Each figure has a W2 panel and an MMD panel (lower is better for both), and a CSV
with the plotted numbers next to it.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
import pandas as pd

METRICS = [("pca_exact_w2", "Δ W2 (PCA space)"), ("pca_mmd", "Δ MMD (PCA space)")]

# Categorical palette in its validated order, plus a marker per slot so series
# don't rely on color alone
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "D", "^", "v"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

# Encoder ablations for figure 1, compared at the reference latent size.
# The latent-size ablation (every other baseline latent size in the run) is added after these.
ABLATIONS = [
    ("ReLU encoder", "relu_enc"),
    ("Deterministic encoder", "deterministic"),
    ("Dropout", "dropout"),
]


def load(run_dir):
    path = os.path.join(run_dir, "all_results.csv")
    if not os.path.exists(path):
        raise SystemExit("No all_results.csv in {}. Run aggregate.py on it first.".format(run_dir))
    return pd.read_csv(path)


def scores(df, method, config=None, latent_dim=None):
    """Metric values per (split, target_day, seed) for one row of the results."""
    rows = df[df["method"] == method]
    if config is not None:
        rows = rows[(rows["config"] == config) & (rows["latent_dim"] == latent_dim)]
    rows = rows.drop_duplicates(["split", "target_day", "seed"])
    return rows.set_index(["split", "target_day", "seed"])[[m for m, _ in METRICS]]


def with_lopo_mean(diff):
    """Add the average over LOPO folds (per seed and day) as split "LOPO mean"."""
    lopo = diff[diff.index.get_level_values("split").str.startswith("lopo_")]
    if lopo.empty:
        return diff
    mean = lopo.groupby(level=["target_day", "seed"]).mean()
    mean["split"] = "LOPO mean"
    mean = mean.reset_index().set_index(["split", "target_day", "seed"])
    return pd.concat([diff, mean])


def summarize(diff, label):
    """Mean and sd over seeds per split and day."""
    grouped = diff.groupby(level=["split", "target_day"])
    out = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_sd"))
    out["series"] = label
    return out.reset_index()


def category_order(splits_days):
    """Holdout first, then each LOPO fold, then the LOPO mean; days in order."""
    def key(sd):
        split, day = sd
        if split.startswith("tp_holdout"):
            rank = 0
        elif split == "LOPO mean":
            rank = 2
        else:
            rank = 1
        return (rank, split, day)
    return sorted(set(splits_days), key=key)


def category_label(split, day):
    if split.startswith("tp_holdout"):
        name = "Holdout"
    elif split.startswith("lopo_"):
        name = split.replace("lopo_", "")
    elif split == "LOPO mean":
        name = "LOPO avg"
    else:
        name = split
    return "{}\nday {}".format(name, day)


def dot_plot(summary, title, subtitle, out_path):
    """One panel per metric; one dot per series per split/day, with sd bars."""
    series = list(dict.fromkeys(summary["series"]))
    categories = category_order(zip(summary["split"], summary["target_day"]))
    x_of = {c: i for i, c in enumerate(categories)}
    width = 0.7
    offsets = np.linspace(-width / 2, width / 2, len(series)) if len(series) > 1 else [0.0]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
                         "axes.labelcolor": TEXT_SECONDARY, "xtick.color": TEXT_SECONDARY,
                         "ytick.color": TEXT_SECONDARY})
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(max(9, 0.95 * len(categories) + 2), 7),
                             sharex=True)

    for ax, (metric, ylabel) in zip(axes, METRICS):
        ax.axhline(0, color=TEXT_SECONDARY, linewidth=1, linestyle="--", zorder=1)
        for i, name in enumerate(series):
            rows = summary[summary["series"] == name]
            xs = [x_of[(s, d)] + offsets[i] for s, d in zip(rows["split"], rows["target_day"])]
            ax.errorbar(xs, rows[metric + "_mean"], yerr=rows[metric + "_sd"].fillna(0),
                        fmt=MARKERS[i], color=COLORS[i], markersize=7, markeredgecolor="white",
                        markeredgewidth=1.5, elinewidth=1.5, capsize=0, label=name, zorder=3)
        # Divider before the LOPO mean
        lopo_mean = [x_of[c] for c in categories if c[0] == "LOPO mean"]
        if lopo_mean:
            ax.axvline(min(lopo_mean) - 0.5, color=GRID, linewidth=1.5, zorder=0)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(TEXT_SECONDARY)

    axes[-1].set_xticks(range(len(categories)))
    axes[-1].set_xticklabels([category_label(s, d) for s, d in categories])
    # Legend of markers only (no error-bar stubs), in one or two rows under the subtitle
    handles = [Line2D([], [], marker=MARKERS[i], color=COLORS[i], linestyle="none", markersize=7,
                      markeredgecolor="white", markeredgewidth=1.5) for i in range(len(series))]
    ncol = len(series) if len(series) <= 3 else int(np.ceil(len(series) / 2))
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", y=0.99)
    fig.text(0.01, 0.948, subtitle, ha="left", va="top", fontsize=9.5, color=TEXT_SECONDARY, wrap=True)
    shift = 0.025 * subtitle.count("\n")           # room for a second subtitle line
    top = (0.86 if ncol < len(series) else 0.885) - shift
    fig.legend(handles, series, loc="upper left", bbox_to_anchor=(0.01, 0.915 - shift), ncol=ncol,
               frameon=False, handletextpad=0.3, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, top))
    for ext in ("png", "pdf"):
        fig.savefig(out_path + "." + ext, dpi=200, facecolor="white")
    plt.close(fig)
    summary.to_csv(out_path + ".csv", index=False)
    print("Wrote {}.png / .pdf / .csv".format(out_path))


def ablation_figure(main, ref_latent, out_dir):
    ref = scores(main, "model", "baseline", ref_latent)
    if ref.empty:
        raise SystemExit("No baseline_d{} in {}; pass --ref-latent".format(ref_latent, "the main run"))
    other_sizes = sorted(set(main.loc[(main["method"] == "model") & (main["config"] == "baseline"),
                                      "latent_dim"]) - {ref_latent})
    variants = [(label, config, ref_latent) for label, config in ABLATIONS]
    variants += [("Latent size {}".format(size), "baseline", size) for size in other_sizes]
    parts = []
    for label, config, latent in variants:
        variant = scores(main, "model", config, latent)
        if variant.empty:
            continue   # this run doesn't have it
        diff = (variant - ref.reindex(variant.index)).dropna()
        parts.append(summarize(with_lopo_mean(diff), label))
    if not parts:
        print("No ablations found next to baseline_d{}; skipping figure 1".format(ref_latent))
        return
    dot_plot(pd.concat(parts, ignore_index=True),
             "VAE ablations vs. baseline scNODE (latent {})".format(ref_latent),
             "Each variant minus baseline, matched by seed. Below 0 = better. "
             "Dots: mean over seeds; bars: sd.",
             os.path.join(out_dir, "ablations"))


def budget_figure(main, long, ref_latent, out_dir, long_label):
    parts = []
    candidates = [("Baseline, default training", main, "baseline"),
                  ("Dropout, default training", main, "dropout"),
                  ("Baseline, " + long_label, long, "baseline"),
                  ("Dropout, " + long_label, long, "dropout")]
    for label, df, config in candidates:
        model = scores(df, "model", config, ref_latent)
        if model.empty:
            continue
        copy_start = scores(df, "copy_start")
        diff = (model - copy_start.reindex(model.index)).dropna()
        parts.append(summarize(with_lopo_mean(diff), label))
    dot_plot(pd.concat(parts, ignore_index=True),
             "scNODE vs. predicting no change, by training length (latent {})".format(ref_latent),
             "Model minus copy_start, matched by seed; below 0 = better than no change.\n"
             "Holdout predicts patients seen in training; P1–P5 are patients held out of training.",
             os.path.join(out_dir, "training_budget"))


def vae_vs_ode_figure(main, long, ref_latent, out_dir, long_label):
    parts = []
    runs = [("default training", main)] + ([(long_label, long)] if long is not None else [])
    for run_label, df in runs:
        copy_start = scores(df, "copy_start")
        for method, name in [("vae_recon_start", "VAE round trip only"), ("model", "Full model (VAE + ODE)")]:
            values = scores(df, method, "baseline", ref_latent)
            if values.empty:
                continue
            diff = (values - copy_start.reindex(values.index)).dropna()
            parts.append(summarize(with_lopo_mean(diff), "{}, {}".format(name, run_label)))
    if not parts:
        print("No recon rows found (runs from before they were added); skipping figure 3")
        return
    dot_plot(pd.concat(parts, ignore_index=True),
             "Where the error comes from: VAE round trip vs. full model (baseline, latent {})".format(ref_latent),
             "Each minus copy_start, matched by seed; below 0 = better than no change.\n"
             "Round trip = start cells encoded and decoded with no ODE step.",
             os.path.join(out_dir, "vae_vs_ode"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main", required=True, help="run folder with the default-training ablations")
    p.add_argument("--long", default=None, help="run folder with the longer training (optional)")
    p.add_argument("--long-label", default="5× training")
    p.add_argument("--ref-latent", type=int, default=32)
    p.add_argument("--out", default="vae_ablation/figures")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    main_df = load(args.main)
    ablation_figure(main_df, args.ref_latent, args.out)
    long_df = load(args.long) if args.long else None
    if long_df is not None:
        budget_figure(main_df, long_df, args.ref_latent, args.out, args.long_label)
    vae_vs_ode_figure(main_df, long_df, args.ref_latent, args.out, args.long_label)


if __name__ == "__main__":
    main()
