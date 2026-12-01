"""Plots for the scNODE loss ablations, next to her PCA / scVI baselines. Reads saved results only.

Inputs (under $PSO_RESULTS_ROOT):
  scnode/<run>/scnode_metrics_*.csv, loss_*.npy        from 10_scnode.py
  scnode/_predictions/pred_<split>.npz                  from 11_scnode_predictions.py (optional)
  baselines/baseline_metrics_all_seeds.csv              from 05_pca_baselines.py (optional)
  baselines/scvi_metrics_<split>.csv                    from 09_scvi_baseline.py (optional)

Output: scnode/plots/*.png  (see the printed list)
"""
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C

RES = C.RESULTS_DIR
OUT = RES / "scnode" / "plots"
OUT.mkdir(parents=True, exist_ok=True)

# ---- style: colour-blind-safe palette, categorical slots in fixed order --------------------------
RUNS = {  # folder -> (label, colour)
    "scnode_mse_blur0.05_align0": ("scNODE control", "#257de0"),
    "scnode_nb_blur0.05_align0": ("+ NB recon loss", "#f47230"),
    "scnode_mse_blur0.05_align0.1": ("+ NL alignment (0.1)", "#00b894"),
    "scnode_mse_blur0.01_align0": ("+ blur 0.01", "#f2a600"),
}
CONTROL = "scnode_mse_blur0.05_align0"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BASE_GREY = "#8c8c8c"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 10, "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight",
})
SPLITS = ["tp_holdout_d3", "forecast_d14", "lopo_P1", "lopo_P2", "lopo_P4", "lopo_P5"]
TASKS = [("tp_holdout_d3", 3, "Day-3 holdout (interpolation)"), ("forecast_d14", 14, "Day-14 forecast"),
         ("lopo", 3, "New patient, day 3 (LOPO)"), ("lopo", 14, "New patient, day 14 (LOPO)")]
METRICS = {
    "pca_exact_w2": "PCA exact W2 (headline)", "pca_mmd": "PCA MMD² (headline)",
    "pca_sinkhorn_w2": "PCA Sinkhorn W2", "gene_exact_w2": "Gene-space exact W2",
    "gene_sinkhorn_w2": "Gene-space Sinkhorn W2", "gene_mmd": "Gene-space MMD²",
    "rq3_pca_exact_w2": "RQ3: PCA W2 to non-lesional", "rq3_pca_mmd": "RQ3: PCA MMD² to non-lesional",
}
BASE_LABEL = {
    "noise_floor": "noise floor (real vs real)", "copy_start": "copy start (no change)",
    "copy_end": "copy end (day 14)", "mixture": "mixture", "mean_shift": "mean shift",
    "ot_interp": "OT interpolation", "copy_last_train": "copy last train day",
    "scvi_recon_start": "scVI recon start", "scvi_mean_shift": "scVI mean shift", "scvi_ot_interp": "scVI OT interp",
}
written = []


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    written.append(name)


# ---- load metrics ------------------------------------------------------------------------------------------
sc_rows = pd.concat([pd.read_csv(f) for f in glob.glob(str(RES / "scnode" / "*" / "scnode_metrics_*.csv"))
                     if Path(f).parent.name in RUNS], ignore_index=True)
ours_base = sc_rows[sc_rows.baseline.isin(["noise_floor", "copy_start"])] \
    .drop_duplicates(["split", "target_day", "baseline", "seed"])
models = sc_rows[sc_rows.baseline.isin(RUNS)].copy()
base_parts, have = [], []
bf = RES / "baselines" / "baseline_metrics_all_seeds.csv"
if bf.exists():
    base_parts.append(pd.read_csv(bf)); have.append("PCA baselines (05)")
sv = [f for f in glob.glob(str(RES / "baselines" / "scvi_metrics_*.csv")) if "all_seeds" not in f]
if sv:
    base_parts.append(pd.concat([pd.read_csv(f) for f in sv])); have.append(f"scVI baselines (09, {len(sv)} splits)")
base = pd.concat(base_parts, ignore_index=True) if base_parts else ours_base
# rows only our runner made (rq3 columns) for noise floor / copy start
rq3 = ours_base.set_index(["split", "target_day", "baseline", "seed"])[["rq3_pca_exact_w2", "rq3_pca_mmd"]]
base = base.join(rq3, on=["split", "target_day", "baseline", "seed"], rsuffix="_o")
allm = pd.concat([base, models], ignore_index=True)
allm["grp"] = allm.split.where(~allm.split.str.startswith("lopo_"), "lopo")
print("baselines available:", have or ["only noise floor / copy start from 10_scnode.py"])

# noise-floor check: our noise floor vs hers must be identical (same halves)
if bf.exists():
    a = ours_base[ours_base.baseline == "noise_floor"].set_index(["split", "target_day", "seed"]).pca_exact_w2
    b = pd.read_csv(bf).query("baseline=='noise_floor'").set_index(["split", "target_day", "seed"]).pca_exact_w2
    j = pd.concat([a, b], axis=1, keys=["ours", "hers"]).dropna()
    print(f"noise floor check: max |ours - hers| pca_exact_w2 = {np.abs(j.ours - j.hers).max():.2e} over {len(j)} rows")


def summarise(df, metric):
    """Per (task, method): mean and sd. LOPO: mean over folds of seed-means, sd across folds."""
    out = []
    for grp, day, _ in TASKS:
        d = df[(df.grp == grp) & (df.target_day == day)].dropna(subset=[metric])
        for meth, g in d.groupby("baseline"):
            per = g.groupby("split")[metric].mean()
            sd = per.std() if grp == "lopo" else g[metric].std()
            out.append({"grp": grp, "day": day, "method": meth, "mean": per.mean(), "sd": sd,
                        "n_folds": per.size})
    return pd.DataFrame(out)


# ---- 1. metric dot plots: every method, every task, one figure per metric ---------------------------------
order_base = ["noise_floor", "copy_start", "copy_end", "mixture", "mean_shift", "ot_interp", "copy_last_train",
              "scvi_recon_start", "scvi_mean_shift", "scvi_ot_interp"]
for metric, title in METRICS.items():
    s = summarise(allm, metric)
    if s.empty:
        continue
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), sharey=True)
    methods = [m for m in order_base if m in set(s.method)] + [r for r in RUNS if r in set(s.method)]
    ypos = {m: i for i, m in enumerate(reversed(methods))}
    for ax, (grp, day, tname) in zip(axes, TASKS):
        t = s[(s.grp == grp) & (s.day == day)].set_index("method")
        for m in methods:
            if m not in t.index:
                continue
            r = t.loc[m]
            col = RUNS[m][1] if m in RUNS else BASE_GREY
            ax.errorbar(r["mean"], ypos[m], xerr=0 if np.isnan(r["sd"]) else r["sd"], fmt="o",
                        ms=6 if m in RUNS else 5, color=col, ecolor=col, elinewidth=1.2, capsize=0,
                        mec="white", mew=1)
            note = "" if (grp != "lopo" or r["n_folds"] == 4) else f"  ({int(r['n_folds'])}/4 folds)"
            if note:
                ax.annotate(note.strip(), (r["mean"], ypos[m]), xytext=(0, 9), textcoords="offset points", fontsize=7, color=INK2, ha="center", va="bottom")
        if "noise_floor" in t.index:
            ax.axvline(t.loc["noise_floor", "mean"], color=INK2, ls="--", lw=1)
        if "copy_start" in t.index:
            ax.axvline(t.loc["copy_start", "mean"], color=BASE_GREY, ls=":", lw=1)
        ax.set_title(tname, loc="left")
        ax.set_xlabel(title + ("  (lower = closer to non-lesional)" if metric.startswith("rq3") else "  (lower = better)"),
                      fontsize=8)
    axes[0].set_yticks(list(ypos.values()))
    axes[0].set_yticklabels([RUNS[m][0] if m in RUNS else BASE_LABEL.get(m, m) for m in ypos])
    for lab in axes[0].get_yticklabels():
        if lab.get_text() in [v[0] for v in RUNS.values()]:
            lab.set_color(INK); lab.set_fontweight("bold")
    fig.suptitle(f"{title} — mean ± sd (seeds 0–2; LOPO: mean ± sd across folds).  "
                 "Dashed = noise floor, dotted = no change", x=0.01, ha="left", fontsize=10)
    save(fig, f"metric_{metric}.png")

# ---- 2. change vs control heatmap ---------------------------------------------------------------------------
rows = []
for metric in METRICS:
    s = summarise(allm[allm.baseline.isin(RUNS)], metric).set_index(["grp", "day", "method"])["mean"]
    for grp, day, tname in TASKS:
        for r in RUNS:
            if r == CONTROL or (grp, day, r) not in s.index:
                continue
            ctl = s.get((grp, day, CONTROL), np.nan)
            rows.append({"metric": METRICS[metric], "task": tname, "run": RUNS[r][0],
                         "pct": 100 * (s[(grp, day, r)] - ctl) / abs(ctl)})
h = pd.DataFrame(rows)
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
lim = np.nanpercentile(np.abs(h.pct), 95)
for ax, (rname) in zip(axes, [v[0] for k, v in RUNS.items() if k != CONTROL]):
    m = h[h.run == rname].pivot(index="metric", columns="task", values="pct") \
        .reindex(index=list(METRICS.values()), columns=[t[2] for t in TASKS])
    im = ax.imshow(m.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for (i, j), v in np.ndenumerate(m.values):
        if not np.isnan(v):
            ax.text(j, i, f"{v:+.1f}%", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 * lim else INK)
    ax.set_xticks(range(m.shape[1])); ax.set_xticklabels(m.columns, rotation=25, ha="right")
    ax.set_yticks(range(m.shape[0])); ax.set_yticklabels(m.index)
    ax.set_title(rname, loc="left"); ax.grid(False)
cb = fig.colorbar(im, ax=axes, shrink=0.8)
cb.set_label("% change vs scNODE control  (blue = lower = better, red = worse)")
fig.suptitle("What each loss change does, relative to plain scNODE (all metrics: lower is better). "
             "NB LOPO averages cover 3/4 folds (lopo_P5 failed).", x=0.01, ha="left", fontsize=10)
save(fig, "change_vs_control_heatmap.png")

# ---- 3. LOPO per fold (averages hide fold-to-fold differences) ---------------------------------------------
for metric in ["pca_exact_w2", "rq3_pca_exact_w2"]:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=False)
    for ax, day in zip(axes, [3, 14]):
        d = allm[(allm.grp == "lopo") & (allm.target_day == day)]
        folds = ["lopo_P1", "lopo_P2", "lopo_P4", "lopo_P5"]
        meths = ["noise_floor", "copy_start"] + [r for r in RUNS]
        w = 0.8 / len(meths)
        for k, m in enumerate(meths):
            g = d[d.baseline == m].groupby("split")[metric].agg(["mean", "std"]).reindex(folds)
            col = RUNS[m][1] if m in RUNS else ("#c4c4c4" if m == "noise_floor" else BASE_GREY)
            lab = RUNS[m][0] if m in RUNS else BASE_LABEL[m]
            ax.bar(np.arange(4) + (k - len(meths) / 2 + 0.5) * w, g["mean"], w * 0.9, yerr=g["std"],
                   color=col, label=lab, error_kw=dict(lw=0.8, ecolor=INK2))
        ax.set_xticks(range(4)); ax.set_xticklabels([f.replace("lopo_", "held-out ") for f in folds])
        ax.set_title(f"New patient, day {day}", loc="left"); ax.set_ylabel(METRICS[metric])
        lo = np.nanmin(d[d.baseline == "noise_floor"].groupby("split")[metric].mean()) * 0.85 \
            if not metric.endswith("mmd") else 0
        ax.set_ylim(bottom=lo)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(f"LOPO folds separately — {METRICS[metric]} (mean ± sd over seeds; "
                 "NB has no lopo_P5 bar: that run failed)", x=0.01, ha="left", fontsize=10)
    save(fig, f"lopo_folds_{metric}.png")

# ---- 4. training loss curves -------------------------------------------------------------------------------
def smooth(x, w=25):
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()

comps = ["Total", "OT (Sinkhorn, gene space)", "Dynamic reg. (latent)", "NL alignment"]
fig, axes = plt.subplots(len(SPLITS), 4, figsize=(17, 2.4 * len(SPLITS)), sharex=True)
for i, split in enumerate(SPLITS):
    for r, (lab, col) in RUNS.items():
        f = RES / "scnode" / r / f"loss_{split}.npy"
        if not f.exists():
            continue
        L = np.load(f)
        for j in range(4):
            if j == 3 and np.allclose(L[:, 3], 0):
                continue
            axes[i, j].plot(smooth(L[:, j]), color=col, lw=1.4, label=lab)
    axes[i, 0].set_ylabel(split, fontweight="bold")
for j, c in enumerate(comps):
    axes[0, j].set_title(c, loc="left")
    axes[-1, j].set_xlabel("training iteration (10 epochs × 100)")
axes[0, 0].legend(loc="upper right", fontsize=7)
fig.suptitle("Training losses after VAE pre-training (rolling mean over 25 iterations). "
             "Note: the NL-alignment term is ~0.01–0.04 vs a total of ~140, i.e. ×0.1 ≈ 0.002% of the objective.",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout()
save(fig, "training_losses.png")

# ---- 5. prediction-level plots (need 11_scnode_predictions.py) ------------------------------------------------
pred_files = sorted((RES / "scnode" / "_predictions").glob("pred_*.npz"))
spread_rows, dead_rows = [], []
for pf in pred_files:
    split = pf.stem.replace("pred_", "")
    P = np.load(pf, allow_pickle=True)
    runs = [r for r in RUNS if r in set(P["runs"])]
    ev = P["explained_var"]
    days = sorted({int(k.split("_d")[-1]) for k in P.files if k.startswith("pc_test_d")})
    for day in days:
        d = f"d{day}"
        # 5a. PCA scatter: real cells vs each run's predictions
        fig, axes = plt.subplots(1, len(runs) + 1, figsize=(3.6 * (len(runs) + 1), 3.8), sharex=True, sharey=True)
        def bg(ax):
            ax.scatter(*P["pc_start"][:, :2].T, s=2, c="#c4c4c4", alpha=0.35, lw=0, label="real day 0 (start)")
            ax.scatter(*P["pc_nl_eval"][:, :2].T, s=2, c="#6a4ce2", alpha=0.25, lw=0, label="non-lesional (eval half)")
        bg(axes[0]); axes[0].scatter(*P[f"pc_test_{d}"][:, :2].T, s=2, c="#404040", alpha=0.35, lw=0,
                                      label=f"real day {day} (test)")
        axes[0].set_title("Real cells", loc="left")
        for ax, r in zip(axes[1:], runs):
            bg(ax)
            ax.scatter(*P[f"pc_test_{d}"][:, :2].T, s=2, c="#404040", alpha=0.15, lw=0)
            ax.scatter(*P[f"pc_pred_{r}_{d}"][:, :2].T, s=2, c=RUNS[r][1], alpha=0.45, lw=0)
            ax.set_title(RUNS[r][0], loc="left")
        for ax in axes:
            ax.set_xlabel(f"PC1 ({100 * ev[0]:.1f}%)"); ax.grid(False)
        axes[0].set_ylabel(f"PC2 ({100 * ev[1]:.1f}%)")
        h = [plt.Line2D([], [], marker="o", ls="", color=c, ms=5) for c in ["#c4c4c4", "#6a4ce2", "#404040"]]
        axes[0].legend(h, ["real day 0 (start)", "non-lesional (eval half)", f"real day {day} (test)"],
                       loc="lower left", fontsize=7, markerscale=1)
        fig.suptitle(f"{split}, day {day}: predicted cells (colour) on the split's PCA, over real cells (grey)",
                     x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        save(fig, f"pca_scatter_{split}_d{day}.png")

        # 5b. per-gene mean & variance vs real test cells (over-smoothing check)
        fig, axes = plt.subplots(2, len(runs), figsize=(3.6 * len(runs), 7), sharex="row", sharey="row")
        mt, vt = P[f"mean_test_{d}"], P[f"var_test_{d}"]
        for j, r in enumerate(runs):
            for i, (stat, real, lab) in enumerate([("mean", mt, "gene mean"), ("var", vt, "gene variance")]):
                ax = axes[i, j]
                pr = P[f"{stat}_pred_{r}_{d}"]
                ax.scatter(real, pr, s=3, c=RUNS[r][1], alpha=0.5, lw=0)
                mx = max(real.max(), pr.max())
                ax.plot([0, mx], [0, mx], color=INK2, lw=0.8, ls="--")
                cc = np.corrcoef(real, pr)[0, 1]
                if stat == "var":
                    dead = 100 * np.mean(pr < 1e-8)
                    txt = f"r = {cc:.3f}\ntotal variance pred/real = {pr.sum() / real.sum():.2f}\n{dead:.0f}% genes predicted 0 in every cell"
                else:
                    txt = f"r = {cc:.3f}"
                ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=8, color=INK)
                ax.set_xlabel(f"real day {day}: {lab}")
                if j == 0:
                    ax.set_ylabel(f"predicted: {lab}")
                if i == 0:
                    ax.set_title(RUNS[r][0], loc="left")
        fig.suptitle(f"{split}, day {day}: per-gene statistics, predicted vs real (2,000 HVGs, log-norm). "
                     "Variance below the diagonal = over-smoothed predictions", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        save(fig, f"gene_mean_var_{split}_d{day}.png")

        # 5c. which genes each loss change moves (predicted gene mean, run minus control)
        if CONTROL in runs and len(runs) > 1:
            hvg = P["hvg"]
            others = [r for r in runs if r != CONTROL]
            fig, axes = plt.subplots(1, len(others), figsize=(4.6 * len(others), 4.6))
            axes = np.atleast_1d(axes)
            for ax, r in zip(axes, others):
                dlt = P[f"mean_pred_{r}_{d}"] - P[f"mean_pred_{CONTROL}_{d}"]
                top = np.argsort(-np.abs(dlt))[:15][::-1]
                ax.barh(range(15), dlt[top], color=[RUNS[r][1] if v > 0 else "#9c9c9c" for v in dlt[top]])
                ax.set_yticks(range(15)); ax.set_yticklabels(hvg[top], fontsize=7)
                ax.axvline(0, color=INK2, lw=0.8)
                ax.set_title(RUNS[r][0], loc="left")
                ax.set_xlabel("Δ predicted mean log-expr vs control")
            fig.suptitle(f"{split}, day {day}: 15 genes whose predicted mean changes most vs scNODE control",
                         x=0.01, ha="left", fontsize=10)
            fig.tight_layout()
            save(fig, f"top_genes_vs_control_{split}_d{day}.png")

        for r in runs:
            v, mr = P[f"var_pred_{r}_{d}"], P[f"mean_test_{d}"]
            dead = v < 1e-8
            dead_rows.append({"task": f"{split} d{day}", "run": r, "pct_dead": 100 * dead.mean(),
                              "real_mean_of_dead": float(mr[dead].mean()) if dead.any() else np.nan,
                              "pct_real_expr_in_dead": 100 * float(mr[dead].sum() / mr.sum())})
        spread_rows += [{"split": split, "day": day, "set": "real start", "spread": float(P["spread_start"])},
                        {"split": split, "day": day, "set": "real test", "spread": float(P[f"spread_test_{d}"])},
                        {"split": split, "day": day, "set": "non-lesional", "spread": float(P["spread_nl_eval"])}]
        spread_rows += [{"split": split, "day": day, "set": RUNS[r][0], "spread": float(P[f"spread_pred_{r}_{d}"])}
                        for r in runs]

if spread_rows:
    sp = pd.DataFrame(spread_rows)
    sp["task"] = sp.split + " d" + sp.day.astype(str)
    sets = ["real start", "real test", "non-lesional"] + [v[0] for v in RUNS.values()]
    cols = ["#c4c4c4", "#404040", "#6a4ce2"] + [v[1] for v in RUNS.values()]
    tasks = list(dict.fromkeys(sp.task))
    fig, ax = plt.subplots(figsize=(max(10, 1.4 * len(tasks)), 4.2))
    w = 0.8 / len(sets)
    for k, (s_, c) in enumerate(zip(sets, cols)):
        v = sp[sp.set == s_].set_index("task").reindex(tasks).spread
        ax.bar(np.arange(len(tasks)) + (k - len(sets) / 2 + 0.5) * w, v, w * 0.9, color=c, label=s_)
    ax.set_xticks(range(len(tasks))); ax.set_xticklabels(tasks, rotation=25, ha="right")
    ax.set_ylabel("mean distance to centroid (50-PC space)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("Diversity of cells: spread of each set around its own centroid (lower than real test = less diverse)",
                 loc="left")
    save(fig, "cell_spread.png")

if dead_rows:
    dd = pd.DataFrame(dead_rows)
    tasks = list(dict.fromkeys(dd.task))
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.2))
    for ax, col, lab in [(axes[0], "pct_dead", "% of 2,000 HVGs predicted as 0 in every cell"),
                         (axes[1], "pct_real_expr_in_dead", "% of real expression (sum of gene means) in those genes")]:
        rr = [r for r in RUNS if r in set(dd.run)]
        w = 0.8 / len(rr)
        for k, r in enumerate(rr):
            v = dd[dd.run == r].set_index("task").reindex(tasks)[col]
            ax.bar(np.arange(len(tasks)) + (k - len(rr) / 2 + 0.5) * w, v, w * 0.9, color=RUNS[r][1], label=RUNS[r][0])
        ax.set_xticks(range(len(tasks))); ax.set_xticklabels(tasks, rotation=25, ha="right")
        ax.set_title(lab, loc="left")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Dead decoder outputs: the ReLU on the decoder's last layer outputs exactly 0 for these genes, "
                 "for every predicted cell", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, "dead_genes.png")
    dd.to_csv(OUT / "dead_genes.csv", index=False)

# ---- 6. every one of the 4 x 6 = 24 array runs, individually ---------------------------------------------------
import json
ABL_ORDER = [CONTROL, "scnode_nb_blur0.05_align0", "scnode_mse_blur0.05_align0.1", "scnode_mse_blur0.01_align0"]
slurm = RES / "scnode" / "slurm_runs.csv"   # written from sacct: task,state,elapsed
slurm = pd.read_csv(slurm).set_index("task") if slurm.exists() else None
mcols = list(METRICS)
run_rows = []
for a, r in enumerate(ABL_ORDER):
    cfgf = RES / "scnode" / r / "config.json"
    cfg = json.loads(cfgf.read_text()) if cfgf.exists() else {}
    for s_i, split in enumerate(SPLITS):
        task = a * len(SPLITS) + s_i
        lf = RES / "scnode" / r / f"loss_{split}.npy"
        L = np.load(lf)[-100:].mean(0) if lf.exists() else [np.nan] * 4
        mm = models[(models.baseline == r) & (models.split == split)]
        base_info = {"array_task": task, "run": RUNS[r][0], "split": split,
                     "recon_loss": cfg.get("recon_loss"), "blur": cfg.get("blur"), "align_coeff": cfg.get("align_coeff"),
                     "status": slurm.loc[task, "state"] if slurm is not None and task in slurm.index else "?",
                     "elapsed": slurm.loc[task, "elapsed"] if slurm is not None and task in slurm.index else "?",
                     "final_total": L[0], "final_ot": L[1], "final_dyn": L[2], "final_align": L[3]}
        days = sorted(mm.target_day.unique()) or [np.nan]
        for d in days:
            row = dict(base_info, target_day=d)
            md = mm[mm.target_day == d]
            ctl = models[(models.baseline == CONTROL) & (models.split == split) & (models.target_day == d)]
            for m in mcols:
                row[m] = md[m].mean() if len(md) else np.nan
                row[m + "_sd"] = md[m].std() if len(md) else np.nan
                row[m + "_pct_vs_control"] = 100 * (row[m] / ctl[m].mean() - 1) if len(md) and len(ctl) else np.nan
            run_rows.append(row)
runs_df = pd.DataFrame(run_rows)
runs_df.to_csv(OUT / "all_runs.csv", index=False)
written.append("all_runs.csv")

# 6a. figure: every run x every split/day, one panel per metric, with noise floor & copy start for scale
cases = [(s, d) for s in SPLITS for d in sorted(models[models.split == s].target_day.unique())]
xl = [f"{s.replace('tp_holdout_d3', 'holdout').replace('forecast_d14', 'forecast')}\nday {d}" for s, d in cases]
fig, axes = plt.subplots(4, 2, figsize=(17, 16))
for ax, m in zip(axes.flat, mcols):
    for b, mk, lab in [("noise_floor", "_", "noise floor"), ("copy_start", "x", "copy start")]:
        v = [ours_base[(ours_base.baseline == b) & (ours_base.split == s) & (ours_base.target_day == d)][m].mean()
             for s, d in cases]
        ax.scatter(range(len(cases)), v, marker=mk, s=70, color=BASE_GREY, lw=1.6, label=lab, zorder=2)
    for k, r in enumerate(ABL_ORDER):
        g = runs_df[runs_df.run == RUNS[r][0]].set_index(["split", "target_day"])
        mu = [g[m].get((s, d), np.nan) for s, d in cases]
        sd = [g[m + "_sd"].get((s, d), np.nan) for s, d in cases]
        ax.errorbar(np.arange(len(cases)) + (k - 1.5) * 0.15, mu, yerr=sd, fmt="o", ms=6, color=RUNS[r][1],
                    mec="white", mew=1, elinewidth=1.2, label=RUNS[r][0], zorder=3)
    ax.set_xticks(range(len(cases))); ax.set_xticklabels(xl, fontsize=7)
    ax.set_title(METRICS[m] + " — lower is better", loc="left")
axes[0, 1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
fig.suptitle("All 24 array runs (4 loss settings × 6 splits): mean ± sd over 3 evaluation seeds. "
             "NB × lopo_P5 is missing (that run crashed).", x=0.01, y=1.01, ha="left", fontsize=11)
fig.tight_layout()
save(fig, "all_runs_metrics.png")

# 6b. figure: % change vs control for every run/split/day and every metric
pct = runs_df[(runs_df.run != RUNS[CONTROL][0]) & runs_df.target_day.notna()].copy()
pct["row"] = pct.run + "  |  " + pct.split + " d" + pct.target_day.astype("Int64").astype(str)
H = pct.set_index("row")[[m + "_pct_vs_control" for m in mcols]]
fig, ax = plt.subplots(figsize=(11, 0.32 * len(H) + 1.5))
lim = np.nanpercentile(np.abs(H.values), 95)
im = ax.imshow(H.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
ax.set_xticks(range(len(mcols))); ax.set_xticklabels([METRICS[m] for m in mcols], rotation=30, ha="right")
ax.set_yticks(range(len(H))); ax.set_yticklabels(H.index, fontsize=7)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v = H.values[i, j]
        if np.isfinite(v):
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.6 * lim else INK)
ax.grid(False)
fig.colorbar(im, ax=ax, label="% change vs scNODE control (blue = better, red = worse)", shrink=0.6)
ax.set_title("Each loss change vs control, per split and day, every metric", loc="left")
save(fig, "all_runs_pct_vs_control.png")

# ---- summary tables ------------------------------------------------------------------------------------------
lines = ["# scNODE loss ablations vs baselines\n", f"Baselines included: {', '.join(have) or 'noise floor / copy start only'}\n"]
lines += ["\n## Shared parameters (all 24 runs)\n",
          "pretrain 200 iters @ lr 1e-3 · 10 epochs × 100 iters @ lr 1e-3 · batch 32 · latent dim 50 · "
          "decoder 50,50 · drift 50,50 · ReLU · latent coeff 1.0 · time = day index · train seed 0 · "
          "3 evaluation seeds · 2,000 HVGs / 50 PCs fit on train+start\n",
          "\n## Every array run (metrics = mean over 3 seeds; final losses = mean of last 100 iterations)\n"]
show = runs_df[["array_task", "run", "split", "target_day", "recon_loss", "blur", "align_coeff", "status", "elapsed",
                "final_total", "final_ot", "final_dyn", "final_align"] + mcols].round(4)
lines += [show.to_markdown(index=False), "\n"]
for metric in ["pca_exact_w2", "pca_mmd", "rq3_pca_exact_w2"]:
    s = summarise(allm, metric)
    s["task"] = s.apply(lambda r: next(t[2] for t in TASKS if t[0] == r.grp and t[1] == r.day), axis=1)
    s["method"] = s.method.map(lambda m: RUNS[m][0] if m in RUNS else BASE_LABEL.get(m, m))
    s["val"] = s["mean"].round(4).astype(str) + " ± " + s["sd"].round(4).astype(str) + \
        s.n_folds.map(lambda n: "" if n in (1, 4) else f" ({n}/4 folds)")
    t = s.pivot(index="method", columns="task", values="val")[[x[2] for x in TASKS]]
    want = [BASE_LABEL[m] for m in order_base] + [v[0] for v in RUNS.values()]
    t = t.reindex([m for m in want if m in t.index]).fillna("–")
    lines += [f"\n## {METRICS[metric]}\n", t.to_markdown(), "\n"]
(OUT / "summary.md").write_text("\n".join(lines))
written.append("summary.md")
print(f"\nWrote {len(written)} files to {OUT}:")
for w_ in written:
    print("  ", w_)
