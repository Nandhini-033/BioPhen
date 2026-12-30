"""A13: draw Supplementary Fig. S4 and optional summary plots of Tables 3 and 5 (not used in the final paper) from the result files.

Figs. 4 and 8: per-channel phenotype-consistency errors (estimator scale) of the four main
strategies, mean +/- standard error over fruits, from the A1 selection files (Poovan errors are
stored as channel sums and are divided by 2, as in Table 5).
Fig. 6: source dissimilarity (1 - source similarity) against interval-kinetic error (Nattu, original experiment).
Fig. S4: calibration and Bland-Altman plots of the revised Nattu estimator on the 31 held-out fruits.

Usage:
    python a13_paper_figures.py A1_SELECTION_DIR NATTU_HELDOUT_PREDICTIONS_CSV OUT_DIR
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

M = ["Random-valid", "Visual-only", "State-only", "BioPhen"]
COL = {"Random-valid": "#888888", "Visual-only": "#3b86c4", "State-only": "#3a9a5b", "BioPhen": "#d95f02"}
MK = {"Random-valid": "o", "Visual-only": "s", "State-only": "^", "BioPhen": "D"}
METRICS = [("point_state_error", "Point-state error", True), ("range_state_error", "Range-state error", True),
           ("interval_kinetic_error", "Interval-kinetic error", True),
           ("monotonic_violation_rate", "Monotonic violation rate", False)]


def consistency_figure(sel_dir, cultivar, divisor, title, out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, (col, label, is_error), letter in zip(axes.flat, METRICS, "abcd"):
        for i, m in enumerate(M):
            d = pd.read_csv(Path(sel_dir) / f"{cultivar}_selected_{m}.csv")[col] / (divisor if is_error else 1)
            mu, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            y = len(M) - 1 - i
            ax.errorbar(mu, y, xerr=se, fmt=MK[m], color=COL[m], mec="k", ms=9, capsize=4, lw=2)
            ax.text(mu + se + 0.002, y, f"{mu:.4f}", va="center", fontsize=10,
                    fontweight="bold" if m == "BioPhen" else "normal")
        ax.set_yticks(range(len(M)))
        ax.set_yticklabels(M[::-1])
        ax.set_title(f"({letter}) {label}", fontsize=12, fontweight="bold", loc="left")
        ax.set_xlabel("Mean ± standard error")
        ax.spines[["top", "right"]].set_visible(False)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + (hi - lo) * 0.2)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def source_vs_kinetic(sel_dir, out):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for m, c in zip(M, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]):
        d = pd.read_csv(Path(sel_dir) / f"nattu_selected_{m}.csv")
        x, y = 1 - d.mean_source_similarity.mean(), d.interval_kinetic_error.mean()
        ax.scatter(x, y, s=120, color=c, zorder=3)
        ax.annotate(f"{m}\n({x:.4f}, {y:.4f})", (x, y), textcoords="offset points", xytext=(8, 4), fontsize=9)
    ax.set_xlabel("Source dissimilarity (1 − source similarity) ↓")
    ax.set_ylabel("Interval-kinetic error ↓")
    ax.set_title("Source preservation vs interval-kinetic consistency\n(original Nattu experiment, estimator scale)")
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + (hi - lo) * 0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def metrics(t, p):
    e = p - t
    sd = e.std(ddof=1)
    ccc = 2 * np.cov(t, p, bias=True)[0, 1] / (t.var() + p.var() + (t.mean() - p.mean()) ** 2)
    return dict(MAE=np.abs(e).mean(), r=np.corrcoef(t, p)[0, 1], CCC=ccc, bias=e.mean(),
                lo=e.mean() - 1.96 * sd, hi=e.mean() + 1.96 * sd)


def calibration_figure(pred_csv, title, out):
    df = pd.read_csv(pred_csv)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for r, ch in enumerate(["PGL", "PB"]):
        t, p = df[f"true_{ch}"].to_numpy(float), df[f"pred_{ch}"].to_numpy(float)
        m = metrics(t, p)
        lim = [min(t.min(), p.min()), max(t.max(), p.max())]
        ax = axes[r, 0]
        ax.scatter(t, p, s=6, alpha=.35, c=df["day"], cmap="viridis")
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlabel(f"Reference {ch} (colour pipeline)")
        ax.set_ylabel(f"EfficientNet-B0 {ch}")
        ax.set_title(f"{ch}: MAE={m['MAE']:.3f}, r={m['r']:.3f}, CCC={m['CCC']:.3f}")
        ax = axes[r, 1]
        bins = np.quantile(t, np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(t, bins[1:-1]), 0, 9)
        ax.errorbar([t[idx == i].mean() for i in range(10)], [p[idx == i].mean() for i in range(10)],
                    yerr=[p[idx == i].std() for i in range(10)], fmt="o-", capsize=2)
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlabel(f"Reference {ch} (decile mean)")
        ax.set_ylabel("Predicted (mean ± SD)")
        ax.set_title("Calibration by decile")
        ax = axes[r, 2]
        ax.scatter((t + p) / 2, p - t, s=6, alpha=.35)
        for v, ls in [(m["bias"], "-"), (m["lo"], "--"), (m["hi"], "--")]:
            ax.axhline(v, color="crimson", ls=ls, lw=1)
        ax.set_xlabel("Mean of reference and prediction")
        ax.set_ylabel("Prediction − reference")
        ax.set_title("Bland–Altman (bias, 95% limits)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    sel_dir, nattu_pred, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    consistency_figure(sel_dir, "nattu", 1,
                       "Nattu, original experiment (23 fruits): phenotype consistency on the estimator scale",
                       out / "fig4_nattu_phenotype_consistency.png")
    consistency_figure(sel_dir, "poovan", 2,
                       "Poovan, 24 held-out fruits: phenotype consistency on the estimator scale",
                       out / "fig8_poovan_phenotype_consistency.png")
    source_vs_kinetic(sel_dir, out / "fig6_source_vs_kinetic.png")
    calibration_figure(nattu_pred, "Nattu phenotype estimator (revised experiment), 31 held-out fruits",
                       out / "estimator_nattu_heldout.png")
    print("figures written to", out)
