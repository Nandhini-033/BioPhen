"""
A3 — (i) Phenotype-estimator validation (R1-3, R2-3, R3-8)
     (ii) Natural monotonicity violations in REAL longitudinal fruit (R1-16)
     (iii) How much interval-kinetic error is produced by estimator noise alone (R3-8)

Inputs (whatever exists):
  Poovan  reports/poovan_phenonet_prior_val_predictions.csv, poovan_phenonet_heldout_real_predictions.csv,
          reports/poovan_phenotype_surrogate_history.csv, cache/poovan_classical_phenotypes.csv
  Nattu   any Run-6 CSV with columns true_PGL,true_PB,pred_PGL,pred_PB (+fruit_id, day)
          run6_day1_day6_phenotypes_with_split.csv
Outputs: results/A3_real_estimator/
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import biophen_core as bc
import paths
from a2_prior_sensitivity import build_prior, VARIANTS

OUT = paths.out("A3_real_estimator")
RNG = np.random.default_rng(7)
PUB = VARIANTS["published (isotonic + anchored logistic)"]


def lin_ccc(x, y):
    mx, my = x.mean(), y.mean()
    return 2 * np.cov(x, y, ddof=0)[0, 1] / (x.var() + y.var() + (mx - my) ** 2)


def regression_metrics(t, p):
    e = p - t
    return dict(n=len(t), MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), bias=e.mean(),
                R2=1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum(),
                pearson_r=pearsonr(t, p).statistic, spearman_rho=spearmanr(t, p).statistic, lin_CCC=lin_ccc(t, p),
                LoA_low=e.mean() - 1.96 * e.std(ddof=1), LoA_high=e.mean() + 1.96 * e.std(ddof=1))


def find_prediction_files():
    files = []
    for folder, cultivar in [(paths.POOVAN_REPORT, "poovan"), (paths.RUN6_DIR, "nattu")]:
        if not folder.exists():
            continue
        for f in sorted(folder.rglob("*.csv")):
            try:
                cols = set(pd.read_csv(f, nrows=2).columns)
            except Exception:
                continue
            if {"true_PGL", "true_PB", "pred_PGL", "pred_PB"} <= cols:
                files.append((cultivar, f))
    return files


def calibration_for(cultivar):
    if cultivar == "poovan":
        p = paths.poovan_phenotypes()
        if p is None:
            return None
        ph = pd.read_csv(p)
        ph = ph[ph.role.isin(["prior_train", "prior_val"])]
    else:
        p = paths.nattu_phenotypes()
        if p is None:
            return None
        ph = pd.read_csv(p)
        ph = ph[ph.split == "train"]
    ph = ph[ph.day.isin(bc.DAYS)].copy()
    ph["fruit_id"] = ph.fruit_id.astype(str)
    return build_prior(ph, **PUB)


def estimator_validation():
    rows, figs = [], []
    for cultivar, f in find_prediction_files():
        df = pd.read_csv(f)
        if "day" in df:
            df = df[df.day.isin(bc.DAYS)]
        if len(df) < 10:
            print("skipping (too few rows):", f)
            continue
        part = f.stem
        prior = calibration_for(cultivar)
        for ch in bc.CH:
            t, p = df[f"true_{ch}"].to_numpy(float), df[f"pred_{ch}"].to_numpy(float)
            rows.append(dict(cultivar=cultivar, file=part, level="image", scale="raw", channel=ch,
                             **regression_metrics(t, p)))
            if prior is not None:
                lo, hi = prior[1][ch]
                tc, pc = np.clip((t - lo) / (hi - lo), 0, 1), np.clip((p - lo) / (hi - lo), 0, 1)
                rows.append(dict(cultivar=cultivar, file=part, level="image", scale="calibrated [0,1]",
                                 channel=ch, **regression_metrics(tc, pc)))
            if {"fruit_id", "day"} <= set(df.columns):
                fd = df.groupby(["fruit_id", "day"])[[f"true_{ch}", f"pred_{ch}"]].median()
                rows.append(dict(cultivar=cultivar, file=part, level="fruit-day median", scale="raw", channel=ch,
                                 **regression_metrics(fd.iloc[:, 0].to_numpy(), fd.iloc[:, 1].to_numpy())))
                for d, g in df.groupby("day"):
                    e = g[f"pred_{ch}"] - g[f"true_{ch}"]
                    rows.append(dict(cultivar=cultivar, file=part, level=f"image, day {d}", scale="raw",
                                     channel=ch, n=len(g), MAE=e.abs().mean(), bias=e.mean()))
        figs.append((cultivar, part, df))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "estimator_validation_metrics.csv", index=False)

    # figures: scatter + binned calibration + Bland-Altman
    for cultivar, part, df in figs:
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        for r, ch in enumerate(bc.CH):
            t, p = df[f"true_{ch}"].to_numpy(float), df[f"pred_{ch}"].to_numpy(float)
            ax = axes[r, 0]
            ax.scatter(t, p, s=6, alpha=.35, c=df["day"] if "day" in df else None, cmap="viridis")
            lim = [min(t.min(), p.min()), max(t.max(), p.max())]
            ax.plot(lim, lim, "k--", lw=1)
            ax.set_xlabel(f"Reference {ch} (colour pipeline)")
            ax.set_ylabel(f"EfficientNet-B0 {ch}")
            m = regression_metrics(t, p)
            ax.set_title(f"{ch}: MAE={m['MAE']:.3f}, r={m['pearson_r']:.3f}, CCC={m['lin_CCC']:.3f}")
            ax = axes[r, 1]
            bins = np.quantile(t, np.linspace(0, 1, 11))
            idx = np.clip(np.digitize(t, bins[1:-1]), 0, 9)
            bt = [t[idx == i].mean() for i in range(10)]
            bp = [p[idx == i].mean() for i in range(10)]
            be = [p[idx == i].std() for i in range(10)]
            ax.errorbar(bt, bp, yerr=be, fmt="o-", capsize=2)
            ax.plot(lim, lim, "k--", lw=1)
            ax.set_xlabel(f"Reference {ch} (decile mean)")
            ax.set_ylabel("Predicted (mean ± SD)")
            ax.set_title("Calibration by decile")
            ax = axes[r, 2]
            ax.scatter((t + p) / 2, p - t, s=6, alpha=.35)
            for v, ls in [(m["bias"], "-"), (m["LoA_low"], "--"), (m["LoA_high"], "--")]:
                ax.axhline(v, color="crimson", ls=ls, lw=1)
            ax.set_xlabel("Mean of reference and prediction")
            ax.set_ylabel("Prediction − reference")
            ax.set_title("Bland–Altman (bias, 95% limits)")
        fig.suptitle(f"{cultivar.capitalize()} phenotype estimator — {part}")
        fig.tight_layout()
        fig.savefig(OUT / f"estimator_{cultivar}_{part}.png", dpi=300)
        plt.close(fig)
    return res


def seq_metrics_real(fd, stage, conv):
    """fd: one row per fruit/day with calibrated PGL/PB -> per-fruit sequence metrics."""
    c = fd.rename(columns={"day": "target_day", "PGL_c": "pred_PGL", "PB_c": "pred_PB"}).copy()
    c["sequence_index"] = 0
    c["sharpness"], c["source_similarity"], c["hard_reject"] = 999.0, 1.0, 0
    return bc.sequence_metrics(c, conv, stage)


def real_monotonicity():
    rows, per_fruit = [], []
    for cultivar, conv in [("nattu", bc.NATTU), ("poovan", bc.POOVAN)]:
        phf = paths.nattu_phenotypes() if cultivar == "nattu" else paths.poovan_phenotypes()
        if phf is None:
            continue
        ph = pd.read_csv(phf)
        ph = ph[ph.day.isin(bc.DAYS)].copy()
        ph["fruit_id"] = ph.fruit_id.astype(str)
        if cultivar == "nattu":
            ph["group"] = np.where(ph.split == "train", "prior-fitting fruits", "fruits not used for the prior")
            prior_ph = ph[ph.split == "train"]
        else:
            ph["group"] = np.where(ph.role == "evaluation", "held-out evaluation fruits", "prior-fitting fruits")
            prior_ph = ph[ph.role.isin(["prior_train", "prior_val"])]
        stage, cal, _ = build_prior(prior_ph, **PUB)
        for ch in bc.CH:
            lo, hi = cal[ch]
            ph[f"{ch}_c"] = np.clip((ph[ch] - lo) / (hi - lo), 0, 1)
        complete = ph.groupby("fruit_id").day.nunique()
        ph = ph[ph.fruit_id.isin(complete[complete == 5].index)]
        for grp, g in ph.groupby("group"):
            # (a) multi-view median per fruit-day (how the prior is built)
            fd = g.groupby(["fruit_id", "day"], as_index=False)[["PGL_c", "PB_c"]].median()
            sm = seq_metrics_real(fd, stage, conv)
            per_fruit.append(sm.assign(cultivar=cultivar, group=grp, aggregation="median of views"))
            r = dict(cultivar=cultivar, group=grp, aggregation="median of views", n_fruits=len(sm))
            for col, n in bc.REPORT_METRICS:
                r[n] = sm[col].mean()
            r["PGL violation rate"] = sm.viol_PGL.mean()
            r["PB violation rate"] = sm.viol_PB.mean()
            r["fruits with >=1 violation (%)"] = 100 * (sm.monotonic_violation_rate > 0).mean()
            rows.append(r)
            # (b) one randomly chosen view per fruit-day (comparable to one generated image per day)
            reps = []
            rng_local = np.random.default_rng(7 if cultivar == "poovan" else 8)
            for _ in range(200):
                one = (g.sample(frac=1.0, random_state=int(rng_local.integers(1e9)))
                        .groupby(["fruit_id", "day"], as_index=False).head(1)
                        [["fruit_id", "day", "PGL_c", "PB_c"]])
                reps.append(seq_metrics_real(one, stage, conv))
            rep = pd.concat(reps)
            r = dict(cultivar=cultivar, group=grp, aggregation="single random view (200 draws)",
                     n_fruits=len(sm))
            for col, n in bc.REPORT_METRICS:
                r[n] = rep[col].mean()
            r["PGL violation rate"] = rep.viol_PGL.mean()
            r["PB violation rate"] = rep.viol_PB.mean()
            r["fruits with >=1 violation (%)"] = 100 * (rep.monotonic_violation_rate > 0).mean()
            rows.append(r)
    # estimator-measured real held-out sequences (same instrument as synthetic images)
    for cultivar, f in find_prediction_files():
        df = pd.read_csv(f)
        if not {"fruit_id", "day"} <= set(df.columns):
            continue
        prior = calibration_for(cultivar)
        if prior is None:
            continue
        stage, cal, _ = prior
        conv = bc.NATTU if cultivar == "nattu" else bc.POOVAN
        for src in ["true", "pred"]:
            d = df.copy()
            for ch in bc.CH:
                lo, hi = cal[ch]
                d[f"{ch}_c"] = np.clip((d[f"{src}_{ch}"] - lo) / (hi - lo), 0, 1)
            fd = d.groupby(["fruit_id", "day"], as_index=False)[["PGL_c", "PB_c"]].median()
            cnt = fd.groupby("fruit_id").day.nunique()
            fd = fd[fd.fruit_id.isin(cnt[cnt == 5].index)]
            if fd.empty:
                continue
            sm = seq_metrics_real(fd, stage, conv)
            r = dict(cultivar=cultivar, group=f"{f.stem}", aggregation=f"median of views, {src} values",
                     n_fruits=len(sm))
            for col, n in bc.REPORT_METRICS:
                r[n] = sm[col].mean()
            r["PGL violation rate"] = sm.viol_PGL.mean()
            r["PB violation rate"] = sm.viol_PB.mean()
            r["fruits with >=1 violation (%)"] = 100 * (sm.monotonic_violation_rate > 0).mean()
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "real_sequence_monotonicity.csv", index=False)
    if per_fruit:
        pd.concat(per_fruit).to_csv(OUT / "real_sequence_per_fruit.csv", index=False)

    # side-by-side with selected synthetic sets (from A1)
    a1 = paths.RESULTS / "A1_selection" / "ablation_summary_both.csv"
    if a1.exists():
        syn = pd.read_csv(a1)
        syn = syn[syn.method.isin(bc.PAPER_METHODS)]
        cvs = [cv for cv in ["nattu", "poovan"] if (syn.cultivar == cv).any()]
        fig, axes = plt.subplots(1, len(cvs), figsize=(6.2 * len(cvs), 4.2), squeeze=False)
        for ax, cv in zip(axes[0], cvs):
            # real reference = fruits NOT used to fit the prior (held-out), both aggregations
            rr = res[(res.cultivar == cv) & res.group.isin(["held-out evaluation fruits", "fruits not used for the prior"])
                     & res.aggregation.isin(["median of views", "single random view (200 draws)"])]
            # one view per fruit-day in the table -> both aggregations are identical; keep one bar
            if len(rr) == 2 and np.isclose(rr["Monotonic violation"].iloc[0], rr["Monotonic violation"].iloc[1]):
                rr = rr.iloc[[1]]
            ss = syn[syn.cultivar == cv].set_index("method").reindex(bc.PAPER_METHODS).reset_index()
            labels = list(ss.method) + [("Real, median of views" if a.startswith("median") else "Real, one view per day")
                                        for a in rr.aggregation]
            vals = list(ss["Monotonic violation"]) + list(rr["Monotonic violation"])
            colors = ["#1f4e79"] * len(ss) + ["#9a9a9a"] * len(rr)
            ax.barh(range(len(vals)), vals, color=colors)
            for i, v in enumerate(vals):
                ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
            ax.set_yticks(range(len(vals)), labels, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlim(0, max(vals) * 1.18)
            ax.set_xlabel("Monotonic violation rate (share of intervals with ΔP < −0.02)")
            nreal = int(rr.n_fruits.iloc[0]) if len(rr) else 0
            title = cv.capitalize() + (f" (real = {nreal} fruits not used for the prior)" if len(rr) else " (no real reference)")
            ax.set_title(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / "real_vs_synthetic_monotonic_violation.png", dpi=300)
        plt.close(fig)
    return res


def estimator_noise_kinetic():
    """Kinetic error and violations produced purely by estimator error on real held-out sequences."""
    rows = []
    for cultivar, f in find_prediction_files():
        df = pd.read_csv(f)
        prior = calibration_for(cultivar)
        if prior is None or not {"fruit_id", "day"} <= set(df.columns):
            continue
        stage, cal, _ = prior
        conv = bc.NATTU if cultivar == "nattu" else bc.POOVAN
        res = {}
        for src in ["true", "pred"]:
            d = df.copy()
            for ch in bc.CH:
                lo, hi = cal[ch]
                d[f"{ch}_c"] = np.clip((d[f"{src}_{ch}"] - lo) / (hi - lo), 0, 1)
            # single-view sequences: first view per fruit-day, as for one generated image
            one = d.sort_values("path" if "path" in d else "fruit_id").groupby(["fruit_id", "day"], as_index=False).first()
            cnt = one.groupby("fruit_id").day.nunique()
            one = one[one.fruit_id.isin(cnt[cnt == 5].index)]
            if one.empty:
                break
            res[src] = seq_metrics_real(one[["fruit_id", "day", "PGL_c", "PB_c"]], stage, conv).set_index("fruit_id")
        if len(res) < 2:
            continue
        common = res["true"].index.intersection(res["pred"].index)
        for col, n in bc.REPORT_METRICS:
            t, p = res["true"].loc[common, col], res["pred"].loc[common, col]
            rows.append(dict(cultivar=cultivar, file=f.stem, metric=n, n_fruits=len(common),
                             with_reference_labels=t.mean(), with_estimator=p.mean(),
                             estimator_induced_increase=(p - t).mean()))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "estimator_noise_contribution.csv", index=False)
    return out


if __name__ == "__main__":
    print(estimator_validation().round(4).head(20).to_string())
    print(real_monotonicity().round(4).to_string())
    print(estimator_noise_kinetic().round(4).to_string())
    print("A3 done ->", OUT)
