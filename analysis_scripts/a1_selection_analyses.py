"""
A1 — Selection analyses on the saved candidate pools (no image generation).

Answers:  R1-6 / R2-4 (weight sensitivity)        R1-15 / R2-9 (separate ablations)
          R1-9 / R2-5 / R3-3 (effect sizes, CIs)   R1-10 (Holm / Benjamini-Hochberg)
          R1-8 / R3-10 (candidate grouping does not create artificial consistency)
          R1-7 (retries / effective strength of selected images)
          Implementation consistency across cultivars (harmonised convention)

Outputs go to results/A1_selection/.
"""
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biophen_core as bc
import paths

OUT = paths.out("A1_selection")
RNG = np.random.default_rng(2026)

MANUSCRIPT = {
    "nattu": {"Random-valid": [.2071, .0956, .2186, .2554], "Visual-only": [.1750, .0787, .2112, .2446],
              "State-only": [.1451, .0501, .1743, .1304], "BioPhen": [.1438, .0528, .1565, .1196]},
    "poovan": {"Random-valid": [.3388, .1890, .3894, .1823], "Visual-only": [.3313, .1891, .4037, .1927],
               "State-only": [.2667, .1280, .3271, .1302], "BioPhen": [.2775, .1357, .2963, .0990]},
}


def load(cultivar):
    if cultivar == "nattu":
        cand = bc.load_candidates(paths.nattu_candidates())
        p = paths.nattu_saved_random()
        saved = pd.read_csv(p) if p else None
        return cand, bc.NATTU, saved
    cand = bc.load_candidates(paths.poovan_candidates())
    saved = None
    p = paths.poovan_saved_selected()
    if p:
        s = pd.read_csv(p)
        saved = s[s.method == "Random-valid"]
    return cand, bc.POOVAN, saved


# ---------------------------------------------------------------------------
def reproduce_and_ablate(cultivar, cand, conv, saved):
    seq = bc.sequence_metrics(cand, conv)
    seq.to_csv(OUT / f"{cultivar}_all_sequence_metrics.csv", index=False)
    sel = bc.select_all(cand, conv, bc.ABLATION_METHODS, seq=seq, saved_random=saved)
    summ = bc.summary_table(sel)
    # exact expectation of Random-valid
    fruits = sel["BioPhen"].fruit_id
    exp_rand = bc.random_expectation(seq[seq.fruit_id.isin(fruits)],
                                     [c for c, _ in bc.REPORT_METRICS] + ["mean_sharpness", "mean_source_similarity"])
    r = {"method": "Random-valid (expected)", "n_fruits": len(exp_rand)}
    for c, n in bc.REPORT_METRICS:
        r[n] = exp_rand[c].mean()
    r["mean_sharpness"] = exp_rand.mean_sharpness.mean()
    r["mean_source_similarity"] = exp_rand.mean_source_similarity.mean()
    summ = pd.concat([summ, pd.DataFrame([r])], ignore_index=True)
    # reproduction check against the manuscript tables
    chk = []
    for m, vals in MANUSCRIPT[cultivar].items():
        row = summ[summ.method == m].iloc[0]
        for (c, n), v in zip(bc.REPORT_METRICS, vals):
            chk.append(dict(method=m, metric=n, manuscript=v, recomputed=round(row[n], 4),
                            match=abs(row[n] - v) < 6e-5))
    chk = pd.DataFrame(chk)
    chk.to_csv(OUT / f"{cultivar}_reproduction_check.csv", index=False)
    summ.to_csv(OUT / f"{cultivar}_ablation_summary_native_scale.csv", index=False)
    bc.to_report_scale(summ, conv).to_csv(OUT / f"{cultivar}_ablation_summary_per_channel_scale.csv", index=False)

    # paired statistics
    stats = [
        bc.compare_methods(sel, "BioPhen", baselines=["Random-valid", "Visual-only", "State-only",
                                                      "State+Kinetic", "State+Mono"], label=cultivar),
        bc.compare_methods(sel, "State+Kinetic", baselines=["State-only"], label=cultivar),
        bc.compare_methods(sel, "State+Mono", baselines=["State-only"], label=cultivar),
        bc.compare_methods(sel, "State-only", baselines=["Random-valid", "Visual-only"], label=cultivar),
    ]
    # also against the exact Random expectation (paired by fruit)
    exp_sel = dict(sel)
    exp_sel["Random-valid (expected)"] = exp_rand
    stats.append(bc.compare_methods(exp_sel, "BioPhen", baselines=["Random-valid (expected)"], label=cultivar))
    stats = pd.concat(stats, ignore_index=True)
    for m in sel:
        sel[m].assign(method=m).to_csv(OUT / f"{cultivar}_selected_{m.replace('+', '_plus_').replace(' ', '_')}.csv",
                                       index=False)
    return seq, sel, summ, stats, chk


def add_corrections(stats):
    """Holm and BH (i) within each cultivar's primary family and (ii) across everything."""
    stats = stats.copy()
    primary = stats.comparison.isin(["BioPhen vs Random-valid", "BioPhen vs Visual-only", "BioPhen vs State-only"])
    stats["family"] = np.where(primary, "primary", "secondary")
    for col in ["holm_within_cultivar_primary", "bh_within_cultivar_primary"]:
        stats[col] = np.nan
    for cv in stats.analysis.unique():
        idx = stats.index[(stats.analysis == cv) & primary]
        stats.loc[idx, "holm_within_cultivar_primary"] = bc.holm(stats.loc[idx, "wilcoxon_p"])
        stats.loc[idx, "bh_within_cultivar_primary"] = bc.bh(stats.loc[idx, "wilcoxon_p"])
    idx = stats.index[primary]
    stats.loc[idx, "holm_all_primary"] = bc.holm(stats.loc[idx, "wilcoxon_p"])
    stats.loc[idx, "bh_all_primary"] = bc.bh(stats.loc[idx, "wilcoxon_p"])
    stats["holm_all_tests"] = bc.holm(stats.wilcoxon_p)
    stats["bh_all_tests"] = bc.bh(stats.wilcoxon_p)
    return stats


# ---------------------------------------------------------------------------
def weight_sensitivity(cultivar, cand, conv, seq):
    fruits = bc.eligible_fruits(seq)
    seq = seq[seq.fruit_id.isin(fruits)].copy()
    terms = bc.METHOD_TERMS["BioPhen"]
    default_sel = bc.select_min(seq, bc.objective(seq, terms))
    default_keys = set(zip(default_sel.fruit_id, default_sel.sequence_index))

    def evaluate(weights, method_terms=terms):
        s = bc.select_min(seq, bc.objective(seq, method_terms, weights))
        keys = set(zip(s.fruit_id, s.sequence_index))
        r = {n: s[c].mean() for c, n in bc.REPORT_METRICS}
        r["agreement_with_default"] = len(keys & default_keys) / len(fruits)
        r["mean_sharpness"] = s.mean_sharpness.mean()
        r["mean_source_similarity"] = s.mean_source_similarity.mean()
        return r, s

    # (a) one-at-a-time scaling
    rows = []
    for t in ["r", "k", "m", "q", "s"]:
        for f in [0, 0.25, 0.5, 1, 2, 4]:
            w = {t: bc.DEFAULT_WEIGHTS[t] * f}
            r, _ = evaluate(w)
            rows.append(dict(term=t, factor=f, weight=w[t], **r))
    oat = pd.DataFrame(rows)
    oat.to_csv(OUT / f"{cultivar}_weights_one_at_a_time.csv", index=False)

    # (b) lambda_k x lambda_m grid
    ks = [0, .05, .1, .2, .35, .5, .75, 1.0, 1.5]
    ms = [0, .05, .1, .2, .4, .8, 1.6]
    grid = []
    for k, m in itertools.product(ks, ms):
        r, _ = evaluate({"k": k, "m": m})
        grid.append(dict(lambda_k=k, lambda_m=m, **r))
    grid = pd.DataFrame(grid)
    grid.to_csv(OUT / f"{cultivar}_weights_grid_k_m.csv", index=False)

    # (c) random joint perturbation: each lambda x exp(U(-ln2, ln2))
    state = bc.select_min(seq, bc.objective(seq, bc.METHOD_TERMS["State-only"]))
    rand_rows = []
    for i in range(2000):
        mult = np.exp(RNG.uniform(-np.log(2), np.log(2), 5))
        w = {t: bc.DEFAULT_WEIGHTS[t] * mlt for t, mlt in zip(["r", "k", "m", "q", "s"], mult)}
        r, s = evaluate(w)
        so = bc.select_min(seq, bc.objective(seq, bc.METHOD_TERMS["State-only"], w))
        rand_rows.append(dict(draw=i, **{f"lambda_{t}": w[t] for t in w}, **r,
                              state_kinetic=so.interval_kinetic_error.mean(),
                              state_mono=so.monotonic_violation_rate.mean(),
                              state_range=so.range_state_error.mean(),
                              biophen_better_kinetic=r["Interval-kinetic"] < so.interval_kinetic_error.mean(),
                              biophen_not_worse_mono=r["Monotonic violation"] <= so.monotonic_violation_rate.mean()))
    rnd = pd.DataFrame(rand_rows)
    rnd.to_csv(OUT / f"{cultivar}_weights_random_perturbation.csv", index=False)
    rsum = dict(cultivar=cultivar, draws=len(rnd),
                frac_biophen_lower_kinetic_than_state=rnd.biophen_better_kinetic.mean(),
                frac_biophen_mono_not_worse=rnd.biophen_not_worse_mono.mean(),
                median_agreement_with_default=rnd.agreement_with_default.median(),
                kinetic_p05=rnd["Interval-kinetic"].quantile(.05), kinetic_p95=rnd["Interval-kinetic"].quantile(.95),
                range_p05=rnd["Range-state"].quantile(.05), range_p95=rnd["Range-state"].quantile(.95),
                mono_p05=rnd["Monotonic violation"].quantile(.05), mono_p95=rnd["Monotonic violation"].quantile(.95))

    # figure: heatmaps of the grid
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, metric in zip(axes, ["Interval-kinetic", "Monotonic violation", "Range-state"]):
        mat = grid.pivot(index="lambda_k", columns="lambda_m", values=metric)
        im = ax.imshow(mat.to_numpy(), origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(ms)), [str(v) for v in ms])
        ax.set_yticks(range(len(ks)), [str(v) for v in ks])
        ax.set_xlabel(r"$\lambda_m$")
        ax.set_ylabel(r"$\lambda_k$")
        ax.set_title(metric)
        dk, dm = ks.index(.35), ms.index(.2)
        ax.scatter([dm], [dk], marker="s", s=120, facecolor="none", edgecolor="white", lw=2)
        fig.colorbar(im, ax=ax, fraction=.046)
    fig.suptitle(f"{cultivar.capitalize()}: selected-set metrics across kinetic/monotonic weights "
                 "(white box = weights used in the paper)")
    fig.tight_layout()
    fig.savefig(OUT / f"{cultivar}_weights_grid_heatmap.png", dpi=300)
    plt.close(fig)
    return oat, grid, rsum


# ---------------------------------------------------------------------------
def grouping_tests(cultivar, cand, conv, seq, n_perm=1000):
    """Does grouping by candidate index create artificial cross-day consistency?"""
    fruits = bc.eligible_fruits(seq)
    c = cand[cand.fruit_id.isin(fruits)].copy()
    res = {}
    # (a) cross-day correlation of within-fruit-day deviations, by candidate index
    for ch in ["pred_PGL", "pred_PB"]:
        c[f"dev_{ch}"] = c[ch] - c.groupby(["fruit_id", "target_day"])[ch].transform("mean")
    piv = {ch: c.pivot_table(index=["fruit_id", "sequence_index"], columns="target_day", values=f"dev_{ch}")
           for ch in ["pred_PGL", "pred_PB"]}

    def adj_corr(p):
        xs, ys = [], []
        for d in bc.DAYS[:-1]:
            xs.append(p[d].to_numpy())
            ys.append(p[d + 1].to_numpy())
        x, y = np.concatenate(xs), np.concatenate(ys)
        ok = np.isfinite(x) & np.isfinite(y)
        return np.corrcoef(x[ok], y[ok])[0, 1]

    for ch, p in piv.items():
        obs = adj_corr(p)
        null = []
        for _ in range(n_perm):
            q = p.copy()
            for d in bc.DAYS:
                q[d] = q[d].groupby(level=0).transform(lambda s: RNG.permutation(s.to_numpy()))
            null.append(adj_corr(q))
        null = np.array(null)
        res[f"adjacent_day_corr_{ch}"] = obs
        res[f"adjacent_day_corr_{ch}_perm_p"] = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)
        res[f"adjacent_day_corr_{ch}_null95"] = float(np.percentile(np.abs(null), 95))

    # (b) regroup candidates at random within fruit-day and re-run selection
    actual_pool = seq[seq.fruit_id.isin(fruits) & (seq.valid_sequence == 1)]
    obs_pool_kin = actual_pool.interval_kinetic_error.mean()
    obs_pool_mono = actual_pool.monotonic_violation_rate.mean()
    sel = bc.select_all(cand, conv, ["State-only", "BioPhen"], seq=seq)
    obs_gain = (sel["BioPhen"].interval_kinetic_error.mean() - sel["State-only"].interval_kinetic_error.mean())
    rows = []
    for i in range(n_perm):
        cc = c.copy()
        cc["sequence_index"] = cc.groupby(["fruit_id", "target_day"]).sequence_index.transform(
            lambda s: RNG.permutation(s.to_numpy()))
        sq = bc.sequence_metrics(cc, conv)
        sq = sq[sq.fruit_id.isin(fruits)]
        pool = sq[sq.valid_sequence == 1]
        s2 = bc.select_all(cc, conv, ["State-only", "BioPhen"], seq=sq)
        rows.append(dict(perm=i, pool_kinetic=pool.interval_kinetic_error.mean(),
                         pool_mono=pool.monotonic_violation_rate.mean(),
                         state_kinetic=s2["State-only"].interval_kinetic_error.mean(),
                         biophen_kinetic=s2["BioPhen"].interval_kinetic_error.mean(),
                         state_mono=s2["State-only"].monotonic_violation_rate.mean(),
                         biophen_mono=s2["BioPhen"].monotonic_violation_rate.mean()))
    perm = pd.DataFrame(rows)
    perm["kinetic_gain"] = perm.biophen_kinetic - perm.state_kinetic
    perm.to_csv(OUT / f"{cultivar}_grouping_permutation.csv", index=False)
    res.update(dict(
        cultivar=cultivar,
        observed_pool_kinetic=obs_pool_kin,
        regrouped_pool_kinetic_mean=perm.pool_kinetic.mean(),
        pool_kinetic_perm_p_lower=(np.sum(perm.pool_kinetic <= obs_pool_kin) + 1) / (n_perm + 1),
        observed_pool_mono=obs_pool_mono,
        regrouped_pool_mono_mean=perm.pool_mono.mean(),
        observed_kinetic_gain_vs_state=obs_gain,
        regrouped_kinetic_gain_mean=perm.kinetic_gain.mean(),
        regrouped_kinetic_gain_p95=perm.kinetic_gain.quantile(.95),
        frac_regroupings_biophen_better_kinetic=(perm.kinetic_gain < 0).mean(),
        frac_regroupings_biophen_mono_not_worse=(perm.biophen_mono <= perm.state_mono).mean(),
    ))
    # seeds: distinct per target day?
    if "seed" in c:
        per = c.groupby(["fruit_id", "sequence_index"]).seed.nunique()
        res["sequences_with_distinct_seed_each_day"] = float((per == bc.N_DAYS).mean())
    return res


def retry_summary(cultivar, cand, sel):
    c = cand.copy()
    if "effective_strength" not in c and "strength" in c:
        c["effective_strength"] = np.clip(c["strength"] - 0.015 * c["retry_attempt"].clip(lower=0), .25, .42)
    rows = []
    for m, s in sel.items():
        imgs = c.merge(s[["fruit_id", "sequence_index"]], on=["fruit_id", "sequence_index"])
        rows.append(dict(cultivar=cultivar, method=m, n_images=len(imgs),
                         pct_images_retried=100 * (imgs.retry_attempt > 0).mean() if "retry_attempt" in imgs else np.nan,
                         mean_effective_strength=imgs.effective_strength.mean() if "effective_strength" in imgs else np.nan))
    pool = c[c.fruit_id.isin(sel["BioPhen"].fruit_id)]
    rows.append(dict(cultivar=cultivar, method="Whole candidate pool", n_images=len(pool),
                     pct_images_retried=100 * (pool.retry_attempt > 0).mean() if "retry_attempt" in pool else np.nan,
                     mean_effective_strength=pool.effective_strength.mean() if "effective_strength" in pool else np.nan))
    return pd.DataFrame(rows)


def forest_plot(stats, fname):
    s = stats[stats.comparison.isin(["BioPhen vs Random-valid", "BioPhen vs Visual-only", "BioPhen vs State-only",
                                     "State+Kinetic vs State-only", "State+Mono vs State-only"])].copy()
    s["label"] = s.analysis.str.capitalize() + " · " + s.comparison
    metrics = [n for _, n in bc.REPORT_METRICS]
    fig, axes = plt.subplots(1, 4, figsize=(16, 0.45 * s.label.nunique() + 1.8), sharey=True)
    labels = list(dict.fromkeys(s.label))
    for ax, met in zip(axes, metrics):
        part = s[s.metric == met].set_index("label").reindex(labels)
        y = np.arange(len(labels))
        ax.errorbar(part.rel_change_pct, y, xerr=[part.rel_change_pct - part.rel_ci_low,
                                                  part.rel_ci_high - part.rel_change_pct],
                    fmt="o", color="#1f4e79", ecolor="#7aa6d1", capsize=2)
        ax.axvline(0, color="grey", lw=1)
        ax.set_title(met)
        ax.set_xlabel("Relative change (%) with 95% CI")
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=300)
    plt.close(fig)


def main():
    all_stats, all_summ, checks, sens, groups, retries = [], [], [], [], [], []
    harm_stats = []
    for cultivar in ["nattu", "poovan"]:
        cand, conv, saved = load(cultivar)
        seq, sel, summ, stats, chk = reproduce_and_ablate(cultivar, cand, conv, saved)
        all_stats.append(stats)
        all_summ.append(summ.assign(cultivar=cultivar))
        checks.append(chk.assign(cultivar=cultivar))
        _, _, rsum = weight_sensitivity(cultivar, cand, conv, seq)
        sens.append(rsum)
        groups.append(grouping_tests(cultivar, cand, conv, seq))
        retries.append(retry_summary(cultivar, cand, sel))
        # harmonised convention (same definitions for both cultivars)
        hseq = bc.sequence_metrics(cand, bc.HARMONISED)
        hsel = bc.select_all(cand, bc.HARMONISED, bc.ABLATION_METHODS, seq=hseq, saved_random=saved)
        bc.summary_table(hsel).assign(cultivar=cultivar).to_csv(
            OUT / f"{cultivar}_harmonised_summary.csv", index=False)
        harm_stats.append(bc.compare_methods(hsel, "BioPhen", baselines=["Random-valid", "Visual-only", "State-only"],
                                             label=cultivar))
        print(f"[{cultivar}] reproduction matches manuscript: {chk.match.sum()}/{len(chk)}")
    stats = add_corrections(pd.concat(all_stats, ignore_index=True))
    stats.to_csv(OUT / "paired_statistics_effect_sizes_corrected.csv", index=False)
    add_corrections(pd.concat(harm_stats, ignore_index=True)).to_csv(
        OUT / "harmonised_paired_statistics.csv", index=False)
    pd.concat(all_summ).to_csv(OUT / "ablation_summary_both.csv", index=False)
    pd.concat(checks).to_csv(OUT / "reproduction_check_both.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "weight_sensitivity_summary.csv", index=False)
    pd.DataFrame(groups).to_csv(OUT / "grouping_tests_summary.csv", index=False)
    pd.concat(retries).to_csv(OUT / "retry_and_strength_summary.csv", index=False)
    forest_plot(stats, "forest_relative_change_CI.png")
    print("A1 done ->", OUT)


if __name__ == "__main__":
    main()
