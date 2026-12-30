"""
A4 — Evaluation of the selected candidate sets with measurements that were NOT used for ranking
     (R1-4, R3-1, R3-11, R3-8, R1-7).  Needs the CSVs produced by local_gpu/L1_independent_colour_rescoring.py
     (place them in results/L1_inputs/{nattu,poovan}_independent.csv) and the A1 selections.

  1. Classical colour pipeline applied directly to the pixels (the reference the estimator imitates),
     calibrated with the published prior -> point / range / kinetic / monotonic metrics.
  2. Prior-free CIELab hue-angle metrics, referenced to each fruit's OWN real source images:
       - ordering:  Spearman rho between day and (-hue) within each selected set
       - hue reversals: day-to-day hue increase > 2 degrees (re-greening)
       - source-anchored trajectory error: mean |dh_generated - dh_source| over the four intervals
       - same-day fidelity: mean |h_generated - h_source|
  3. Agreement of the EfficientNet-B0 estimator with the classical pipeline ON GENERATED IMAGES.
  4. Generator-induced shift per day (generated minus same-day source) for R1-7.
Outputs: results/A4_independent/
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import biophen_core as bc
import paths
from a2_prior_sensitivity import build_prior, VARIANTS

OUT = paths.out("A4_independent")
INP = paths.RESULTS / "L1_inputs"
A1 = paths.RESULTS / "A1_selection"
HUE_TOL = 2.0  # degrees


def prior(cultivar):
    if cultivar == "nattu":
        ph = pd.read_csv(paths.nattu_phenotypes())
        ph = ph[ph.split == "train"]
    else:
        ph = pd.read_csv(paths.poovan_phenotypes())
        ph = ph[ph.role.isin(["prior_train", "prior_val"])]
    ph = ph[ph.day.isin(bc.DAYS)].copy()
    ph["fruit_id"] = ph.fruit_id.astype(str)
    return build_prior(ph, **VARIANTS["published (isotonic + anchored logistic)"])


def hue_metrics(gen, src):
    """gen: rows of one selected set (5 days); src: source hue by day for that fruit."""
    g = gen.sort_values("target_day")
    h = g.hue_angle.to_numpy(float)
    hs = src.reindex(g.target_day).to_numpy(float)
    dh, dhs = np.diff(h), np.diff(hs)
    rho = spearmanr(g.target_day, -h).statistic if np.ptp(h) > 0 else np.nan
    return dict(hue_order_rho=rho, hue_reversal_rate=float((dh > HUE_TOL).mean()),
                hue_trajectory_error=float(np.abs(dh - dhs).mean()),
                hue_sameday_error=float(np.abs(h - hs).mean()),
                dark_trajectory_error=float(np.abs(np.diff(g.dark_fraction.to_numpy(float))
                                                   - np.diff(src.attrs["dark"].reindex(g.target_day).to_numpy(float))).mean()))


INDEP_METRICS = [("point_state_error", "Point-state (classical)"), ("range_state_error", "Range-state (classical)"),
                 ("interval_kinetic_error", "Interval-kinetic (classical)"),
                 ("monotonic_violation_rate", "Monotonic violation (classical)"),
                 ("hue_order_rho", "Hue ordering rho (higher better)"),
                 ("hue_reversal_rate", "Hue reversal rate"),
                 ("hue_trajectory_error", "Hue trajectory error vs own source (deg)"),
                 ("hue_sameday_error", "Same-day hue error vs source (deg)"),
                 ("dark_trajectory_error", "Dark-area trajectory error vs own source")]


def run(cultivar):
    f = INP / f"{cultivar}_independent.csv"
    if not f.exists():
        print("missing", f)
        return None
    ind = pd.read_csv(f)
    ind["fruit_id"] = ind.fruit_id.astype(str)
    ind = ind[ind.get("error", "").fillna("") == ""]
    conv = bc.NATTU if cultivar == "nattu" else bc.POOVAN
    cand = bc.load_candidates(paths.nattu_candidates() if cultivar == "nattu" else paths.poovan_candidates())
    stage, cal, _ = prior(cultivar)
    gen = ind[ind.kind == "generated"].drop(columns=["kind"])
    gen["sequence_index"] = gen.sequence_index.astype(int)
    c = cand.merge(gen[["fruit_id", "sequence_index", "target_day", "indep_PGL", "indep_PB", "hue_angle",
                        "dark_fraction", "L_star", "a_star", "b_star"]],
                   on=["fruit_id", "sequence_index", "target_day"], how="left")
    for ch in bc.CH:
        lo, hi = cal[ch]
        c[f"indep_cal_{ch}"] = np.clip((c[f"indep_{ch}"] - lo) / (hi - lo), 0, 1)
    seq_ind = bc.sequence_metrics(c, conv, stage, pred_cols=("indep_cal_PGL", "indep_cal_PB"))

    src = ind[ind.kind == "source"]
    src_h = src.set_index(["fruit_id", "target_day"]).hue_angle
    src_d = src.set_index(["fruit_id", "target_day"]).dark_fraction

    rows = []
    stats_in = {}
    for m in bc.ABLATION_METHODS:
        fsel = A1 / f"{cultivar}_selected_{m.replace('+', '_plus_').replace(' ', '_')}.csv"
        if not fsel.exists():
            continue
        sel = pd.read_csv(fsel)
        sel["fruit_id"] = sel.fruit_id.astype(str)
        keys = sel[["fruit_id", "sequence_index"]]
        si = seq_ind.merge(keys, on=["fruit_id", "sequence_index"])
        hm = []
        for _, k in keys.iterrows():
            g = c[(c.fruit_id == k.fruit_id) & (c.sequence_index == k.sequence_index)]
            s = src_h.loc[k.fruit_id] if k.fruit_id in src_h.index.get_level_values(0) else None
            if s is None or g.hue_angle.isna().any():
                continue
            s = s.copy()
            s.attrs["dark"] = src_d.loc[k.fruit_id]
            hm.append(dict(fruit_id=k.fruit_id, **hue_metrics(g, s)))
        si = si.merge(pd.DataFrame(hm), on="fruit_id", how="left")
        stats_in[m] = si
        r = dict(cultivar=cultivar, method=m, n_fruits=len(si))
        for col, lab in INDEP_METRICS:
            r[lab] = si[col].mean()
        rows.append(r)
    summ = pd.DataFrame(rows)
    # paired statistics, BioPhen vs baselines, on independent metrics
    st = []
    ref = stats_in["BioPhen"].set_index("fruit_id")
    for b in ["Random-valid", "Visual-only", "State-only", "State+Kinetic", "State+Mono"]:
        if b not in stats_in:
            continue
        base = stats_in[b].set_index("fruit_id")
        common = ref.index.intersection(base.index)
        for col, lab in INDEP_METRICS:
            s = bc.paired_stats(base.loc[common, col], ref.loc[common, col])
            st.append(dict(cultivar=cultivar, comparison=f"BioPhen vs {b}", metric=lab, **s))
    st = pd.DataFrame(st)

    # estimator vs classical on generated images
    agree = []
    for ch in bc.CH:
        ok = c[[f"pred_{ch}", f"indep_cal_{ch}"]].dropna()
        e = ok[f"pred_{ch}"] - ok[f"indep_cal_{ch}"]
        agree.append(dict(cultivar=cultivar, channel=ch, n_images=len(ok), MAE_calibrated=e.abs().mean(),
                          bias=e.mean(), pearson_r=pearsonr(ok.iloc[:, 0], ok.iloc[:, 1]).statistic,
                          spearman_rho=spearmanr(ok.iloc[:, 0], ok.iloc[:, 1]).statistic))
    # generator shift relative to the same-day real source (R1-7)
    sh = c.merge(src[["fruit_id", "target_day", "hue_angle", "indep_PGL", "indep_PB"]].rename(
        columns={"hue_angle": "src_hue", "indep_PGL": "src_PGL", "indep_PB": "src_PB"}), on=["fruit_id", "target_day"])
    shift = sh.groupby("target_day").agg(
        strength=("strength", "mean") if "strength" in sh else ("target_day", "size"),
        source_hue=("src_hue", "mean"), generated_hue=("hue_angle", "mean"),
        hue_shift_mean=("hue_angle", lambda x: np.nan),
        source_PGL=("src_PGL", "mean"), generated_PGL=("indep_PGL", "mean"),
        source_PB=("src_PB", "mean"), generated_PB=("indep_PB", "mean")).reset_index()
    shift["hue_shift_mean"] = (sh.hue_angle - sh.src_hue).groupby(sh.target_day).mean().to_numpy()
    shift["abs_hue_shift_mean"] = (sh.hue_angle - sh.src_hue).abs().groupby(sh.target_day).mean().to_numpy()
    shift["PGL_shift_mean"] = (sh.indep_PGL - sh.src_PGL).groupby(sh.target_day).mean().to_numpy()
    shift["PB_shift_mean"] = (sh.indep_PB - sh.src_PB).groupby(sh.target_day).mean().to_numpy()
    shift.insert(0, "cultivar", cultivar)
    return summ, st, pd.DataFrame(agree), shift


def main():
    outs = [r for r in (run("nattu"), run("poovan")) if r is not None]
    if not outs:
        return
    names = ["independent_metrics_summary", "independent_paired_statistics", "estimator_vs_classical_on_generated",
             "generator_shift_vs_source"]
    for i, n in enumerate(names):
        df = pd.concat([o[i] for o in outs], ignore_index=True)
        if n == "independent_paired_statistics":
            prim = df.comparison.isin(["BioPhen vs Random-valid", "BioPhen vs Visual-only", "BioPhen vs State-only"])
            df["holm_primary"] = np.nan
            df.loc[prim, "holm_primary"] = bc.holm(df.loc[prim, "wilcoxon_p"])
            df["bh_all"] = bc.bh(df.wilcoxon_p)
        df.to_csv(OUT / f"{n}.csv", index=False)
        print(df.round(4).head(30).to_string())
    print("A4 done ->", OUT)


if __name__ == "__main__":
    main()
