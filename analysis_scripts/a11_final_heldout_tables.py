"""
A11 - Final held-out evaluation tables for the revised manuscript (both cultivars).

Selections come from A9 (results/A9_clean_heldout/{cultivar}_selected_{scorer}_{method}.csv).
Per fruit, every selected Day 1-5 set is evaluated with measurements that are independent of the
learned estimator:
  Hue-based (prior-free, CIELab; not used by any scorer):
    hue_stage_error   mean |hue(day d) - median hue of the OTHER held-out fruits' real photos on day d|
    hue_reversal_rate share of the 4 day-to-day intervals with a hue increase > 2 deg (re-greening)
    hue_order_rho     Spearman rho between day and -hue (1 = perfectly ordered)
    hue_sameday_error mean |hue(generated) - hue(own real source, same day)|  (fidelity to the source)
  Classical colour pipeline (PGL/PB), calibrated with the run's prior:
    point_state_error, interval_kinetic_error, monotonic_violation_rate
    (independent for estimator-scored methods; used BY the classical scorer, so circular for those)
Random-valid = exact expectation over all valid candidate sets of each fruit.
Primary endpoints (Holm within cultivar): hue_stage_error, hue_reversal_rate, hue_order_rho.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import biophen_core as bc
import paths

A9 = paths.RESULTS / "A9_clean_heldout"
OUT = paths.out("A11_final_heldout")
HUE_TOL = 2.0
PRIMARY = ["hue_stage_error", "hue_reversal_rate", "hue_order_rho"]
HUE = PRIMARY + ["hue_sameday_error"]
CLS = ["point_state_error", "interval_kinetic_error", "monotonic_violation_rate"]
METHODS = [("estimator", "Visual-only"), ("estimator", "State-only"), ("estimator", "BioPhen"),
           ("classical", "State-only"), ("classical", "BioPhen")]
LABEL = {("expectation", "Random-valid"): "Random-valid",
         ("estimator", "Visual-only"): "Visual-only",
         ("estimator", "State-only"): "State-only (learned estimator)",
         ("estimator", "BioPhen"): "BioPhen (learned estimator)",
         ("classical", "State-only"): "State-only (colour-pipeline scorer)",
         ("classical", "BioPhen"): "BioPhen (colour-pipeline scorer)"}


def run(cultivar, run_dir, ind_csv):
    rep = Path(run_dir) / "reports"
    cand = bc.load_candidates(rep / f"{cultivar}_all_sequence_candidate_images.csv")
    fit = json.loads((rep / f"{cultivar}_kinetic_fit_parameters.json").read_text())
    stage = bc.stage_tables_from_candidates(cand)
    ind = pd.read_csv(ind_csv)
    ind["fruit_id"] = ind.fruit_id.astype(str)
    if "error" in ind:
        ind = ind[ind.error.fillna("") == ""]
    gen = ind[ind.kind == "generated"].copy()
    gen["sequence_index"] = gen.sequence_index.astype(int)
    src = ind[ind.kind == "source"]
    c = cand.merge(gen[["fruit_id", "sequence_index", "target_day", "indep_PGL", "indep_PB", "hue_angle"]],
                   on=["fruit_id", "sequence_index", "target_day"], how="left")
    for ch in bc.CH:
        lo, hi = fit[ch]["raw_low"], fit[ch]["raw_high"]
        c[f"indep_cal_{ch}"] = np.clip((c[f"indep_{ch}"] - lo) / (hi - lo), 0, 1)
    seq_cls = bc.sequence_metrics(c, bc.POOVAN, stage, pred_cols=("indep_cal_PGL", "indep_cal_PB"))
    seq_cls = seq_cls.set_index(["fruit_id", "sequence_index"])

    src_h = src.pivot_table(index="fruit_id", columns="target_day", values="hue_angle")
    hue = c.pivot_table(index=["fruit_id", "sequence_index"], columns="target_day", values="hue_angle")
    ref_cache = {f: src_h.drop(index=f).median() for f in src_h.index}

    def metrics(keys):
        rows = []
        for f, s in keys:
            h = hue.loc[(f, s)].reindex(bc.DAYS).to_numpy(float)
            hs = src_h.loc[f].reindex(bc.DAYS).to_numpy(float)
            ref = ref_cache[f].reindex(bc.DAYS).to_numpy(float)
            r = dict(fruit_id=f, sequence_index=s,
                     hue_stage_error=float(np.nanmean(np.abs(h - ref))),
                     hue_reversal_rate=float((np.diff(h) > HUE_TOL).mean()),
                     hue_order_rho=float(spearmanr(bc.DAYS, -h).statistic) if np.ptp(h) > 0 else np.nan,
                     hue_sameday_error=float(np.nanmean(np.abs(h - hs))))
            r.update({m: float(seq_cls.loc[(f, s), m]) for m in CLS})
            rows.append(r)
        return pd.DataFrame(rows)

    fruits = sorted(src_h.index)
    valid = seq_cls[seq_cls.valid_sequence == 1].reset_index()
    valid = valid[valid.fruit_id.isin(fruits)]
    allm = metrics(list(zip(valid.fruit_id, valid.sequence_index)))
    res = {("expectation", "Random-valid"): allm.groupby("fruit_id")[HUE + CLS].mean()}
    for scorer, m in METHODS:
        f = A9 / f"{cultivar}_selected_{scorer}_{m.replace('+', '_plus_').replace(' ', '_')}.csv"
        sel = pd.read_csv(f)
        sel["fruit_id"] = sel.fruit_id.astype(str)
        res[(scorer, m)] = metrics(list(zip(sel.fruit_id, sel.sequence_index.astype(int)))).set_index("fruit_id")

    common = sorted(set.intersection(*[set(v.index) for v in res.values()]))
    summ = []
    for k, v in res.items():
        v = v.loc[common]
        row = dict(cultivar=cultivar, method=LABEL[k], scorer=k[0], n_fruits=len(v))
        for mtr in HUE + CLS:
            row[mtr] = v[mtr].mean()
        summ.append(row)
    summ = pd.DataFrame(summ)

    st = []
    base = res[("expectation", "Random-valid")].loc[common]
    for k in METHODS:
        prop = res[k].loc[common]
        for mtr in HUE + CLS:
            x, y = base[mtr], prop[mtr]
            if mtr == "hue_order_rho":
                x, y = 1 - x, 1 - y      # convert to an error (lower = better)
            st.append(dict(cultivar=cultivar, comparison=f"{LABEL[k]} vs Random-valid", metric=mtr,
                           circular=(k[0] == "classical" and mtr in CLS), **bc.paired_stats(x, y)))
    for scorer in ["estimator", "classical"]:
        b, p = res[(scorer, "State-only")].loc[common], res[(scorer, "BioPhen")].loc[common]
        for mtr in HUE + CLS:
            x, y = b[mtr], p[mtr]
            if mtr == "hue_order_rho":
                x, y = 1 - x, 1 - y
            st.append(dict(cultivar=cultivar, comparison=f"{LABEL[(scorer, 'BioPhen')]} vs {LABEL[(scorer, 'State-only')]}",
                           metric=mtr, circular=(scorer == "classical" and mtr in CLS), **bc.paired_stats(x, y)))
    st = pd.DataFrame(st)
    prim = st.metric.isin(PRIMARY)
    st["holm_primary"] = np.nan
    st.loc[prim, "holm_primary"] = bc.holm(st.loc[prim, "wilcoxon_p"])
    return summ, st


def main():
    runs = [("nattu", sys.argv[1], sys.argv[2]), ("poovan", sys.argv[3], sys.argv[4])]
    outs = [run(*r) for r in runs]
    summ = pd.concat([o[0] for o in outs], ignore_index=True)
    st = pd.concat([o[1] for o in outs], ignore_index=True)
    summ.to_csv(OUT / "final_heldout_summary.csv", index=False)
    st.to_csv(OUT / "final_heldout_paired.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.round(4).to_string())
    cols = ["cultivar", "comparison", "metric", "baseline_mean", "proposed_mean", "rel_change_pct", "rel_ci_low",
            "rel_ci_high", "n_better", "n_worse", "wilcoxon_p", "holm_primary", "circular"]
    print(st[st.metric.isin(PRIMARY + ["hue_sameday_error"])][cols].round(4).to_string())


if __name__ == "__main__":
    main()
