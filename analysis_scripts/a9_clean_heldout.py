"""
A9 - Clean held-out Nattu experiment (Run 12): fruit-level split, estimator trained only on prior_train
fruits, prior fitted only on prior fruits, candidates generated only for 31 unseen fruits.

Selection uses the same convention as the Poovan experiment (notebook 03 = bc.POOVAN).
Evaluation:
  (a) objective-aligned (estimator)                        - reported for continuity only
  (b) independent classical colour pipeline (L1) calibrated with this run's prior endpoints
  (c) prior-free CIELab hue metrics relative to each fruit's own real source photographs
  (d) estimator-vs-classical agreement within fruit-day on generated images
Also: selection scored with the classical pipeline instead of the estimator (diagnostic).

Usage: python a9_clean_heldout.py RUN_DIR INDEPENDENT_CSV [cultivar]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import biophen_core as bc
import paths
from a4_independent_evaluation import hue_metrics

OUT = paths.out("A9_clean_heldout")
METHODS = ["Random-valid", "Visual-only", "State-only", "State+Kinetic", "State+Mono", "BioPhen"]
EST_METRICS = ["point_state_error", "range_state_error", "interval_kinetic_error", "monotonic_violation_rate"]
HUE = ["hue_order_rho", "hue_reversal_rate", "hue_trajectory_error", "hue_sameday_error", "dark_trajectory_error"]


def main(run_dir, ind_csv, cultivar="nattu", tag=""):
    run_dir = Path(run_dir)
    rep = run_dir / "reports"
    conv = bc.POOVAN
    suffix = f"_{tag}" if tag else ""
    cand = bc.load_candidates(rep / f"{cultivar}_all_sequence_candidate_images{suffix}.csv")
    fit = json.loads((rep / f"{cultivar}_kinetic_fit_parameters.json").read_text())
    stage = bc.stage_tables_from_candidates(cand)

    ind = pd.read_csv(ind_csv)
    ind["fruit_id"] = ind.fruit_id.astype(str)
    if "error" in ind:
        ind = ind[ind.error.fillna("") == ""]
    gen = ind[ind.kind == "generated"].drop(columns=["kind"]).copy()
    gen["sequence_index"] = gen.sequence_index.astype(int)
    c = cand.merge(gen[["fruit_id", "sequence_index", "target_day", "indep_PGL", "indep_PB", "hue_angle",
                        "dark_fraction", "mask_source"]], on=["fruit_id", "sequence_index", "target_day"], how="left")
    for ch in bc.CH:
        lo, hi = fit[ch]["raw_low"], fit[ch]["raw_high"]
        c[f"indep_cal_{ch}"] = np.clip((c[f"indep_{ch}"] - lo) / (hi - lo), 0, 1)
    print(f"{cultivar}: {cand.fruit_id.nunique()} held-out fruits, {len(cand)} candidates, "
          f"{c.indep_PGL.notna().sum()} with independent measurement")

    seq_est = bc.sequence_metrics(c, conv, stage)
    seq_cls = bc.sequence_metrics(c, conv, stage, pred_cols=("indep_cal_PGL", "indep_cal_PB"))
    fruits = sorted(set(bc.eligible_fruits(seq_est)) & set(bc.eligible_fruits(seq_cls)))

    src = ind[ind.kind == "source"]
    src_h = src.set_index(["fruit_id", "target_day"]).hue_angle
    src_d = src.set_index(["fruit_id", "target_day"]).dark_fraction

    def indep_table(keys):
        out = keys.merge(seq_cls[["fruit_id", "sequence_index"] + EST_METRICS], on=["fruit_id", "sequence_index"])
        hrows = []
        for _, k in keys.iterrows():
            g = c[(c.fruit_id == k.fruit_id) & (c.sequence_index == k.sequence_index)]
            s = src_h.loc[k.fruit_id].copy()
            s.attrs["dark"] = src_d.loc[k.fruit_id]
            hrows.append(dict(fruit_id=k.fruit_id, sequence_index=k.sequence_index, **hue_metrics(g, s)))
        return out.merge(pd.DataFrame(hrows), on=["fruit_id", "sequence_index"]).set_index("fruit_id")

    results = {}
    for scorer, seq in [("estimator", seq_est), ("classical", seq_cls)]:
        s = seq[seq.fruit_id.isin(fruits)]
        sel = bc.select_all(c, conv, methods=METHODS, seq=s)
        for m, df in sel.items():
            if scorer == "classical" and m in ("Random-valid", "Visual-only"):
                continue
            keys = df[["fruit_id", "sequence_index"]]
            est = keys.merge(seq_est[["fruit_id", "sequence_index"] + EST_METRICS],
                             on=["fruit_id", "sequence_index"]).set_index("fruit_id")
            results[(scorer, m)] = (est, indep_table(keys))
            df.assign(scorer=scorer, method=m).to_csv(OUT / f"{cultivar}{suffix}_selected_{scorer}_{m.replace('+', '_plus_').replace(' ', '_')}.csv", index=False)
    # Random-valid expectation (all valid sets)
    allk = seq_cls[seq_cls.fruit_id.isin(fruits) & (seq_cls.valid_sequence == 1)][["fruit_id", "sequence_index"]]
    allind = indep_table(allk).reset_index()
    allest = allk.merge(seq_est[["fruit_id", "sequence_index"] + EST_METRICS], on=["fruit_id", "sequence_index"])
    results[("expectation", "Random-valid")] = (allest.groupby("fruit_id")[EST_METRICS].mean(),
                                                allind.groupby("fruit_id")[EST_METRICS + HUE].mean())

    # summary
    rows = []
    for (scorer, m), (est, idp) in results.items():
        r = dict(scorer=scorer, method=m, n_fruits=len(idp))
        r.update({f"est_{k}": est[k].mean() for k in EST_METRICS})
        r.update({f"indep_{k}": idp[k].mean() for k in EST_METRICS + HUE})
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / f"{cultivar}{suffix}_summary.csv", index=False)

    # paired statistics
    st = []
    for scorer in ["estimator", "classical"]:
        ref_est, ref_ind = results[(scorer, "BioPhen")]
        for base in (["Random-valid", "Visual-only", "State-only"] if scorer == "estimator" else ["State-only"]):
            b_est, b_ind = results[(scorer, base)]
            for fam, ref, b, mets in [("objective-aligned", ref_est, b_est, EST_METRICS),
                                      ("independent", ref_ind, b_ind, EST_METRICS + HUE)]:
                com = ref.index.intersection(b.index)
                for met in mets:
                    better_high = met == "hue_order_rho"
                    x, y = (b.loc[com, met], ref.loc[com, met])
                    if better_high:
                        x, y = -x, -y
                    st.append(dict(cultivar=cultivar, scorer=scorer, family=fam, comparison=f"BioPhen vs {base}",
                                   metric=met, **bc.paired_stats(x, y)))
        b_est, b_ind = results[("expectation", "Random-valid")]
        com = ref_ind.index.intersection(b_ind.index)
        for met in EST_METRICS + HUE:
            x, y = b_ind.loc[com, met], ref_ind.loc[com, met]
            if met == "hue_order_rho":
                x, y = -x, -y
            st.append(dict(cultivar=cultivar, scorer=scorer, family="independent",
                           comparison="BioPhen vs Random-valid (expectation)", metric=met, **bc.paired_stats(x, y)))
    st = pd.DataFrame(st)
    prim = (st.family == "independent") & st.metric.isin(["interval_kinetic_error", "point_state_error",
                                                          "hue_trajectory_error"])
    st["holm_primary"] = np.nan
    st.loc[prim, "holm_primary"] = bc.holm(st.loc[prim, "wilcoxon_p"])
    st.to_csv(OUT / f"{cultivar}{suffix}_paired.csv", index=False)

    # estimator vs classical agreement on generated images
    ag = []
    ok = c.dropna(subset=["indep_PGL"])
    for ch in bc.CH:
        rs = [spearmanr(g[f"raw_pred_{ch}"], g[f"indep_{ch}"]).statistic
              for _, g in ok.groupby(["fruit_id", "target_day"]) if g[f"indep_{ch}"].std() > 0]
        ag.append(dict(channel=ch, overall_r=np.corrcoef(ok[f"raw_pred_{ch}"], ok[f"indep_{ch}"])[0, 1],
                       within_fruitday_spearman_median=np.nanmedian(rs),
                       within_fruitday_sd_classical=ok.groupby(["fruit_id", "target_day"])[f"indep_{ch}"].std().mean(),
                       within_fruitday_sd_estimator=ok.groupby(["fruit_id", "target_day"])[f"raw_pred_{ch}"].std().mean()))
    ag = pd.DataFrame(ag)
    ag.to_csv(OUT / f"{cultivar}{suffix}_estimator_vs_classical.csv", index=False)

    pd.set_option("display.width", 250)
    print(summ.round(4).to_string())
    print(st[["scorer", "family", "comparison", "metric", "baseline_mean", "proposed_mean", "rel_change_pct",
              "rel_ci_low", "rel_ci_high", "n_better", "n_worse", "wilcoxon_p", "holm_primary"]].round(4).to_string())
    print(ag.round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
