"""
A8 - Diagnostic: does sequence-level selection help when candidates are scored with the
reference colour pipeline (L1) instead of the EfficientNet estimator?

Selection uses the calibrated classical PGL/PB of every candidate. Evaluation uses CIELab hue
measured on the same images relative to each fruit's own real source photographs (a different
colour quantity), plus the classical metrics themselves (circular, reported for reference).
Random-valid is reported as the expectation over all valid candidate sets of each fruit.
"""
import numpy as np
import pandas as pd

import biophen_core as bc
import paths
from a4_independent_evaluation import INP, prior, hue_metrics

OUT = paths.out("A8_classical_selection")
METHODS = ["State-only", "State+Kinetic", "BioPhen"]


def hue_table(c, src_h, src_d, keys):
    rows = []
    for _, k in keys.iterrows():
        g = c[(c.fruit_id == k.fruit_id) & (c.sequence_index == k.sequence_index)]
        if g.hue_angle.isna().any() or k.fruit_id not in src_h.index.get_level_values(0):
            continue
        s = src_h.loc[k.fruit_id].copy()
        s.attrs["dark"] = src_d.loc[k.fruit_id]
        rows.append(dict(fruit_id=k.fruit_id, sequence_index=k.sequence_index, **hue_metrics(g, s)))
    return pd.DataFrame(rows)


def run(cultivar):
    ind = pd.read_csv(INP / f"{cultivar}_independent.csv")
    ind["fruit_id"] = ind.fruit_id.astype(str)
    conv = bc.NATTU if cultivar == "nattu" else bc.POOVAN
    cand = bc.load_candidates(paths.nattu_candidates() if cultivar == "nattu" else paths.poovan_candidates())
    stage, cal, _ = prior(cultivar)
    gen = ind[ind.kind == "generated"].drop(columns=["kind"])
    c = cand.merge(gen[["fruit_id", "sequence_index", "target_day", "indep_PGL", "indep_PB", "hue_angle",
                        "dark_fraction"]], on=["fruit_id", "sequence_index", "target_day"], how="left")
    for ch in bc.CH:
        lo, hi = cal[ch]
        c[f"indep_cal_{ch}"] = np.clip((c[f"indep_{ch}"] - lo) / (hi - lo), 0, 1)
    seq_cls = bc.sequence_metrics(c, conv, stage, pred_cols=("indep_cal_PGL", "indep_cal_PB"))
    seq_est = bc.sequence_metrics(c, conv, stage)
    fruits = sorted(set(bc.eligible_fruits(seq_cls)) & set(bc.eligible_fruits(seq_est)))
    src = ind[ind.kind == "source"]
    src_h = src.set_index(["fruit_id", "target_day"]).hue_angle
    src_d = src.set_index(["fruit_id", "target_day"]).dark_fraction

    # every valid candidate set, with hue metrics (for Random-valid expectation)
    allk = seq_cls[seq_cls.fruit_id.isin(fruits) & (seq_cls.valid_sequence == 1)][["fruit_id", "sequence_index"]]
    hue_all = hue_table(c, src_h, src_d, allk)
    cls_all = seq_cls.merge(hue_all, on=["fruit_id", "sequence_index"])
    metrics = ["interval_kinetic_error", "point_state_error", "monotonic_violation_rate",
               "hue_trajectory_error", "hue_sameday_error", "hue_reversal_rate"]
    metrics = [m for m in metrics if m in cls_all]
    res = {"Random-valid (expectation)": cls_all.groupby("fruit_id")[metrics].mean()}
    for scorer, seq in [("classical", seq_cls), ("estimator", seq_est)]:
        s = seq[seq.fruit_id.isin(fruits)].copy()
        for m in METHODS:
            pick = bc.select_min(s, bc.objective(s, bc.METHOD_TERMS[m]))[["fruit_id", "sequence_index"]]
            res[f"{m} [{scorer} scorer]"] = cls_all.merge(pick, on=["fruit_id", "sequence_index"]).set_index("fruit_id")[metrics]
    summ = pd.DataFrame({k: v.mean() for k, v in res.items()}).T
    summ.insert(0, "n_fruits", [len(v) for v in res.values()])
    st = []
    for scorer in ["classical", "estimator"]:
        ref = res[f"BioPhen [{scorer} scorer]"]
        for b in ["Random-valid (expectation)", f"State-only [{scorer} scorer]"]:
            base = res[b]
            com = ref.index.intersection(base.index)
            for col in ["hue_trajectory_error", "hue_sameday_error", "interval_kinetic_error"]:
                st.append(dict(cultivar=cultivar, scorer=scorer, comparison=f"BioPhen vs {b}", metric=col,
                               **bc.paired_stats(base.loc[com, col], ref.loc[com, col])))
    summ.to_csv(OUT / f"{cultivar}_summary.csv")
    st = pd.DataFrame(st)
    st.to_csv(OUT / f"{cultivar}_paired.csv", index=False)
    print(f"\n=== {cultivar} ({len(fruits)} fruits) ===")
    print(summ.round(4).to_string())
    print(st[["scorer", "comparison", "metric", "baseline_mean", "proposed_mean", "rel_change_pct",
              "rel_ci_low", "rel_ci_high", "n_better", "n_worse", "wilcoxon_p"]].round(4).to_string())


if __name__ == "__main__":
    for cv in ["nattu", "poovan"]:
        run(cv)
