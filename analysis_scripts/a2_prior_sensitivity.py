"""
A2 — Sensitivity of the longitudinal prior (R1-5): isotonic regression, endpoint anchoring,
trajectory model, aggregation statistic and range anchoring.

For each alternative prior the stored RAW estimator outputs of every candidate are re-calibrated,
targets/ranges rebuilt, and Random/State-only/BioPhen re-selected. Reported:
  * selection agreement with the published prior
  * within-fruit Kendall tau between BioPhen scores (published vs alternative prior)
  * metrics of the re-selected sets evaluated under the PUBLISHED prior and under their OWN prior
  * BioPhen vs State-only kinetic / monotonic differences under each prior
Outputs: results/A2_prior/
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import kendalltau
from sklearn.isotonic import IsotonicRegression

import biophen_core as bc
import paths

OUT = paths.out("A2_prior")
S = np.array([0, .25, .5, .75, 1.0])


def anchored_logistic(s, rate, mid):
    s = np.asarray(s, float)
    sig = expit(rate * (s - mid))
    s0, s1 = expit(rate * (0 - mid)), expit(rate * (1 - mid))
    return np.clip((sig - s0) / max(s1 - s0, 1e-8), 0, 1)


def fit_logistic(y):
    r = least_squares(lambda p: anchored_logistic(S, p[0], p[1]) - y, x0=[5.0, .5],
                      bounds=([.5, .05], [25, .95]), loss="soft_l1", f_scale=.04, max_nfev=20000)
    return anchored_logistic(S, *r.x), dict(rate=r.x[0], midpoint=r.x[1])


VARIANTS = {
    "published (isotonic + anchored logistic)": dict(iso=True, model="logistic", agg="median", anchor_ranges=True),
    "no isotonic (raw medians + anchored logistic)": dict(iso=False, model="logistic", agg="median", anchor_ranges=True),
    "isotonic + piecewise-linear (no parametric fit)": dict(iso=True, model="piecewise", agg="median", anchor_ranges=True),
    "no isotonic + piecewise-linear (empirical medians)": dict(iso=False, model="piecewise", agg="median", anchor_ranges=True),
    "linear trajectory (constant rate)": dict(iso=True, model="linear", agg="median", anchor_ranges=True),
    "mean aggregation (instead of median)": dict(iso=True, model="logistic", agg="mean", anchor_ranges=True),
    "ranges not endpoint-anchored": dict(iso=True, model="logistic", agg="median", anchor_ranges=False),
}


def build_prior(ph: pd.DataFrame, iso, model, agg, anchor_ranges):
    fd = ph.groupby(["fruit_id", "day"], as_index=False).agg(PGL=("PGL", agg), PB=("PB", agg))
    ds = fd.groupby("day").agg(PGL=("PGL", agg), PB=("PB", agg)).reindex(bc.DAYS)
    stage = {"day": bc.DAYS}
    calib = {}
    params = {}
    for ch in bc.CH:
        raw = ds[ch].to_numpy(float)
        mono = IsotonicRegression(increasing=True).fit_transform(S, raw) if iso else raw
        lo, hi = float(mono[0]), float(mono[-1])
        calib[ch] = (lo, hi)
        norm = np.clip((mono - lo) / max(hi - lo, 1e-8), 0, 1) if iso else (mono - lo) / max(hi - lo, 1e-8)
        norm[0], norm[-1] = 0.0, 1.0
        if model == "logistic":
            target, p = fit_logistic(norm)
            params[ch] = p
        elif model == "piecewise":
            target = norm
        else:
            target = S.copy()
        stage[f"target_{ch}"] = target
    stage = pd.DataFrame(stage)
    for ch in bc.CH:
        lo, hi = calib[ch]
        fd[f"{ch}_cal"] = np.clip((fd[ch] - lo) / max(hi - lo, 1e-8), 0, 1)
    rng = fd.groupby("day").agg(**{f"{ch}_low": (f"{ch}_cal", lambda x: np.quantile(x, .25)) for ch in bc.CH},
                                **{f"{ch}_high": (f"{ch}_cal", lambda x: np.quantile(x, .75)) for ch in bc.CH}
                                ).reindex(bc.DAYS).reset_index()
    if anchor_ranges:
        rng.loc[rng.day == 1, ["PGL_low", "PB_low"]] = 0.0
        rng.loc[rng.day == 5, ["PGL_high", "PB_high"]] = 1.0
    stage = stage.merge(rng, on="day")
    return stage, calib, params


def recalibrate(cand, calib):
    c = cand.copy()
    for ch in bc.CH:
        lo, hi = calib[ch]
        c[f"pred_{ch}"] = np.clip((c[f"raw_pred_{ch}"] - lo) / max(hi - lo, 1e-8), 0, 1)
    return c


def run(cultivar):
    if cultivar == "nattu":
        php = paths.nattu_phenotypes()
        cand = bc.load_candidates(paths.nattu_candidates())
        conv = bc.NATTU
        if php is None:
            print("nattu: Run-6 phenotype table missing; skipped")
            return None
        ph = pd.read_csv(php)
        ph = ph[(ph.split == "train") & ph.day.isin(bc.DAYS)]
    else:
        php = paths.poovan_phenotypes()
        cand = bc.load_candidates(paths.poovan_candidates())
        conv = bc.POOVAN
        if php is None:
            print("poovan: phenotype cache missing; skipped")
            return None
        ph = pd.read_csv(php)
        ph = ph[ph.role.isin(["prior_train", "prior_val"]) & ph.day.isin(bc.DAYS)]
    ph = ph.copy()
    ph["fruit_id"] = ph.fruit_id.astype(str)
    ph["day"] = ph.day.astype(int)

    # sanity: published prior must reproduce stored calibrated predictions and targets
    pub_stage, pub_cal, pub_par = build_prior(ph, **VARIANTS["published (isotonic + anchored logistic)"])
    rec = recalibrate(cand, pub_cal)
    sanity = dict(cultivar=cultivar,
                  max_abs_diff_pred_PGL=float(np.nanmax(np.abs(rec.pred_PGL - cand.pred_PGL))),
                  max_abs_diff_pred_PB=float(np.nanmax(np.abs(rec.pred_PB - cand.pred_PB))),
                  max_abs_diff_targets=float(np.max(np.abs(
                      pub_stage[["target_PGL", "target_PB"]].to_numpy()
                      - bc.stage_tables_from_candidates(cand)[["target_PGL", "target_PB"]].to_numpy()))),
                  fitted_params=str(pub_par))
    pub_seq = bc.sequence_metrics(cand, conv)  # stored predictions + stored targets
    fruits = bc.eligible_fruits(pub_seq)
    pub_seq = pub_seq[pub_seq.fruit_id.isin(fruits)]
    pub_sel = bc.select_all(cand, conv, ["State-only", "BioPhen"], seq=pub_seq)
    pub_scores = pub_seq.assign(score=bc.objective(pub_seq, bc.METHOD_TERMS["BioPhen"]))

    rows, targets = [], []
    for name, cfg in VARIANTS.items():
        stage, cal, _ = build_prior(ph, **cfg)
        targets.append(stage.assign(variant=name))
        c2 = recalibrate(cand, cal)
        seq2 = bc.sequence_metrics(c2, conv, stage)
        seq2 = seq2[seq2.fruit_id.isin(fruits)]
        sel2 = bc.select_all(c2, conv, ["State-only", "BioPhen"], seq=seq2)
        sc2 = seq2.assign(score=bc.objective(seq2, bc.METHOD_TERMS["BioPhen"]))
        taus = []
        for f in fruits:
            a = pub_scores[pub_scores.fruit_id == f].sort_values("sequence_index")
            b = sc2[sc2.fruit_id == f].sort_values("sequence_index")
            ok = (a.valid_sequence.to_numpy() == 1) & (b.valid_sequence.to_numpy() == 1)
            if ok.sum() >= 3:
                taus.append(kendalltau(a.score.to_numpy()[ok], b.score.to_numpy()[ok]).statistic)
        for m in ["State-only", "BioPhen"]:
            keys = sel2[m][["fruit_id", "sequence_index"]]
            agree = len(keys.merge(pub_sel[m][["fruit_id", "sequence_index"]])) / len(fruits)
            under_pub = pub_seq.merge(keys, on=["fruit_id", "sequence_index"])
            r = dict(cultivar=cultivar, variant=name, method=m, selection_agreement=agree,
                     median_kendall_tau_biophen_scores=float(np.nanmedian(taus)) if taus else np.nan)
            for col, lab in bc.REPORT_METRICS:
                r[f"{lab} (published prior)"] = under_pub[col].mean()
                r[f"{lab} (own prior)"] = sel2[m][col].mean()
            rows.append(r)
        # BioPhen vs State-only under the alternative prior (own-prior evaluation)
        st = bc.compare_methods(sel2, "BioPhen", baselines=["State-only"], label=name)
        st["cultivar"] = cultivar
        rows_stats.append(st)
    pd.concat(targets).to_csv(OUT / f"{cultivar}_alternative_prior_targets.csv", index=False)
    return pd.DataFrame(rows), sanity


rows_stats = []


def main():
    res, san = [], []
    for cv in ["nattu", "poovan"]:
        r = run(cv)
        if r is not None:
            res.append(r[0])
            san.append(r[1])
    if res:
        pd.concat(res).to_csv(OUT / "prior_sensitivity_summary.csv", index=False)
        pd.DataFrame(san).to_csv(OUT / "prior_reproduction_sanity.csv", index=False)
        pd.concat(rows_stats).to_csv(OUT / "prior_sensitivity_biophen_vs_state.csv", index=False)
        print(pd.DataFrame(san).T)
    print("A2 done ->", OUT)


if __name__ == "__main__":
    main()
