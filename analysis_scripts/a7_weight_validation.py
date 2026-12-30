"""
A7 — Do the image phenotypes track a physiological measurement (fresh-weight loss)?  (R1-2, R3-2)

Weight loss since Day 1 is computed per fruit from banana_daily_weight_firmness.csv (daily weights after correction of 41 transcription errors against the handwritten records). Fruits with implausible weight
records (a day-to-day change > 30% or a gain > 5% over Day 1) are excluded and listed.
Correlations are reported overall and WITHIN DAY (day-centred values, Days 2-5), so that they are not
driven by storage time alone.
Output: results/A7_weight/
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import paths

OUT = paths.out("A7_weight")
MEAS = os.environ.get("BIOPHEN_MEASUREMENTS", str(__import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "banana_daily_weight_firmness.csv"))


def weight_loss():
    m = pd.read_csv(MEAS)
    m.columns = [c.strip() for c in m.columns]
    w = m.pivot_table(index="banana_id", columns="day", values="weight_g")
    loss = (1 - w.div(w[1], axis=0)) * 100
    bad = (w.pct_change(axis=1).abs() > 0.3).any(axis=1) | (loss < -5).any(axis=1)
    flagged = []
    for f in bad[bad].index:
        row = w.loc[f]
        flagged.append(dict(fruit_id=f, weights_g_day1_to_6=" / ".join(f"{v:g}" for v in row.values)))
    pd.DataFrame(flagged).to_csv(OUT / "implausible_weight_records.csv", index=False)
    L = loss[~bad].stack().rename("weight_loss_pct").reset_index().rename(columns={"banana_id": "fruit_id"})
    firm = m.rename(columns={"banana_id": "fruit_id"})[["fruit_id", "day", "firmness"]]
    return L, firm, flagged


def within_day(df, x, y):
    d = df[df.day > 1]
    a = d[x] - d.groupby("day")[x].transform("mean")
    b = d[y] - d.groupby("day")[y].transform("mean")
    r = spearmanr(a, b)
    return r.statistic, r.pvalue, len(d)


def main():
    L, firm, flagged = weight_loss()
    rows = []
    # Poovan: fruit-day phenotypes of the prior fruits + held-out reference values
    pv = paths.poovan_phenotypes()
    if pv is not None:
        ph = pd.read_csv(pv)
        poo = ph.groupby(["fruit_id", "day"], as_index=False)[["PGL", "PB"]].median()
        poo["cultivar"] = "poovan"
    nat = None
    # held-out Nattu experiment (157 fruits, N1 output) if available, else the in-sample Nattu run
    nv = os.environ.get("BIOPHEN_NATTU_PHENOTYPES") or paths.nattu_phenotypes()
    if nv is not None:
        ph = pd.read_csv(nv)
        nat = ph.groupby(["fruit_id", "day"], as_index=False)[["PGL", "PB"]].median()
        nat["cultivar"] = "nattu"
    for df in [poo, nat]:
        if df is None:
            continue
        d = df[df.day.between(1, 5)].merge(L, on=["fruit_id", "day"]).merge(firm, on=["fruit_id", "day"], how="left")
        cv = d.cultivar.iloc[0]
        for ch in ["PGL", "PB"]:
            ov = spearmanr(d[ch], d.weight_loss_pct)
            wd = within_day(d, ch, "weight_loss_pct")
            fr_ov = spearmanr(d[ch], d.firmness)
            fr_wd = within_day(d, ch, "firmness") if d.groupby("day").firmness.nunique().max() > 1 else (np.nan, np.nan, 0)
            rows.append(dict(cultivar=cv, phenotype=ch, n_fruits=d.fruit_id.nunique(), n_fruit_days=len(d),
                             rho_weightloss_overall=ov.statistic, p_overall=ov.pvalue,
                             rho_weightloss_within_day=wd[0], p_within_day=wd[1], n_within_day=wd[2],
                             rho_firmness_overall=fr_ov.statistic, rho_firmness_within_day=fr_wd[0],
                             p_firmness_within_day=fr_wd[1]))
        d.to_csv(OUT / f"{cv}_phenotype_weight_firmness.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "weight_firmness_validation.csv", index=False)
    # firmness informativeness per cultivar: does it vary between fruits on the same day?
    f2 = firm.copy()
    f2["cultivar"] = f2.fruit_id.str[0].map({"p": "poovan", "n": "nattu", "r": "rasthali"})
    info = f2.groupby(["cultivar", "day"]).firmness.agg(["nunique", "std"]).reset_index()
    info.to_csv(OUT / "firmness_variation_within_day.csv", index=False)
    print(res.round(4).to_string())
    print("flagged:", [f["fruit_id"] for f in flagged])


if __name__ == "__main__":
    main()
