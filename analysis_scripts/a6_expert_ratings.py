"""
A6 — Analysis of the blinded expert ratings collected with local_gpu/L3_build_expert_rating_kit.py.
Inputs: results/expert/<cultivar>/KEY_do_not_send.csv and rating_sheet_rater*.xlsx (filled in)
Reports per condition means, Friedman test across conditions (blocked by fruit, rater-averaged),
paired BioPhen-vs-baseline Wilcoxon with Holm correction, inter-rater agreement (ICC(2,k), Kendall's W),
and the rate at which raters judged generated strips to be real.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

import biophen_core as bc
import paths

OUT = paths.out("A6_expert")
Q = {"Q1": "realism", "Q2": "progression", "Q3": "mismatched_days", "Q4": "artefacts", "Q5": "browning",
     "Q6": "judged"}


def load(cultivar, d=None):
    d = Path(d) if d is not None else paths.RESULTS / "expert" / cultivar
    key = pd.read_csv(d / "KEY_do_not_send.csv")
    frames = []
    for f in sorted(d.glob("rating_sheet_rater*.xlsx")):
        x = pd.read_excel(f, header=1)
        x.columns = ["code"] + [Q[c.split()[0]] for c in x.columns[1:7]] + ["comments"]
        x["rater"] = f.stem.split("rater")[-1]
        frames.append(x)
    r = pd.concat(frames).merge(key, on="code")
    for c in ["artefacts", "judged"]:
        r[c] = r[c].astype(str).str.strip().str.lower()
    r["artefact_score"] = r.artefacts.map({"none": 0, "minor": 1, "major": 2})
    for c in ["realism", "progression", "mismatched_days", "browning"]:
        r[c] = pd.to_numeric(r[c], errors="coerce")
    r["judged_real"] = (r.judged == "real").astype(float)
    # optional raters.csv (columns: rater, group) e.g. 1,agriculture / 3,biotechnology
    g = d / "raters.csv"
    r["group"] = "all"
    if g.exists():
        grp = pd.read_csv(g, dtype=str).set_index("rater").group
        r["group"] = r.rater.astype(str).map(grp).fillna("unknown")
    return r


def icc2k(mat):
    """ICC(2,k): two-way random, average of k raters. mat: targets x raters."""
    mat = mat.dropna().to_numpy(float)
    n, k = mat.shape
    gm = mat.mean()
    msr = k * ((mat.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((mat.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((mat - mat.mean(1, keepdims=True) - mat.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (msc - mse) / n)


def main(cultivar, subset=None):
    r = load(cultivar)
    tag = cultivar
    if subset:
        r = r[r.group == subset]
        tag = f"{cultivar}_{subset}"
        print(f"\n=== {cultivar}: {subset} raters only ({r.rater.nunique()} raters) ===")
    items = ["realism", "progression", "mismatched_days", "artefact_score", "browning", "judged_real"]
    summ = r.groupby("condition")[items].mean().reset_index()
    summ.to_csv(OUT / f"{tag}_condition_means.csv", index=False)
    agg = r.groupby(["fruit_id", "condition"])[items].mean().reset_index()
    rows = []
    for it in items[:-1]:
        piv = agg.pivot(index="fruit_id", columns="condition", values=it).dropna()
        fr = friedmanchisquare(*[piv[c] for c in piv.columns])
        icc = icc2k(r.pivot_table(index="code", columns="rater", values=it))
        for b in ["Real", "Random-valid", "Visual-only", "State-only"]:
            if b in piv:
                s = bc.paired_stats(piv[b], piv["BioPhen"])
                rows.append(dict(item=it, comparison=f"BioPhen vs {b}", friedman_p=fr.pvalue, icc2k=icc, **s))
    st = pd.DataFrame(rows)
    st["holm"] = bc.holm(st.wilcoxon_p)
    st.to_csv(OUT / f"{tag}_paired_tests.csv", index=False)
    print(summ.round(3).to_string())
    print(st[["item", "comparison", "baseline_mean", "proposed_mean", "wilcoxon_p", "holm", "icc2k"]].round(4).to_string())


if __name__ == "__main__":
    for cv in (sys.argv[1:] or ["poovan", "nattu"]):
        if (paths.RESULTS / "expert" / cv).exists():
            main(cv)
            if (paths.RESULTS / "expert" / cv / "raters.csv").exists():
                for grp in ["agriculture", "biotechnology"]:
                    main(cv, grp)
