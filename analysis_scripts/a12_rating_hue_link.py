"""A12: link blinded ratings to measured hue change (Sec. 4.1, 'Blinded rating').

For every rated strip, computes the CIELab hue angle per day from the independent
colour measurements (L1 output), then the Day1-Day5 hue drop, and correlates the
strip-mean ratings with it (Spearman). Real strips use the real source photographs;
generated strips use the sequence selected by each method (A1 selection files).

Usage:
    python a12_rating_hue_link.py RATING_DIR INDEPENDENT_CSV SELECTION_DIR
      RATING_DIR       folder with rating_sheet_rater*.xlsx and KEY_do_not_send.csv
      INDEPENDENT_CSV  L1 output for the cultivar (e.g. poovan_independent.csv)
      SELECTION_DIR    folder with poovan_selected_<method>.csv (A1 output)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from a6_expert_ratings import load  # noqa: E402

METHODS = ["BioPhen", "State-only", "Random-valid", "Visual-only"]
ITEMS = ["realism", "progression", "mismatched_days", "artefact_score", "browning", "judged_real"]


def strip_hue(key, ind, sel):
    rows = []
    for _, k in key.iterrows():
        g = ind[ind.fruit_id == k.fruit_id]
        if k.condition == "Real":
            g = g[g.kind == "source"].drop_duplicates(["target_day"])
        else:
            seq = int(sel[k.condition][k.fruit_id])
            g = g[(g.kind == "generated") & (g.sequence_index == seq)]
        h = g.groupby("target_day").hue_angle.mean().sort_index()
        if len(h) < 5:
            rows.append((k.code, np.nan, np.nan))
            continue
        rows.append((k.code, h.values[0] - h.values[-1], 1 - spearmanr(h.index, -h.values).statistic))
    return pd.DataFrame(rows, columns=["code", "hue_drop", "order_err"]).set_index("code")


def main(rating_dir, ind_csv, sel_dir, cultivar="poovan"):
    ratings = load(cultivar, Path(rating_dir))
    key = pd.read_csv(Path(rating_dir) / "KEY_do_not_send.csv")
    ind = pd.read_csv(ind_csv)
    ind["fruit_id"] = ind.fruit_id.astype(str)
    sel = {m: pd.read_csv(Path(sel_dir) / f"{cultivar}_selected_{m}.csv").set_index("fruit_id").sequence_index
           for m in METHODS}
    s = ratings.groupby("code")[ITEMS].mean().join(strip_hue(key, ind, sel))
    out = []
    for item in ["progression", "mismatched_days", "realism", "browning"]:
        for m in ["hue_drop", "order_err"]:
            c = spearmanr(s[item], s[m], nan_policy="omit")
            out.append({"rating": item, "hue_measure": m, "spearman_rho": c.statistic, "p": c.pvalue})
    res = pd.DataFrame(out)
    print(res.round(3).to_string(index=False))
    res.to_csv(Path(rating_dir) / "rating_vs_hue.csv", index=False)
    s.to_csv(Path(rating_dir) / "strip_ratings_with_hue.csv")


if __name__ == "__main__":
    main(*sys.argv[1:4])
