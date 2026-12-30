"""
A14 — Fruit-level checks of the downstream experiment (R1-13, R2-7, R3-5).

Needs the output of match_classification_to_daywise.py (image_scripts), which links every
classification photograph to a fruit of the daily dataset (or "unmatched": earlier collection).

(1) Composition of the three-class classification set by cultivar, class and split.
(2) Original protocol (notebook 02, SGD), test accuracy reported separately for Nattu,
    Poovan/Rasthali and unmatched test photographs.
(3) Fruit-disjoint experiment: Nattu ripening vs overripe only (no cultivar confound), photographs
    split BY FRUIT (no fruit in more than one of train/validation/test; the 15 synthetic source
    fruits always in training), repeated over 10 random fruit splits; same conditions, selection
    of K / synthetic weight / regularisation on validation (L-BFGS logistic regression), test on unseen fruits.
Set A14_WORKER=i/n to split part 2 and 3 over n processes; finished units are cached in results/A14_fruit_level/cache.

Usage: python a14_fruit_level_checks.py MATCHES_CSV
Outputs: results/A14_fruit_level/
"""
import re
import sys
import os, time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score, accuracy_score

import a5_downstream as a5
import biophen_core as bc
import paths

OUT = paths.out("A14_fruit_level")
CONDS = ["random_img2img", "state_only", "state_plus_kinetic", "real_oversample_control"]


def key(p):
    return re.sub(r"\.[a-z]+$", "", str(p).replace("/", "\\").lower())


def load_real():
    parts = []
    for name, split in [("real_train", "train"), ("real_val", "validate"), ("real_test", "test")]:
        X, y, p = a5.npz(name)
        d = pd.DataFrame({"path": p, "y": y, "split": split})
        d["key"] = d.path.map(key)
        d["ext_rank"] = d.path.str.lower().str.endswith(".heic").astype(int)  # prefer the JPEG copy
        d["row"] = np.arange(len(d))
        parts.append((d, X))
    return parts


def paired(res, cond):
    out = []
    for frac, g in res.groupby("fraction"):
        r = g[g.condition == "real_only"].set_index("seed").test_macro_f1
        a = g[g.condition == cond].set_index("seed").test_macro_f1
        c = r.index.intersection(a.index)
        d = (a[c] - r[c]).to_numpy()
        rng = np.random.default_rng(2026)
        b = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
        p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)
        out.append(dict(fraction=frac, condition=cond, n=len(d), real_only=r[c].mean(), with_aug=a[c].mean(),
                        mean_change=d.mean(), ci95_low=np.percentile(b, 2.5), ci95_high=np.percentile(b, 97.5),
                        improved=int((d > 0).sum()), wilcoxon_p=p))
    return out


def main():
    t0 = time.time()
    m = pd.read_csv(sys.argv[1])
    m["key"] = m.class_path.map(key)
    m["fruit_id"] = m.fruit_id.fillna("").astype(str)
    m["cultivar"] = m.cultivar.fillna("unmatched")
    fmap = m.drop_duplicates("key").set_index("key")[["fruit_id", "cultivar"]]

    # ---------------- (1) composition ----------------
    comp = m.groupby(["split", "class_name", "cultivar"]).agg(photos=("key", "size"), fruits=("fruit_id", "nunique")).reset_index()
    comp.to_csv(OUT / "classification_set_composition.csv", index=False)
    nat = m[m.cultivar == "nattu"]
    tr_f = set(nat[nat.split == "train"].fruit_id)
    te_f = set(nat[nat.split == "test"].fruit_id)
    overlap = dict(nattu_fruits_train=len(tr_f), nattu_fruits_test=len(te_f),
                   nattu_test_fruits_also_in_train=len(te_f & tr_f),
                   nattu_test_photos_of_train_fruits=int(nat[(nat.split == "test") & nat.fruit_id.isin(tr_f)].shape[0]),
                   nattu_test_photos=int((nat.split == "test").sum()))
    pd.Series(overlap).to_csv(OUT / "nattu_fruit_overlap_original_splits.csv")
    print("overlap:", overlap)

    topk, _, _ = a5.reproduce_topk()
    Xc, yc, pc = a5.npz("all_topk_candidates")
    p2i = {p: i for i, p in enumerate(pc)}
    src = set(topk.fruit_key)
    print("synthetic source fruits:", sorted(src))

    # ---------------- (2) original protocol, accuracy by cultivar group ----------------
    (dtr, Xtr), (dv, Xv), (dt, Xt) = load_real()
    data = (Xtr, dtr.y.to_numpy(), Xv, dv.y.to_numpy(), Xt, dt.y.to_numpy(), Xc, yc)
    grp = dt.key.map(fmap.cultivar).fillna("unmatched").replace({"poovan": "poovan_rasthali", "rasthali": "poovan_rasthali"})
    import pickle
    CK = OUT / "cache"; CK.mkdir(exist_ok=True)
    preds = {}
    WI, WN = (int(x) for x in os.environ.get("A14_WORKER", "0/1").split("/"))   # optional parallel workers
    units = [(fr_, sd) for fr_ in a5.MAIN_FRACTIONS for sd in a5.SEEDS]
    for u, (fr_, sd) in enumerate(units):    # finished (fraction, seed) units are cached so the run can resume
        f = CK / f"p2_{fr_}_{sd}.pkl"
        if not f.exists() and u % WN == WI:
            _, pr = a5.run_protocol("sgd_logistic", data, topk, p2i, [fr_], [sd], with_control=False)
            pickle.dump(pr, open(f, "wb"))
            print(f"  part 2 unit {u + 1}/{len(units)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if WN > 1 or not all((CK / f"p2_{a}_{b}.pkl").exists() for a, b in units):
        p2_done = False
    else:
        p2_done = True
        for a, b in units:
            preds.update(pickle.load(open(CK / f"p2_{a}_{b}.pkl", "rb")))
    if p2_done:
        rows = []
        yt = dt.y.to_numpy()
        for (frac, seed, cond), p in preds.items():
            for g in ["nattu", "poovan_rasthali", "unmatched"]:
                msk = (grp == g).to_numpy()
                rows.append(dict(fraction=frac, seed=seed, condition=cond, group=g, n=int(msk.sum()),
                                 accuracy=accuracy_score(yt[msk], p[msk])))
            msk = (grp != "unmatched").to_numpy()   # photographs of fruits verified to be absent from training
            rows.append(dict(fraction=frac, seed=seed, condition=cond, group="verified_fruit_disjoint_macroF1",
                             n=int(msk.sum()), accuracy=f1_score(yt[msk], p[msk], average="macro")))
        acc = pd.DataFrame(rows)
        acc.to_csv(OUT / "original_protocol_accuracy_by_cultivar_group.csv", index=False)
        s = acc.pivot_table(index=["group", "fraction"], columns="condition", values="accuracy").reset_index()
        s.to_csv(OUT / "original_protocol_accuracy_by_cultivar_group_summary.csv", index=False)
        print(s.round(4).to_string())
        v = acc[acc.group == "verified_fruit_disjoint_macroF1"].rename(columns={"accuracy": "test_macro_f1"})
        vs = pd.DataFrame([x for c in ["random_img2img", "state_only", "state_plus_kinetic"] for x in paired(v, c)])
        vs["holm"] = bc.holm(vs.wilcoxon_p)
        vs.to_csv(OUT / "original_protocol_verified_fruit_disjoint_test.csv", index=False)
        print(vs.round(4).to_string())

    # ---------------- (3) fruit-disjoint Nattu ripening vs overripe ----------------
    allr = pd.concat([d.assign(block=i) for i, (d, _) in enumerate([(dtr, Xtr), (dv, Xv), (dt, Xt)])], ignore_index=True)
    allr["fruit_id"] = allr.key.map(fmap.fruit_id)
    allr["cultivar"] = allr.key.map(fmap.cultivar)
    Xall = [Xtr, Xv, Xt]
    allr = allr[(allr.cultivar == "nattu") & allr.y.isin([1, 2])]
    allr = allr.sort_values("ext_rank").drop_duplicates("key")            # one copy per photograph
    X = np.stack([Xall[b][r] for b, r in zip(allr.block, allr.row)])
    y = allr.y.to_numpy()
    fr = allr.fruit_id.to_numpy()
    fruits = np.array(sorted(set(fr)))
    others = np.array([f for f in fruits if f not in src])
    print(f"fruit-disjoint pool: {len(y)} Nattu photos, {len(fruits)} fruits ({len(src)} source fruits kept in training)")
    tk = topk[topk.class_name.isin(["ripening", "overripe"])]
    out, info = [], []
    for rep in range(10):
        rng = np.random.default_rng(500 + rep)
        perm = rng.permutation(others)
        test_f, val_f = set(perm[:30]), set(perm[30:50])
        te, va = np.isin(fr, list(test_f)), np.isin(fr, list(val_f))
        tr = ~(te | va)
        info.append(dict(split=rep, train_fruits=len(set(fr[tr])), val_fruits=len(val_f), test_fruits=len(test_f),
                         train_photos=int(tr.sum()), val_photos=int(va.sum()), test_photos=int(te.sum()),
                         source_fruits_in_test=len(test_f & src)))
        d = (X[tr], y[tr], X[va], y[va], X[te], y[te], Xc, yc)
        rs = []
        for j, fr_ in enumerate([0.25, 0.50, 1.0]):
            f = CK / f"p3_{rep}_{fr_}.pkl"
            if not f.exists() and (3 * rep + j) % WN == WI:
                r, _ = a5.run_protocol("logreg_lbfgs", d, tk, p2i, [fr_], [rep], with_control=True)
                pickle.dump(r, open(f, "wb"))
            if f.exists():
                rs.append(pickle.load(open(f, "rb")))
        if len(rs) < 3:
            continue
        r = pd.concat(rs, ignore_index=True)
        r["split"] = rep
        out.append(r)
        print(f"  split {rep + 1}/10 done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if len(out) < 10:
        sys.exit(f"part 3: {len(out)}/10 splits complete (worker {WI}/{WN})")
    res3 = pd.concat(out, ignore_index=True)
    res3["seed"] = res3.split
    res3.to_csv(OUT / "fruit_disjoint_results.csv", index=False)
    pd.DataFrame(info).to_csv(OUT / "fruit_disjoint_splits.csv", index=False)
    summ = pd.DataFrame([x for c in CONDS for x in paired(res3, c)])
    summ["holm"] = bc.holm(summ.wilcoxon_p)
    summ.to_csv(OUT / "fruit_disjoint_summary.csv", index=False)
    print(summ.round(4).to_string())
    print(f"A14 done in {(time.time() - t0) / 60:.1f} min ->", OUT)


if __name__ == "__main__":
    main()
