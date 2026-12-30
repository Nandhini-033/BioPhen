"""A15: day-labelled, fruit-disjoint downstream test (all three cultivars).

Labels come from storage day, not from visual inspection:
    early = Day 1-2, middle = Day 3-4, late = Day 5-6.
Real photographs: ambient daily collection (Nattu 159, Poovan 121, Rasthali 14 fruits).
Synthetic images: one selected five-image sequence per held-out fruit
(31 Nattu + 24 Poovan fruits never used to train the learned estimator), target days 1-5.
Selections compared: Random-valid, BioPhen (colour pipeline), BioPhen (learned estimator).

Up to four photographs per fruit and day are used. Splits are at fruit level and repeated (10 random splits, stratified by cultivar). The 55
synthetic-source fruits are never placed in validation or test. Training subsets are drawn as a
fraction of the training fruits. Classifier and validation-based tuning follow A5 (L2-regularised logistic regression,
alpha in {1e-4, 1e-3}, synthetic weight in {0.15, 0.25, 0.35, 0.5}); a coverage-matched control
adds the same number of re-sampled real images as the colour-pipeline BioPhen configuration.

usage: python a15_daywise_downstream.py <daywise_features_dir> <A9_clean_heldout_dir>
Environment: A15_WORKER=i/n to split work over n processes; finished units are cached.
"""
import os, sys, time, pickle
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
import biophen_core as bc
import paths

FEAT, A9 = Path(sys.argv[1]), Path(sys.argv[2])
OUT = paths.RESULTS / "A15_daywise_downstream"
CK = OUT / "cache"; CK.mkdir(parents=True, exist_ok=True)
DAY2CLS = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2}
FRACTIONS = [0.05, 0.10, 0.25, 1.00]
N_SPLITS = 10
ALPHAS = [1e-4, 1e-3]
WEIGHTS = [0.15, 0.25, 0.35, 0.5]
SELECTIONS = {"random_valid": "selected_estimator_Random-valid",
              "biophen_colour": "selected_classical_BioPhen",
              "biophen_estimator": "selected_estimator_BioPhen"}
MAX_VIEWS = 4
CULT = ["nattu", "poovan", "rasthali"]


def load():
    z = np.load(FEAT / "daywise_real.npz", allow_pickle=True)
    rm = pd.read_csv(FEAT / "daywise_real_meta.csv")
    assert (rm.path.to_numpy() == z["paths"]).all()
    rm["y"] = rm.day.map(DAY2CLS)
    # up to MAX_VIEWS photographs per fruit and day (limits near-duplicate views; fixed seed)
    keep = (rm.reset_index().groupby(["fruit_id", "day"], group_keys=False)
              .apply(lambda g: g.sample(min(len(g), MAX_VIEWS), random_state=0))["index"].sort_values().to_numpy())
    zc = np.load(FEAT / "daywise_candidates.npz", allow_pickle=True)
    cm = pd.read_csv(FEAT / "daywise_candidates_meta.csv")
    assert (cm.generated_path.to_numpy() == zc["paths"]).all()
    cm["y"] = cm.target_day.map(DAY2CLS)
    sel = {}
    for name, stem in SELECTIONS.items():
        s = pd.concat([pd.read_csv(A9 / f"{c}_{stem}.csv") for c in ["nattu", "poovan"]])
        idx = cm.reset_index().merge(s[["fruit_id", "sequence_index"]], on=["fruit_id", "sequence_index"])["index"].to_numpy()
        sel[name] = np.sort(idx)
    return z["X"][keep].astype(np.float32), rm.iloc[keep].reset_index(drop=True), zc["X"].astype(np.float32), cm, sel


def make_split(rm, src, rep):
    rng = np.random.default_rng(1000 + rep)
    te, va = set(), set()
    for c in CULT:
        f = np.array(sorted(set(rm.fruit_id[rm.cultivar == c]) - src))
        n = len(set(rm.fruit_id[rm.cultivar == c]))
        f = rng.permutation(f)
        nt, nv = max(2, round(0.25 * n)), max(2, round(0.15 * n))
        te |= set(f[:nt]); va |= set(f[nt:nt + nv])
    tr = sorted(set(rm.fruit_id) - te - va)
    return tr, sorted(va), sorted(te)


def subset_train(rm, tr, frac, rep):
    if frac >= 1:
        return list(tr)
    rng = np.random.default_rng(2000 + rep + int(frac * 1000))
    out = []
    for c in CULT:                                   # keep the cultivar mix of the training pool
        f = [x for x in tr if rm.cultivar[rm.fruit_id == x].iloc[0] == c]
        out += list(rng.choice(f, size=max(1, round(frac * len(f))), replace=False))
    return out


def cw(y):
    cl, n = np.unique(y, return_counts=True)
    w = {c: len(y) / (len(cl) * k) for c, k in zip(cl, n)}
    return np.array([w[v] for v in y])


def fit(X, y, w, a):
    sc = StandardScaler().fit(X)
    # same L2-regularised log-loss objective as the A5 SGD classifier (alpha), solved exactly with L-BFGS:
    # SGD minimises mean(w*loss) + alpha/2*||b||^2, i.e. C = 1 / (alpha * n)
    clf = LogisticRegression(C=1.0 / (a * len(y)), max_iter=2000)
    clf.fit(sc.transform(X), y, sample_weight=w)
    return sc, clf


def run_unit(X, rm, Xc, cm, sel, rep, frac):
    src = set(cm.fruit_id)
    tr, va, te = make_split(rm, src, rep)
    trs = subset_train(rm, tr, frac, rep)
    itr = np.where(rm.fruit_id.isin(trs))[0]
    iva = np.where(rm.fruit_id.isin(va))[0]
    ite = np.where(rm.fruit_id.isin(te))[0]
    Xr, yr = X[itr], rm.y.to_numpy()[itr]
    Xv, yv = X[iva], rm.y.to_numpy()[iva]
    Xt, yt = X[ite], rm.y.to_numpy()[ite]
    best = {}
    configs = [("real_only", None, 1.0)] + [(m, sel[m], w) for m in SELECTIONS for w in WEIGHTS]
    for meth, si, w in configs:
        if si is None:
            Xf, yf, ow = Xr, yr, np.ones(len(yr))
        else:
            Xf, yf = np.concatenate([Xr, Xc[si]]), np.concatenate([yr, cm.y.to_numpy()[si]])
            ow = np.concatenate([np.ones(len(yr)), np.full(len(si), w)])
        for a in ALPHAS:
            sc, clf = fit(Xf, yf, cw(yf) * ow, a)
            vf = f1_score(yv, clf.predict(sc.transform(Xv)), average="macro")
            if meth not in best or vf > best[meth]["vf1"]:
                best[meth] = dict(vf1=vf, w=w, a=a, sc=sc, clf=clf, ys=yf[len(yr):])
    b = best["biophen_colour"]                       # coverage-matched real re-sampling control
    rng = np.random.default_rng(rep + 7)
    extra = np.concatenate([rng.choice(np.where(yr == c)[0], size=int((b["ys"] == c).sum()), replace=True)
                            for c in np.unique(b["ys"])]).astype(int)
    Xf, yf = np.concatenate([Xr, Xr[extra]]), np.concatenate([yr, yr[extra]])
    ow = np.concatenate([np.ones(len(yr)), np.full(len(extra), b["w"])])
    sc, clf = fit(Xf, yf, cw(yf) * ow, b["a"])
    best["real_resample_control"] = dict(vf1=np.nan, w=b["w"], a=b["a"], sc=sc, clf=clf)
    rows = []
    cult_t = rm.cultivar.to_numpy()[ite]
    for meth, bb in best.items():
        p = bb["clf"].predict(bb["sc"].transform(Xt))
        r = dict(split=rep, fraction=frac, condition=meth, val_macro_f1=bb["vf1"], syn_weight=bb["w"], alpha=bb["a"],
                 train_fruits=len(trs), train_photos=len(itr), test_fruits=len(te), test_photos=len(ite),
                 test_macro_f1=f1_score(yt, p, average="macro"), test_accuracy=accuracy_score(yt, p))
        for c in CULT:
            m = cult_t == c
            r[f"f1_{c}"] = f1_score(yt[m], p[m], average="macro")
        rows.append(r)
    return pd.DataFrame(rows)


def paired(res, cond, ref, metric="test_macro_f1"):
    out = []
    for frac, g in res.groupby("fraction"):
        a = g[g.condition == cond].set_index("split")[metric]
        r = g[g.condition == ref].set_index("split")[metric]
        d = (a - r.reindex(a.index)).to_numpy()
        rng = np.random.default_rng(0)
        bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)
        out.append(dict(fraction=frac, comparison=f"{cond} - {ref}", metric=metric, n=len(d),
                        mean_cond=a.mean(), mean_ref=r.mean(), mean_change=d.mean(),
                        ci95_low=np.percentile(bs, 2.5), ci95_high=np.percentile(bs, 97.5),
                        improved=int((d > 0).sum()), wilcoxon_p=p))
    return out


def main():
    t0 = time.time()
    X, rm, Xc, cm, sel = load()
    print({k: len(v) for k, v in sel.items()}, "synthetic images per selection")
    WI, WN = (int(x) for x in os.environ.get("A15_WORKER", "0/1").split("/"))   # "0/0" = claim mode
    units = [(r, f) for r in range(N_SPLITS) for f in FRACTIONS]
    order = list(enumerate(units))[::-1] if WN == 0 else list(enumerate(units))
    for u, (rep, frac) in order:
        f = CK / f"u_{rep}_{frac}.pkl"
        lock = f.with_suffix(".lock")
        if WN == 0:                                   # claim mode: any free unit, lock files prevent duplicates
            if f.exists() or lock.exists():
                continue
            lock.touch()
        elif f.exists() or u % WN != WI:
            continue
        if True:
            pickle.dump(run_unit(X, rm, Xc, cm, sel, rep, frac), open(f, "wb"))
            print(f"unit {u + 1}/{len(units)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    done = [CK / f"u_{r}_{f}.pkl" for r, f in units]
    if not all(p.exists() for p in done):
        sys.exit(f"{sum(p.exists() for p in done)}/{len(units)} units complete")
    res = pd.concat([pickle.load(open(p, "rb")) for p in done], ignore_index=True)
    res.to_csv(OUT / "daywise_results.csv", index=False)
    tr, va, te = make_split(rm, set(cm.fruit_id), 0)
    info = rm.assign(part=np.select([rm.fruit_id.isin(te), rm.fruit_id.isin(va)], ["test", "val"], "train"))
    info.groupby(["part", "cultivar"]).agg(fruits=("fruit_id", "nunique"), photos=("path", "size")).to_csv(OUT / "split0_composition.csv")
    mean = res.groupby(["fraction", "condition"])[["test_macro_f1", "test_accuracy", "f1_nattu", "f1_poovan", "f1_rasthali"]].mean()
    mean.to_csv(OUT / "daywise_mean_by_condition.csv")
    print(mean.round(4).to_string())
    comps = [("random_valid", "real_only"), ("biophen_colour", "real_only"), ("biophen_estimator", "real_only"),
             ("biophen_colour", "random_valid"), ("biophen_estimator", "random_valid"),
             ("biophen_colour", "real_resample_control")]
    summ = pd.DataFrame([x for c, r in comps for x in paired(res, c, r)])
    summ["holm"] = bc.holm(summ.wilcoxon_p)
    summ.to_csv(OUT / "daywise_paired_tests.csv", index=False)
    print(summ.round(4).to_string())
    print(f"A15 done in {(time.time() - t0) / 60:.1f} min ->", OUT)


if __name__ == "__main__":
    main()
