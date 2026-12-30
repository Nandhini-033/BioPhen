"""
A5 — Downstream classification analyses on the CACHED EfficientNet-B0 features.

Re-runs notebook 02 (cells 2 and 4) exactly, but this time keeps the test predictions, and adds:
  R1-11        class-wise precision / recall / F1 and confusion matrices
  R1-12, R3-6  class-coverage analysis: per-class change, predicted-class shift, and a
               coverage-matched REAL-oversampling control (same classes, same count, same weight)
  R2-8         additional classifiers on the same features (logistic regression, linear SVM,
               RBF-SVM, k-NN), each validation-tuned in the same way
  R1-13, R2-7, R3-5  leakage sensitivity: test images stratified by their maximum cosine
               similarity to the real training pool; gain re-estimated on the least-similar test images
  R1-14        unique source fruits / source images per synthetic set and feature diversity (Vendi score)

Usage:  python a5_downstream.py [--quick]      (--quick: fewer seeds, for testing)
Outputs: results/A5_downstream/
"""
import re
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, accuracy_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

import biophen_core as bc
import paths

QUICK = "--quick" in sys.argv
BACKBONE_ONLY = "--backbone-only" in sys.argv
CACHE = sys.argv[sys.argv.index("--cache") + 1] if "--cache" in sys.argv else "cache"
DEDUP = "--dedup" in sys.argv   # drop second copies of the same photo (HEIC/JPEG + JPG with one name)
OUT = paths.out(("A5_downstream" if CACHE == "cache" else f"A5_downstream_{CACHE}") + ("_dedup" if DEDUP else ""))
CLASSES = ["green", "ripening", "overripe"]
C2I = {c: i for i, c in enumerate(CLASSES)}
MAIN_FRACTIONS = [0.10, 0.25, 0.50, 0.75]
SUPP_FRACTIONS = [0.15, 0.35]
FRACTIONS = sorted(MAIN_FRACTIONS + SUPP_FRACTIONS)
SEEDS = [42, 52, 62, 72, 82, 92, 102, 112, 122, 132]
K_VALUES = [1, 2, 3]
SYNTH_WEIGHTS = [0.15, 0.25, 0.35, 0.50]
ALPHAS = [1e-4, 1e-3]
MIN_SYNTH_PER_CLASS = 10
METHODS = ["random_img2img", "state_only", "state_plus_kinetic"]
LABEL = {"real_only": "Real only", "random_img2img": "Real + Random img2img",
         "state_only": "Real + State-only", "state_plus_kinetic": "Real + BioPhen",
         "real_oversample_control": "Real + matched real oversampling (control)"}
if QUICK:
    SEEDS, FRACTIONS = SEEDS[:3], [0.10, 0.25]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def npz(name):
    z = np.load(paths.DOWN_DIR / CACHE / f"{name}.npz", allow_pickle=True)
    X, y, p = z["X"].astype(np.float32), z["y"].astype(int), z["paths"].astype(str)
    if DEDUP and name.startswith("real_"):
        key = pd.Series(p).str.replace(r"\.[A-Za-z]+$", "", regex=True).str.lower()
        keep = ~key.duplicated().to_numpy()
        print(f"{name}: {len(p)} files -> {keep.sum()} unique photos")
        X, y, p = X[keep], y[keep], p[keep]
    return X, y, p


def norm_fruit(x):
    m = re.search(r"n0*(\d+)", str(x).lower())
    return f"n{int(m.group(1)):03d}" if m else None


def robust_z(s):
    s = pd.to_numeric(s, errors="coerce")
    med = s.median()
    mad = (s - med).abs().median()
    return ((s - med) / max(float(mad) * 1.4826, 1e-8)).clip(-3, 3)


def reproduce_topk():
    """Notebook 02 cell 1-2. Uses the saved top-K table when present."""
    saved = paths.DOWN_DIR / "reports" / "run10b_topk_selected_candidates.csv"
    cand = bc.load_candidates(paths.nattu_candidates())
    mp = paths.first_existing(paths.MAPPING_CSV,
                              paths.MAPPING_CSV.parent / "run10b_random_img2img_lab_complete_case_synthetic.csv",
                              paths.MAPPING_CSV.parent / "run10b_random_img2img_balanced_synthetic.csv")
    if mp is None:
        raise FileNotFoundError("no fruit-day -> class mapping file found")
    m = pd.read_csv(mp)
    fcol = next(c for c in m.columns if c.lower() in ["fruit_id", "fruit_id_normalised", "fruit_id_normalized", "fruit_key"])
    dcol = next(c for c in m.columns if c.lower() in ["day", "source_day", "target_day", "day_key"])
    ccol = next(c for c in m.columns if c.lower() in ["class_name", "mapped_class", "class"])
    scol = next((c for c in m.columns if c.lower() in ["split", "mapped_split", "class_split"]), None)
    m["fruit_key"] = m[fcol].map(norm_fruit)
    m["day_key"] = pd.to_numeric(m[dcol], errors="coerce").astype("Int64")
    m["class_name"] = m[ccol].astype(str).str.lower().str.strip()
    m["mapped_split"] = m[scol].astype(str).str.lower().str.strip() if scol else "train"
    lookup = m[["fruit_key", "day_key", "class_name", "mapped_split"]].dropna().drop_duplicates(["fruit_key", "day_key"])
    cand["fruit_key"] = cand.fruit_id.map(norm_fruit)
    cand["day_key"] = cand.target_day.astype(int)
    c = cand.merge(lookup, on=["fruit_key", "day_key"], how="left")
    c = c[(c.mapped_split == "train") & (c.hard_reject == 0)].copy()
    c["path"] = c.generated_path.astype(str)
    c["label"] = c.class_name.map(C2I).astype(int)
    if saved.exists():
        topk = pd.read_csv(saved)
        topk["path"] = topk.path.astype(str)
        return topk, c, "saved"

    seq = bc.sequence_metrics(cand, bc.NATTU)
    seq["fruit_key"] = seq.fruit_id.map(norm_fruit)
    seq = seq[seq.fruit_key.isin(c.fruit_key.unique())].copy()
    seq["state_objective"] = robust_z(seq.point_state_error) + 0.5 * robust_z(seq.range_state_error)
    seq["biophen_objective"] = (robust_z(seq.point_state_error) + 0.5 * robust_z(seq.range_state_error)
                                + 1.0 * robust_z(seq.interval_kinetic_error)
                                + 0.5 * robust_z(seq.monotonic_violation_rate))
    seq["visual_penalty"] = (-0.25 * robust_z(np.log1p(seq.mean_sharpness.clip(lower=0)))
                             - 0.25 * robust_z(seq.mean_source_similarity))

    def greedy(frame, obj, k):
        chosen, rem = [], frame.copy()
        while len(chosen) < k and len(rem):
            if not chosen:
                idx = (rem[obj] + rem.visual_penalty).idxmin()
            else:
                ch = frame.loc[chosen]
                sd_s = max(frame.mean_sharpness.std(), 1e-8)
                sd_m = max(frame.mean_source_similarity.std(), 1e-8)
                pen = rem.apply(lambda r: float(np.exp(-np.sqrt(((r.mean_sharpness - ch.mean_sharpness) / sd_s) ** 2
                                                               + ((r.mean_source_similarity - ch.mean_source_similarity) / sd_m) ** 2)).max()), axis=1)
                idx = (rem[obj] + rem.visual_penalty + 0.30 * pen).idxmin()
            chosen.append(idx)
            rem = rem.drop(index=idx)
        return frame.loc[chosen]

    rows = []
    for fruit, part in seq.groupby("fruit_key"):
        valid = part[part.valid_sequence == 1].copy()
        if len(valid) < 3:
            valid = part.copy()
        for k in K_VALUES:
            rng = np.random.default_rng(1000 + int(re.sub(r"\D", "", fruit)))
            rid = rng.choice(valid.index, size=min(k, len(valid)), replace=False)
            for meth, chosen in [("random_img2img", valid.loc[rid]),
                                 ("state_only", greedy(valid, "state_objective", k)),
                                 ("state_plus_kinetic", greedy(valid, "biophen_objective", k))]:
                for _, r in chosen.iterrows():
                    rows.append(dict(fruit_key=fruit, sequence_index=int(r.sequence_index), method=meth, K=k))
    sel = pd.DataFrame(rows)
    topk = c.merge(sel, on=["fruit_key", "sequence_index"], how="inner")
    keep = topk.groupby(["method", "K", "class_name"]).size().unstack(fill_value=0).min()
    topk = topk[topk.class_name.isin([cl for cl in CLASSES if keep.get(cl, 0) >= MIN_SYNTH_PER_CLASS])].copy()
    return topk, c, "recomputed"


# ---------------------------------------------------------------------------
# Classifier protocol (identical to notebook 02 for SGD)
# ---------------------------------------------------------------------------
def strat_idx(y, frac, seed):
    rng = np.random.default_rng(seed)
    out = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx) if frac >= 1 else max(2, round(len(idx) * frac))
        out.extend(idx[:int(n)])
    return np.asarray(sorted(out))


def class_weights(y):
    cnt = np.bincount(y, minlength=3).astype(float)
    w = len(y) / (3 * np.maximum(cnt, 1))
    return w[y]


def make_clf(kind, hp):
    if kind == "sgd_logistic":
        return SGDClassifier(loss="log_loss", alpha=hp, max_iter=3000, tol=1e-4, random_state=0, average=True)
    if kind == "logreg_lbfgs":
        return LogisticRegression(C=hp, max_iter=2000)
    if kind == "linear_svm":
        return LinearSVC(C=hp, max_iter=5000)
    if kind == "rbf_svm":
        return SVC(C=hp, kernel="rbf", gamma="scale")
    if kind == "knn":
        return KNeighborsClassifier(n_neighbors=hp, weights="distance", metric="cosine")
    raise ValueError(kind)


HP = {"sgd_logistic": ALPHAS, "logreg_lbfgs": [0.01, 0.1], "linear_svm": [0.001, 0.01],
      "rbf_svm": [1.0, 10.0], "knn": [7, 15]}


def fit(kind, hp, X, y, w):
    sc = StandardScaler().fit(X)
    clf = make_clf(kind, hp)
    Xs = sc.transform(X)
    if kind == "knn":
        clf.fit(Xs, y)       # k-NN cannot take sample weights
    else:
        clf.fit(Xs, y, sample_weight=w)
    return sc, clf


def run_protocol(kind, data, topk, path_to_idx, fractions, seeds, weights=SYNTH_WEIGHTS, ks=K_VALUES,
                 with_control=False):
    Xtr, ytr, Xv, yv, Xt, yt, Xc, yc = data
    rows, preds = [], {}
    for frac in fractions:
        for seed in seeds:
            ridx = strat_idx(ytr, frac, seed)
            Xr, yr = Xtr[ridx], ytr[ridx]
            configs = [("real_only", 0, 0.0, None)]
            for meth in METHODS:
                for k in ks:
                    sdf = topk[(topk.method == meth) & (topk.K == k)]
                    for w in weights:
                        configs.append((meth, k, w, sdf))
            best = {}
            for meth, k, w, sdf in configs:
                if meth == "real_only":
                    Xf, yf, ow = Xr, yr, np.ones(len(yr))
                else:
                    si = np.asarray([path_to_idx[p] for p in sdf.path])
                    Xf, yf = np.concatenate([Xr, Xc[si]]), np.concatenate([yr, yc[si]])
                    ow = np.concatenate([np.ones(len(yr)), np.full(len(si), w)])
                for hp in HP[kind]:
                    sc, clf = fit(kind, hp, Xf, yf, class_weights(yf) * ow)
                    vf1 = f1_score(yv, clf.predict(sc.transform(Xv)), average="macro")
                    if meth not in best or vf1 > best[meth]["vf1"]:
                        best[meth] = dict(vf1=vf1, K=k, w=w, hp=hp, sc=sc, clf=clf, n_syn=len(yf) - len(yr),
                                          syn_labels=yf[len(yr):])
            if with_control:
                # coverage-matched control: same number of extra samples per class as BioPhen's chosen
                # configuration, drawn (with replacement) from the REAL subset, same synthetic weight
                b = best["state_plus_kinetic"]
                rng = np.random.default_rng(seed + 7)
                extra = []
                for cl in np.unique(b["syn_labels"]):
                    n = int((b["syn_labels"] == cl).sum())
                    pool = np.where(yr == cl)[0]
                    extra.extend(rng.choice(pool, size=n, replace=True))
                extra = np.asarray(extra, int)
                Xf, yf = np.concatenate([Xr, Xr[extra]]), np.concatenate([yr, yr[extra]])
                ow = np.concatenate([np.ones(len(yr)), np.full(len(extra), b["w"])])
                sc, clf = fit(kind, b["hp"], Xf, yf, class_weights(yf) * ow)
                best["real_oversample_control"] = dict(vf1=f1_score(yv, clf.predict(sc.transform(Xv)), average="macro"),
                                                       K=b["K"], w=b["w"], hp=b["hp"], sc=sc, clf=clf,
                                                       n_syn=len(extra), syn_labels=yr[extra])
            for meth, b in best.items():
                p = b["clf"].predict(b["sc"].transform(Xt))
                preds[(frac, seed, meth)] = p
                pr, rc, f1, _ = precision_recall_fscore_support(yt, p, labels=[0, 1, 2], zero_division=0)
                r = dict(classifier=kind, fraction=frac, seed=seed, condition=meth, best_K=b["K"],
                         best_synth_weight=b["w"], best_hparam=b["hp"], n_real=len(yr), n_synthetic=b["n_syn"],
                         validation_macro_f1=b["vf1"], test_accuracy=accuracy_score(yt, p),
                         test_macro_f1=f1_score(yt, p, average="macro"),
                         test_balanced_accuracy=balanced_accuracy_score(yt, p))
                for i, cl in enumerate(CLASSES):
                    r[f"precision_{cl}"], r[f"recall_{cl}"], r[f"f1_{cl}"] = pr[i], rc[i], f1[i]
                    r[f"pred_share_{cl}"] = (p == i).mean()
                    r[f"n_synth_{cl}"] = int((b["syn_labels"] == i).sum()) if b["n_syn"] else 0
                rows.append(r)
    return pd.DataFrame(rows), preds


def paired_vs_real(res, metric_cols, conditions):
    rows = []
    for (clf, frac), g in res.groupby(["classifier", "fraction"]):
        real = g[g.condition == "real_only"].set_index("seed")
        for cond in conditions:
            a = g[g.condition == cond].set_index("seed")
            if a.empty:
                continue
            common = real.index.intersection(a.index)
            for mcol in metric_cols:
                d = (a.loc[common, mcol] - real.loc[common, mcol]).to_numpy()
                rng = np.random.default_rng(2026)
                boots = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
                p = 1.0 if np.allclose(d, 0) else (float(wilcoxon(d).pvalue) if len(d) >= 6 else np.nan)
                rows.append(dict(classifier=clf, fraction=frac, condition=cond, metric=mcol, n=len(d),
                                 mean_change=d.mean(), ci95_low=np.percentile(boots, 2.5),
                                 ci95_high=np.percentile(boots, 97.5), wilcoxon_p=p))
    out = pd.DataFrame(rows)
    if len(out):
        out["holm_within_classifier_metric"] = np.nan
        for _, idx in out.groupby(["classifier", "metric"]).groups.items():
            out.loc[idx, "holm_within_classifier_metric"] = bc.holm(out.loc[idx, "wilcoxon_p"])
    return out


def confusion_figure(preds, yt, fname):
    fr = [f for f in MAIN_FRACTIONS if any(k[0] == f for k in preds)]
    conds = ["real_only", "state_plus_kinetic"]
    fig, axes = plt.subplots(len(conds), len(fr), figsize=(3.4 * len(fr), 6.6), squeeze=False)
    for j, f in enumerate(fr):
        for i, cnd in enumerate(conds):
            cms = [confusion_matrix(yt, p, labels=[0, 1, 2], normalize="true")
                   for (ff, s, c), p in preds.items() if ff == f and c == cnd]
            cm = np.mean(cms, axis=0)
            ax = axes[i, j]
            ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
            for a in range(3):
                for b in range(3):
                    ax.text(b, a, f"{cm[a, b]:.3f}", ha="center", va="center",
                            color="white" if cm[a, b] > .6 else "black", fontsize=9)
            ax.set_xticks(range(3), CLASSES, fontsize=8)
            ax.set_yticks(range(3), CLASSES, fontsize=8)
            ax.set_title(f"{LABEL[cnd]}, {int(f * 100)}% real", fontsize=9)
            if j == 0:
                ax.set_ylabel("True class")
            if i == len(conds) - 1:
                ax.set_xlabel("Predicted class")
    fig.suptitle("Row-normalised test confusion matrices (mean over 10 paired subsets)")
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=300)
    plt.close(fig)


def vendi(X):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    K = Xn @ Xn.T / len(X)
    ev = np.clip(np.linalg.eigvalsh(K), 1e-12, None)
    ev = ev / ev.sum()
    return float(np.exp(-(ev * np.log(ev)).sum()))


def main():
    t0 = time.time()
    topk, pool, how = reproduce_topk()
    print("top-K table:", how, len(topk), "rows")
    Xtr, ytr, ptr = npz("real_train")
    Xv, yv, _ = npz("real_val")
    Xt, yt, pt = npz("real_test")
    Xc, yc, pc = npz("all_topk_candidates")
    p2i = {p: i for i, p in enumerate(pc)}
    missing = set(topk.path) - set(p2i)
    if missing:
        raise RuntimeError(f"{len(missing)} top-K images have no cached feature")
    data = (Xtr, ytr, Xv, yv, Xt, yt, Xc, yc)

    # ---- R1-14: composition and diversity of the synthetic sets ----
    comp = []
    rng = np.random.default_rng(0)
    for (meth, k), g in topk.groupby(["method", "K"]):
        r = dict(method=meth, K=k, n_images=len(g), unique_source_fruits=g.fruit_key.nunique(),
                 unique_source_images=g.source_path.nunique() if "source_path" in g else np.nan,
                 unique_candidate_sets=g[["fruit_key", "sequence_index"]].drop_duplicates().shape[0])
        for cl in CLASSES:
            gg = g[g.class_name == cl]
            r[f"n_{cl}"] = len(gg)
            r[f"fruits_{cl}"] = gg.fruit_key.nunique()
        feats = Xc[[p2i[p] for p in g.path]]
        r["vendi_synthetic"] = vendi(feats)
        # real reference of equal size and class mix
        ref = []
        for cl, n in g.class_name.value_counts().items():
            ref.extend(rng.choice(np.where(ytr == C2I[cl])[0], size=n, replace=False))
        r["vendi_real_same_size_mix"] = vendi(Xtr[ref])
        r["images_per_source_fruit"] = len(g) / max(g.fruit_key.nunique(), 1)
        comp.append(r)
    pd.DataFrame(comp).to_csv(OUT / "synthetic_set_composition_diversity.csv", index=False)
    pool_summary = pool.groupby("class_name").agg(fruits=("fruit_key", "nunique"), images=("path", "nunique"))
    pool_summary.to_csv(OUT / "eligible_pool_by_class.csv")

    # ---- reproduction of Table 4 + class-wise + coverage control (SGD, original protocol) ----
    res, preds = run_protocol("sgd_logistic", data, topk, p2i, FRACTIONS, SEEDS, with_control=True)
    res.to_csv(OUT / "sgd_results_with_classwise.csv", index=False)
    np.savez_compressed(OUT / "sgd_test_predictions.npz",
                        keys=np.array([f"{f}|{s}|{c}" for f, s, c in preds]), preds=np.stack(list(preds.values())),
                        y_test=yt)
    summ = res.groupby(["fraction", "condition"]).agg(
        macro_f1_mean=("test_macro_f1", "mean"), macro_f1_sd=("test_macro_f1", "std"),
        bal_acc_mean=("test_balanced_accuracy", "mean"),
        **{f"f1_{c}_mean": (f"f1_{c}", "mean") for c in CLASSES},
        **{f"recall_{c}_mean": (f"recall_{c}", "mean") for c in CLASSES},
        **{f"precision_{c}_mean": (f"precision_{c}", "mean") for c in CLASSES},
        **{f"pred_share_{c}": (f"pred_share_{c}", "mean") for c in CLASSES},
        median_K=("best_K", "median"), median_w=("best_synth_weight", "median")).reset_index()
    summ.to_csv(OUT / "table4_reproduction_and_classwise_summary.csv", index=False)
    stats = paired_vs_real(res, ["test_macro_f1", "test_balanced_accuracy"] + [f"f1_{c}" for c in CLASSES]
                           + [f"recall_{c}" for c in CLASSES],
                           METHODS + ["real_oversample_control"])
    stats.to_csv(OUT / "paired_changes_vs_real_only_classwise.csv", index=False)
    # BioPhen vs the coverage-matched control, paired by seed
    ctrl = []
    for frac, g in res.groupby("fraction"):
        a = g[g.condition == "state_plus_kinetic"].set_index("seed")
        b = g[g.condition == "real_oversample_control"].set_index("seed")
        for mcol in ["test_macro_f1", "f1_green", "f1_ripening", "f1_overripe"]:
            d = (a[mcol] - b.loc[a.index, mcol]).to_numpy()
            ctrl.append(dict(fraction=frac, metric=mcol, biophen_minus_control=d.mean(),
                             wilcoxon_p=1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)))
    pd.DataFrame(ctrl).to_csv(OUT / "biophen_vs_coverage_matched_control.csv", index=False)
    confusion_figure(preds, yt, "confusion_matrices_real_vs_biophen.png")
    print(f"SGD protocol done in {(time.time() - t0) / 60:.1f} min")
    if BACKBONE_ONLY:
        return

    # ---- R1-13 / R2-7 / R3-5: similarity-stratified test evaluation ----
    tr_n = Xtr / np.linalg.norm(Xtr, axis=1, keepdims=True)
    te_n = Xt / np.linalg.norm(Xt, axis=1, keepdims=True)
    max_sim = np.concatenate([(te_n[i:i + 500] @ tr_n.T).max(1) for i in range(0, len(te_n), 500)])
    # train-to-train leave-one-out nearest neighbour, for reference
    sims_tt = []
    for i in range(0, len(tr_n), 500):
        s = tr_n[i:i + 500] @ tr_n.T
        s[np.arange(s.shape[0]), np.arange(i, i + s.shape[0])] = -1
        sims_tt.append(s.max(1))
    sims_tt = np.concatenate(sims_tt)
    q = np.quantile(max_sim, [.25, .5, .75])
    stratum = np.digitize(max_sim, q)
    pd.DataFrame(dict(path=pt, label=yt, max_cosine_to_train=max_sim, quartile=stratum + 1)).to_csv(
        OUT / "test_similarity_to_train.csv", index=False)
    srows = []
    for (frac, seed, cond), p in preds.items():
        if cond not in ("real_only", "state_plus_kinetic"):
            continue
        for qq in range(4):
            m = stratum == qq
            srows.append(dict(fraction=frac, seed=seed, condition=cond, similarity_quartile=qq + 1,
                              n=int(m.sum()), macro_f1=f1_score(yt[m], p[m], average="macro"),
                              accuracy=(yt[m] == p[m]).mean()))
    strat = pd.DataFrame(srows)
    strat.to_csv(OUT / "similarity_stratified_results_long.csv", index=False)
    piv = strat.pivot_table(index=["fraction", "seed", "similarity_quartile"], columns="condition",
                            values="macro_f1").reset_index()
    piv["gain"] = piv.state_plus_kinetic - piv.real_only
    sg = piv.groupby(["fraction", "similarity_quartile"]).agg(
        real_only=("real_only", "mean"), biophen=("state_plus_kinetic", "mean"), gain_mean=("gain", "mean"),
        gain_sd=("gain", "std")).reset_index()
    sg.to_csv(OUT / "similarity_stratified_summary.csv", index=False)
    pd.DataFrame([dict(test_to_train_median=np.median(max_sim), test_to_train_p05=np.quantile(max_sim, .05),
                       train_to_train_loo_median=np.median(sims_tt),
                       train_to_train_loo_p05=np.quantile(sims_tt, .05),
                       n_test_above_0p95=int((max_sim > .95).sum()), n_test_above_0p98=int((max_sim > .98).sum()),
                       quartile_cuts=str(np.round(q, 4)))]).to_csv(OUT / "similarity_distribution_summary.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(sims_tt, bins=60, alpha=.6, density=True, label="train → nearest other train image")
    ax[0].hist(max_sim, bins=60, alpha=.6, density=True, label="test → nearest train image")
    ax[0].set_xlabel("Maximum cosine similarity (EfficientNet-B0 features)")
    ax[0].legend(fontsize=8)
    for f in MAIN_FRACTIONS:
        g = sg[sg.fraction == f]
        if len(g):
            ax[1].plot(g.similarity_quartile, g.gain_mean, "o-", label=f"{int(f * 100)}% real")
    ax[1].axhline(0, color="grey", lw=1)
    ax[1].set_xticks([1, 2, 3, 4], ["Q1\n(least similar)", "Q2", "Q3", "Q4\n(most similar)"])
    ax[1].set_ylabel("Macro-F1 gain, BioPhen − Real only")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "leakage_similarity_stratified.png", dpi=300)
    plt.close(fig)

    # ---- R2-8: additional classifiers (reduced grid, same validation protocol) ----
    extra = []
    for kind in (["logreg_lbfgs", "knn"] if QUICK else ["logreg_lbfgs", "linear_svm", "rbf_svm", "knn"]):
        t1 = time.time()
        r, _ = run_protocol(kind, data, topk, p2i, MAIN_FRACTIONS if not QUICK else FRACTIONS, SEEDS,
                            weights=[0.25, 0.50])
        extra.append(r)
        print(f"{kind} done in {(time.time() - t1) / 60:.1f} min")
    extra = pd.concat(extra)
    extra.to_csv(OUT / "other_classifiers_results.csv", index=False)
    esum = extra.groupby(["classifier", "fraction", "condition"]).agg(
        macro_f1_mean=("test_macro_f1", "mean"), macro_f1_sd=("test_macro_f1", "std")).reset_index()
    esum.to_csv(OUT / "other_classifiers_summary.csv", index=False)
    paired_vs_real(extra, ["test_macro_f1"], METHODS).to_csv(OUT / "other_classifiers_paired_vs_real.csv", index=False)
    print(f"A5 done in {(time.time() - t0) / 60:.1f} min ->", OUT)


if __name__ == "__main__":
    main()
