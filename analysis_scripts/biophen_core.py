"""
biophen_core.py
Faithful re-implementation of the BioPhen sequence scoring used in the
original notebooks, so that every additional analysis can be run on the saved
candidate tables without regenerating any image.

Two conventions exist in the original code and are reproduced exactly:

  NATTU  (01_BioPhen_Augmentation_and_Selection.ipynb, cell 7)
    - point / range / kinetic errors are AVERAGED over the two channels
    - BioPhen uses the monotonic MAGNITUDE penalty  mean(max(-dP, 0))
    - reported monotonic violation rate uses dP < -0.02
    - Visual-only (Table 2) is the robust-z composite of notebook 04

  POOVAN (03_Poovan_Cross_Cultivar_Validation.ipynb, cell 24)
    - point / range / kinetic errors are SUMMED over the two channels
    - BioPhen uses the monotonic violation RATE (dP < -0.02)
    - Visual-only is Eq. 27 (lambda_q E_qual + lambda_s E_sim)

A third, HARMONISED convention (per-channel mean, rate-based monotonicity
with tolerance) is provided so both cultivars can be re-selected and
reported on one scale in the revision.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DAYS = [1, 2, 3, 4, 5]
N_DAYS = 5
CH = ["PGL", "PB"]

DEFAULT_WEIGHTS = dict(r=1.00, k=0.35, m=0.20, q=0.10, s=0.10, I=1000.0)


@dataclass(frozen=True)
class Convention:
    name: str
    channel_agg: str          # "mean" or "sum"
    mono_term: str            # "magnitude" or "rate"
    visual: str               # "robustz" or "eq27"
    tol: float = 0.02
    q_ref: float = 250.0
    random_rule: str = "nattu"  # how the original Random-valid draw was made


NATTU = Convention("nattu", "mean", "magnitude", "robustz", random_rule="nattu")
POOVAN = Convention("poovan", "sum", "rate", "eq27", random_rule="poovan")
HARMONISED = Convention("harmonised", "mean", "rate", "eq27", random_rule="poovan")

CONVENTIONS = {c.name: c for c in (NATTU, POOVAN, HARMONISED)}

# Method = which objective terms are switched on (weights multiply DEFAULT_WEIGHTS)
METHOD_TERMS = {
    "Visual-only":     ("q", "s", "I"),
    "State-only":      ("r", "q", "s", "I"),
    "State+Kinetic":   ("r", "k", "q", "s", "I"),
    "State+Mono":      ("r", "m", "q", "s", "I"),
    "Kinetic+Mono":    ("k", "m", "q", "s", "I"),
    "BioPhen":         ("r", "k", "m", "q", "s", "I"),
}
PAPER_METHODS = ["Random-valid", "Visual-only", "State-only", "BioPhen"]
ABLATION_METHODS = ["Random-valid", "Visual-only", "State-only",
                    "State+Kinetic", "State+Mono", "Kinetic+Mono", "BioPhen"]

REPORT_METRICS = [
    ("point_state_error", "Point-state"),
    ("range_state_error", "Range-state"),
    ("interval_kinetic_error", "Interval-kinetic"),
    ("monotonic_violation_rate", "Monotonic violation"),
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_candidates(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["fruit_id"] = df["fruit_id"].astype(str)
    df["sequence_index"] = pd.to_numeric(df["sequence_index"]).astype(int)
    df["target_day"] = pd.to_numeric(df["target_day"]).astype(int)
    df = df[df["target_day"].isin(DAYS)].copy()
    for c in ["pred_PGL", "pred_PB", "sharpness", "source_similarity"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["hard_reject"] = pd.to_numeric(df["hard_reject"], errors="coerce").fillna(1).astype(int)
    return df


def stage_tables_from_candidates(cand: pd.DataFrame) -> pd.DataFrame:
    """Day-wise targets and ranges as stored in the candidate table."""
    cols = ["target_PGL", "target_PB", "PGL_low", "PGL_high", "PB_low", "PB_high"]
    t = cand.groupby("target_day")[cols].first().reindex(DAYS)
    t.index.name = "day"
    return t.reset_index()


# ---------------------------------------------------------------------------
# Sequence metrics
# ---------------------------------------------------------------------------
def _cube(cand: pd.DataFrame, cols: list[str]):
    """Return keys (n_seq x 2) and array (n_seq, 5, len(cols))."""
    piv = cand.pivot_table(index=["fruit_id", "sequence_index"],
                           columns="target_day", values=cols, aggfunc="first")
    keys = piv.index.to_frame(index=False)
    arr = np.stack([piv[c].reindex(columns=DAYS).to_numpy(float) for c in cols], axis=-1)
    return keys, arr


def sequence_metrics(cand: pd.DataFrame, conv: Convention,
                     stage: pd.DataFrame | None = None,
                     pred_cols=("pred_PGL", "pred_PB")) -> pd.DataFrame:
    """
    Compute every sequence-level quantity used by any selection strategy.
    `stage` (columns day,target_PGL,target_PB,PGL_low,...) overrides the
    targets stored in the candidate table (used by the prior-sensitivity
    analysis). `pred_cols` lets the same code run on an independent
    phenotype measurement.
    """
    if stage is None:
        stage = stage_tables_from_candidates(cand)
    stage = stage.set_index("day").reindex(DAYS)
    tgt = stage[["target_PGL", "target_PB"]].to_numpy(float)              # (5,2)
    lo = stage[["PGL_low", "PB_low"]].to_numpy(float)
    hi = stage[["PGL_high", "PB_high"]].to_numpy(float)

    keys, P = _cube(cand, list(pred_cols))                                 # (n,5,2)
    _, V = _cube(cand, ["sharpness", "source_similarity", "hard_reject"])
    complete = np.isfinite(P).all(axis=(1, 2)) & np.isfinite(V[..., 2]).all(axis=1)

    agg = np.mean if conv.channel_agg == "mean" else np.sum
    point = agg(np.abs(P - tgt), axis=2).mean(axis=1)
    range_err = agg(np.maximum(lo - P, 0) + np.maximum(P - hi, 0), axis=2).mean(axis=1)
    dP = np.diff(P, axis=1)                                                # (n,4,2)
    dT = np.diff(tgt, axis=0)                                              # (4,2)
    kinetic = agg(np.abs(dP - dT), axis=2).mean(axis=1)
    mono_mag = np.maximum(-dP, 0).mean(axis=(1, 2))
    mono_rate = (dP < -conv.tol).mean(axis=(1, 2))

    sharp = V[..., 0].mean(axis=1)
    sim = V[..., 1].mean(axis=1)
    invalid = (V[..., 2] > 0).any(axis=1) | ~complete

    out = keys.copy()
    out["complete"] = complete
    out["valid_sequence"] = (~invalid).astype(int)
    out["point_state_error"] = point
    out["range_state_error"] = range_err
    out["interval_kinetic_error"] = kinetic
    out["monotonic_penalty"] = mono_mag
    out["monotonic_violation_rate"] = mono_rate
    out["mean_sharpness"] = sharp
    out["mean_source_similarity"] = sim
    out["E_qual"] = 1.0 - np.minimum(sharp / conv.q_ref, 1.0)
    out["E_sim"] = 1.0 - np.clip(sim, 0.0, 1.0)
    out["I_invalid"] = invalid.astype(float)
    out["E_mono"] = mono_mag if conv.mono_term == "magnitude" else mono_rate
    # per-channel kinetic error (useful for diagnostics)
    for j, c in enumerate(CH):
        out[f"kinetic_{c}"] = np.abs(dP[..., j] - dT[:, j]).mean(axis=1)
        out[f"viol_{c}"] = (dP[..., j] < -conv.tol).mean(axis=1)
    return out


def objective(seq: pd.DataFrame, terms, weights: dict | None = None) -> np.ndarray:
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    colmap = dict(r="range_state_error", k="interval_kinetic_error", m="E_mono",
                  q="E_qual", s="E_sim", I="I_invalid")
    total = np.zeros(len(seq))
    for t in terms:
        total = total + w[t] * seq[colmap[t]].to_numpy(float)
    return total


def visual_robustz_scores(cand: pd.DataFrame, fruits) -> pd.DataFrame:
    """Notebook 04 Visual-only baseline (higher = better)."""
    c = cand[cand.fruit_id.isin(set(fruits)) & (cand.hard_reject == 0)].copy()

    def rz(s):
        s = pd.to_numeric(s, errors="coerce")
        med = s.median()
        mad = (s - med).abs().median()
        return ((s - med) / max(float(mad) * 1.4826, 1e-8)).clip(-3, 3)

    c["visual_score"] = 0.5 * rz(np.log1p(c["sharpness"].clip(lower=0))) + 0.5 * rz(c["source_similarity"])
    g = c.groupby(["fruit_id", "sequence_index"]).agg(
        n_days=("target_day", "nunique"), visual_score=("visual_score", "mean"),
        mean_source_similarity=("source_similarity", "mean")).reset_index()
    return g[g.n_days == N_DAYS]


def select_min(seq: pd.DataFrame, score: np.ndarray, valid_only=True) -> pd.DataFrame:
    s = seq.copy()
    s["_score"] = score
    if valid_only:
        s = s[s.valid_sequence == 1]
    s = s.sort_values(["fruit_id", "_score", "sequence_index"])
    return s.groupby("fruit_id", as_index=False).first()


def eligible_fruits(seq: pd.DataFrame) -> list[str]:
    """Fruits with at least one complete valid candidate set."""
    v = seq[seq.valid_sequence == 1]
    return sorted(v.fruit_id.unique().tolist())


def select_all(cand: pd.DataFrame, conv: Convention, methods=PAPER_METHODS,
               weights: dict | None = None, stage=None, seq=None,
               saved_random: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Return {method: one selected row per fruit} on the common eligible fruits."""
    if seq is None:
        seq = sequence_metrics(cand, conv, stage)
    fruits = eligible_fruits(seq)
    seq = seq[seq.fruit_id.isin(fruits)].copy()
    out = {}
    for m in methods:
        if m == "Random-valid":
            out[m] = random_valid(seq, conv, saved_random)
        elif m == "Visual-only" and conv.visual == "robustz":
            vz = visual_robustz_scores(cand, fruits)
            best = (vz.sort_values(["fruit_id", "visual_score", "mean_source_similarity"],
                                   ascending=[True, False, False])
                      .drop_duplicates("fruit_id")[["fruit_id", "sequence_index"]])
            out[m] = seq.merge(best, on=["fruit_id", "sequence_index"])
        else:
            out[m] = select_min(seq, objective(seq, METHOD_TERMS[m], weights))
        out[m] = out[m].sort_values("fruit_id").reset_index(drop=True)
    return out


def random_valid(seq: pd.DataFrame, conv: Convention, saved: pd.DataFrame | None = None):
    """
    Reproduce the original Random-valid draw. If the saved manifest is
    supplied it is used directly (exact). Otherwise the original RNG rule
    is replayed.
    """
    if saved is not None:
        keys = saved[["fruit_id", "sequence_index"]].drop_duplicates().copy()
        keys["fruit_id"] = keys.fruit_id.astype(str)
        keys["sequence_index"] = keys.sequence_index.astype(int)
        return seq.merge(keys, on=["fruit_id", "sequence_index"])
    v = seq[seq.valid_sequence == 1].sort_values(["fruit_id", "sequence_index"])
    rows = []
    if conv.random_rule == "nattu":
        rng = np.random.default_rng(42 + 9100)
        for _, part in v.groupby("fruit_id"):
            rows.append(part.loc[int(rng.choice(part.index.to_numpy()))])
    else:
        rng = np.random.default_rng(42)
        for _, part in v.groupby("fruit_id"):
            part = part.reset_index(drop=True)
            rows.append(part.iloc[int(rng.integers(0, len(part)))])
    return pd.DataFrame(rows)


def random_expectation(seq: pd.DataFrame, metrics) -> pd.DataFrame:
    """Exact expected value of Random-valid (mean over all valid sets per fruit)."""
    v = seq[seq.valid_sequence == 1]
    return v.groupby("fruit_id")[list(metrics)].mean().reset_index()


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.maximum.accumulate((m - np.arange(m)) * p[ok][idx])
    tmp = np.empty(m)
    tmp[idx] = np.minimum(adj, 1.0)
    out[ok] = tmp
    return out


def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = ok.sum()
    idx = np.argsort(p[ok])
    ranked = p[ok][idx] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty(m)
    tmp[idx] = np.minimum(adj, 1.0)
    out[ok] = tmp
    return out


def paired_stats(baseline, proposed, n_boot=10000, seed=2026) -> dict:
    """
    Paired fruit-level comparison. d = proposed - baseline (negative = proposed better
    for error metrics). Returns mean difference with bootstrap 95% CI, relative change,
    Cohen's dz, matched-pairs rank-biserial r, and the two-sided Wilcoxon p.
    """
    a = np.asarray(baseline, float)
    b = np.asarray(proposed, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = b - a
    n = len(d)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    base_boot = a[rng.integers(0, n, size=(n_boot, n))]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # relative change CI (paired bootstrap of the ratio of means)
    idx = rng.integers(0, n, size=(n_boot, n))
    rel_boot = 100 * (b[idx].mean(1) - a[idx].mean(1)) / np.where(a[idx].mean(1) == 0, np.nan, a[idx].mean(1))
    rlo, rhi = np.nanpercentile(rel_boot, [2.5, 97.5])
    sd = d.std(ddof=1)
    dz = d.mean() / sd if sd > 0 else np.nan
    nz = d[d != 0]
    if len(nz):
        ranks = pd.Series(np.abs(nz)).rank().to_numpy()
        wpos, wneg = ranks[nz > 0].sum(), ranks[nz < 0].sum()
        rbc = (wpos - wneg) / (wpos + wneg)
    else:
        rbc = 0.0
    if n < 6 or np.allclose(d, 0):
        p = 1.0 if n >= 6 else np.nan
    else:
        try:
            p = float(wilcoxon(b, a, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p = np.nan
    return dict(n=n, baseline_mean=a.mean(), proposed_mean=b.mean(),
                mean_diff=d.mean(), ci_low=lo, ci_high=hi,
                rel_change_pct=100 * d.mean() / a.mean() if a.mean() != 0 else np.nan,
                rel_ci_low=rlo, rel_ci_high=rhi,
                median_diff=float(np.median(d)), cohens_dz=dz, rank_biserial=rbc,
                n_better=int((d < 0).sum()), n_worse=int((d > 0).sum()), n_tied=int((d == 0).sum()),
                wilcoxon_p=p)


def compare_methods(selected: dict, reference: str = "BioPhen",
                    metrics=REPORT_METRICS, baselines=None, label="") -> pd.DataFrame:
    rows = []
    baselines = baselines or [m for m in selected if m != reference]
    ref = selected[reference].set_index("fruit_id")
    for b in baselines:
        base = selected[b].set_index("fruit_id")
        common = ref.index.intersection(base.index)
        for col, name in metrics:
            st = paired_stats(base.loc[common, col], ref.loc[common, col])
            rows.append(dict(analysis=label, comparison=f"{reference} vs {b}", metric=name, **st))
    return pd.DataFrame(rows)


def summary_table(selected: dict, extra_cols=("mean_sharpness", "mean_source_similarity")) -> pd.DataFrame:
    rows = []
    for m, df in selected.items():
        r = {"method": m, "n_fruits": len(df)}
        for col, name in REPORT_METRICS:
            r[name] = df[col].mean()
        for c in extra_cols:
            if c in df:
                r[c] = df[c].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def to_report_scale(df: pd.DataFrame, conv: Convention) -> pd.DataFrame:
    """Convert summed-channel errors to per-channel means for cross-cultivar reporting."""
    out = df.copy()
    if conv.channel_agg == "sum":
        for col in ["point_state_error", "range_state_error", "interval_kinetic_error",
                    "Point-state", "Range-state", "Interval-kinetic"]:
            if col in out:
                out[col] = out[col] / 2.0
    return out
