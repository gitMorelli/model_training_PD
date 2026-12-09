"""Weighted descriptive statistics, standardized mean differences and matched-set tests."""

import numpy as np
import pandas as pd
from scipy import stats as sps


def _clean(x, w=None):
    x = np.asarray(x, dtype=float)
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=float)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return x[ok], w[ok]


def wmean(x, w=None):
    x, w = _clean(x, w)
    return float(np.sum(w * x) / np.sum(w)) if len(x) else np.nan


def wvar(x, w=None):
    x, w = _clean(x, w)
    if len(x) < 2:
        return np.nan
    m = np.sum(w * x) / np.sum(w)
    return float(np.sum(w * (x - m) ** 2) / np.sum(w))


def wquantile(x, w=None, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    """Weighted quantiles (interpolated on the weighted ECDF midpoints)."""
    x, w = _clean(x, w)
    if len(x) == 0:
        return np.full(len(qs), np.nan)
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return np.interp(qs, cw, x)


def describe(x, w=None, prefix=""):
    """n (unweighted count), weighted mean / sd / quantiles."""
    xc, wc = _clean(x, w)
    q = wquantile(xc, wc, (0.0, 0.25, 0.5, 0.75, 1.0))
    sd = np.sqrt(wvar(xc, wc)) if len(xc) > 1 else np.nan
    d = {"n": len(xc), "mean": wmean(xc, wc), "sd": sd, "min": q[0], "q25": q[1],
         "median": q[2], "q75": q[3], "max": q[4]}
    return {f"{prefix}{k}": v for k, v in d.items()}


def bxp_stats(x, w=None, label=""):
    """Box statistics for matplotlib's Axes.bxp: whiskers at p5/p95, box p25/p75."""
    p = wquantile(x, w, (0.05, 0.25, 0.5, 0.75, 0.95))
    return {"label": label, "whislo": p[0], "q1": p[1], "med": p[2], "q3": p[3], "whishi": p[4],
            "fliers": []}


def pooled_sd(x1, w1, x0, w0):
    v1, v0 = wvar(x1, w1), wvar(x0, w0)
    return np.sqrt((v1 + v0) / 2.0)


def smd(x1, w1, x0, w0, denom=None):
    """Standardized mean difference (group1 - group0) / denom.
    denom defaults to the pooled SD of the two samples; pass the pre-matching pooled SD
    to make before/after values comparable (the convention used in this package)."""
    m1, m0 = wmean(x1, w1), wmean(x0, w0)
    if denom is None:
        denom = pooled_sd(x1, w1, x0, w0)
    if not np.isfinite(denom) or denom == 0:
        return np.nan if not np.isfinite(m1 - m0) or m1 != m0 else 0.0
    return (m1 - m0) / denom


def binary_sd(p1, p0):
    return np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2.0)


def cmh_test(df, strata, group, exposure):
    """Cochran-Mantel-Haenszel test of exposure (0/1) vs group (0/1) across strata.
    Uninformative strata (no variance) contribute nothing. Returns MH odds ratio, chi2
    (no continuity correction) and p-value, and the number of informative strata."""
    d = df[[strata, group, exposure]].dropna()
    if d.empty:
        return {"mh_or": np.nan, "cmh_chi2": np.nan, "cmh_p": np.nan, "n_informative_sets": 0}
    g = d[group].astype(int).values
    e = d[exposure].astype(int).values
    s = d[strata].values
    t = pd.DataFrame({"s": s, "a": g * e, "b": g * (1 - e), "c": (1 - g) * e, "d": (1 - g) * (1 - e)})
    t = t.groupby("s").sum()
    n = t.sum(axis=1).astype(float)
    m1 = t["a"] + t["b"]
    m0 = t["c"] + t["d"]
    x1 = t["a"] + t["c"]
    x0 = t["b"] + t["d"]
    keep = (n > 1) & (m1 > 0) & (m0 > 0) & (x1 > 0) & (x0 > 0)
    t, n, m1, m0, x1, x0 = t[keep], n[keep], m1[keep], m0[keep], x1[keep], x0[keep]
    if len(t) == 0:
        return {"mh_or": np.nan, "cmh_chi2": np.nan, "cmh_p": np.nan, "n_informative_sets": 0}
    ea = m1 * x1 / n
    va = m1 * m0 * x1 * x0 / (n ** 2 * (n - 1))
    chi2 = (t["a"].sum() - ea.sum()) ** 2 / va.sum() if va.sum() > 0 else np.nan
    num = (t["a"] * t["d"] / n).sum()
    den = (t["b"] * t["c"] / n).sum()
    mh_or = num / den if den > 0 else np.inf
    p = float(sps.chi2.sf(chi2, 1)) if np.isfinite(chi2) else np.nan
    return {"mh_or": mh_or, "cmh_chi2": chi2, "cmh_p": p, "n_informative_sets": int(len(t))}


def within_set_diff(df, value, set_col, case_col):
    """Per matched set: case value minus the mean of its controls' (non-missing) values."""
    d = df[[set_col, case_col, value]].dropna(subset=[value])
    case_v = d[d[case_col] == 1].groupby(set_col)[value].mean()
    ctrl_v = d[d[case_col] == 0].groupby(set_col)[value].mean()
    both = pd.concat([case_v.rename("case"), ctrl_v.rename("control")], axis=1).dropna()
    return (both["case"] - both["control"]).rename("diff")


def paired_summary(diff, prefix=""):
    """Mean difference with t-based 95% CI and Wilcoxon signed-rank p-value."""
    diff = pd.Series(diff).dropna()
    n = len(diff)
    out = {"n_sets": n, "mean_diff": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
           "median_diff": np.nan, "wilcoxon_p": np.nan}
    if n == 0:
        return {f"{prefix}{k}": v for k, v in out.items()}
    m = diff.mean()
    out["mean_diff"], out["median_diff"] = m, diff.median()
    if n > 1:
        se = diff.std(ddof=1) / np.sqrt(n)
        tq = sps.t.ppf(0.975, n - 1)
        out["ci_lo"], out["ci_hi"] = m - tq * se, m + tq * se
        if (diff != 0).any():
            try:
                out["wilcoxon_p"] = float(sps.wilcoxon(diff[diff != 0]).pvalue)
            except ValueError:
                pass
    return {f"{prefix}{k}": v for k, v in out.items()}
