"""When does a binned metric separate from its null value before diagnosis?

Each metric is compared with its no-discrimination value (difference 0, AUC and
C-index 0.5, LR+ / LR- 1) using the confidence bands of `binned_metrics`. A bin
is *separated* when the whole band is on the informative side of that value:
lower bound > null (LR-: upper bound < 1).

Only bins that lie entirely in [t_min, t_max] are used (t_max = 0: before
diagnosis on the case_dt axis), in time order. Two onsets are reported, as the
bin centre (the point drawn on the curve):
    first      earliest separated bin
    sustained  earliest bin from which every later bin up to t_max is separated,
               i.e. the curve separates and stays separated until diagnosis.
               NaN if the last bin before t_max is not separated.
A bin with no estimate (too few rows) counts as not separated.
"""
import numpy as np
import pandas as pd

# metric -> (null value, +1 if the informative side is above it, -1 if below)
NULL_VALUES = {"difference": (0.0, 1), "roc_auc": (0.5, 1), "matched_cindex": (0.5, 1),
               "lr_plus": (1.0, 1), "lr_minus": (1.0, -1)}
BANDS = {"pointwise": ("ci_low", "ci_high"), "simultaneous": ("sim_low", "sim_high")}


def separation_times(res, metric, band="pointwise", t_min=-np.inf, t_max=0.0):
    """dict(first, sustained, n_separated, n_bins, null) for one `binned_metrics` result."""
    if metric not in NULL_VALUES:
        raise ValueError(f"no null value for {metric!r}; choose one of {sorted(NULL_VALUES)}")
    if band not in BANDS:
        raise ValueError(f"band must be one of {sorted(BANDS)}")
    null, side = NULL_VALUES[metric]
    lo_col, hi_col = BANDS[band]

    # every bin, also those dropped from `res` because the metric was NaN there
    bc = res.attrs.get("bin_counts")
    if bc is not None:
        bins = pd.DataFrame({k: bc[k] for k in ("center", "bin_low", "bin_high")})
    else:
        bins = res.drop_duplicates("center")[["center", "bin_low", "bin_high"]]
    eps = 1e-9
    bins = bins[(bins["bin_low"] >= t_min - eps) & (bins["bin_high"] <= t_max + eps)]
    bins = bins.sort_values("center").reset_index(drop=True)

    d = res[res["metric"] == metric].set_index("center")
    sep = []
    for c in bins["center"]:
        hit = d.index[np.isclose(d.index.to_numpy(dtype=float), c)]
        if len(hit) == 0:
            sep.append(False)
            continue
        row = d.loc[hit[0]]
        lo, hi = float(row[lo_col]), float(row[hi_col])
        sep.append(bool(lo > null) if side > 0 else bool(hi < null))
    sep = np.array(sep, dtype=bool)
    centers = bins["center"].to_numpy(dtype=float)

    first = float(centers[sep][0]) if sep.any() else np.nan
    sustained = np.nan
    if sep.size and sep[-1]:
        start = sep.size - 1
        while start > 0 and sep[start - 1]:
            start -= 1
        sustained = float(centers[start])
    return dict(first=first, sustained=sustained, n_separated=int(sep.sum()),
                n_bins=int(sep.size), null=null)
