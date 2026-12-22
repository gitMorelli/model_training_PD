"""Share of subjects whose predicted probability is at or above a cut.

Use the prevalence as the cut for calibrated probabilities, 0.5 for the raw scores of a model
trained at 1:1: both ask whether a subject is scored above the average risk. The rest of this
note is about raw scores.

A model trained on balanced data is calibrated to a prior of about 0.5, not to the
prevalence it is evaluated at. With a prevalence of 0.11, a useful model should
put most subjects below 0.5; when most of them sit above it, the outputs are
shifted up or squeezed around the prior. Per class, the share among positives
is the sensitivity at the cut and the share among negatives is 1 - specificity.

post_hoc_analysis.process_single computes it per censoring horizon, from the same
rows as summary.pkl (each subject's last prediction before the horizon), and saves
    posthoc_analysis/axis_<axis>/share_above_<cut>.csv
    posthoc_analysis/axis_<axis>/share_above_<cut>.png
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np
import pandas as pd

# fixed slots, same as the prior monitor: positives blue, negatives orange; all subjects neutral
_ALL_COLOR, _POS_COLOR, _NEG_COLOR = "#3d3d3a", "#257de0", "#f47230"


def wilson_interval(k: int, n: int, z: float = 1.959964):
    """Wilson score interval for a binomial proportion k / n (nan when n == 0)."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    # the interval contains p; rounding can put a bound 1e-16 on the wrong side when p is 0 or 1
    return max(0.0, min(p, centre - half)), min(1.0, max(p, centre + half))


def positive_probability(all_probs: np.ndarray, prob_cols: Optional[Iterable[str]] = None) -> np.ndarray:
    """Probability of the positive class from the probability_* columns.

    Uses the column named probability_1 when `prob_cols` is given, else the
    second column (or the only one)."""
    probs = np.asarray(all_probs, dtype=float)
    if probs.ndim == 1:
        return probs
    if prob_cols is not None:
        cols = list(prob_cols)
        if "probability_1" in cols:
            return probs[:, cols.index("probability_1")]
    return probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]


def share_above_threshold(p_pos: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    """Share of subjects with p >= threshold: overall, among positives and among negatives,
    each with a Wilson 95% interval, plus the counts and the prevalence."""
    p_pos = np.asarray(p_pos, dtype=float).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(int)
    keep = ~np.isnan(p_pos)
    p_pos, labels = p_pos[keep], labels[keep]
    above = p_pos >= threshold
    out = {"threshold": threshold, "n": int(above.size), "n_pos": int((labels == 1).sum()),
           "n_neg": int((labels == 0).sum()),
           "prevalence": float((labels == 1).mean()) if labels.size else float("nan")}
    for name, sel in (("all", np.ones_like(above)), ("pos", labels == 1), ("neg", labels == 0)):
        n, k = int(sel.sum()), int(above[sel].sum())
        lo, hi = wilson_interval(k, n)
        out[f"share_{name}"] = k / n if n else float("nan")
        out[f"share_{name}_lo"], out[f"share_{name}_hi"] = lo, hi
        out[f"mean_prob_{name}"] = float(p_pos[sel].mean()) if n else float("nan")
    return out


def _horizon_key(h):
    return math.inf if str(h) == "inf" else float(h)


def share_table(rows: list) -> pd.DataFrame:
    """Rows from share_above_threshold (each with a 'horizon' key) -> DataFrame sorted by horizon."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["horizon"] = df["horizon"].astype(str)
    order = sorted(df["horizon"].unique(), key=_horizon_key)
    df["horizon"] = pd.Categorical(df["horizon"], categories=order, ordered=True)
    return df.sort_values("horizon").reset_index(drop=True)


def plot_share_above_threshold(df: pd.DataFrame, time_axis: str = "case_dt", title: Optional[str] = None):
    """Share above the cut per horizon: all subjects, positives and negatives, with Wilson 95% CIs.
    The dotted line is the prevalence (the share of positives)."""
    import matplotlib.pyplot as plt

    threshold = float(df["threshold"].iloc[0])
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    series = (("all", "all subjects", _ALL_COLOR, "-", "o", 2.2),
              ("pos", "positives (= sensitivity)", _POS_COLOR, "-", "o", 1.6),
              ("neg", "negatives (= 1 − specificity)", _NEG_COLOR, "--", "s", 1.6))
    for key, label, color, ls, mk, lw in series:
        y = df[f"share_{key}"].to_numpy(float)
        err = np.vstack([y - df[f"share_{key}_lo"].to_numpy(float),
                         df[f"share_{key}_hi"].to_numpy(float) - y])
        err = np.where(np.isnan(err), np.nan, np.clip(err, 0.0, None))   # matplotlib refuses negatives
        ax.errorbar(x, y, yerr=err, color=color, ls=ls, marker=mk, ms=4.5, lw=lw,
                    elinewidth=0.9, capsize=2.5, label=label)
    # direct label for the headline series, at its last point
    y_last = float(df["share_all"].iloc[-1])
    ax.annotate(f"{100 * y_last:.0f}%", (x[-1], y_last), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8.5, color="0.2")
    ax.plot(x, df["prevalence"].to_numpy(float), color="0.45", lw=0.9, ls=":", label="prevalence")
    ax.axhline(0.5, color="0.75", lw=0.8, ls="-", zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels([str(h) for h in df["horizon"]])
    ax.set_xlim(-0.4, len(df) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"horizon (rows with {time_axis} before it; last row per subject)")
    ax.set_ylabel(f"share of subjects with p ≥ {threshold:.3g}")
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    if title:
        ax.set_title(title, fontsize=10)
    n_txt = ", ".join(f"{h}: {n}" for h, n in zip(df["horizon"], df["n"]))
    fig.text(0.99, 0.01, f"subjects per horizon — {n_txt} · bars: Wilson 95% CI",
             ha="right", va="bottom", fontsize=7, color="0.4")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig
