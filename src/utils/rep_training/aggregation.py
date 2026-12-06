"""Row-level probabilities -> one score per subject.

Models trained at the questionnaire or modality level output one probability per
row; everything is compared at the subject level, so the row probabilities of a
subject are pooled into one score.

methods
    mean        average of P(y=1) (default)
    median      median of P(y=1)
    max         highest P(y=1) ("any row looks positive")
    logit_mean  average in logit space, i.e. a geometric mean of the odds;
                less dominated by a single extreme row than "mean"
    majority    majority vote: score = fraction of rows with P(y=1) >= threshold,
                label = score > 0.5 (ties broken by the mean probability).
                The score only takes values k/n, so PR-AUC has many ties.
    none        identity; only valid when every subject has exactly one row
                (subject level).

A subject with no row (all its blocks missing/masked) gets ``fallback`` as its
score, by default the positive rate of the training subjects, i.e. "no
information". Their count is reported in ``n_rows == 0``.
"""
from typing import Optional

import numpy as np
import pandas as pd

AGG_METHODS = ("mean", "median", "max", "logit_mean", "majority", "none")
_EPS = 1e-6


def _agg_scores(df: pd.DataFrame, method: str, threshold: float) -> pd.DataFrame:
    g = df.groupby("uid", sort=False)["p"]
    n = g.size()
    if method in ("mean", "none"):
        score = g.mean()
    elif method == "median":
        score = g.median()
    elif method == "max":
        score = g.max()
    elif method == "logit_mean":
        p = df["p"].clip(_EPS, 1 - _EPS)
        z = np.log(p / (1 - p)).groupby(df["uid"], sort=False).mean()
        score = 1.0 / (1.0 + np.exp(-z))
    elif method == "majority":
        score = (df["p"] >= threshold).groupby(df["uid"], sort=False).mean()
    else:
        raise ValueError(f"unknown aggregation {method!r}; use one of {AGG_METHODS}")

    out = pd.DataFrame({"score": score, "n_rows": n})
    if method == "majority":
        mean_p = g.mean()
        tie = np.isclose(out["score"], 0.5)
        out["label"] = (out["score"] > 0.5).astype(int)
        out.loc[tie, "label"] = (mean_p[tie] >= threshold).astype(int)
    else:
        out["label"] = (out["score"] >= threshold).astype(int)
    return out


def aggregate_to_subject(row_uid, row_prob, subjects: pd.DataFrame,
                         method: str = "mean", threshold: float = 0.5,
                         fallback: Optional[float] = None) -> pd.DataFrame:
    """Subject-level prediction frame.

    row_uid, row_prob : one entry per row
    subjects          : DataFrame with columns uid, y (every subject to score,
                        including those that have no row)
    fallback          : score for subjects without rows (default 0.5 if None)

    Returns the same columns as the old ``_predict_frame`` (unique_id,
    true_label, predicted_label, probability_0, probability_1) plus n_rows,
    so ``analyze_results`` can be used unchanged.
    """
    rows = pd.DataFrame({"uid": np.asarray(row_uid), "p": np.asarray(row_prob, dtype=float)})
    if method == "none" and rows["uid"].duplicated().any():
        raise ValueError("aggregation 'none' needs one row per subject")
    agg = _agg_scores(rows, method, threshold)

    fb = 0.5 if fallback is None else float(fallback)
    out = subjects[["uid", "y"]].merge(agg, left_on="uid", right_index=True, how="left")
    missing = out["score"].isna()
    out.loc[missing, "score"] = fb
    out.loc[missing, "label"] = int(fb >= threshold)
    out["n_rows"] = out["n_rows"].fillna(0).astype(int)

    return pd.DataFrame({
        "unique_id": out["uid"].to_numpy(),
        "true_label": out["y"].to_numpy().astype(int),
        "predicted_label": out["label"].to_numpy().astype(int),
        "probability_0": 1.0 - out["score"].to_numpy(),
        "probability_1": out["score"].to_numpy(),
        "n_rows": out["n_rows"].to_numpy(),
    })
