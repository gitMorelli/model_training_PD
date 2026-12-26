"""Permutation importance measured on the subject-level metric.

Columns of a group are shuffled together across the rows of the evaluation
set, the rows are re-predicted and re-aggregated to subjects, and the drop in
subject-level PR-AUC (or ROC-AUC) is the importance. At the subject level this
is ordinary grouped permutation importance; at the questionnaire / modality
level it measures what the property contributes to the final subject score.

group_by
    "prop"   one group per property (the part after "|"); the context one-hot
             columns form a single "context" group
    "key"    one group per block (the part before "|"), e.g. digit_original_q3
    "column" every column alone
With "prop" and "key" every covariate is one group, e.g. "cov|age_q*".
"""
from typing import Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

from .aggregation import aggregate_to_subject
from .covariates import COVARIATE_PREFIX, covariate_of
from .pipeline import predict_positive_proba
from .rows import CONTEXT_PREFIX, RowSet

_METRICS = {"pr_auc": average_precision_score, "roc_auc": roc_auc_score}


def column_groups(names, group_by: str = "prop") -> dict:
    groups = {}
    for j, n in enumerate(names):
        n = str(n)
        if n.startswith(CONTEXT_PREFIX):
            g = "context"
        elif n.startswith(COVARIATE_PREFIX) and group_by in ("prop", "key"):
            g = covariate_of(n)
        elif group_by == "prop":
            g = n.split("|", 1)[1] if "|" in n else n
        elif group_by == "key":
            g = n.split("|", 1)[0]
        elif group_by == "column":
            g = n
        else:
            raise ValueError("group_by must be 'prop', 'key' or 'column'")
        groups.setdefault(g, []).append(j)
    return groups


def _score(pipeline, X, rows: RowSet, method, threshold, fallback, metric):
    p = predict_positive_proba(pipeline, X)
    fr = aggregate_to_subject(rows.uid, p, rows.subjects, method, threshold, fallback)
    return _METRICS[metric](fr["true_label"], fr["probability_1"])


def _group_drops(pipeline, rows, cols, n_repeats, seed, baseline, method, threshold,
                 fallback, metric):
    rng = np.random.default_rng(seed)
    X = rows.X.copy()
    orig = rows.X[:, cols]
    drops = np.empty(n_repeats)
    for i in range(n_repeats):
        X[:, cols] = orig[rng.permutation(len(X))]
        drops[i] = baseline - _score(pipeline, X, rows, method, threshold, fallback, metric)
    return drops


def subject_permutation_importance(pipeline, rows: RowSet, config: dict,
                                   fallback: Optional[float] = None, group_by: str = "prop",
                                   n_repeats: int = 10, metric: str = "pr_auc",
                                   seed: int = 0, n_jobs: int = 1) -> pd.DataFrame:
    agg = config["aggregation"]
    method = agg["method"]
    threshold = agg["threshold"] if agg["threshold"] is not None else 0.5
    groups = column_groups(rows.names, group_by)
    baseline = _score(pipeline, rows.X, rows, method, threshold, fallback, metric)
    print(f"[importance] baseline subject {metric} = {baseline:.4f}; "
          f"{len(groups)} groups x {n_repeats} repeats")

    seeds = np.random.SeedSequence(seed).spawn(len(groups))
    drops = Parallel(n_jobs=n_jobs)(
        delayed(_group_drops)(pipeline, rows, cols, n_repeats, s, baseline, method,
                              threshold, fallback, metric)
        for cols, s in zip(groups.values(), seeds))
    drops = np.vstack(drops)
    return (pd.DataFrame({
        "group": list(groups.keys()),
        "n_columns": [len(c) for c in groups.values()],
        "importance_mean": drops.mean(axis=1),
        "importance_std": drops.std(axis=1),
    }).sort_values("importance_mean", ascending=False, ignore_index=True))
