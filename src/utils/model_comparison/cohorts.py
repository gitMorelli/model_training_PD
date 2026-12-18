"""Recompute AP on the same IDs per horizon, with paired cluster resampling."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import average_precision_score


def _steps(run, split, modality, dates):
    path = Path(run.run_dir) / f"evaluation_on_{split}" / modality / "per_step_predictions.csv"
    df = pd.read_csv(path, dtype={"unique_id": str})
    if "predicted_label" in df:
        df = df.dropna(subset=["predicted_label"])
    if dates is not None:
        df = df.drop(columns="case_dt", errors="ignore").merge(
            dates, on=["unique_id", "slot"], validate="many_to_one")
    elif "list_of_ids_paths" in run.exp_params:
        # Use the same authoritative time axis and split as post_hoc_analysis.
        from src.scripts.post_hoc_analysis import load_external_data
        df = load_external_data(df.drop(columns="case_dt", errors="ignore"),
                                run.exp_params, {"split_to_examine": split})
    df = df[["unique_id", "case_dt", "true_label", "probability_1"]].dropna()
    if not df.true_label.isin([0, 1]).all() or not df.probability_1.between(0, 1).all():
        raise ValueError("expected binary labels and probabilities")
    return df


def _clusters(ids):
    # Link matched sets that share any person, including across horizons.
    parts = [uid.rsplit("_", 1) for uid in ids]
    people = pd.factorize(pd.Index([p[0] for p in parts]))[0]
    groups = pd.factorize(pd.Index([p[1] if len(p) == 2 else p[0] for p in parts]))[0]
    groups += people.max() + 1
    size = int(groups.max()) + 1
    graph = coo_matrix((np.ones(len(ids)), (people, groups)), shape=(size, size))
    count, labels = connected_components(graph, directed=False)
    return count, pd.Series(labels[people], index=ids)


def _weighted_ap(y, scores, weights):
    """Average precision for a batch of resamples, grouping tied scores."""
    order = np.argsort(-scores)
    ends = np.r_[np.diff(scores[order]) != 0, True]
    w = weights[:, order]
    tp = np.cumsum(w * y[order], axis=1)[:, ends]
    n = np.cumsum(w, axis=1)[:, ends]
    precision = tp / np.maximum(n, 1)
    positives = tp[:, -1]
    result = (precision * np.diff(tp, prepend=0, axis=1)).sum(axis=1) / np.maximum(positives, 1)
    result[(positives == 0) | (positives == n[:, -1])] = np.nan
    return result


def common_scores(runs, split, modality, horizons, n_boot, dates_path=None):
    """Each horizon uses the intersection across all models. Draw clusters once per replicate."""
    dates = None
    if dates_path:
        dates = pd.read_csv(dates_path, dtype={"unique_id": str})[["unique_id", "slot", "case_dt"]]
    frames = {}
    bins = {f"bin{end}": end for end in (-15, -10, -5, 0)}
    for run in runs.itertuples():
        df = _steps(run, split, modality, dates)
        for t in [*horizons, *bins]:
            if t in bins:
                end = bins[t]
                eligible = df[(df.case_dt >= end - 5) & (df.case_dt < end)]
            else:
                eligible = df[df.case_dt < float(t)]
            latest = eligible.loc[eligible.groupby("unique_id").case_dt.idxmax()].set_index("unique_id")
            if t not in frames:
                frames[t] = latest[["true_label"]].copy()
            shared = frames[t].index.intersection(latest.index)
            if (frames[t].loc[shared, "true_label"] != latest.loc[shared, "true_label"]).any():
                raise ValueError(f"inconsistent labels for {run.run}")
            frames[t] = frames[t].loc[shared]
            frames[t][run.run] = latest.loc[shared, "probability_1"]

    ids = pd.Index(sorted(set().union(*(set(f.index) for f in frames.values()))))
    if not len(ids):
        raise ValueError("no common dated predictions")
    count, clusters = _clusters(ids)
    scores, boot, counts = {}, {}, {}
    for t, frame in frames.items():
        y = frame.true_label.to_numpy(dtype=float)
        counts[t] = (len(y), y.mean() if len(y) else np.nan)
        scores[t] = np.full(len(runs), np.nan)
        if frame.true_label.nunique() != 2:
            continue
        matrix = frame[runs.run].to_numpy(dtype=float).T
        scores[t] = np.array([average_precision_score(y, s) for s in matrix])
        if not n_boot or (t not in bins and float(t) > 0) or clusters.loc[frame.index].nunique() < 2:
            continue
        rng = np.random.default_rng(42)
        samples = np.empty((n_boot, len(runs)))
        group = clusters.loc[frame.index].to_numpy()
        batch = max(1, min(64, 500000 // max(len(y), count)))
        for start in range(0, n_boot, batch):
            size = min(batch, n_boot - start)
            w = rng.multinomial(count, np.full(count, 1 / count), size=size)[:, group]
            for j, s in enumerate(matrix):
                samples[start:start + size, j] = _weighted_ap(y, s, w)
        boot[t] = samples
    binned = []
    for t, end in bins.items():
        values = scores.pop(t)
        n, prevalence = counts.pop(t)
        draws = boot.pop(t, None)
        for i, run in enumerate(runs.run):
            low = high = np.nan
            if draws is not None and np.isfinite(draws[:, i]).sum() >= max(30, .8*n_boot):
                low, high = np.nanpercentile(draws[:, i], [2.5, 97.5])
            binned.append(dict(run=run, metric="pr_auc", bin_low=end-5, bin_high=end,
                               center=end-2.5, estimate=values[i], n=n, prevalence=prevalence,
                               ci_low=low, ci_high=high))
    return pd.DataFrame(scores), boot, counts, pd.DataFrame(binned)
