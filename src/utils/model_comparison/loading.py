"""Read the post-hoc outputs of one run.

<run_dir>/evaluation_on_<split>/<modality>/<posthoc_folder>/axis_<axis>/
    summary.pkl                                   {censoring: {threshold: {metric: value}}}
    binned_metrics/threshold_<t>/binned_metrics_upperbound=<u>.npz

<posthoc_folder> is posthoc_analysis, or posthoc_analysis_calibrated when post_hoc_analysis
ran with calibration.
"""
import math
import os
import pickle

import pandas as pd

from src.utils.evaluation.binned_metrics import load_binned_metrics


RAW_FOLDER = "posthoc_analysis"
CALIBRATED_FOLDER = "posthoc_analysis_calibrated"


def posthoc_dir(run_dir, split, modality, axis, posthoc_folder=RAW_FOLDER):
    return os.path.join(run_dir, f"evaluation_on_{split}", modality, posthoc_folder, f"axis_{axis}")


def find_posthoc_folder(run_dir, split, modality, axis):
    """Post-hoc folder to read for a run: calibrated if available, otherwise uncalibrated.

    A folder with summary.pkl wins over one without (interrupted analysis). None if the run
    has neither for this split / modality / axis.
    """
    found = [f for f in (CALIBRATED_FOLDER, RAW_FOLDER)
             if os.path.isdir(posthoc_dir(run_dir, split, modality, axis, f))]
    complete = [f for f in found
                if os.path.isfile(os.path.join(posthoc_dir(run_dir, split, modality, axis, f), "summary.pkl"))]
    return next(iter(complete + found), None)


def censoring_label(value):
    """Same label for -5, -5.0, '-5' (val keys are numbers, test keys folder names)."""
    v = float(value)
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return str(int(v)) if v.is_integer() else f"{v:g}"


def censoring_sort_key(label):
    return float(label)


def load_summary(run_dir, split, modality, axis, posthoc_folder=RAW_FOLDER):
    """Long table: censoring, threshold, metric, value. None if the run has no summary."""
    path = os.path.join(posthoc_dir(run_dir, split, modality, axis, posthoc_folder), "summary.pkl")
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        summary = pickle.load(f)
    rows = [dict(censoring=censoring_label(c), threshold=t, metric=m, value=v)
            for c, per_t in summary.items() for t, metrics in per_t.items()
            for m, v in metrics.items()]
    return pd.DataFrame(rows, columns=["censoring", "threshold", "metric", "value"])


def binned_metrics_path(run_dir, split, modality, axis, threshold, upperbound, posthoc_folder=RAW_FOLDER):
    return os.path.join(posthoc_dir(run_dir, split, modality, axis, posthoc_folder), "binned_metrics",
                        f"threshold_{threshold}",
                        f"binned_metrics_upperbound={censoring_label(upperbound)}.npz")


def load_binned(run_dir, split, modality, axis, threshold, upperbound, posthoc_folder=RAW_FOLDER):
    """`binned_metrics` result saved by post_hoc_analysis, or None if missing."""
    path = binned_metrics_path(run_dir, split, modality, axis, threshold, upperbound, posthoc_folder)
    return load_binned_metrics(path) if os.path.isfile(path) else None
