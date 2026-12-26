"""Compare the models of a comparison folder (built by src/scripts/compare_DL_models.py).

    from src.utils.model_comparison import compare_models
    out = compare_models(comparison_dir, modality="X_window+digit_window", split="val",
                         axis="case_dt", threshold="youden", metric="roc_auc")
"""
from .discovery import find_runs
from .loading import load_summary, load_binned, binned_metrics_path, posthoc_dir, find_posthoc_folder
from .separation import separation_times, NULL_VALUES
from .report import compare_models
