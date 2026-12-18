"""Compare the models trained by compare_DL_models.py.

python -m src.scripts.compare_models_results --comparison_dir <dir> \
    --modality X_window+digit_window --split val --axis case_dt --threshold youden --metric roc_auc

For every run in <dir>: the summary.pkl metrics (all censoring horizons) at the chosen
threshold, the overlay of the binned metric, and when that curve separates from its null
value before diagnosis. See src/utils/model_comparison.

For case_dt open report.html in the output directory. Ranking averages AP at
-15, -10 and -5 years by default, falling back to available negative cutoffs
if incomplete. Each cutoff uses the last observation strictly before it.
With dated predictions, cohorts are matched across models per cutoff. Five-year
bins use the last prediction in [start, end) per ID. Cluster resampling keeps
matched sets with shared people together. Intervals describe evaluation sampling
uncertainty for fitted models. Each change includes all overrides vs its YAML C0.
Existing summary AP uses the saved cohorts when dated predictions are unavailable.
"""
import argparse

import matplotlib
matplotlib.use("Agg")

from src.utils.model_comparison import compare_models, NULL_VALUES


def get_args():
    p = argparse.ArgumentParser(description="Compare the models of a comparison folder")
    p.add_argument("--comparison_dir", type=str,
                   default="/home/a_morelli/models/model_training_logs/PD/comparisons_DL/comparison_16_12_26",
                   help="folder given to compare_DL_models.py --comparison_dir")
    p.add_argument("--configs_folder", default="configs/comparison_DL",
                   help="training YAML directory for comparing each run with config 0")
    p.add_argument("--modality", type=str, default="X_window+digit_window+text_window",
                   help="evaluation subfolder, e.g. X_window+digit_window")
    p.add_argument("--split", type=str, default="val", choices=["val", "test"])
    p.add_argument("--axis", type=str, default="case_dt", help="case_dt, censoring_dt, age")
    p.add_argument("--threshold", type=str, default="youden",
                   help="youden, target_sensitivity, fixed, ...")
    p.add_argument("--metric", type=str, default="roc_auc", choices=sorted(NULL_VALUES),
                   help="binned metric to overlay and test for separation")
    p.add_argument("--upperbound", type=str, default="0",
                   help="binned_metrics_upperbound=<x>.npz to use; 0 = data before diagnosis")
    p.add_argument("--band", type=str, default="pointwise", choices=["pointwise", "simultaneous"],
                   help="band used for the separation marked on the plot (the table has both)")
    p.add_argument("--t_max", type=float, default=0.0, help="end of the separation window")
    p.add_argument("--out_dir", type=str, default=None,
                   help="default: <comparison_dir>/model_comparison/<split>/<modality>/axis_<axis>/threshold_<t>")
    p.add_argument("--bootstrap", type=int, default=500,
                   help="paired cluster replicates for AP changes, 0 to disable")
    p.add_argument("--dates_csv", help="optional CSV with unique_id, slot (zero-based), case_dt")
    p.add_argument("--score_times", type=float, nargs="+", default=[-15, -10, -5],
                   help="negative years for ranking on the case_dt axis")
    args = p.parse_args()
    if args.bootstrap < 0 or any(t >= 0 for t in args.score_times):
        p.error("bootstrap must be nonnegative and score times must be negative")
    return args


def main():
    a = get_args()
    compare_models(a.comparison_dir, modality=a.modality, split=a.split, axis=a.axis,
                   threshold=a.threshold, metric=a.metric, upperbound=a.upperbound,
                   band=a.band, t_max=a.t_max, out_dir=a.out_dir, configs_folder=a.configs_folder,
                   n_boot=a.bootstrap, dates_path=a.dates_csv, score_times=a.score_times)


if __name__ == "__main__":
    main()
