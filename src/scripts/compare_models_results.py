"""Compare the models trained by compare_DL_models.py.

python -m src.scripts.compare_models_results --comparison_dir <dir> \
    --modality X_window+digit_window --split val --axis case_dt --threshold youden --metric roc_auc

For every run in <dir>: the summary.pkl metrics (all censoring horizons) at the chosen
threshold, the overlay of the binned metric, and when that curve separates from its null
value before diagnosis. See src/utils/model_comparison.

For case_dt and censoring_dt, report.html summarizes saved AP at each cutoff. Ranking defaults to
all negative cutoffs. Set --score_times -5 -3 or --score_window -5 0 to choose
the grid. Repeat --effect_window NAME START END for additional C0 comparisons.
Intervals include both endpoints. Only fully contained saved bins contribute to
the binned mean and separation analysis.

Each run is read from posthoc_analysis_calibrated if it has it, otherwise from
posthoc_analysis. Use --posthoc_folder to read only one of them.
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
    p.add_argument("--axis", type=str, default="case_dt", help="case_dt, censoring_dt, age (no report.html for age)")
    p.add_argument("--threshold", type=str, default="youden",
                   help="youden, target_sensitivity, fixed, ...")
    p.add_argument("--posthoc_folder", type=str, default="auto",
                   help="auto (calibrated if available, otherwise uncalibrated), or the folder to read for "
                        "all runs: posthoc_analysis, posthoc_analysis_calibrated, ...")
    p.add_argument("--metric", type=str, default="roc_auc", choices=sorted(NULL_VALUES),
                   help="binned metric to overlay and test for separation")
    p.add_argument("--upperbound", type=str, default="0",
                   help="binned_metrics_upperbound=<x>.npz to use; 0 = data before diagnosis")
    p.add_argument("--band", type=str, default="pointwise", choices=["pointwise", "simultaneous"],
                   help="band used for the separation marked on the plot (the table has both)")
    p.add_argument("--t_min", type=float, default=float("-inf"), help="start of binned analysis")
    p.add_argument("--t_max", type=float, default=0.0, help="end of binned analysis")
    p.add_argument("--out_dir", type=str, default=None,
                   help="default: <comparison_dir>/model_comparison/<split>/<modality>/axis_<axis>/threshold_<t>")
    p.add_argument("--relative", action="store_true",
                   help="show changes as 100 * (value - reference) / reference at each cutoff")
    p.add_argument("--exclude_groups", nargs="+", action="extend", default=[], metavar="GROUP",
                   help="omit YAML parent folders from all comparisons, e.g. encoder sampling")
    p.add_argument("--reference", help="run ID (identity/checkpoints/v_40) or YAML and key "
                   "(mixer/pooling.yaml:1). Default: config 0 of each YAML")
    ranking = p.add_mutually_exclusive_group()
    ranking.add_argument("--score_times", type=float, nargs="+",
                         help="exact saved AP cutoffs required for ranking")
    ranking.add_argument("--score_window", type=float, nargs=2, metavar=("START", "END"),
                         help="rank over saved AP cutoffs in this inclusive range")
    p.add_argument("--effect_window", action="append", nargs=3, metavar=("NAME", "START", "END"),
                   help="repeat to compare mean AP changes vs C0 over named inclusive ranges")
    args = p.parse_args()
    args.windows = {}
    
    for name, start, end in args.effect_window or []:
        if name in args.windows or name == "Selection":
            p.error(f"duplicate or reserved window name: {name}")
        try:
            args.windows[name] = (float(start), float(end))
        except ValueError:
            p.error("effect window bounds must be numbers")
    return args


def main():
    a = get_args()
    compare_models(a.comparison_dir, modality=a.modality, split=a.split, axis=a.axis,
                   threshold=a.threshold, metric=a.metric, upperbound=a.upperbound,
                   band=a.band, t_max=a.t_max, out_dir=a.out_dir, configs_folder=a.configs_folder,
                   t_min=a.t_min, score_times=a.score_times, score_window=a.score_window,
                   effect_windows=a.windows, reference=a.reference,
                   relative=a.relative, exclude_groups=a.exclude_groups,
                   posthoc_folder=a.posthoc_folder)


if __name__ == "__main__":
    main()
