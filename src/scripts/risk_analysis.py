"""Risk-model evaluation plots from the per-step predictions of PD_model_evaluation.py.

    python -m src.scripts.risk_analysis --pred <eval dir>/<group>/per_step_predictions.csv
        [--intervals risk_intervals.json] [--cuts 2 5 10 20] [--horizon 10]
        [--out <dir>] [--n-boot 500] [--seed 0] [--keep-missing-modality]

Writes to <dir of the csv>/risk_analysis unless --out is given: one CSV and one PNG per
analysis plus summary.json. See src/utils/evaluation/risk_analysis.py for the definitions.
"""
import argparse
import json

from src.utils.evaluation.risk_analysis import run_risk_analysis


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True, help="per_step_predictions.csv of a risk model")
    p.add_argument("--intervals", default=None, help="risk_intervals.json (default: next to --pred)")
    p.add_argument("--cuts", type=float, nargs="+", default=None, help="interval edges, overrides the json")
    p.add_argument("--horizon", type=float, default=None, help="years, must be a cut (default: from the json)")
    p.add_argument("--out", default=None, help="output folder (default: <csv dir>/risk_analysis)")
    p.add_argument("--n-boot", type=int, default=500, help="subject-bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-missing-modality", action="store_true",
                   help="keep steps with has_modality_data == False (subset groups)")
    return p.parse_args()


if __name__ == "__main__":
    args = get_args()
    summary = run_risk_analysis(args.pred, out_dir=args.out, intervals_json=args.intervals, cuts=args.cuts,
                                horizon=args.horizon, n_boot=args.n_boot, seed=args.seed,
                                require_present=not args.keep_missing_modality)
    print(json.dumps({k: summary[k] for k in ("rows", "n_subjects", "n_case_images", "n_control_images", "km")},
                     indent=2, default=float))
