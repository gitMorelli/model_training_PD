"""Train on stored representations / handwriting features with a choice of row
level and a person-grouped k-fold hyperparameter search.

mode = "cv"       k-fold search on the train split (folds grouped on the person
                  part XXX of XXX_YY), the best configuration by subject-level
                  PR-AUC is refitted on all of train and tested once on val.
mode = "holdout"  fit `holdout_config` on train, test on val (no search).

Everything about the search lives in `search_space` (see
src/utils/rep_training/search.py for the format and all options).

    python -u -m src.scripts.t_on_representations_cv
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np


from src.utils.data_loading import return_file_paths, load_FE_files
from src.utils.evaluation import analyze_results
from src.utils.file_utils import tee_stdout
from src.utils.rep_training import (copy_summary, cross_validate_search, describe,
                                    fit_and_evaluate, subject_permutation_importance,
                                    subsample_persons)
from src.utils.rep_training.data import next_version_dir, prepare_long_df, save_pickle
from src.utils.training_utils import get_hyperparameter_grid, get_holdout_config

RESUME_DIR = "/home/a_morelli/models/model_training_logs/PD/feature_extraction/from_shards/09-12-26/trained_models/cv_xgb/v_11"

params = {
    # ---- resume an interrupted run --------------------------------------------
    # Run folder (…/trained_models/cv_<model>/v_N) of an interrupted "cv" run, or None.
    # Every cv run saves a checkpoint there; with resume_dir (or --resume) the finished
    # configurations are not run again. Settings, data and folds must be unchanged.
    "resume_dir": RESUME_DIR, #RESUME_DIR, #os.path.join(RESUME_DIR) or none 

    "mode": "cv",                         # "cv" | "holdout"
    "type_of_repr": "feature",            # representation, feature
    "problem": "PD",
    "model": "shards", #or shards, dataloader (for features)
    #clip-vit-large-patch14-inter
    "seed": 42,

    "class_col": "diag_park_final1_quest",
    "grouped": False,                     # kept for prepare_exclusion_sets_PD
    "filter_missing": "last_q",

    "balanced_data": False,
    "balance_validation": False,
    "balancing_factor": 3,
    "mask_features": True, 
    "copy_col": "copy",
    # dtype of the feature vectors and of every training matrix built from them.
    # float32 halves the memory (XGBoost works in float32 anyway); "float64" = old behaviour
    "rep_dtype": "float32",
    "selected_modalities": ["X","number","hand","hand_sentences_full"],#hand_sentences_full, hand, X, number, number_random
    #automatically set to [X_original, number_original, hand_original] if pattern_sampler==none, otherwise to these
    "drop_cols": ['median'], #[list of aggregate columns to drop], ['median']

    "censor_time": "pre_diagnosis" ,#"all_matched", #if any of these is none -> pattern sampler cannot be built and returns none (in data.py)
    "filter_modality": "digit_ordered", #is automatically matched to the available modality names (eg if i use old format i.e. pattern_sampler==none -> digit becomes digit_original)
    "time_axis": "case", # "case", (set to none to use the questinonaire_to_keep approach [non-balanced selection])
    "case_pattern_matching": "random_controls",
    "match_modality_pattern": True, #not used
    "match_num_chunks": True, #not used

    # ---- search -----------------------------------------------------------
    "selected_model": "xgb",              # fixed for the whole search; logreg, rf, xgb, lgbm, catboost, mlp
    "n_splits": 5,
    "n_repeats": 1,                       # >1 = repeated grouped k-fold, steadier ranking
    "select_by": "mean_pr_auc",           # "mean_pr_auc" | "pooled_pr_auc"
    "n_jobs": 4,                          # CV: parallel (config, fold) fits, 1 thread each;
                                          # final / holdout fit and importance: n_jobs threads
                                          # / workers. Match --cpus-per-task
    "person_sep": "_",                    # XXX_YY -> XXX (split on the last separator)
    # Augmented copies: column in the long df, 0 = original missing pattern, 1..k = copies
    # with the same subject_id. Used for training at the subject level only; every score
    # (held-out folds, val) is on the originals. Absent column = no copies.
    "copy_col": "copy",
    "copies_per_person": 2,   # number of copies per person (0 = no copies, use own), None = all availabel copies

    "search_space": {
        "model_params": {
        },
        "data": {
            "row_level": ["subject","modality"], # "questionnaire", "modality"],
            "combine": ["concat", "mod"],# "mod", "mean"],   # per level, invalid ones are collapsed
            "add_context": [True], # appends one-hot columns telling the model which questionnaire
                                    #(and, for the modality level, which modality) a row comes from
        },

        "preprocessing": [
            {"impute": ["median",None], "use_pca": [False], "max_nan_frac": [0.95],
             "fit_preprocessing_on": ["all"]},     # "original": only with copies
            {"impute": ["median"], "use_pca": [True], "n_components": [0.95], #N_components can also be int
             "max_nan_frac": [0.95], "fit_preprocessing_on": ["all"]},
        ],
        #fit_preprocessing_on -> "all": the preprocessing learns from the same rows as the model; "original": the preprocessing learns only from copy 0
        # impute: None | "mean" | "median" | "most_frequent" | "zero" | "constant" | "knn"
        #   "constant" fills with "fill_value" (default -999.0), e.g.
        #   {"impute": ["constant"], "fill_value": [-999.0], "use_pca": [False]}
        # "add_indicator": [False, True] adds a 0/1 "was missing" column per feature
        #   with missing values (mainly useful for logreg; ignored without an imputer)

        # "subject": every subject weighs 1 (copies share it); "none": copies also oversample
        # train_on "copies": train on the sampled patterns (copies 1..k), copy 0 (own
        # pattern) only for out-of-fold / val scores; "all" also trains on copy 0
        "training": {"row_weighting": ["subject", "none"], "train_on": ["copies"]},
        "aggregation": {"method": ["mean"], "threshold": [0.5]}, #mean,majority
    },

    # used when mode == "holdout" (missing keys take the package defaults)
    "holdout_config": {
        "data": {"row_level": "subject", "combine": "concat"},
        "preprocessing": {"max_nan_frac": 0.95},
        # train_on: the pattern copies only (copy 0 is for scoring) 
        # rwo_weighting: subject = weigh every subject once, so cases with ~10 copies are not over-weighted on top of ; None = same weight to every row
        # scale_pos_weight (no effect without copies)
        "training": {"train_on": "copies", "row_weighting": "none"}, 
        "model_params": {},
    },

    # ---- importance on val, measured on subject-level PR-AUC ----------------
    "importance": False,
    "importance_group_by": "prop",        # prop | key | column
    "importance_repeats": 10,

    # ---- quick test on the real data, without the full search ---------------
    # Runs the whole script (loading, masking, copies, CV, final fit, analysis) on a
    # fraction of the persons, with few folds and few configs. Also: --debug.
    "debug": {
        "enabled": False,
        "frac_persons": 0.2,    # fraction of persons kept in each split (cases kept apart)
        "n_splits": 2,
        "max_configs": 6,       # one per data setting (row level / combine) first, then random
        "importance": False,    # permutation importance is slow; off in debug runs
    },
}

VERBOSE = True


def main():
    args = load_args()
    params["n_jobs"] = args.num_workers if args.num_workers is not None else params["n_jobs"]
    if args.debug:
        params["debug"]["enabled"] = True
    if args.resume:
        params["resume_dir"] = args.resume
    dbg = params["debug"] if params["debug"]["enabled"] else None
    print(f"using {params['n_jobs']} workers", flush=True)
    params["list_of_ids_paths"], params["data_folder"], params["grid_dict_path"] = return_file_paths(
    params["problem"], False, False)

    params['input_file_path'] = load_FE_files(params["type_of_repr"], params["model"])
    params["source_path"] = os.path.dirname(params['input_file_path'])
    get_hyperparameter_grid(params)  # fills params["search_space"]["model_params"] in place
    # (no `params = ...` here: assigning makes `params` local to main and the first
    # line of main raises UnboundLocalError)

    start = time.time()
    df, prop_names, _ = prepare_long_df(params, verbose=VERBOSE)
    print(f"----- > data ready in {time.time() - start:.1f}s", flush=True)

    n_splits, n_repeats, max_configs = params["n_splits"], params["n_repeats"], None
    do_importance = params.get("importance")
    if dbg:
        print(f"===== DEBUG RUN: {dbg} =====")
        df = subsample_persons(df, dbg["frac_persons"], params["seed"], params["person_sep"],
                               class_col=params["class_col"])
        n_splits, n_repeats, max_configs = dbg["n_splits"], 1, dbg["max_configs"]
        do_importance = do_importance and dbg["importance"]

    resume_dir = params.get("resume_dir")
    if resume_dir:
        if not os.path.isfile(os.path.join(resume_dir, "cv_checkpoint_meta.json")):
            raise FileNotFoundError(f"{resume_dir} has no checkpoint (cv_checkpoint_meta.json)")
        save_dir = resume_dir
    else:
        save_dir = next_version_dir(os.path.join(
            params["source_path"], "trained_models",
            f"{'debug_' if dbg else ''}cv_{params['selected_model']}"))
    common = dict(model=params["selected_model"], class_col=params["class_col"],
                  seed=params["seed"])

    with tee_stdout(os.path.join(save_dir, "stats.txt"), mode="a" if resume_dir else "w"):
        if resume_dir:
            print(f"\n===== RESUMED {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
        print(f"saving to {save_dir}")
        if params["copy_col"] in df.columns:
            copy_summary(df, params["class_col"], params["copy_col"])
        layout = None
        if params["mode"] == "cv":
            search = cross_validate_search(
                df, search_space=params["search_space"], prop_names=prop_names,
                n_splits=n_splits, n_repeats=n_repeats, max_configs=max_configs,
                person_id_fn=params["person_sep"], select_by=params["select_by"],
                n_jobs=params["n_jobs"], copy_col=params["copy_col"], verbose=VERBOSE,
                checkpoint_dir=save_dir, **common)
            search.results.to_csv(os.path.join(save_dir, "cv_results.csv"), index=False)
            search.best_oof.to_csv(os.path.join(save_dir, "cv_oof_best.csv"), index=False)
            config, layout = search.best_config, search.layout
            cv_row = search.results.iloc[0]
            print(f"\nCV estimate of the selected config: PR-AUC {cv_row['mean_pr_auc']:.4f} "
                  f"± {cv_row['std_pr_auc']:.4f} (pooled {cv_row['pooled_pr_auc']:.4f})")
        elif params["mode"] == "holdout":
            get_holdout_config(params)  # fills params["holdout_config"] in place
            config = params["holdout_config"]
        else:
            raise ValueError(f"unknown mode {params['mode']!r}")

        # model_n_jobs: the single final fit uses n_jobs threads (xgb would otherwise
        # follow OMP_NUM_THREADS=1 from the launcher and train on one thread)
        final = fit_and_evaluate(df, config, layout=layout, prop_names=prop_names,
                                 copy_col=params["copy_col"], model_n_jobs=params["n_jobs"],
                                 verbose=VERBOSE, **common)
        print(f"\nFinal config: {describe(final.config)}")
        with open(os.path.join(save_dir, "best_config.json"), "w") as f:
            json.dump(final.config, f, indent=2, default=str)

        res = final.results_df
        probs = res[["probability_0", "probability_1"]].to_numpy()
        analyze_results(probs, res["true_label"].to_numpy(), res, split="validation",
                        pos_label=1, threshold=None, strategy="youden",
                        target=0.90, plot=True, out_dir_path=save_dir)

        if do_importance:
            prevalence = float(final.rows_train.subjects["y"].mean())
            imp = subject_permutation_importance(
                final.pipeline, final.rows_eval, final.config, fallback=prevalence,
                group_by=params["importance_group_by"], n_repeats=params["importance_repeats"],
                seed=params["seed"], n_jobs=params["n_jobs"])
            print(f"Permutation importance (drop in subject PR-AUC):\n{imp.head(30).to_string()}")
            imp.to_csv(os.path.join(save_dir, "feature_importance.csv"), index=False)

        res.to_csv(os.path.join(save_dir, "results.csv"), index=False)
        final.row_results_df.to_csv(os.path.join(save_dir, "results_rows.csv"), index=False)
        save_pickle(params, os.path.join(save_dir, "params.pkl"))
        save_pickle(final.pipeline, os.path.join(save_dir, "pipeline.pkl"))
        print(f"results saved to {save_dir} | total {time.time() - start:.1f}s")


def load_args() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_workers", type=int, default=None,
                        help="set params['n_jobs'] to this value (overrides config)")
    parser.add_argument("--resume", type=str, default=None,
                        help="run folder of an interrupted cv run to continue")
    parser.add_argument("--debug", action="store_true",
                        help="quick test run: params['debug'] settings (subsample, few "
                             "folds and configs)")
    args = parser.parse_args()

    return args

if __name__ == "__main__":
    # Exit without the normal interpreter shutdown, once every output is written.
    # This environment loads two OpenMP runtimes (Intel libiomp from torch / MKL and
    # LLVM libomp from xgboost); after a multi-threaded fit their shutdown can
    # deadlock, which kept a finished job running for hours. Errors still print
    # their traceback and give a non-zero exit code.
    code = 0
    try:
        main()
    except SystemExit as e:              # argparse --help, sys.exit(...)
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
