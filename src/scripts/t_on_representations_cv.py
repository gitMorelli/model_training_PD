"""Train on stored representations / handwriting features with a choice of row
level and a person-grouped k-fold hyperparameter search.

mode = "cv"       k-fold search on the train split (folds grouped on the person
                  part XXX of XXX_YY), the best configuration by subject-level
                  PR-AUC is refitted on all of train and tested once on val.
mode = "holdout"  fit `holdout_config` on train, test on val (no search).

The search space and the model-parameter grid are YAML files:
configs/cross_val/search_spaces/<search_space_config>.yaml, which names its grid in
configs/cross_val/model_params/ (see configs/cross_val/README.md). Feature selection
is not searched: params["feature_selection"] sets it for every fold.

Training uses censor_time. Held-out folds and final validation use questionnaires
through diagnosis (inclusive). Per-step predictions use all available time points
with the final model. Predictions are saved like PD_model_evaluation.py does:
<run>/evaluation_on_<split>/all/per_step_predictions.csv (and predictions.csv).

    python -u -m src.scripts.t_on_representations_cv
"""
import argparse
import copy
import json
import os
import sys
import time
import traceback

import pandas as pd


from src.utils.data_loading import return_file_paths, load_FE_files
from src.utils.evaluation import analyze_results
from src.utils.file_utils import tee_stdout
from src.utils.rep_training import (RowLayout, copy_summary, cross_validate_search, describe,
                                    fit_and_evaluate, subject_permutation_importance,
                                    subsample_persons)
from src.utils.rep_training.configs import load_search_space, save_used_configs
from src.utils.rep_training.data import (load_long_df, next_version_dir, prepare_window_df, save_pickle,
                                         write_sampler_log)
from src.utils.rep_training.explore import (explore_feature_selection, load_selection_options,
                                            save_exploration)
from src.utils.rep_training.predictions import (per_step_predictions, predict_split,
                                                save_evaluation, save_exp_params)
from src.utils.training_utils import apply_model_requirements, get_holdout_config

RESUME_DIR = "/home/a_morelli/models/model_training_logs/PD/feature_extraction/from_shards/09-12-26/trained_models/cv_xgb/v_19"

params = {
    # ---- resume an interrupted run --------------------------------------------
    # Run folder (…/trained_models/cv_<model>/v_N) of an interrupted "cv" run, or None.
    # Every cv run saves a checkpoint there; with resume_dir (or --resume) the finished
    # configurations are not run again. Settings, data and folds must be unchanged.
    "resume_dir": RESUME_DIR, #RESUME_DIR, #RESUME_DIR or none 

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
    "drop_cols": [],#['median'], #[list of aggregate columns to drop], ['median']

    "censor_time": "+5y",                 # training only; upper bound included
    "validation_censor_time": "pre_diagnosis",
    "per_step_censor_time": "all_matched",
    "filter_modality": "digit_ordered", #is automatically matched to the available modality names (eg if i use old format i.e. pattern_sampler==none -> digit becomes digit_original)
    "time_axis": "case", # "case", (set to none to use the questinonaire_to_keep approach [non-balanced selection])
    "case_pattern_matching": "random_controls",
    "match_modality_pattern": False, #training only. True: a modality is hidden where the control whose pattern is used does not share it
    #with its case (as for the DL models), so that missing modalities do not tell the classes apart
    "match_num_chunks": True, #not used
    "min_available_steps": None, #e.g. 3: remove (all splits) the subjects with fewer steps than this in the training window (censor_time);
    #a removed case takes its controls with it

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
    "copies_per_person": 3,   # number of copies per person (0 = no copies, use own), None = all availabel copies

    # configs/cross_val/search_spaces/<name>.yaml (also --search_space <name>); it names
    # its model-parameter grid in configs/cross_val/model_params/
    "search_space_config": "xgb_concat",

    # ---- feature selection: fixed settings, not searched ----------------------
    "feature_selection": {
        # by name, from the handwriting_features registry; applied once when loading
        # (no labels involved). include (feature names) overrides groups / families.
        # None or [] = No filter on this
        "by_name": {
            "groups": None,         # e.g. ["pd"]  (generic | pd) , None
            "families": None,       # e.g. ["contour", "region"] (layout, slant, contour,
                                    # texture, gradient, region, topology, allograph)
            "include": None,        # e.g. ["pd_pdad", "zones"]
            "exclude": None,        # e.g. ["trends"]
            "keep_unmatched": False,  # keep columns no registered feature produces (hf_status, ...)
            "per_modality": None,   # e.g. {"number": {"groups": ["pd"]}}: extra rules for one
                                    # modality (excluded properties are blanked there only)
        },
        # data-driven, fitted on the training rows of every CV fold and of the final fit
        # (held-out rows never choose features); whole properties are kept or dropped
        "data_driven": {
            "drop_constant": True,  # properties without variation
            "max_corr": 0.95,       # e.g. 0.95: of two properties more correlated, keep one
            "top_k": 400,          # e.g. 100 or 0.2: properties that best separate the classes
            "unit": "modality_property",     # "property" or "modality_property": select (modality, property)
                                    # pairs, so a property can stay for X and go for number
                                    # (needs columns per modality: subject concat / mod,
                                    # questionnaire concat; else falls back to property)
        },
    },

    # used when mode == "holdout" (missing keys take the package defaults)
    "holdout_config": {
        "data": {"row_level": "subject", "combine": "concat"},
        "preprocessing": {"max_nan_frac": 0.95},
        "training": {"train_on": "copies", "row_weighting": "subject"}, 
        # train_on: the pattern copies only (copy 0 is for scoring) 
        # rwo_weighting: subject = weigh every subject once, so cases with ~10 copies are not over-weighted on top of ; "none" = same weight to every row
        # scale_pos_weight (no effect without copies)
        "model_params": {},
    },

    # ---- predictions of the final model (PD_model_evaluation layout) -----------
    # <run>/evaluation_on_<split>/all/{predictions.csv, per_step_predictions.csv}
    "eval_splits": ["val"],          # e.g. ["val", "test"]
    "per_step_mode": "cumulative",   # cumulative: slot q uses questionnaires <= q; step: only q

    # ---- importance on val, measured on subject-level PR-AUC ----------------
    "importance": False,
    "importance_group_by": "prop",        # prop | key | column
    "importance_repeats": 10,

    # ---- count what feature-selection options keep (no training) ---------------
    # With enabled (or --explore_selection [folder]) the script only prepares the data
    # with the parameters above and applies every option of config_dir (one YAML file
    # each, see configs/feature_selection/README.md) to the training split. Results:
    # <features folder>/feature_selection/v_N/summary.txt (+ summary.csv, details/).
    "explore_selection": {
        "enabled": False,
        "config_dir": "configs/feature_selection",
        "row_level": "modality",    # default matrix for the data-driven steps
    },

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
    if args.search_space:
        params["search_space_config"] = args.search_space
    dbg = params["debug"] if params["debug"]["enabled"] else None
    print(f"using {params['n_jobs']} workers", flush=True)
    params["list_of_ids_paths"], params["data_folder"], params["grid_dict_path"] = return_file_paths(
    params["problem"], False, False)

    params['input_file_path'] = load_FE_files(params["type_of_repr"], params["model"])
    params["source_path"] = os.path.dirname(params['input_file_path'])
    if args.explore_selection is not None:
        params["explore_selection"]["enabled"] = True
        if args.explore_selection:
            params["explore_selection"]["config_dir"] = args.explore_selection
    if params["explore_selection"]["enabled"]:
        run_selection_exploration(dbg)     # prepares the data, counts, no training
        return
    config_paths = {}
    if params["mode"] == "cv":     # load (and check) the YAML before the slow data loading
        params["search_space"], config_paths = load_search_space(
            params["search_space_config"], model=params["selected_model"])
        apply_model_requirements(params["search_space"], params["selected_model"])
    fs_data = (params.get("feature_selection") or {}).get("data_driven") or None

    start = time.time()
    raw_df, prop_names = load_long_df(params, verbose=VERBOSE)

    n_splits, n_repeats, max_configs = params["n_splits"], params["n_repeats"], None
    do_importance = params.get("importance")
    if dbg:
        print(f"===== DEBUG RUN: {dbg} =====")
        raw_df = subsample_persons(raw_df, dbg["frac_persons"], params["seed"], params["person_sep"],
                                   class_col=params["class_col"])
        n_splits, n_repeats, max_configs = dbg["n_splits"], 1, dbg["max_configs"]
        do_importance = do_importance and dbg["importance"]

    eval_splits = params.get("eval_splits") or ["val"]
    validation_splits = {"val", *eval_splits}
    if params["mode"] == "cv":
        validation_splits.add("train")
    train_df = prepare_window_df(raw_df[raw_df["split"] == "train"], params, params["censor_time"])
    validation_df = prepare_window_df(raw_df[raw_df["split"].isin(validation_splits)], params,
                                      params["validation_censor_time"], inference=True)
    if train_df.empty or not validation_df["split"].eq("val").any():
        raise ValueError("the training and final validation windows must both contain data")
    df = pd.concat([train_df, validation_df[validation_df["split"] == "val"]], ignore_index=True)
    layout = RowLayout.from_df(raw_df, prop_names)
    print(f"----- > data ready in {time.time() - start:.1f}s", flush=True)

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

    write_sampler_log(os.path.join(save_dir, "pattern_sampler_log.txt"), params, train_df, validation_df)
    with tee_stdout(os.path.join(save_dir, "stats.txt"), mode="a" if resume_dir else "w"):
        if resume_dir:
            print(f"\n===== RESUMED {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
        print(f"saving to {save_dir}")
        save_used_configs(config_paths, save_dir)
        if params["copy_col"] in df.columns:
            copy_summary(df, params["class_col"], params["copy_col"])
        print(f'Training window: {params["censor_time"]} | '
              f'Validation window: {params["validation_censor_time"]} | '
              f'Per-step window: {params["per_step_censor_time"]}')
        if params["mode"] == "cv":
            search = cross_validate_search(
                df, search_space=params["search_space"], prop_names=prop_names,
                layout=layout, fold_eval_df=validation_df,
                n_splits=n_splits, n_repeats=n_repeats, max_configs=max_configs,
                person_id_fn=params["person_sep"], select_by=params["select_by"],
                n_jobs=params["n_jobs"], copy_col=params["copy_col"], verbose=VERBOSE,
                checkpoint_dir=save_dir, feature_selection=fs_data, **common)
            search.results.to_csv(os.path.join(save_dir, "cv_results.csv"), index=False)
            search.best_oof.to_csv(os.path.join(save_dir, "cv_oof_best.csv"), index=False)
            config = search.best_config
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
                                 feature_selection=fs_data, verbose=VERBOSE, **common)
        if final.selection_report is not None:
            final.selection_report.to_csv(os.path.join(save_dir, "selected_features.csv"),
                                          index=False)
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

        # predictions in the PD_model_evaluation layout, for post_hoc_analysis & co.
        save_exp_params(save_dir, params)
        per_step_df = prepare_window_df(raw_df[raw_df["split"].isin(eval_splits)], params,
                                        params["per_step_censor_time"], inference=True)
        for split in eval_splits:
            preds = predict_split(final, validation_df, split)
            steps = per_step_predictions(final, per_step_df, split, mode=params["per_step_mode"])
            gdir = save_evaluation(save_dir, split, preds, steps, metadata=params)
            if split != final.eval_split:
                from sklearn.metrics import average_precision_score
                print(f"[predictions] {split}: subject-level PR-AUC "
                      f"{average_precision_score(preds['true_label'], preds['probability_1']):.4f} "
                      f"(prevalence {preds['true_label'].mean():.3f})")
            print(f"[predictions] saved to {gdir}")

        res.to_csv(os.path.join(save_dir, "results.csv"), index=False)
        final.row_results_df.to_csv(os.path.join(save_dir, "results_rows.csv"), index=False)
        save_pickle(params, os.path.join(save_dir, "params.pkl"))
        save_pickle(final.pipeline, os.path.join(save_dir, "pipeline.pkl"))
        print(f"results saved to {save_dir} | total {time.time() - start:.1f}s")


def run_selection_exploration(dbg=None):
    """Prepare the data with the current parameters and count what every option of
    params["explore_selection"]["config_dir"] keeps; writes a report next to the features."""
    cfg = params["explore_selection"]
    options = load_selection_options(cfg["config_dir"])   # fail before the slow loading
    print(f"[explore] {len(options)} options from {cfg['config_dir']}: {list(options)}")
    # every option starts from all features: no by-name filter while loading
    p = copy.deepcopy(params)
    p["feature_selection"] = {**(p.get("feature_selection") or {}), "by_name": None}
    start = time.time()
    raw_df, prop_names = load_long_df(p, verbose=VERBOSE)
    if prop_names is None:
        raise ValueError("feature-selection exploration needs named features "
                         "(type_of_repr='feature')")
    if dbg:
        raw_df = subsample_persons(raw_df, dbg["frac_persons"], p["seed"], p["person_sep"],
                                   class_col=p["class_col"])
    train_df = prepare_window_df(raw_df[raw_df["split"] == "train"], p, p["censor_time"])
    print(f"----- > data ready in {time.time() - start:.1f}s", flush=True)

    summary, details = explore_feature_selection(
        train_df, prop_names, options, class_col=p["class_col"], copy_col=p["copy_col"],
        default_row_level=cfg.get("row_level", "modality"), seed=p["seed"])
    out_dir = next_version_dir(os.path.join(params["source_path"], "feature_selection"))
    n_subj = train_df.loc[train_df["copy"] == 0, "subject_id"].nunique() \
        if "copy" in train_df else train_df["subject_id"].nunique()
    context = {
        "features": params["input_file_path"],
        "options from": os.path.abspath(cfg["config_dir"]),
        "data": f"train split, copy 0: {n_subj} subjects" + (" (DEBUG subsample)" if dbg else ""),
        "modalities": list(p["selected_modalities"]),
        "drop_cols": p.get("drop_cols"),
        "censor_time": p.get("censor_time"),
        "mask_features": p.get("mask_features"),
    }
    path = save_exploration(out_dir, summary, details, options, context)
    print(open(path).read())
    print(f"[explore] report saved to {out_dir} | total {time.time() - start:.1f}s")


def load_args() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_workers", type=int, default=None,
                        help="set params['n_jobs'] to this value (overrides config)")
    parser.add_argument("--resume", type=str, default=None,
                        help="run folder of an interrupted cv run to continue")
    parser.add_argument("--explore_selection", nargs="?", const="", default=None,
                        metavar="FOLDER",
                        help="only prepare the data and count what the feature-selection "
                             "options of FOLDER (default params['explore_selection']"
                             "['config_dir']) keep; no training")
    parser.add_argument("--search_space", type=str, default=None,
                        help="name of configs/cross_val/search_spaces/<name>.yaml (or a path)")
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
