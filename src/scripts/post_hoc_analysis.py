import pickle
import time
import os
import pandas as pd
import time
import numpy as np 
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Optional, Sequence
import contextlib
import io
#import faulthandler
#faulthandler.dump_traceback_later(60, repeat=True)

from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import norm

from src.utils.data_loading import prepare_exclusion_sets_PD, return_file_paths, return_dt_path, return_censoring_dt_path, return_age_path
from src.utils.evaluation import  analyze_results, plot_probability_trajectories, roc_auc_over_time
from src.utils.evaluation.analysis import pick_threshold
#from src.scripts.t_on_representations import balance_data, reshape_features, mask_features, add_info_to_df
from src.utils.evaluation.helpers import build_modality_names
from src.utils.longitudinal_analysis import run_discrimination
from src.utils.longitudinal_analysis import run_analysis, compare_models, compare_range
from src.utils.evaluation.binned_metrics import binned_metrics, plot_binned_metrics
from src.utils.evaluation.calibration import calibrate_test, calibrate_val, calibration_report, shift_prior
from src.utils.evaluation.case_evolution import case_evolution, plot_case_evolution
from src.utils.evaluation.risk_rescoring import TIME_MATCHED, horizon_tag, load_baseline, load_cuts, rescore_risk_horizon, rescore_time_matched
from src.utils.evaluation.share_above_threshold import (share_above_threshold, positive_probability, share_table,
                                                        plot_share_above_threshold)
from src.utils.file_utils import tee_stdout
from src.utils.evaluation.analysis import get_threshold_from_results_df
from src.utils.others import set_randomicity
from src.tests.tests import inspect_eval_results, predict_from_sequence_patterns_train_epoch0


map_axis_to_threshold_time = {
        "case_dt": -1,
        "censoring_dt": -1, #same sign convention as case_dt (see load_external_data)
        "age": None, #average age at diagnosis
    }

YEARS_FROM_DIAGNOSIS = ("case_dt", "censoring_dt") #time axes in years from diagnosis, negative before it

VERBOSE = True 
  
def main(source_path=None, cfg=None):
    if cfg is not None:
        version = cfg.get('version', None)
        parallel_run = cfg.get('parallel_run', 1)
        parallel_run_ext = f"_{parallel_run}" if parallel_run>1 else ""
        model_name = cfg['experiment']['model']
        params = cfg['post_hoc_analysis']
        params['input_folder'] = os.path.join(source_path, f"{model_name}_model_results",f"checkpoints{parallel_run_ext}",f"v_{version}")
    else:
        HOME_PATH = "/home/a_morelli/models/model_training_logs/PD/"
        def get_input_folder_path(name):
            if name=="FE":
                input_file = os.path.join(HOME_PATH, "feature_extraction/from_shards/09-12-26/trained_models/cv_xgb/v_23")
            elif name=="deep":
                parallel_run=3
                version=10
                parallel_run_ext = f"_{parallel_run}" if parallel_run>1 else ""
                input_file = os.path.join(HOME_PATH, f"convnext_tiny_model_results/checkpoints{parallel_run_ext}/v_{version}")
                #input_file = os.path.join(HOME_PATH, "convnext_tiny_model_results/checkpoints/v_26")
            return input_file
        model_type="deep" #FE or "deep"
        params = {
            #input info
            "input_folder":get_input_folder_path(model_type), 
            "per_modality": ['X_window+digit_window+text_window'],#['X_window+digit_window+text_window'], #["all_combinations"]
            #,'X_window','digit_window','text_window'
            "per_censoring" : [-5,-3,-1,0,5,'inf'],#pre, all, * (if * it will repeat results on all censoring options) 
            "time_axis": "censoring_dt",#"case_dt", # "case_dt", "censoring_dt", "age"
            "thresholds" : {
                'youden': None,
                'target_sensitivity':0.9,
                'fixed': 0.5
            },
            #cut for the share of subjects scored above it (share_above_<cut>.png/.csv). "prevalence": the prevalence of the
            #calibrated probabilities, or train_prior (0.5) when calibration is off; a number is used as it is
            "share_threshold": "prevalence",
            #cases only: change vs their own level before baseline_dt (reference: change expected from time alone), and sensitivity at a fixed specificity. None to skip
            "case_evolution": {"baseline_dt": -15, "bin_years": 5, "specificity": 0.9},
            #risk models only: null keeps probability_1 = risk within the training horizon; a cut (e.g. 20) or 'inf'
            #recomputes it from the hazard_k columns and writes the results to posthoc_analysis_risk<H>/
            #'time_matched' (matched_training: risk only): each questionnaire on the interval of its time to diagnosis
            "risk_score_horizon": None,
            #None: use the scores as they are. Otherwise Platt calibration, fit on val per modality and reused on test;
            #results go to posthoc_analysis_calibrated/. reference_dt: rows before it on the time axis
            #are used for the fit (on case_dt when the axis is age)
            "calibration": {"reference_dt": 0, "train_prior": 0.5}, #or None for unclaibrated results
            #this is used if the file path is a directory -> i have per modality results
            "split_to_examine":'val',
            "threshold_to_load_in_test": 'youden',
            "seed": 42,
            "inspect_pattern": True, #if true run a shortcut analysis on the pattern file
            
        }
        if model_type=="FE":
            params['per_modality'] = ['all_combinations']
        
    set_randomicity(params['seed'])
    #check if params['input_file'] is a directory or a file
    is_directory = os.path.isdir(params['input_folder'])
    if is_directory:
        params_path = os.path.join(params['input_folder'], "exp_params.pkl")
        with open(params_path, "rb") as f:
            exp_params = pickle.load(f)

        eval_path = os.path.join(params['input_folder'], 'evaluation_on_' + params['split_to_examine'])
        if 'all_combinations' in params['per_modality']:
            #get unique modality values
            modalities = exp_params['data_modality']
            unique_modalities = list(set(modalities))
            #get all the subfolders of eval_path that start with a modality name
            subfolders = [f for f in os.listdir(eval_path) if os.path.isdir(os.path.join(eval_path, f)) and any(f.startswith(mod) for mod in unique_modalities)]
            modalities = subfolders
            print(f"[INFO] Found subfolders for modality combinations: {subfolders}")
        else:
            modalities = params['per_modality']
        for m in modalities:
            print(f"Running analysis for modality combination: {m}")
            path = os.path.join(eval_path,m)
            if not os.path.exists(path):
                print(f"[WARNING] Path {path} does not exist, skipping modality {m}") #should skip the combinations that are not in 
                #the correct order (eg X+digit is present but not digit+X)
                continue
            process_single(path=path, modality=m,exp_params=exp_params, params=params)
    else:
        process_single(path=params['input_folder'], modality=None,exp_params=None, params=params)


def process_single(path=None, modality=None, exp_params=None, params=None):
    if params is None:
        raise ValueError("process_single needs the post-hoc params (built in main)")

    summary={}
    all_predictions_path = os.path.join(path, "per_step_predictions.csv")
    if not os.path.exists(all_predictions_path):
        print(f"[INFO] No per_step_predictions.csv found in {path}, running analysis only on pre_diag and full sequences predictions")
        no_sequence_analysis(path)
        return
        
    df = pd.read_csv(all_predictions_path) 
    #drop case_dt
    df = df.drop(columns=['case_dt'], errors='ignore')

    #risk models: optionally score every step at another horizon (from its hazards) instead of the training one
    risk_score_horizon = params.get('risk_score_horizon', None) if exp_params.get('risk_model', False) else None
    if risk_score_horizon is not None and risk_score_horizon != TIME_MATCHED:
        df = rescore_risk_horizon(df, risk_score_horizon, cuts=load_cuts(path))
        print(f"[INFO] probability_1 recomputed as the risk of diagnosis within {horizon_tag(risk_score_horizon)} years "
              f"(hazard columns, risk_intervals.json)", flush=True)
    print(f"[INFO] Loaded predictions df, columns: {df.columns}, shape: {df.shape}")
    #has columns -> true_label, predicted_label, probability_0, probability_1, unique_id, slot
    #may have "time" (time before censoring in risk models), "hazard_{k}" (in risk models) and "has_modality_data" (tells if the row had data for the modality 
    #or if that step was skipped)
    print("[INFO] unique values in the slot column: ", df['slot'].unique())

    #add case_control column
    df['set'] = df['unique_id'].str.split('_').str[1]
    #convert the set column to int
    df['set'] = df['set'].astype(int)

    #load data from case_dt, censoring_dt, age_dt
    df = load_external_data(df, exp_params, params)
    if risk_score_horizon == TIME_MATCHED: #needs case_dt: matched_training only
        df = rescore_time_matched(df, load_cuts(path), load_baseline(path))
        print("[INFO] probability_1 recomputed on the interval of each questionnaire's time to diagnosis", flush=True)
    #get the statistics of the time_column (case_dt, censoring_dt, age) for the split_to_examine
    time_column = params['time_axis']
    time_stats = df[time_column].describe()
    #print(f"[INFO] Statistics of the {time_column} column for split {params['split_to_examine']}: {time_stats}")
    #add the number of quesitonnaires used for an observation
    df = df.sort_values(["unique_id", "q"])
    df["n_quest"] = df.groupby("unique_id").cumcount() + 1   # 1st, 2nd, 3rd... completed questionnaire
    
    #calibrate probability_0/1 (before the matched subset is taken, so both cohorts share one calibrator)
    calibration = params.get('calibration', None)
    if calibration:
        if any(col.startswith('hazard_') for col in df.columns):
            raise ValueError("calibration is for the binary classifiers: a risk within a horizon is not P(true_label=1)")
        val_path = os.sep.join('evaluation_on_val' if part == 'evaluation_on_test' else part for part in path.split(os.sep))
        calibration_axis = params['time_axis'] if params['time_axis'] in YEARS_FROM_DIAGNOSIS else 'case_dt'
        calibration_path = os.path.join(val_path, "calibration", f"axis_{calibration_axis}")
        if params['split_to_examine'] == 'val':
            df, calibrator = calibrate_val(df, calibration_path, reference_dt=calibration.get('reference_dt', -1), seed=params['seed'],
                                           time_column=calibration_axis)
        else:
            df, calibrator = calibrate_test(df, calibration_path)

    #compute matched df
    matched_ids = get_matched_ids(df,exp_params, split=params['split_to_examine'])
    df_matched = df[df['unique_id'].isin(matched_ids)]

    subfolder = 'posthoc_analysis' if risk_score_horizon is None else f'posthoc_analysis_risk{horizon_tag(risk_score_horizon)}'
    if calibration:
        subfolder += '_calibrated'
    local_save_path = os.path.join(path, subfolder,'axis_' + params['time_axis'])
    summary_save_path = os.path.join(local_save_path, "summary.pkl")

    if params['split_to_examine'] == 'val':
        all_thresholds = dict(params['thresholds']) #on val i do the analysis for different thresholds
        if calibration and all_thresholds.get('fixed') is not None:
            #the fixed cut is meant for a 1:1 ratio: restate it at the prevalence of the calibrated probabilities (0.5 -> prevalence)
            all_thresholds['fixed'] = shift_prior(all_thresholds['fixed'], calibration.get('train_prior', 0.5), calibrator['prevalence'])
    else:
        all_thresholds = {params['threshold_to_load_in_test']: None} #on test i select the threshold to use to get results
    
    if params['split_to_examine'] == 'val':
        threshold_dict = {}
    elif params['split_to_examine'] == 'test':
        #load the threshold_dict from the validation set
        print(f"[INFO] Loading threshold_dict from validation set")
        threshold_dict_path =  os.path.join(os.sep.join('evaluation_on_val' if part == 'evaluation_on_test' else part for part in local_save_path.split(os.sep)),
                                            "threshold_dict.pkl")
        with open(threshold_dict_path, "rb") as f:
            threshold_dict = pickle.load(f)
        print(f"[INFO] Loaded threshold_dict from {threshold_dict_path}: {threshold_dict}")

    if params['split_to_examine'] == 'test': #i load the correct time intervals from the subfolders -> i am sure there are no misalignements
        params['per_censoring'] = force_censoring_parameters(os.path.dirname(threshold_dict_path))

    if calibration:
        rows_by_horizon = {}
        for cens in params['per_censoring']:
            rows = select_data_n_years_before_diagnosis(df, dt_years=np.inf if cens == 'inf' else float(cens), time_column=params['time_axis'])
            if not rows.empty:
                rows_by_horizon[cens] = last_row_per_subject(rows, time_column=params['time_axis'])
        calibration_report(rows_by_horizon, matched_ids, calibrator, local_save_path, train_prior=calibration.get('train_prior', 0.5))

    share_rows = [] #share of subjects scored above params['share_threshold'], one row per horizon
    share_cut = params.get('share_threshold', 0.5)
    share_name = f"share_above_{share_cut}" if share_cut == 'prevalence' else f"share_above_{share_cut:g}"
    if share_cut == 'prevalence':
        share_cut = calibrator['prevalence'] if calibration else 0.5 #uncalibrated scores: the prior of the balanced training
    for cens in params['per_censoring']:
        summary[cens] = {}

        #same rows as the summary (last prediction per subject before the horizon); independent of the threshold method
        c_share = np.inf if cens == 'inf' else float(cens)
        share_src = select_data_n_years_before_diagnosis(df, dt_years=c_share, time_column=params['time_axis'])
        if not share_src.empty:
            probs_s, _, labels_s = extract_probs_labels_from_results_df(share_src, time_column=params['time_axis'])
            prob_cols = [col for col in share_src.columns if col.startswith('probability_')]
            share_rows.append({"horizon": cens, **share_above_threshold(positive_probability(probs_s, prob_cols),
                                                                         labels_s, threshold=share_cut)})

        for t in all_thresholds:
            thresh_summary = {}
            combination_path = os.path.join(local_save_path, f"censoring_{cens}", f"threshold_{t}")
            os.makedirs(combination_path, exist_ok=True)
            log_path = os.path.join(combination_path, f"stats.txt")
            with tee_stdout(log_path):

                print(f"[INFO] Analyzing results for censoring time {cens} and threshold {t}", flush=True)
                print(f"[INFO] Using time axis: {params['time_axis']}", flush=True)

                if cens=='inf':
                    c = np.inf
                else:
                    c = float(cens)
                
                if params['split_to_examine'] == 'test':
                    print(f"[INFO] Using corresponding threshold from validation set for test evaluation", flush=True)
                    value = threshold_dict.get((c, t), None)
                    if value is None:
                        raise ValueError(f"[ERROR] Threshold for censoring {c} and threshold {t} not found in threshold_dict: {threshold_dict}") 
                else:
                    value = all_thresholds[t]
                print(f"[INFO] Threshold value to use for analysis: {value}", flush=True)

                result_df = select_data_n_years_before_diagnosis(df, dt_years=c, time_column=params['time_axis'])
                all_probs, all_preds, all_labels = extract_probs_labels_from_results_df(result_df, time_column=params['time_axis'])

                threshold_arg = value if params['split_to_examine'] == 'test' or t=='fixed' else None
                out_analysis = analyze_results(all_probs, all_labels, df, split=params['split_to_examine'],threshold=threshold_arg, target=value, strategy=t, plot=True, 
                                                    out_dir_path=combination_path)

                #append to summary
                metrics_to_get = ["prevalence",'threshold','roc_auc', 'pr_auc', 'sensitivity', 'specificity', 'balanced_acc', "precision_positive"]
                for metric in metrics_to_get:
                    thresh_summary[metric] = out_analysis[metric]

                threshold = out_analysis['threshold']
                if params['split_to_examine'] == 'val':
                    #get the threshold from the results, I'll use it for the test evaluation
                    threshold_dict[(c, t)] = threshold

                result_df_matched = select_data_n_years_before_diagnosis(df_matched, dt_years=c, time_column=params['time_axis'])
                all_probs_matched, all_preds_matched, all_labels_matched = extract_probs_labels_from_results_df(result_df_matched, time_column=params['time_axis'])

                print(f"[INFO] Analyzing matched data using same threshold established for unbalanced data {value}", flush=True)
                matched_out_analysis = analyze_results(all_probs_matched, all_labels_matched, df_matched, split=f"matched_{params['split_to_examine']}",threshold=threshold,
                                target=value, strategy=t, plot=False, out_dir_path=combination_path)
                thresh_summary['matched_acc'] = matched_out_analysis['accuracy']

            summary[cens][t] = thresh_summary

    #save the summary to a pickle file
    with open(summary_save_path, "wb") as f:
        pickle.dump(summary, f)

    #share of subjects scored above share_cut, per horizon (all, positives, negatives)
    if share_rows:
        share_df = share_table(share_rows)
        share_df.to_csv(os.path.join(local_save_path, f"{share_name}.csv"), index=False)
        fig = plot_share_above_threshold(share_df, time_axis=params['time_axis'],
                                         title=f"{params['split_to_examine']} · {os.path.basename(os.path.normpath(path))}")
        fig.savefig(os.path.join(local_save_path, f"{share_name}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] Share of subjects with probability_1 >= {share_cut:g}:")
        print(share_df[["horizon", "n", "prevalence", "share_all", "share_pos", "share_neg"]].round(3).to_string(index=False))
    
    #evolution of the cases vs time from diagnosis
    if params.get('case_evolution') and params['time_axis'] in YEARS_FROM_DIAGNOSIS:
        evolution = case_evolution(df, seed=params['seed'], time_column=params['time_axis'], **params['case_evolution'])
        evolution.to_csv(os.path.join(local_save_path, "case_evolution.csv"), index=False)
        fig = plot_case_evolution(evolution, title=f"{params['split_to_examine']} · {os.path.basename(os.path.normpath(path))}")
        fig.savefig(os.path.join(local_save_path, "case_evolution.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] Case evolution, onset in years from diagnosis: {evolution.attrs['onset']}")

    #save the threshold_dict to a pickle file
    if params['split_to_examine'] == 'val':
        threshold_dict_path = os.path.join(local_save_path, "threshold_dict.pkl")
        with open(threshold_dict_path, "wb") as f:
            pickle.dump(threshold_dict, f)

    #determine the reference age for the thresholding (only if time_axis is age)
    reference_age= get_reference_age_for_threshold(df)
    keys_of_threshold_dict = list(dict.fromkeys(k[0] for k in threshold_dict.keys()))
    #get the largest key that is smaller than the reference_age
    closest_key = max([k for k in keys_of_threshold_dict if k <= reference_age], default=None)
    map_axis_to_threshold_time['age'] = closest_key
    print(f"[INFO] Reference age for thresholding: {reference_age}, closest key in threshold_dict: {closest_key}, updated map_axis_to_threshold_time: {map_axis_to_threshold_time}")
    
    for t in all_thresholds:
        binned_metrics_path = os.path.join(local_save_path, "binned_metrics",f"threshold_{t}")
        os.makedirs(binned_metrics_path, exist_ok=True)
        log_path = os.path.join(binned_metrics_path, f"stats.txt")
        with tee_stdout(log_path):
            print(f"[INFO] Analyzing binned metrics for threshold {t}", flush=True)
            c = map_axis_to_threshold_time[params['time_axis']] #reference time for thresholding (eg -5 means 5 years before diagnosis)
            
            threshold = threshold_dict.get((c, t), None)
            if threshold is None:
                raise ValueError(f"[ERROR] Threshold for censoring {c} and threshold {t} not found in threshold_dict: {threshold_dict}")

            #for each interval in the params i draw te plots (but always with the same threshold)
            for upperbound in params['per_censoring']:

                if upperbound=='inf':
                    u = np.inf
                else:
                    u = float(upperbound)

                df_filtered = select_data_n_years_before_diagnosis(df, dt_years=u, time_column=params['time_axis'])
                res = binned_metrics(df_filtered, n_steps=10,step_is_years=False, group_column="set",
                                threshold=threshold, alpha=0.05, n_boot=2000, time_column=params['time_axis'])
                u_name = int(upperbound) if upperbound != 'inf' else 'inf'
                fig, _ = plot_binned_metrics(res, save_path=binned_metrics_path, save_name=f"binned_metrics_upperbound={u_name}",
                                    data_path=os.path.join(binned_metrics_path, f"binned_metrics_upperbound={u_name}.npz"))
                plt.close(fig)

                #same rows, binned by the number of questionnaires used for the prediction (one bin per value)
                n_quest_path = os.path.join(binned_metrics_path, "n_quest")
                os.makedirs(n_quest_path, exist_ok=True)
                n_max = int(df_filtered["n_quest"].max())
                res_nq = binned_metrics(df_filtered, group_column="set", threshold=threshold, alpha=0.05, n_boot=2000,
                                        time_column="n_quest", bin_edges=np.arange(0.5, n_max + 1.5))
                fig, _ = plot_binned_metrics(res_nq, xlabel="number of questionnaires used",
                                    save_path=n_quest_path, save_name=f"binned_metrics_upperbound={u_name}",
                                    data_path=os.path.join(n_quest_path, f"binned_metrics_upperbound={u_name}.npz"))
                plt.close(fig)
    
    inspect_eval_results(summary_save_path, save_to_txt=True)
            

# MARK: Helpers

def get_reference_age_for_threshold(df_source):
    df = df_source[df_source['split'] == 'test'].copy()
    filtered_df = df[df['case_dt'] < map_axis_to_threshold_time['case_dt']] #keep only observations before the case_dt threshold
    #keep the most recent observation for each unique_id
    filtered_df = filtered_df.loc[filtered_df.groupby('unique_id')['case_dt'].idxmax()]
    return filtered_df['age'].mean()

def load_external_data(df_source, exp_params, params):
    '''
    load: the age at each q, the censoring time at each q and the case_dt at each q
    '''
    print("[INFO] Loading external data (age, censoring_dt, case_dt) from the original csv file", flush=True)

    df=df_source.copy()
    csv_path = exp_params['list_of_ids_paths']
    #if the csv_path contains 'model' as a substring it means i am dealing with the old format in which i change list_of_ids during training -> 
    # force absolute path instead
    if 'model' in csv_path:
        print(f"[WARNING] list_of_ids_paths contains 'model', using absolute path instead of relative path: {csv_path}")
        csv_path = return_file_paths('PD', False, False)[0]
    csv_data = pd.read_parquet(csv_path)
    #print('df','case_dt' in df.columns)
    #print('csv_data','case_dt' in csv_data.columns)

    #merge split information from csv to df
    df = df.merge(csv_data[['unique_id', 'split']], on='unique_id', how='left', validate='many_to_one')
    #select split to consider
    df = df[df['split']==params['split_to_examine']]
    #count the rows with missing values in the predicted_label column for the two 'true_label' classes
    missing_predicted_label = df[df['predicted_label'].isna()].groupby('true_label').size()
    print(f"Missing predicted_label counts by true_label:\n{missing_predicted_label}")
    #drop rows with missing predicted_label values
    df = df.dropna(subset=['predicted_label'])

    #rename slot to q, convert to int and sum 1, then show unique values
    df = df.rename(columns={'slot': 'q'})
    df['q'] = df['q'].astype(int) + 1   
    print(f"[INFO] Unique values in the q column after renaming and adjusting: {df['q'].unique()}", flush=True)
    
    from src.utils.tabular_data_utils import _force_dt_values, _force_age_values, _force_censoring_dt_values
    csv_data = _force_dt_values(csv_data, csv_path)
    csv_data = _force_age_values(csv_data, csv_path)
    csv_data = _force_censoring_dt_values(csv_data, csv_path)

    def merge_quarter_data(df, csv_data):
        dt_columns = ([f'case_dt_dateq{i}' for i in range(1, 14)]
                    + [f'censoring_dt_dateq{i}' for i in range(1, 14)]
                    + [f'age_q{i}' for i in range(1, 14)])
        csv_data = csv_data[['unique_id'] + dt_columns].copy()

        # remove duplicate ids (keep the first occurrence)
        n_dup = csv_data['unique_id'].duplicated().sum()
        if n_dup:
            print(f'Dropping {n_dup} duplicate unique_id rows')
            csv_data = csv_data.drop_duplicates('unique_id', keep='first')

        # make all value columns numeric before melting
        was_na = csv_data[dt_columns].isna()
        csv_data[dt_columns] = csv_data[dt_columns].apply(pd.to_numeric, errors='coerce')
        n_bad = (csv_data[dt_columns].isna() & ~was_na).sum().sum()
        if n_bad:
            print(f'Warning: {n_bad} non-numeric values were set to NaN')

        # wide -> long
        csv_data_long = csv_data.melt(id_vars='unique_id', value_vars=dt_columns,
                                    var_name='variable', value_name='value')
        csv_data_long['q'] = csv_data_long['variable'].str.extract(r'(\d+)$')[0].astype(int)
        csv_data_long['type'] = csv_data_long['variable'].str.extract(
            r'^(case_dt|censoring_dt|age)_(?:date)?q\d+$')[0]

        # long -> one row per unique_id and q
        csv_data_long = (csv_data_long
                        .pivot(index=['unique_id', 'q'], columns='type', values='value')
                        .reset_index())
        csv_data_long.columns.name = None

        # make sure q is an integer in both tables before merging
        q_num = pd.to_numeric(df['q'], errors='coerce')
        if q_num.isna().any() or (q_num % 1 != 0).any():
            raise ValueError("df['q'] has missing or non-integer values")
        df = df.assign(q=q_num.astype(int))
        assert pd.api.types.is_integer_dtype(csv_data_long['q'])

        # merge with df
        df = df.merge(csv_data_long, on=['unique_id', 'q'], how='left',
                    validate='many_to_one')
        return df, csv_data_long

    df, _ = merge_quarter_data(df, csv_data)
    df['censoring_dt'] *= -1  # invert sign for censoring_dt to match the convention used in the analysis
    print(f"[INFO] Merged external data, resulting df shape: {df.shape}, columns: {df.columns}", flush=True)
    return df

def get_matched_ids(df_source,exp_params, split='val'):
    exp_params_temp=exp_params.copy()
    exp_params_temp['balance_validation'] = True
    exp_params_temp['balancing_factor'] = 1.0
    if split=='val':
        _, exclusion_set, _ = prepare_exclusion_sets_PD(exp_params_temp,verbose=False,class_col=exp_params['class_col'], exclude_cases=True)
    elif split=='test':
        exclusion_set, _, _ = prepare_exclusion_sets_PD(exp_params_temp,verbose=False,class_col=exp_params['class_col'], exclude_cases=True,
                                                        test_set=True)
    #get the unique_ids of the df_source that are in the split
    df_split = df_source[df_source['split']==split]
    #get the unique_ids of the df_split that are in the exclusion_set
    df_excluded = df_split[df_split['unique_id'].isin(exclusion_set)]
    exclusion_ids = df_excluded['unique_id'].unique()
    all_ids = df_split['unique_id'].unique()
    matched_ids = list(set(all_ids) - set(exclusion_ids))
    return matched_ids

# MARK: test split spcific helpers
def force_censoring_parameters(local_save_path):
    #get he name of the subfolders of local_save_path that start with "censoring_"
    subfolders = [f for f in os.listdir(local_save_path) if f.startswith("censoring_")]
    #strip all the "censoring_" from the subfolders and convert to float
    censoring_values = [f.replace("censoring_", "") for f in subfolders]
    return censoring_values

# MARK: Analysis from per_step predictions
def select_data_n_years_before_diagnosis(result_df_source, dt_years=0, time_column='case_dt'):
    if dt_years == 'inf':
        dt_years = np.inf
    result_df = result_df_source.copy()
    #eliminate rows that have nan time_column
    result_df = result_df[~result_df[time_column].isna()]
    if time_column in ['case_dt','censoring_dt']:
        #select only rows with time_column < n_years (n_years expected negative, eg diagnosis on data older than 5 years before diagnosis -> dt_years=-5)
        result_df = result_df[result_df[time_column] < dt_years]
    elif time_column == 'age':
        #select only rows with time_column < n_years (n_years expected positive, it is the age)
        result_df = result_df[result_df[time_column] < dt_years]
    return result_df
def last_row_per_subject(result_df_source, time_column='case_dt'):
    #filter the result_df to only include one row for each unique_id, the row with the highest case_dt (closest to diagnosis)
    return result_df_source.loc[result_df_source.groupby('unique_id')[time_column].idxmax()]
def extract_probs_labels_from_results_df(result_df_source, time_column='case_dt'):
    result_df = last_row_per_subject(result_df_source, time_column=time_column)
    #get the all_probs, all_preds, all_labels from the columns of result_df
    prob_cols = [col for col in result_df.columns if col.startswith('probability_')]
    all_probs = result_df[prob_cols].values
    all_preds = result_df['predicted_label'].values
    all_labels = result_df['true_label'].values
    return all_probs, all_preds, all_labels


# MARK: Analysis from cross sectional predictions
def no_sequence_analysis(path):
    return

def get_args():
    import argparse
    parser = argparse.ArgumentParser(description="I/O Benchmark for Multi-Tar Dataset")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of DataLoader workers")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for DataLoader")
    parser.add_argument("--batches_to_test", type=int, default=50, help="Number of batches to process for benchmark")
    return parser.parse_args()


if __name__ == "__main__":
    main()


