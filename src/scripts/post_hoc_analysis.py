import time
from tkinter.font import names
import os
import pandas as pd
import time
import numpy as np 
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Optional, Sequence
import contextlib
import io

from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import norm

from src.utils.data_loading import prepare_exclusion_sets_PD, return_file_paths, return_dt_path
from src.utils.evaluation import  analyze_results, plot_probability_trajectories, roc_auc_over_time
from src.utils.evaluation.analysis import pick_threshold
from src.scripts.t_on_representations import balance_data, reshape_features, mask_features, add_info_to_df
from src.scripts.time_series_analysis import force_case_dt
from src.utils.evaluation.helpers import build_modality_names
from src.utils.longitudinal_analysis import run_discrimination
from src.utils.longitudinal_analysis import run_analysis, compare_models, compare_range
from src.utils.evaluation.binned_metrics import binned_metrics, plot_binned_metrics
from src.utils.file_utils import tee_stdout
from src.utils.evaluation.analysis import get_threshold_from_results_df

MAP_PREFIXES = {
    'pre': 'pre',
    'all': '',
}

HOME_PATH = "/home/a_morelli/models/model_training_logs/PD/"
def get_input_file_path(name):
    if name=="FE":
        input_file = os.path.join(HOME_PATH, "feature_extraction/17092026/trained_models/xgb/v_13")
    elif name=="deep":
        input_file = os.path.join(HOME_PATH, "convnext_tiny_model_results/checkpoints/v_27")
        #input_file = os.path.join(HOME_PATH, "convnext_tiny_model_results/checkpoints/v_26")
    return input_file

params = {
    #input info
    "input_file":get_input_file_path("deep"), 
    "force_case_dt": True, #if True it will force the case_dt to the value in the time_df, if False it will use the case_dt in the input_file
    "per_modality": ['all'], #if "all_combinations" combinations are built
    #,'X_window','digit_window','text_window'
    "per_censoring" : ['pre'],#pre, all, * (if * it will repeat results on all censoring options) 
    "thresholds" : {
        'youden':None,
        'target_sensitivity':0.9,
    },
    #this is used if the file path is a directory -> i have per modality results
    "split_to_examine":'val',
    "set_threshold": 'youden',
    
}
params['list_of_ids_paths'], params['data_folder'], params['grid_dict_path'] = return_file_paths('PD', 
                                                                                                 False, False)
VERBOSE = True 
EXPERIMENT = "binned_metrics"#"full_analysis"   

def main(path=None):

    df = pd.read_csv(path)
    #has all columns of reference_df plus the one added during the evaluation 
    #true_label, predicted_label, probability_0, probability_1, has_modality_data, case_dt (case_dt of the last_avail_q before diagnosis)

    df['set'] = df['unique_id'].str.split('_').str[1]
    #convert the set column to int
    df['set'] = df['set'].astype(int)

    #select split to consider
    df = df[df['split']==params['split_to_examine']]
    #count the rows with missing values in the predicted_label column for the two 'true_label' classes
    missing_predicted_label = df[df['predicted_label'].isna()].groupby('true_label').size()
    print(f"Missing predicted_label counts by true_label:\n{missing_predicted_label}")
    #drop rows with missing predicted_label values
    df = df.dropna(subset=['predicted_label'])

    #get the probabilities and labels
    all_probs = df[['probability_0', 'probability_1']].values
    all_labels = df['true_label'].values

    subfolder = 'posthoc_analysis'
    if path is not None:
        local_save_path = os.path.join(os.path.dirname(path), subfolder)
    else:
        local_save_path = os.path.join(os.path.dirname(params['input_file']), subfolder)
    local_save_path = os.path.join(local_save_path, EXPERIMENT)

    all_thresholds = params['thresholds']
    plot=True
    for t in all_thresholds:
        value = all_thresholds[t]
        log_path = os.path.join(local_save_path,f'stats_{t}.txt')

        with tee_stdout(log_path):
            if EXPERIMENT == "full_analysis":
                analyze_results(all_probs, all_labels, df, split=params['split_to_examine'],target=value, strategy=t, plot=plot, 
                                out_dir_path=local_save_path)
                plot = False
            elif EXPERIMENT == "binned_metrics":
                path_dir = os.path.dirname(path)
                per_step_df = pd.read_csv(os.path.join(path_dir, f"per_step_predictions.csv"))
                time_df_path = return_dt_path(params['list_of_ids_paths'])
                time_df = pd.read_parquet(time_df_path)
                per_step_df = force_case_dt(per_step_df, time_df, params) #adding the case_dt to the df
                per_step_df['set'] = per_step_df['unique_id'].str.split('_').str[1]
                #convert the set column to int
                per_step_df['set'] = per_step_df['set'].astype(int)
                per_step_df = per_step_df[per_step_df['case_dt'] < 0] # only consider predictions before diagnosis
                print(f"Number og groups without case (label 1) at any time point: {groups_without_case_control(per_step_df, group_column='set', label_column='true_label')}")

                threshold = get_threshold_from_results_df(df, split='val', 
                                                      strategy=t, target=value, 
                                                      pos_label=1, threshold=None)
                res = binned_metrics(per_step_df, n_steps=10,step_is_years=False, group_column="set",
                                threshold=threshold, alpha=0.05, n_boot=2000)
                plot_binned_metrics(res, save_path=local_save_path, save_name=f"binned_metrics_{t}")



def groups_without_case_control(df, group_column="group", label_column="true_label",
                           return_ids=False, target_label=1):
    """Number of groups with no control row (label 0) at any time point.

    Looks at all rows of each group, ignoring time bins. Rows with a missing
    group or label are dropped first. Groups like this only add case rows:
    they never form a pair for `matched_cindex`.

    return_ids : if True, return (count, array of group ids) instead.
    """
    d = df.dropna(subset=[group_column, label_column])
    has_control = d[label_column].eq(target_label).groupby(d[group_column]).any()
    ids = has_control.index[~has_control.to_numpy()].to_numpy()
    return (len(ids), ids) if return_ids else len(ids)

def get_args():
    import argparse
    parser = argparse.ArgumentParser(description="I/O Benchmark for Multi-Tar Dataset")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of DataLoader workers")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for DataLoader")
    parser.add_argument("--batches_to_test", type=int, default=50, help="Number of batches to process for benchmark")
    return parser.parse_args()


if __name__ == "__main__":
    #check if params['input_file'] is a directory or a file
    is_directory = os.path.isdir(params['input_file'])
    if is_directory:
        if params['per_modality'] == 'all_combinations':
            modalities = build_modality_names(params['filter_modality'])
        else:
            modalities = params['per_modality']
        if params['per_censoring'] == '*':
            censoring_options = ['pre', 'all']
        else:
            censoring_options = params['per_censoring']
        for m in modalities:
            for c in censoring_options:
                print(f"Running analysis for modality: {m}, censoring: {c}")
                path = os.path.join(params['input_file'], m, f"predictions_{MAP_PREFIXES.get(c, '')}.csv")
                main(path=path)
    else:
        main()


def pieces():
    strategy = THRESHOLD_MODE
    target_recall = THRESHOLD_TARGET
    pos_label = 1
    threshold = None
    if RUN_ON=='test': # I get the threshold from the validation set, and use it for the test evaluation
        load_probs_path = os.path.dirname(log_path)
        log_probs_path = os.path.join(load_probs_path, "predictions_pre.csv")
        try:
            val_probs_df = pd.read_csv(log_probs_path)
        except FileNotFoundError:
            print("[ERROR] File not found: predictions_pre.csv -> you need to run the validation set first", flush=True)
            return
        val_probs_df = val_probs_df[val_probs_df['split']=='val']
        val_probs_df = val_probs_df.dropna(subset=['predicted_label'])
        #get the probabilities and labels
        all_probs = val_probs_df[['probability_0', 'probability_1']].values
        all_labels = val_probs_df['true_label'].values
        threshold = get_threshold_from_results_df(val_probs_df, split='val', 
                                                    strategy=THRESHOLD_MODE, target=THRESHOLD_TARGET, pos_label=1, threshold=None)
        print("[INFO] Using threshold from validation set for test evaluation (from pre-diagnosis data)", flush=True)
        print(f"[INFO] Modality is {THRESHOLD_MODE}, Target is {THRESHOLD_TARGET}, Computed threshold: {threshold}", flush=True)

    
    #analysis on all timesteps (all_matched)
    results_df, all_probs, all_preds, all_labels = results[group_name]
    analyze_results(all_probs, all_labels, results_df, split="validation",
                    pos_label=pos_label, threshold=threshold, strategy=strategy,
                    target=target_recall, plot=True, out_dir_path=save_path)

    if exp_params.get('cross_sectional_train', False) and results_df_per_step is not None:
        steps = results_df_per_step[group_name]
        analyze_results(steps[['probability_0', 'probability_1']].values, steps['true_label'].values, steps,
                        split=f"per_step_{exp_params.get('cross_sectional_per_step', 'step')}_validation",
                        pos_label=pos_label, threshold=threshold,
                        strategy=strategy, target=target_recall, plot=False, out_dir_path=save_path)
    
    if exp_params['matched_validation']:
        results_df_matched, all_probs_matched, all_preds_matched, all_labels_matched = get_results_matched(results_df, exp_params)
        analyze_results(all_probs_matched, all_labels_matched, results_df_matched, split="matched_validation",
                        pos_label=pos_label, threshold=threshold, strategy=strategy,
                        target=target_recall, plot=False, out_dir_path=save_path)

    #analysis on all pre_diagnosis
    if results_df_pre_diagnosis is not None:
        #i have computed them in a separate forward pass, simply take the result
        results_df_pre, all_probs_pre, all_preds_pre, all_labels_pre = results_df_pre_diagnosis[group_name]
    elif results_df_per_step is not None:
        #i have to compute them from the results_df_per_step
        results_df_pre, all_probs_pre, all_preds_pre, all_labels_pre = get_pre_diagnosis_only_results(results_df_per_step[group_name], exp_params)
    else:
        print("[INFO] No pre-diagnosis results available for analysis, both results_df_pre_diagnosis and results_df_per_step are None", flush=True)
    superimpose_on = {
        'pr': os.path.join(save_path, f"pr_curve_validation.npz"),
        'roc': os.path.join(save_path, f"roc_curve_validation.npz")
    }
    analyze_results(all_probs_pre, all_labels_pre, results_df_pre, split="pre_diagnosis_validation",
                                pos_label=pos_label, threshold=threshold, strategy=strategy,
                                target=target_recall, plot=True, out_dir_path=save_path, superimpose_on=superimpose_on)
    if exp_params['matched_validation']:
        results_df_matched_pre, all_probs_matched_pre, all_preds_matched_pre, all_labels_matched_pre = get_results_matched(results_df_pre, exp_params)
        analyze_results(all_probs_matched_pre, all_labels_matched_pre, results_df_matched_pre, split="matched_pre_diagnosis_validation",
                        pos_label=pos_label, threshold=threshold, strategy=strategy,
                        target=target_recall, plot=False, out_dir_path=save_path)

    #longitudinal analysis
    if results_df_per_step is not None: #the trained model returns predictions per step, i can aggregate those
        options = {"class_names": ("negative", "positive"), "min_count": 1}
        results_to_process = results_df_per_step[group_name]
        plot_probability_trajectories(results_to_process, n_steps=20,save_path=save_path,save_name=f"probability_trajectories", **options)
        #keep only pre_diagnosis predictions for the longitudinal analysis
        results_to_process_pre = results_to_process[results_to_process['case_dt'] < 0]
        plot_probability_trajectories(results_to_process_pre, n_steps=10, save_path=save_path,save_name=f"probability_trajectories_pre_diagnosis", **options)
        #save the per_step results in a csv file
        results_to_process.to_csv(os.path.join(save_path, f"per_step_predictions.csv"), index=False)
        if exp_params.get('risk_model', False):
            # the interval edges the hazard_k columns refer to, for src/scripts/risk_analysis.py
            with open(os.path.join(save_path, "risk_intervals.json"), "w") as f:
                json.dump({"interval_cuts": [float(c) for c in exp_params['risk_interval_cuts']],
                            "horizon": float(exp_params.get('risk_horizon', 10.0)),
                            "eval_horizons": [float(h) for h in (exp_params.get('risk_eval_horizons')
                                                                    or [exp_params.get('risk_horizon', 10.0)])]},
                            f, indent=2)

    if results_training is not None:
        results_df_train, all_probs, all_preds, all_labels = results_training[group_name]
        analyze_results(all_preds, all_labels, results_df, split="train")

        #concatenate the result dataframes
        results_complete = pd.concat([results_df, results_df_train], ignore_index=True)
        results_df = results_complete.copy()
    
    store_results(csv_data, results_df, results_df_pre, save_path,exp_params, group_name=group_name)