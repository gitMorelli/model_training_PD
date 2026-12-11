import pickle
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

from src.utils.data_loading import prepare_exclusion_sets_PD, return_file_paths, return_dt_path, return_censoring_dt_path, return_age_path
from src.utils.evaluation import  analyze_results, plot_probability_trajectories, roc_auc_over_time
from src.utils.evaluation.analysis import pick_threshold
#from src.scripts.t_on_representations import balance_data, reshape_features, mask_features, add_info_to_df
from src.utils.evaluation.helpers import build_modality_names
from src.utils.longitudinal_analysis import run_discrimination
from src.utils.longitudinal_analysis import run_analysis, compare_models, compare_range
from src.utils.evaluation.binned_metrics import binned_metrics, plot_binned_metrics
from src.utils.file_utils import tee_stdout
from src.utils.evaluation.analysis import get_threshold_from_results_df
from src.utils.others import set_randomicity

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
    "per_modality": ['all_combinations'], #if "all_combinations" combinations are built
    #,'X_window','digit_window','text_window'
    "per_censoring" : [-5,-3,0,'inf'],#pre, all, * (if * it will repeat results on all censoring options) 
    #recall to use (before diagnosis) negative values for case_dt and  positive values for censoring_dt 
    "time_axis": "case_dt", # "case_dt", "censoring_dt", "age"
    "thresholds" : {
        'youden': None,
        'target_sensitivity':0.9,
    },
    #this is used if the file path is a directory -> i have per modality results
    "split_to_examine":'val',
    "threshold_to_load_in_test": 'youden',
    "seed": 42,
    
}

map_axis_to_threshold_time = {
        "case_dt": -1,
        "censoring_dt": 1,
        "age": None, #average age at diagnosis
    }

VERBOSE = True 
  

def main(path=None):

    params_path = os.path.join(params['input_file'], "exp_params.pkl")
    with open(params_path, "rb") as f:
        exp_params = pickle.load(f)

    all_predictions_path = os.path.join(path, "per_step_predictions.csv")
    if not os.path.exists(all_predictions_path):
        print(f"[INFO] No per_step_predictions.csv found in {path}, running analysis only on pre_diag and full sequences predictions")
        no_sequence_analysis(path)
        return
        
    df = pd.read_csv(path) 
    print(f"[INFO] Loaded predictions df, columns: {df.columns}, shape: {df.shape}")
    #has columns -> true_label, predicted_label, probability_0, probability_1, unique_id, slot
    #may have "time" (time before censoring in risk models), "hazard_{k}" (in risk models) and "has_modality_data" (tells if the row had data for the modality 
    #or if that step was skipped)
    print("[INFO] unique values in the slot column: ", df['slot'].unique())

    #add case_control column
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

    #load data from case_dt, censoring_dt, age_dt
    df = load_external_data(df, exp_params)
    #compute matched df
    matched_ids = get_matched_ids(df,exp_params, split=params['split_to_examine'])
    df_matched = df[df['unique_id'].isin(matched_ids)]

    subfolder = 'posthoc_analysis'
    if path is not None:
        local_save_path = os.path.join(os.path.dirname(path), subfolder)
    else:
        local_save_path = os.path.join(os.path.dirname(params['input_file']), subfolder)
    local_save_path = os.path.join(local_save_path, params['split_to_examine'],'axis_' + params['time_axis'])
    params['per_censoring'] = force_censoring_parameters(local_save_path)

    if params['split_to_examine'] == 'val':
        all_thresholds = params['thresholds'] #on val i do the analysis for different thresholds
    else:
        all_thresholds = {params['threshold_to_load_in_test']: None} #on test i select the threshold to use to get results
    
    if params['split_to_examine'] == 'val':
        threshold_dict = {}
    elif params['split_to_examine'] == 'test':
        #load the threshold_dict from the validation set
        threshold_dict_path =  os.path.join(os.sep.join('val' if part == 'test' else part for part in local_save_path.split(os.sep)),
                                            "threshold_dict.pkl")
        with open(threshold_dict_path, "rb") as f:
            threshold_dict = pickle.load(f)
        print(f"[INFO] Loaded threshold_dict from {threshold_dict_path}: {threshold_dict}")

    for cens in params['per_censoring']:
        for t in all_thresholds:
            combination_path = os.path.join(local_save_path, f"censoring_{cens}", f"threshold_{t}")
            os.makedirs(combination_path, exist_ok=True)
            log_path = os.path.join(combination_path, f"stats.txt")
            with tee_stdout(log_path):

                print(f"[INFO] Analyzing results for censoring time {c} and threshold {t}", flush=True)
                print(f"[INFO] Using time axis: {params['time_axis']}", flush=True)

                if cens=='inf':
                    c = np.inf
                else:
                    c = float(cens)
                
                if params['split_to_examine'] == 'test':
                    print(f"[INFO] Using corresponding threshold from validation set for test evaluation", flush=True)
                    value = threshold_dict.get((c, t), None)
                    if value is None:
                        raise ValueError(f"[ERROR] Threshold for censoring {c} and threshold {t} not found in threshold_dict: {threshold_dict}", flush=True) 
                else:
                    value = all_thresholds[t]
                print(f"[INFO] Threshold value to use for analysis: {value}", flush=True)

                result_df = select_data_n_years_before_diagnosis(df, dt_years=t, time_column=params['time_axis'])
                all_probs, all_preds, all_labels = extract_probs_labels_from_results_df(result_df, time_column=params['time_axis'])

                out_analysis = analyze_results(all_probs, all_labels, df, split=params['split_to_examine'],target=value, strategy=t, plot=True, 
                                                    out_dir_path=combination_path)

                threshold = out_analysis['threshold']
                if params['split_to_examine'] == 'val':
                    #get the threshold from the results, I'll use it for the test evaluation
                    threshold_dict[(c, t)] = threshold

                result_df_matched = select_data_n_years_before_diagnosis(df_matched, dt_years=t, time_column=params['time_axis'])
                all_probs_matched, all_preds_matched, all_labels_matched = extract_probs_labels_from_results_df(result_df_matched, time_column=params['time_axis'])

                print(f"[INFO] Analyzing matched data using same threshold established for unbalanced data {value}", flush=True)
                analyze_results(all_probs_matched, all_labels_matched, df_matched, split=f"matched_{params['split_to_examine']}",threshold=threshold,
                                target=value, strategy=t, plot=False, out_dir_path=combination_path)
    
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
                raise ValueError(f"[ERROR] Threshold for censoring {c} and threshold {t} not found in threshold_dict: {threshold_dict}", flush=True)

            #for each interval in the params i draw te plots (but always with the same threshold)
            for upperbound in params['per_censoring']:

                if upperbound=='inf':
                    upperbound = np.inf
                else:
                    upperbound = float(upperbound)

                df_filtered = select_data_n_years_before_diagnosis(df, dt_years=upperbound, time_column=params['time_axis'])
                res = binned_metrics(df_filtered, n_steps=10,step_is_years=False, group_column="set",
                                threshold=threshold, alpha=0.05, n_boot=2000)
                plot_binned_metrics(res, save_path=local_save_path, save_name=f"binned_metrics_upperbound={upperbound}_threshold={threshold}")
            

# MARK: Helpers
def get_reference_age_for_threshold(df_source):
    df = df_source[df_source['split'] == 'val'].copy()
    filtered_df = df[df['case_dt'] < map_axis_to_threshold_time['case_dt']] #keep only observations before the case_dt threshold
    #keep the most recent observation for each unique_id
    filtered_df = filtered_df.loc[filtered_df.groupby('unique_id')['case_dt'].idxmax()]
    return filtered_df['age'].mean()

def load_external_data(df_source, exp_params):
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
    print(f"[INFO] Merged external data, resulting df shape: {df.shape}, columns: {df.columns}", flush=True)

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
    df_split = df_split[df_split['unique_id'].isin(exclusion_set)]
    matched_ids = df_split['unique_id'].unique()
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
    result_df = result_df_source.copy()
    #eliminate rows that have nan time_column
    result_df = result_df[~result_df[time_column].isna()]
    if time_column == 'case_dt':
        #select only rows with time_column < n_years (n_years expected negative, eg diagnosis on data older than 5 years before diagnosis -> dt_years=-5)
        result_df = result_df[result_df[time_column] < dt_years]
    elif time_column == 'censoring_dt':
        #select only rows with time_column < n_years (n_years expected positive, eg diagnosis on data older than 5 years before censoring -> dt_years=5)
        result_df = result_df[result_df[time_column] > dt_years]
    elif time_column == 'age':
        #select only rows with time_column < n_years (n_years expected positive, it is the age)
        result_df = result_df[result_df[time_column] < dt_years]
    return result_df
def extract_probs_labels_from_results_df(result_df_source, time_column='case_dt'):
    #filter the result_df to only include one row for each unique_id, the row with the highest case_dt (closest to diagnosis)
    result_df = result_df_source.loc[result_df_source.groupby('unique_id')[time_column].idxmax()]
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
    set_randomicity(params['seed'])
    #check if params['input_file'] is a directory or a file
    is_directory = os.path.isdir(params['input_file'])
    if is_directory:
        if params['per_modality'] == 'all_combinations':
            modalities = build_modality_names(params['filter_modality'])
        else:
            modalities = params['per_modality']
        for m in modalities:
            print(f"Running analysis for modality combination: {m}")
            path = os.path.join(params['input_file'], m)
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