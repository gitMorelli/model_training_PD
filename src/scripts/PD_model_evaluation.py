import torch
import torchvision.transforms as T
import os
import pandas as pd
import glob
import lightning as L
import random
import sys
import pickle
import json
from itertools import combinations
import numpy as np

import sys, os, contextlib


from src.utils.data_loading import prepare_exclusion_sets_PD, load_grid_dict, prepare_loaders_PD, return_file_paths, return_dt_path
from src.utils.data_loading import build_pattern_sampler
from src.utils.image_processing import  get_mu_std
from src.utils.training_utils import PDClassificationModule, PDRiskModule, load_legacy_state_dict
from src.scripts.train_PD_model import model_initialization, load_and_modify_train_df
from src.utils.tabular_data_utils import preprocess_PD_csv
from src.utils.evaluation import analyze_results, plot_probability_trajectories
from src.utils.file_utils import tee_stdout, get_last_best_checkpoint
from src.utils.evaluation.analysis import get_threshold_from_results_df
from src.utils.data_loading.map_style_dataset.pd_indexed import build_pd_dataset, make_pd_collate
from torch.utils.data import DataLoader


experiment = "PD" #"pre_trained_models/E3N" # "PD"
SOURCE_PATH = f"/home/a_morelli/models/model_training_logs/{experiment}/"
model_name = 'convnext_tiny'#'resnet18_32' #efficientnet_v2_s' #convnext_tiny'#'resnet50'#'FiveStageResidualStridedConvNet' #"FiveStageResidualStridedConvNet"
CHECKPOINT_PATH = f"/home/a_morelli/models/model_training_logs/{experiment}/{model_name}_model_results/checkpoints"
version='30'
RUN_ON = 'val' # 'test'
THRESHOLD_MODE = "youden" # "target_recall" # "youden"
THRESHOLD_TARGET = 0.90
old_run=False
params_path = os.path.join(CHECKPOINT_PATH,f"v_{version}", "exp_params.pkl")
#get the most recent ckpt file with best in the name 
checkpoint_to_load = get_last_best_checkpoint(CHECKPOINT_PATH,version)
#open and save as exp_params dict
with open(params_path, 'rb') as f:
    exp_params = pd.read_pickle(f) 

#exp_params['filter_missing']='all'
#exp_params['censor_time']='all'

exp_params['predict_on_train'] = False
exp_params['balance_validation'] = False
exp_params['batch_size'] = 64 if exp_params.get('cross_sectional_train') else 4
# cross-sectional models only: what a per-step prediction means
#   'step'       -> the model's output for that questionnaire alone
#   'cumulative' -> aggregate of the subject's steps up to and including it (what a causal model sees)
exp_params['cross_sectional_per_step'] = 'step'
#'precision': "16-mixed",

if exp_params['pre_training']:
    exp_params['matched_validation'] = False
else:
    exp_params['matched_validation'] = True 

#PATHS
#SOURCE_PATTERN = os.path.join(SOURCE_PATH,exp_params['data_folder'])
if RUN_ON == 'val':
    SHARD_PATTERN_val = os.path.join(exp_params['data_folder'],"val/worker*_shard-*.tar")
else:
    SHARD_PATTERN_val = os.path.join(exp_params['data_folder'],"test/worker*_shard-*.tar")
SHARD_PATTERN_train = os.path.join(exp_params['data_folder'],"train/worker*_shard-*.tar")

VERBOSE = False
CLASS_COL = exp_params['class_col'] 

if old_run:
    exp_params['list_of_ids_paths'], exp_params['data_folder'], exp_params['grid_dict_path'] = return_file_paths('PD', False, False)
    print(exp_params['custom_pre_trained_weights'],flush=True) 
    exp_params['custom_pre_trained_weights_old'] = exp_params['custom_pre_trained_weights']
    exp_params['custom_pre_trained_weights'] = None #why do i need this?

def main(exp_params):
    args = get_args()
    worker = args.num_workers
    prefetch_factor = 2 if worker > 0 else None

    #fix all the seeds for reproducibility 
    torch.manual_seed(exp_params['seed'])
    random.seed(exp_params['seed'])
    #with lightning 
    L.seed_everything(exp_params['seed'], workers=True) 

    #load grid_files for selecting chunks from the images during the dataloading
    grid_dict = load_grid_dict(exp_params)
    pattern_sampler = build_pattern_sampler(exp_params) #pattern sampler is a tuple (sampler, chunk_lookup)

    csv_data = pd.read_parquet(exp_params['list_of_ids_paths']) #if dataset is synthetic the list_of_ids_paths
    #is 

    exp_params['norm_mu'],exp_params['norm_std'] = get_mu_std(exp_params, verbose=VERBOSE)

    censor_time_during_training = exp_params['censor_time']
    print(f"[INFO] Censor time during training was: {censor_time_during_training}", flush=True)
    exp_params['censor_time'] = 'pre_diagnosis' #'all_matched' #for evaluation i want to use all the data, not only the data up to the censor_time
    # TODO: reinstate al_matched
    print(f"[INFO] Censor time for evaluation is set to for evaluation: {exp_params['censor_time']}", flush=True)

    #exclude controls from the training if i want to reduce the asimmetry of the dataset (for example if i want to have a 1:1 ratio between cases and controls)
    if RUN_ON == 'val':
        exclusion_set, val_exclusion_set, counts = prepare_exclusion_sets_PD(exp_params,verbose=VERBOSE,class_col=CLASS_COL)
    elif RUN_ON == 'test':
        val_exclusion_set, _, _ = prepare_exclusion_sets_PD(exp_params,verbose=VERBOSE,class_col=CLASS_COL, test=True)
        exclusion_set = set()

    #_,transform = get_model(name=exp_params['model'], pretrained=True)
    #transform = get_transforms(exp_params, transform)
    model, transform = model_initialization(None,exp_params,verbose=VERBOSE,val=True, **exp_params['model_parameters'])
    
    train_df, exclusion_set, val_exclusion_set = load_and_modify_train_df(exp_params, exclusion_set, val_exclusion_set)

    train_loader,val_loader,_,_= prepare_loaders_PD(worker,prefetch_factor,exp_params,exclusion_set,val_exclusion_set, grid_dict, transform, 
                                                    SHARD_PATTERN_train=SHARD_PATTERN_train, SHARD_PATTERN_val=SHARD_PATTERN_val, train_df=train_df,
                                                    running_eval=True, pattern_sampler=pattern_sampler)
    
    # 1. Gather predictions using the best checkpoint saved during training
    # Setting ckpt_path="best" tells Lightning to automatically find your top model
    ckpt_path=os.path.join(CHECKPOINT_PATH,checkpoint_to_load) 
    lit_model = litmodel_initialization_from_checkpoint(model, ckpt_path, exp_params)
    save_path = os.path.dirname(ckpt_path)
    save_path = os.path.join(save_path, f"evaluation_on_{RUN_ON}")
    os.makedirs(save_path, exist_ok=True)

    tb_logger=False
    # 4. Initialize Trainer and Fit
    trainer = L.Trainer(
        max_epochs=1,
        logger = tb_logger,
        accelerator="auto" ,               # Automatically selects GPU/CPU/MPu
        #precision='bf16-mixed'
    )
    '''res= trainer.validate(lit_model, val_loader)
    print(res[0]['val/pr_auc'], flush=True)
    return'''

    # ---- modality subsets ----
    lit_model.predict_subsets = None
    if lit_model._supports_subsets():          # needs forward_subsets AND view_groups
        names = lit_model.model.get_modalities_names()
        print(f"[INFO] Model supports subsets. Modalities names: {names}", flush=True)
        lit_model.predict_subsets = [None] + [list(c) for r in range(1, len(names) + 1)
                                            for c in combinations(names, r)]
        print(f"Predicting on subsets: {lit_model.predict_subsets}", flush=True)

    # ---- what kind of per-step predictions can we get? ----
    per_step = getattr(lit_model, 'per_step', False)
    has_causal = callable(getattr(lit_model.model, 'forward_prefixes_subsets', False))
    # a per-step model with a causal mixer already gives causal per-step outputs
    need_causal_pass = has_causal and not per_step 
    cross_sectional = exp_params.get('cross_sectional_train', False)
    if cross_sectional:
        need_causal_pass = False                  # a one-step prefix is the step itself
        lit_model.predict_cross_sectional = True
    if has_causal:
        print("[INFO] Model supports causal predictions", flush=True)
    if cross_sectional:
        print("[INFO] Model is trained on cross-sectional data", flush=True)

    time_df = None
    if per_step or need_causal_pass or cross_sectional:
        time_df = pd.read_parquet(return_dt_path(exp_params['list_of_ids_paths']))
    
    lit_model.predict_causal = need_causal_pass
    lit_model.causal_max_cost = exp_params.get('causal_max_cost', 200_000)

    #run model forward
    outputs = trainer.predict(lit_model, dataloaders=val_loader)

    lit_model.predict_causal = False #for the predict on train
    results = get_result_dfs_per_group(outputs, class_names=None)

    # model's own per-step outputs: causal only if the mixer is causal
    results_df_per_step = None
    results_df_pre_diagnosis = None
    if cross_sectional:
        print("[INFO] Cross-sectional model: aggregating per-step predictions per subject")
        agg = exp_params.get('subject_agg', 'mean_logit')
        results_df_per_step = get_per_step_results_per_group(outputs, time_df)
        results = {g: aggregate_steps_per_subject(df, how=agg) for g, df in results_df_per_step.items()}
        results_df_pre_diagnosis = {
            g: aggregate_steps_per_subject(df[df['case_dt'].notna() & (df['case_dt'] < 0)], how=agg)
            for g, df in results_df_per_step.items()}
        # after the subject-level tables, which need each step's own probability
        per_step_mode = exp_params.get('cross_sectional_per_step', 'step')
        if per_step_mode not in ('step', 'cumulative'):
            raise ValueError(f"cross_sectional_per_step must be 'step' or 'cumulative', got {per_step_mode!r}")
        print(f"[INFO] Per-step predictions of the cross-sectional model: {per_step_mode}", flush=True)
        if per_step_mode == 'cumulative':
            results_df_per_step = {g: cumulative_step_predictions(df, how=agg)
                                   for g, df in results_df_per_step.items()}
    elif per_step:
        print("[INFO] Model has per_step predictions; evaluating per-step predictions")
        results_df_per_step = get_per_step_results_per_group(outputs, time_df, class_names=None)
        # prefix predictions: each step sees only steps <= itself, for any mixer
    elif need_causal_pass:
        print("[INFO] Model has not per_step predictions but supports causal predictions; evaluating per-step predictions")
        results_df_per_step = get_per_step_results_per_group(outputs, time_df,class_names=None)
    else:
        print("[INFO] Model has no per_step predictions and no method for causal predictions; skipping per-step evaluation \n" \
        "Re-running the model for computing pre_diagnosis predictions...")
        exp_params_temp=exp_params.copy()
        exp_params_temp['censor_time'] = 'pre_diagnosis'
        #exclude controls from the training if i want to reduce the asimmetry of the dataset (for example if i want to have a 1:1 ratio between cases and controls)
        
        exclusion_set_temp, val_exclusion_set_temp, counts = prepare_exclusion_sets_PD(exp_params_temp,verbose=VERBOSE,class_col=CLASS_COL)
        _,val_loader_temp,_,_= prepare_loaders_PD(worker,prefetch_factor,exp_params_temp,exclusion_set_temp,val_exclusion_set_temp, grid_dict, transform, 
                                                        SHARD_PATTERN_train=SHARD_PATTERN_train, SHARD_PATTERN_val=SHARD_PATTERN_val, train_df=train_df,
                                                        running_eval=True, pattern_sampler=pattern_sampler)
        outputs_temp = trainer.predict(lit_model, dataloaders=val_loader_temp)
        results_df_pre_diagnosis = get_result_dfs_per_group(outputs_temp, class_names=None)

        

    results_training = None
    if exp_params['predict_on_train']:
        outputs_training = trainer.predict(lit_model, dataloaders=train_loader)
        results_training = get_result_dfs_per_group(outputs_training, class_names=None)

    print(f"Evaluating model on validation set using checkpoint: {ckpt_path}")

    for k in results.keys():
        print(f"Processing results for group: {k}", flush=True)
        process_results_per_group(save_path, k, results, results_df_pre_diagnosis, results_df_per_step, results_training,
                                 exp_params, csv_data)

def process_results_per_group(save_path,group_name,results, results_df_pre_diagnosis, results_df_per_step, results_training
                              , exp_params, csv_data):

    save_path = os.path.join(save_path, group_name)
    os.makedirs(save_path, exist_ok=True)
    log_path = os.path.join(save_path, f"stats.txt") #copy prints also to a log file in the checkpoint folder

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
    
    with tee_stdout(log_path):
        return_model_info(exp_params)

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

def get_per_step_results_per_group(outputs, train_df, class_names=None):
    """{subset_name: per-step DataFrame}; handles old and per-subset outputs."""
    if not outputs:
        return {}
    if "probs" in outputs[0]:                                  # old format
        return {"all": get_per_step_results(outputs, train_df, class_names)}
    return {name: get_per_step_results([b[name] for b in outputs], train_df, class_names)
            for name in outputs[0]}
def get_per_step_results(outputs, train_df,class_names=None):
    """Per-timestep predictions from a per_step=True run.

    Returns one row per (subject, slot), sorted subject-major then by slot.
    Empty if the run wasn't per-step (nothing to assemble).
    """
    if not outputs or "tok_probs" not in outputs[0]:
        return pd.DataFrame()

    tok_probs = torch.cat([b["tok_probs"] for b in outputs]).cpu().float().numpy()
    tok_preds = torch.cat([b["tok_preds"] for b in outputs]).cpu().float().numpy()

    # seq_ids index into each batch's subject_ids list, so map them per-batch
    # before concatenating — a global cat would collide across batches.
    subj, label, slot = [], [], []
    for b in outputs:
        sids = b["subject_ids"]                            # list, len = B_batch
        labels_b = b["labels"].cpu().numpy()               # (B_batch,)
        seq_b  = b["tok_seq_ids"].cpu().numpy()            # (n_tok_batch,)
        slot_b = b["tok_slot_ids"].cpu().numpy()
        subj.extend(sids[i] for i in seq_b)
        label.extend(labels_b[i] for i in seq_b)
        slot.extend(slot_b.tolist())

    n_classes = tok_probs.shape[1] 
    if class_names is None:
        class_names = list(range(n_classes))
    assert len(class_names) == n_classes

    df = pd.DataFrame({
        "unique_id":       subj,
        "slot":            slot,
        "true_label":      label,
        "predicted_label": tok_preds,
    })
    for i, name in enumerate(class_names):
        df[f"probability_{name}"] = tok_probs[:, i]
    
    def add_case_dt(result_df, train_df, n_slots=13):
        """Attach case_dt to result_df by matching (unique_id, slot=i) to
        train_df's case_dt_dateq{i+1}. Missing pairs get NaN."""
        cols = [f"case_dt_dateq{i}" for i in range(1, n_slots + 1)]

        long = (train_df[["unique_id", *cols]]
                .melt(id_vars="unique_id", value_vars=cols,
                    var_name="_col", value_name="case_dt"))
        long["slot"] = long["_col"].str.removeprefix("case_dt_dateq").astype(int) - 1

        return result_df.merge(long[["unique_id", "slot", "case_dt"]],
                            on=["unique_id", "slot"], how="left")
    
    if "tok_present" in outputs[0]:
        df["has_modality_data"] = torch.cat([b["tok_present"] for b in outputs]).numpy()
    if "tok_hazards" in outputs[0]:     # risk model: each step's own per-interval hazards
        tok_hazards = torch.cat([b["tok_hazards"] for b in outputs]).float().numpy()
        for k in range(tok_hazards.shape[1]):
            df[f"hazard_{k}"] = tok_hazards[:, k]
    if "tok_risk_time" in outputs[0]:   # years from the questionnaire to diagnosis / censoring
        df["time"] = torch.cat([b["tok_risk_time"] for b in outputs]).float().numpy()
    result_df = add_case_dt(df, train_df)

    return result_df.sort_values(["unique_id", "slot"]).reset_index(drop=True)
def get_result_dfs_per_group(outputs, class_names=None):
    """Returns {subset_name: (results_df, all_probs, all_preds, all_labels)}.
    Handles both the old flat output and the per-subset output."""
    if "probs" in outputs[0]:                       # old format (predict_subsets = None)
        return {"all": get_result_df(outputs, class_names)}
    return {name: get_result_df([batch[name] for batch in outputs], class_names)
            for name in outputs[0]}
def get_result_df(outputs, class_names=None):
    all_probs = torch.cat([batch["probs"] for batch in outputs]).detach().cpu()
    all_preds = torch.cat([batch["preds"] for batch in outputs]).detach().cpu()
    all_labels = torch.cat([batch["labels"] for batch in outputs]).detach().cpu()
    all_subjects = [sid for batch in outputs for sid in batch["subject_ids"]]

    n_classes = all_probs.shape[1]
    if class_names is None:
        class_names = range(n_classes)
    assert len(class_names) == n_classes

    results_df = pd.DataFrame({
        "unique_id": all_subjects,
        "true_label": all_labels.numpy(),
        "predicted_label": all_preds.float().numpy(),
    })
    probs_np = all_probs.float().numpy()
    for i, name in enumerate(class_names):
        results_df[f"probability_{name}"] = probs_np[:, i]

    return results_df, all_probs, all_preds, all_labels

def get_results_matched(result_df, exp_params):
    exp_params_temp=exp_params.copy()
    exp_params_temp['balance_validation'] = True
    exp_params_temp['balancing_factor'] = 1.0
    train_df = pd.read_parquet(exp_params_temp['list_of_ids_paths'])
    exclusion_set, val_exclusion_set, counts = prepare_exclusion_sets_PD(exp_params_temp,verbose=VERBOSE,class_col=CLASS_COL, exclude_cases=True)
    #remove rows from result_df that are in val_exclusion_set
    result_df = result_df[~result_df['unique_id'].isin(val_exclusion_set)]
    #get the all_probs, all_preds, all_labels from the columns of result_df
    prob_cols = [col for col in result_df.columns if col.startswith('probability_')]
    all_probs = result_df[prob_cols].values
    all_preds = result_df['predicted_label'].values
    all_labels = result_df['true_label'].values
    return result_df, all_probs, all_preds, all_labels
def get_pre_diagnosis_only_results(result_df, exp_params):
    #eliminate rows that have nan case_dt
    result_df = result_df[~result_df['case_dt'].isna()]
    #select only rows with case_dt < 0
    result_df = result_df[result_df['case_dt'] < 0]
    #filter the result_df to only include one row for each unique_id, the row with the highest case_dt (closest to diagnosis)
    result_df = result_df.loc[result_df.groupby('unique_id')['case_dt'].idxmax()]
    #get the all_probs, all_preds, all_labels from the columns of result_df
    prob_cols = [col for col in result_df.columns if col.startswith('probability_')]
    all_probs = result_df[prob_cols].values
    all_preds = result_df['predicted_label'].values
    all_labels = result_df['true_label'].values
    return result_df, all_probs, all_preds, all_labels

def override_val_exclusion(train_df, val_exclusion_set, exp_params):
    if exp_params['pre_training']:
        N=2000
        #reduce the number of samples in the validation set to 1000 for pre-training
        #identify the remaining ids after filtering for val_exclusion_set
        val_df = train_df[train_df['split']=='val']
        all_val_ids = set(val_df['unique_id'].unique())
        remaining_ids = set(val_df[~val_df['unique_id'].isin(val_exclusion_set)]['unique_id'].unique())
        #randomly sample N ids from the remaining ids
        sampled_ids = random.sample(list(remaining_ids), N)
        val_exclusion_set = all_val_ids - set(sampled_ids)
        print(f"Reduced the number of samples in the validation set from {len(all_val_ids)} to {N} for pre-training. Excluded {len(val_exclusion_set)} samples.", flush=True)
    return val_exclusion_set

def return_model_info(params):
    print(f"Model properties:")
    print(f"Model name -----> {params['model']}")
    if 'custom_pre_trained_weights_old' in params:
        print(f"Initial weights -----> {params['custom_pre_trained_weights_old']} (old run)")
    else:
        print(f"Initial weights -----> {params['custom_pre_trained_weights']}")
    print(f"Decoder structure -----> {params['model_structure']}")
    print(f"Fine tuning strategy -----> {params['layers_to_unfreeze']}")
    print(f"Data modality -----> {params['data_modality']}")
    print(f"Balancing strategy -----> factor={params['balancing_factor']}, balanced_data={params['balanced_data']}, weighted_loss={params['use_balanced_weights']}, balance_validation={params['balance_validation']}")
    print(f"Selected sequence -----> {params['censor_time']}")
    print('Training parameters:')
    print(f"  use_opt_groups: {params['use_opt_groups']}")
    print(f"  lr_backbone: {params['lr_backbone']}")
    print(f"  lr_classifier_head: {params['lr_classifier_head']}")
    print(f"  lr_scheduling: {params['lr_scheduling']}")
    #print(f"  batch_size: {params['batch_size']}")
    print(f"  num_epochs: {params['num_epochs']}")
    print(f"  patience: {params['patience']}")
    print(f"  eta_min_cosine: {params['eta_min_cosine']}")
    print(f"  weight_decay: {params['weight_decay']}")
    print(f"  warmup_fraction: {params['warmup_fraction']}")
    print(f"Head parameters: {params['model_parameters']}")

def prepare_balanced_validation(worker,prefetch_factor,exp_params, grid_dict, transform, pattern_sampler=None):
    exp_params_temp=exp_params.copy()
    exp_params_temp['balance_validation'] = True
    exp_params_temp['balancing_factor'] = 1.0

    train_df = pd.read_parquet(exp_params_temp['list_of_ids_paths'])
    exclusion_set, val_exclusion_set, counts = prepare_exclusion_sets_PD(exp_params_temp,verbose=VERBOSE,class_col=CLASS_COL, exclude_cases=True)
    train_df, *_ = preprocess_PD_csv(train_df,exp_params.get('selected_properties', None), split_col='split')

    _,val_loader,_,_= prepare_loaders_PD(worker,prefetch_factor,exp_params_temp,exclusion_set,val_exclusion_set, grid_dict, transform, 
                                                    SHARD_PATTERN_train=SHARD_PATTERN_train, SHARD_PATTERN_val=SHARD_PATTERN_val, train_df=train_df,
                                                    pattern_sampler=pattern_sampler)
    return val_loader

def get_args():
    import argparse
    parser = argparse.ArgumentParser(description="I/O Benchmark for Multi-Tar Dataset")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of DataLoader workers")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for DataLoader")
    parser.add_argument("--batches_to_test", type=int, default=50, help="Number of batches to process for benchmark")
    return parser.parse_args()

def store_results(csv_data, results_df, results_df_pre, ckpt_path,params, group_name=None):
    merged_df = pd.merge(csv_data, results_df, on='unique_id', how='left')
    merged_df_pre = pd.merge(csv_data, results_df_pre, on='unique_id', how='left')
    #check for duplicate rows
    if merged_df.duplicated(subset=['unique_id']).any():
        print("Warning: There are duplicate rows in the merged dataframe based on 'unique_id'.")
    else:
        print("No duplicate rows found in the merged dataframe based on 'unique_id'.")
    #save the merged dataframe in a csv file
    merged_df.to_csv(os.path.join(ckpt_path, f"predictions.csv"), index=False)
    merged_df_pre.to_csv(os.path.join(ckpt_path, f"predictions_pre.csv"), index=False)
    #save params dict as predictions_metadata.pkl
    #save the exp_params dictionary to a pickle file in the checkpoint folder
    with open(os.path.join(ckpt_path, f"predictions_metadata.pkl"), 'wb') as f:
        pickle.dump(params, f)

def litmodel_initialization_from_checkpoint(model, ckpt_path, exp_params):
    if exp_params['grouped']:
        raise ValueError("Grouped models are not supported in this function. Please use the appropriate function for grouped models.")
    if exp_params.get('risk_model', False):
        # no legacy fallback: it would rebuild a single-logit classifier around the interval head
        # (risk_cfg, class counts and loss weights are restored from the checkpoint's hyperparameters)
        # recent torch loads checkpoints with weights_only=True: allow the repo's config dataclasses
        if hasattr(torch.serialization, "add_safe_globals"):
            from src.utils.training_utils import (DataShape, EvalConfig, LossConfig, OptimConfig,
                                                  OptimGroup, RiskConfig, SchedulerConfig)
            torch.serialization.add_safe_globals([DataShape, EvalConfig, LossConfig, OptimConfig,
                                                  OptimGroup, RiskConfig, SchedulerConfig])
        return PDRiskModule.load_from_checkpoint(ckpt_path, model=model, strict=False)
    model_class=PDClassificationModule
    try:
        lit_model = model_class.load_from_checkpoint(ckpt_path, write_log=False, model=model, strict=False)
    except Exception as e:
        from src.utils.training_utils import DataShape
        print(f"Strict loading failed with error: {e}. Attempting to load with legacy")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        class_counts = (1,1) # Placeholder; replace with actual class counts if available
        lit_model = PDClassificationModule(model, class_counts, DataShape(total_units=1), num_classes=1)
        load_legacy_state_dict(lit_model, ckpt["state_dict"])
    return lit_model

# MARK: Helpers cross-sectional analysis
def _step_values(prob_1, how):
    """Per-step values to aggregate: logits for mean_logit, probabilities otherwise."""
    p = prob_1.clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)) if how == "mean_logit" else p

def _values_to_prob(x, how):
    return 1 / (1 + np.exp(-x)) if how == "mean_logit" else x

def _usable_steps(step_df, require_present):
    """Steps that count in the aggregate. In a modality-subset group a step without data
    for the subset only shows the model an imputed blank, so it is left out."""
    if require_present and "has_modality_data" in step_df:
        return step_df["has_modality_data"].astype(bool)
    return pd.Series(True, index=step_df.index)

def aggregate_steps_per_subject(step_df, how="mean_logit", threshold=0.5, require_present=True):
    """One row per subject, same tuple as get_result_df: (df, probs (N,2), preds, labels).

    With require_present, steps without modality data are left out; a subject with no
    such step at all falls back to all its steps, so every group keeps the same subjects.
    """
    if how not in ("mean_logit", "mean_prob", "max_prob"):
        raise ValueError(f"unknown aggregation {how!r}")
    sid = step_df["unique_id"]
    if step_df["true_label"].groupby(sid).nunique().max() > 1:
        raise ValueError("a subject has steps with different labels")
    use = _usable_steps(step_df, require_present)
    keep = use | ~use.groupby(sid).transform("any")
    v = _step_values(step_df["probability_1"], how).where(keep)     # NaN = left out
    agg = v.groupby(sid).max() if how == "max_prob" else v.groupby(sid).mean()
    p1 = _values_to_prob(agg, how)
    df = pd.DataFrame({"unique_id": p1.index,
                       "true_label": step_df["true_label"].groupby(sid).first().values,
                       "predicted_label": (p1.values > threshold).astype(float),
                       "probability_0": 1 - p1.values, "probability_1": p1.values,
                       "n_steps": sid.groupby(sid).size().values,
                       "n_steps_used": keep.groupby(sid).sum().values})
    if "has_modality_data" in step_df:
        df["has_modality_data"] = step_df["has_modality_data"].astype(bool).groupby(sid).any().values
    probs = df[["probability_0", "probability_1"]].values
    return df, probs, df["predicted_label"].values, df["true_label"].values

def cumulative_step_predictions(step_df, how="mean_logit", threshold=0.5, require_present=True):
    """Each step's prediction becomes the aggregate of the subject's steps up to and
    including it, in questionnaire (slot) order: what a causal model would output there.
    The step's own probability is kept in probability_1_step.

    Same rule as aggregate_steps_per_subject: steps without modality data are left out
    once the subject has a step with data; before that, all steps so far are used. So the
    value at a subject's last pre-diagnosis step equals its pre-diagnosis aggregate.
    """
    if how not in ("mean_logit", "mean_prob", "max_prob"):
        raise ValueError(f"unknown aggregation {how!r}")
    df = step_df.sort_values(["unique_id", "slot"]).copy()
    sid = df["unique_id"]
    v = _step_values(df["probability_1"], how)

    def running(mask):
        if how == "max_prob":   # NaN until the first step in mask, then carried forward
            return v.where(mask).groupby(sid).cummax().groupby(sid).ffill()
        n = mask.astype(float).groupby(sid).cumsum()
        return v.where(mask, 0.0).groupby(sid).cumsum() / n.replace(0, np.nan)

    use = _usable_steps(df, require_present)
    run = running(use).fillna(running(pd.Series(True, index=df.index)))
    p1 = _values_to_prob(run, how)
    df["probability_1_step"] = df["probability_1"]
    df["probability_1"] = p1
    df["probability_0"] = 1 - p1
    df["predicted_label"] = (p1 > threshold).astype(float)
    df["n_steps_seen"] = sid.groupby(sid).cumcount() + 1
    return df

# MARK: Tests
def check_for_determinism(outputs, val_loader, lit_model, trainer, exp_params, save_path, VERBOSE, CLASS_COL, 
                          SHARD_PATTERN_train, SHARD_PATTERN_val, grid_dict, transform, exclusion_set, 
                          val_exclusion_set, train_df, worker, prefetch_factor, need_causal_pass, pattern_sampler=None):
    def _probs(outputs, group='all'):
        df = get_result_dfs_per_group(outputs, class_names=None)[group][0]
        dup = df['unique_id'].duplicated().sum()
        if dup:
            print(f'[check] {dup} duplicated subject ids in one run', flush=True)
        return df.drop_duplicates('unique_id').set_index('unique_id')


    def _compare(a, b, name_a, name_b, out_dir):
        pcols = [c for c in a.columns if c.startswith('probability_')]
        j = a[pcols].join(b[pcols], lsuffix='_a', rsuffix='_b', how='outer')
        only = j.isna().any(axis=1)
        d = np.abs(j.loc[~only, [c + '_a' for c in pcols]].values
                - j.loc[~only, [c + '_b' for c in pcols]].values).max(1)
        print(f'[check] {name_a} vs {name_b}: {len(d)} common subjects, {int(only.sum())} in only one run; '
            f'max |dp| {d.max():.3g}, median {np.median(d):.3g}, >1e-3: {(d > 1e-3).sum()}', flush=True)
        j.assign(maxdiff=pd.Series(d, index=j.index[~only])).to_csv(
            os.path.join(out_dir, f'check_{name_a}_vs_{name_b}.csv'))


    out_dir = os.path.join(save_path, 'reproducibility')
    os.makedirs(out_dir, exist_ok=True)
    lit_model.predict_causal = need_causal_pass

    # A and B: same loader, same model, two passes (RNG state advances in between)
    run_a = _probs(outputs)                                        # the pass you already ran
    run_b = _probs(trainer.predict(lit_model, dataloaders=val_loader))
    _compare(run_a, run_b, 'run_a', 'run_b', out_dir)

    # C: batch size 1 (no batch-mates, no padding to other subjects)
    exp_bs1 = {**exp_params, 'batch_size': 1}
    _, val_loader_bs1, _, _ = prepare_loaders_PD(worker, prefetch_factor, exp_bs1, exclusion_set, val_exclusion_set,
                                                grid_dict, transform, SHARD_PATTERN_train=SHARD_PATTERN_train,
                                                SHARD_PATTERN_val=SHARD_PATTERN_val, train_df=train_df,
                                                running_eval=True, pattern_sampler=pattern_sampler)
    run_c = _probs(trainer.predict(lit_model, dataloaders=val_loader_bs1))
    _compare(run_a, run_c, 'run_a', 'batch1', out_dir)

    # D: plain forward instead of the causal-prefix pass (what seqxai uses)
    lit_model.predict_causal = False
    run_d = _probs(trainer.predict(lit_model, dataloaders=val_loader))
    _compare(run_a, run_d, 'run_a', 'plain_forward', out_dir)
    lit_model.predict_causal = need_causal_pass
    return

def compare_w_seqxai(outputs, val_loader, lit_model, trainer, exp_params, save_path, VERBOSE, CLASS_COL, 
                          SHARD_PATTERN_train, SHARD_PATTERN_val, grid_dict, transform, exclusion_set, 
                          val_exclusion_set, train_df, worker, prefetch_factor, need_causal_pass, time_df):
    def _probs(outputs, group='all'):
        df = get_result_dfs_per_group(outputs, class_names=None)[group][0]
        dup = df['unique_id'].duplicated().sum()
        if dup:
            print(f'[check] {dup} duplicated subject ids in one run', flush=True)
        return df.drop_duplicates('unique_id').set_index('unique_id')

    def _probs_from_pre(outputs, group='all'):
        df = get_pre_diagnosis_only_results(get_per_step_results_per_group(outputs, time_df, class_names=None)[group],exp_params)[0]
        dup = df['unique_id'].duplicated().sum()
        if dup:
            print(f'[check] {dup} duplicated subject ids in one run', flush=True)
        return df.drop_duplicates('unique_id').set_index('unique_id')


    def _compare(a, b, name_a, name_b, out_dir):
        pcols = [c for c in a.columns if c.startswith('probability_')]
        j = a[pcols].join(b[pcols], lsuffix='_a', rsuffix='_b', how='outer')
        only = j.isna().any(axis=1)
        d = np.abs(j.loc[~only, [c + '_a' for c in pcols]].values
                - j.loc[~only, [c + '_b' for c in pcols]].values).max(1)
        print(f'[check] {name_a} vs {name_b}: {len(d)} common subjects, {int(only.sum())} in only one run; '
            f'max |dp| {d.max():.3g}, median {np.median(d):.3g}, >1e-3: {(d > 1e-3).sum()}', flush=True)
        j.assign(maxdiff=pd.Series(d, index=j.index[~only])).to_csv(
            os.path.join(out_dir, f'check_{name_a}_vs_{name_b}.csv'))

    VAL_PREFIX = "val/"
    INDEX_CSV = '/home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_id_to_shard_offsets.csv'
    from src.utils.image_processing import get_augmentation_transform
    out_dir = os.path.join(save_path, 'reproducibility')
    os.makedirs(out_dir, exist_ok=True)
    lit_model.predict_causal = need_causal_pass

    # A and B: same loader, same model, two passes (RNG state advances in between)
    run_a = _probs(outputs)                                        # the pass you already ran
    run_b = _probs_from_pre(outputs)                                        # the pass you already ran (pre-diagnosis)
    

    #pass from seqxai df using all_matched data 
    ds = build_pd_dataset(INDEX_CSV, exp_params['data_folder'], exp_params, transform, grid_dict,
                      exclusion_set=val_exclusion_set, train_df=train_df, shard_prefix=VAL_PREFIX,
                      ids=run_a.index.tolist())
    loader_e = DataLoader(ds, batch_size=exp_params['batch_size'], collate_fn=make_pd_collate(exp_params),
                        num_workers=worker)
    lit_model.predict_causal = False
    run_e = _probs(trainer.predict(lit_model, dataloaders=loader_e))

    #pass from seqxai df using pre_diagnosis data
    temp_exp_params = exp_params.copy()
    temp_exp_params['censor_time'] = 'pre_diagnosis'
    ds_2 = build_pd_dataset(INDEX_CSV, temp_exp_params['data_folder'], temp_exp_params, transform, grid_dict,
                          exclusion_set=val_exclusion_set, train_df=train_df, shard_prefix=VAL_PREFIX,
                          ids=run_a.index.tolist())
    loader_f = DataLoader(ds_2, batch_size=exp_params['batch_size'], collate_fn=make_pd_collate(temp_exp_params),
                        num_workers=worker)
    run_f = _probs(trainer.predict(lit_model, dataloaders=loader_f))

    _compare(run_a, run_e, 'run_a', 'indexed', out_dir)
    _compare(run_b, run_f, 'run_b', 'indexed', out_dir)

    #save the run_a and run_e dataframes in a csv file
    run_a.to_csv(os.path.join(out_dir, f"run_a.csv"))
    run_b.to_csv(os.path.join(out_dir, f"run_b.csv"))
    run_e.to_csv(os.path.join(out_dir, f"run_e.csv"))
    run_f.to_csv(os.path.join(out_dir, f"run_f.csv"))

    return

def compare_censor_pre_diag(outputs, val_loader, lit_model, trainer, exp_params, save_path, VERBOSE, CLASS_COL, 
                          SHARD_PATTERN_train, SHARD_PATTERN_val, grid_dict, transform, exclusion_set, 
                          val_exclusion_set, train_df, worker, prefetch_factor, need_causal_pass, time_df):
    def _probs(outputs, group='all'):
        df = get_result_dfs_per_group(outputs, class_names=None)[group][0]
        dup = df['unique_id'].duplicated().sum()
        if dup:
            print(f'[check] {dup} duplicated subject ids in one run', flush=True)
        return df.drop_duplicates('unique_id').set_index('unique_id')

    def _probs_from_pre(outputs, group='all'):
        df = get_pre_diagnosis_only_results(get_per_step_results_per_group(outputs, time_df, class_names=None)[group],exp_params)[0]
        dup = df['unique_id'].duplicated().sum()
        if dup:
            print(f'[check] {dup} duplicated subject ids in one run', flush=True)
        return df.drop_duplicates('unique_id').set_index('unique_id')


    def _compare(a, b, name_a, name_b, out_dir):
        pcols = [c for c in a.columns if c.startswith('probability_')]
        j = a[pcols].join(b[pcols], lsuffix='_a', rsuffix='_b', how='outer')
        only = j.isna().any(axis=1)
        d = np.abs(j.loc[~only, [c + '_a' for c in pcols]].values
                - j.loc[~only, [c + '_b' for c in pcols]].values).max(1)
        print(f'[check] {name_a} vs {name_b}: {len(d)} common subjects, {int(only.sum())} in only one run; '
            f'max |dp| {d.max():.3g}, median {np.median(d):.3g}, >1e-3: {(d > 1e-3).sum()}', flush=True)
        j.assign(maxdiff=pd.Series(d, index=j.index[~only])).to_csv(
            os.path.join(out_dir, f'check_{name_a}_vs_{name_b}.csv'))

    VAL_PREFIX = "val/"
    INDEX_CSV = '/home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_id_to_shard_offsets.csv'
    from src.utils.image_processing import get_augmentation_transform
    out_dir = os.path.join(save_path, 'reproducibility')
    os.makedirs(out_dir, exist_ok=True)
    lit_model.predict_causal = need_causal_pass

    # A and B: same loader, same model, two passes (RNG state advances in between)
    run_c = _probs(outputs)                                        # the pass you already ran                                      # the pass you already ran (pre-diagnosis)
    

    #pass from seqxai df using all_matched data 
    ds = build_pd_dataset(INDEX_CSV, exp_params['data_folder'], exp_params, transform, grid_dict,
                      exclusion_set=val_exclusion_set, train_df=train_df, shard_prefix=VAL_PREFIX,
                      ids=run_c.index.tolist())
    loader_g = DataLoader(ds, batch_size=exp_params['batch_size'], collate_fn=make_pd_collate(exp_params),
                        num_workers=worker)
    lit_model.predict_causal = False
    run_g = _probs(trainer.predict(lit_model, dataloaders=loader_g))

    _compare(run_c, run_g, 'run_c', 'indexed', out_dir)

    #save the run_a and run_e dataframes in a csv file
    run_c.to_csv(os.path.join(out_dir, f"run_c.csv"))
    run_g.to_csv(os.path.join(out_dir, f"run_g.csv"))

    #load b and f from the csv files and compare them
    def load_run(path):
        return pd.read_csv(path, index_col='unique_id', dtype={'unique_id': str})
    run_b = load_run(os.path.join(out_dir, f"run_b.csv"))
    run_f = load_run(os.path.join(out_dir, f"run_f.csv"))

    _compare(run_c, run_b, 'run_c', 'run_b', out_dir)
    _compare(run_c, run_f, 'run_c', 'run_f', out_dir)
    _compare(run_g, run_f, 'run_g', 'run_f', out_dir)

    return


if __name__ == "__main__":
    main(exp_params)
    