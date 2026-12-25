import tarfile
import time
import io
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import os
import pandas as pd 
import torch.nn as nn
import time
import webdataset as wds
import glob
from tqdm import tqdm
import torch.optim as optim
from torchvision import models
import torchvision.utils as vutils
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger
from torchmetrics.classification import MulticlassRecall
import random
import shutil
#from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.callbacks import Callback
import re
import signal
import sys
import pickle
from pympler import asizeof
import numpy as np
import psutil
import math
from peft import LoraConfig, get_peft_model

from src.utils.training_utils import load_config
from src.utils.data_loading import prepare_loaders_PD, load_grid_dict, synthetic_data_override, prepare_rep_dataloaders, build_pattern_sampler
from src.utils.data_loading.sampler_report import adjust_class_counts, sampler_report
from src.utils.data_loading import prepare_PD_dataset, prepare_exclusion_sets_PD, return_file_paths, get_representation_file_path, pre_trained_weights
from src.utils.models import SequenceQuestionnaireModel, SetQuestionnaireModel, load_ln_checkpoint, FlexibleSequenceQuestionnaireModel, ModularModel
from src.utils.models import get_model, test_output, unfreeze_layers
from src.utils.visualization import debug_images_PD, debug_print_batch_meta
from src.utils.image_processing import ResizeLongestSide, PadToSquare, get_augmentation_transform, get_transforms,get_mu_std, ALL_SYNTHETIC_TRANSFORMS
from src.utils.image_processing import ALL,NO_AUG,PHOTO_ONLY,GEOM_ONLY
from src.utils.tabular_data_utils import preprocess_PD_csv, _manage_cases_selected_as_controls
from src.utils.training_utils import get_input_modality

from src.utils.training_utils.pd_training.logging_utils import training_log
from src.utils.training_utils import (DataShape, EvalConfig, LossConfig, OptimConfig, RiskConfig, SchedulerConfig,
                         PDClassificationModule, PDRiskModule,
                         PDMatchedClassificationModule, PDMatchedRiskModule, setup_matched_training,
                         default_callbacks, trainer_kwargs,
                         set_automatic_hyperparameters, get_optimization_groups)
from src.utils.training_utils.pd_training.callbacks.smoothing import SmoothedMetric, split_smoothed_metric
from src.utils.training_utils.pd_training.callbacks.sequence_patterns import SequencePatternLogger
from src.utils.training_utils.pd_training.callbacks.example_batches import ExampleBatchLogger
from src.utils.data_loading.pd_shared_helpers import property_names
from src.utils.training_utils.pd_training.callbacks.diagnostics import (BestMetricTracker, ClearCache, 
                                                                        TimeLoader, MemMonitor, BatchTimer, ThroughputMonitor, WriteProbe,
                                                                        ParameterSummary)


RESTORE = False
version_override =  7
SAVE_DEBUG_PATH = "/home/a_morelli/vscode_projects/model_training/data/debug_training"
VERBOSE = False

#if you need the following variables load them from the csv_data ->
#last available questionnaire for the subject, last_q = id_row['last_avail_q']
#variables_to_add = ['etudegp', 'profq2', 'lateralite', 'relative_age', 'birth_date', 'follow_up_time']
#filter these first when rebalancing: warning==1 if the control was selected with at least -> "at_least_warning": at_least_warning,
    
def main(cfg = None, source_path=None):
    if cfg is None:
        cfg = load_config()
    
    exp_params = cfg.get("experiment", {})
    worker = cfg.get("num_workers", 4)
    parallel_run = cfg.get("parallel_run", 1)
    parallel_run_ext = f"_{parallel_run}" if parallel_run > 1 else ""
    exp_params["data_modality"] = get_input_modality(exp_params["data_modality_name"])
    exp_params['view_mask_always'] = True #record for the evaluation: before this key, models without covariates never got the mask
    exp_params['custom_pre_trained_weights'] = pre_trained_weights(exp_params.get('custom_pre_trained_weights_name', None))
    exp_params['synthetic_proportions'] = [1/len(ALL_SYNTHETIC_TRANSFORMS) for _ in range(len(ALL_SYNTHETIC_TRANSFORMS))]

    SOURCE_PATH = get_source_path(exp_params, path=source_path)
    # Authomatic settings
    exp_params['list_of_ids_paths'], exp_params['data_folder'], exp_params['grid_dict_path'] = return_file_paths(exp_params['problem'], exp_params['grouped'], exp_params['pre_training'])
    exp_params = set_automatic_hyperparameters(exp_params)
    exp_params = setup_matched_training(exp_params) #checks the options it needs; does nothing when matched_training is null
    SHARD_PATTERN_train = os.path.join(exp_params['data_folder'],"train/worker*_shard-*.tar")
    SHARD_PATTERN_val = os.path.join(exp_params['data_folder'],"val/worker*_shard-*.tar")

    define_optimization_groups, last_stage = get_optimization_groups(model_name=exp_params['model'],exp_params=exp_params)
    if 'last_stage' in exp_params['layers_to_unfreeze']:
        exp_params['layers_to_unfreeze'] = last_stage+['classifier']
    print(f"define_optimization_groups: {define_optimization_groups}", flush=True)

    OUTPUT_PATH = os.path.join(SOURCE_PATH,f"{exp_params['model']}_model_results")
    CHECKPOINT_PATH = os.path.join(OUTPUT_PATH, f"checkpoints{parallel_run_ext}")
    exp_params['CHECKPOINT_PATH'] = CHECKPOINT_PATH
    exp_params['OUTPUT_PATH'] = OUTPUT_PATH
    exp_params['SOURCE_PATH'] = SOURCE_PATH
            
    prefetch_factor = exp_params['prefetch_factor'] if worker > 0 else None
    exp_params['precision'] = _resolve_precision(exp_params['precision'])
    exp_params['debug_imgs'] = True

    print(f"baseline: {rss_gb():.2f}") #0.81

    validity_checks(exp_params)

    #set seed with lightning for reproducibility
    L.seed_everything(exp_params['seed'], workers=True)

    exp_params['norm_mu'],exp_params['norm_std'] = get_mu_std(exp_params, verbose=VERBOSE)

    exp_params=synthetic_data_override(exp_params, verbose=VERBOSE)
    
    #load grid_files for selecting chunks from the images during the dataloading
    grid_dict = load_grid_dict(exp_params)
    pattern_sampler = build_pattern_sampler(exp_params) #pattern sampler is a tuple (sampler, chunk_lookup) 
    

    print(f"after grid_dict : {rss_gb():.2f}", flush=True) #8.10

    #exclude controls from the training if i want to reduce the asimmetry of the dataset (for example if i want to have a 1:1 ratio between cases and controls)
    exclusion_set, val_exclusion_set, counts = prepare_exclusion_sets_PD(exp_params,verbose=VERBOSE,class_col=exp_params['class_col'])

    if RESTORE:
        restore(version_override, exp_params, CHECKPOINT_PATH, define_optimization_groups)
        return
    
    write_log, current_version = logging_initialization(CHECKPOINT_PATH,OUTPUT_PATH) 
    print(f"current_version: {current_version}", flush=True)

    train_df, exclusion_set, val_exclusion_set = load_and_modify_train_df(exp_params, exclusion_set, val_exclusion_set)

    #print the value counts for each unique value of the split column
    print(f"[DEBUG] train_df split value counts:\n{train_df['split'].value_counts()}", flush=True)

    n_local,n_global = _selected_properties_get_dims(exp_params, train_df)
    print(f"n_local: {n_local}, n_global: {n_global}", flush=True)
    model, transform = model_initialization(write_log,exp_params,verbose=VERBOSE, **exp_params['model_parameters'], 
                                            n_local=n_local, n_global=n_global)

    if VERBOSE:
        with pd.option_context('display.max_rows', None, 'display.max_columns', None):
            print("train_df after preprocessing:", train_df.head(), flush=True)

    val_exclusion_set = override_val_exclusion(train_df, val_exclusion_set, exp_params)

    counts = log_sampler_eliminations(pattern_sampler, train_df, exclusion_set, val_exclusion_set, counts,
                                      exp_params['class_col'], os.path.join(CHECKPOINT_PATH, f"v_{current_version}"), write_log)
    counts = setup_paired_sampling(pattern_sampler, train_df, exclusion_set, counts, write_log)
    
    #get_memory_usage(grid_dict, train_df, exclusion_set)
    train_loader,val_loader = get_loaders_helper(worker,prefetch_factor,exp_params,
                       exclusion_set,val_exclusion_set, grid_dict, 
                       transform,SHARD_PATTERN_train=SHARD_PATTERN_train, SHARD_PATTERN_val=SHARD_PATTERN_val,
                       train_df=train_df, pattern_sampler=pattern_sampler)
    
    '''p = psutil.Process(os.getpid())
    for i, batch in enumerate(train_loader):
        del batch
        if i % 200 == 0:
            print(f"batch {i}: rss={p.memory_info().rss/1e9:.2f} GB", flush=True)
        if i == 300: break'''
    
    if exp_params['debug_imgs']:
        debug(train_loader,val_loader,exp_params, parallel_run_ext=parallel_run_ext)
    
    with training_log(write_log):
        lit_model, shape, eval_cfg = litmodel_initialization(model,counts,write_log,define_optimization_groups,exp_params, 
                                                             exclusion_set, VERBOSE)

        trainer, metrics_tracker = trainer_definition(current_version, exp_params, lit_model, shape,eval_cfg,
                                                      pattern_sampler=pattern_sampler, parallel_run_ext=parallel_run_ext,
                                                      train_columns=train_df.columns)

        exp_params['timestamp'] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        exp_params['best_epoch'] = "N/A (Cancelled)"
        exp_params['best_val_loss'] = "N/A (Cancelled)"
        exp_params['best_val_acc'] = "N/A (Cancelled)"
        exp_params['best_train_acc'] = "N/A (Cancelled)"
        exp_params['current_version'] = current_version

        '''it = iter(train_loader)
        for _ in range(60): next(it)
        t = time.time()
        for _ in range(300): next(it)
        print("pre-fit time per dataloader:", (time.time() - t) / 300)'''

        trainer.fit(lit_model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    
    # If it finishes successfully, update the metrics dictionary with the real values
    exp_params["best_epoch"] = metrics_tracker.best_epoch
    exp_params["best_val_loss"] = metrics_tracker.best_val_loss
    exp_params["best_val_acc"] = metrics_tracker.best_val_acc
    exp_params["best_train_acc"] = metrics_tracker.best_train_acc
    #with save_top_k > 1 there are several best-*.ckpt files: record which one is the best
    best_ckpt = next((cb.best_model_path for cb in trainer.checkpoint_callbacks
                      if cb.monitor is not None and cb.best_model_path), None)
    exp_params["best_checkpoint"] = os.path.basename(best_ckpt) if best_ckpt else None
    #copy the list_ids parquet file to the checkpoint folder with the name  -> i can check which csv was used for the training of this model
    base_name = os.path.basename(exp_params['list_of_ids_paths'])
    copy_path = os.path.join(CHECKPOINT_PATH,f'v_{current_version}', 'during_training_' + base_name)
    train_df.to_parquet(copy_path, index=False)
    exp_params['optimization_groups'] = define_optimization_groups
    
    # Save normal log
    save_experiment_logs(exp_params)
        
    #save the exp_params dictionary to a pickle file in the checkpoint folder
    with open(os.path.join(CHECKPOINT_PATH,f'v_{current_version}', 'exp_params.pkl'), 'wb') as f:
        pickle.dump(exp_params, f)
    return int(current_version)   # numpy int when read from experiments_log.csv

#### test functions ######


#### HELPER FUCNTIONS #### 
def load_and_modify_train_df(exp_params, exclusion_set, val_exclusion_set):
    csv_path = exp_params['list_of_ids_paths']
    if 'model' in csv_path:
        print(f"[WARNING] list_of_ids_paths contains 'model', using absolute path instead of relative path: {csv_path}")
        csv_path = return_file_paths('PD', False, False)[0]
    
    train_df = pd.read_parquet(csv_path)
    print(f"Loaded train_df with {len(train_df)} rows from {exp_params['list_of_ids_paths']}", flush=True)
    covariate_cols = (exp_params.get('selected_properties') or [])+(exp_params.get('risk_columns') or [])
    print(f"Using covariate columns: {covariate_cols}", flush=True)
    train_df, *_ = preprocess_PD_csv(train_df, covariate_cols, split_col='split',
                                        train_df_path=csv_path)
    train_df, exclusion_set, val_exclusion_set = _manage_cases_selected_as_controls(train_df, exp_params, exclusion_set, val_exclusion_set, verbose=VERBOSE)
    return train_df, exclusion_set, val_exclusion_set

def get_source_path(exp_params=None, path=None):
    if path is not None:
        return path
    if exp_params['problem'] == 'PD' and not exp_params['pre_training']:
        return "/home/a_morelli/models/model_training_logs/PD/"
        #return "/mnt/beegfs02/scratch/a_morelli/model_training/PD/"
    elif exp_params['problem'] == 'PD' and exp_params['pre_training']:
        return "/home/a_morelli/models/model_training_logs/pre_trained_models/E3N"
        #return "/mnt/beegfs02/scratch/a_morelli/model_training/pre_trained_models/E3N"
    elif exp_params['problem'] == 'handedness':
        return "/home/a_morelli/models/model_training_logs/handedness/"
        #return "/mnt/beegfs02/scratch/a_morelli/model_training/handedness/"
    else:
        raise ValueError(f"Unknown problem type: {exp_params['problem']}")

def get_loaders_helper(worker,prefetch_factor,exp_params,
                       exclusion_set,val_exclusion_set, grid_dict, 
                       transform,SHARD_PATTERN_train, SHARD_PATTERN_val,
                       train_df, pattern_sampler=None, running_eval=False):
    repr_file_path = exp_params.get('representation_file_path',None)
    view_groups = _build_view_groups(exp_params['data_modality']) if exp_params['model_parameters'].get('use_view_groups', False) else None
    if repr_file_path is not None:
        #matched_training: batches of whole matched sets. Not for the evaluation, which predicts on every subject as usual
        matched = None
        if exp_params.get('matched_training') and not running_eval:
            matched = dict(sets_per_batch=exp_params.get('matched_sets_per_batch', 8),
                           controls_per_case=exp_params.get('matched_controls_per_case'))
        #the table keeps the labels of when it was extracted: 'convert' (cases selected as controls -> 0) needs those of train_df
        labels = None
        if exp_params.get('manage_cases_selected_as_controls') == 'convert':
            labels = train_df.set_index(train_df['unique_id'].astype(str))[exp_params['class_col']].to_dict()
        loaders = prepare_rep_dataloaders(repr_file_path, train_df, exp_params,
                                          view_groups, batch_size=exp_params.get('batch_size', 16), num_workers=worker,
                                          exclusion_set=exclusion_set, val_exclusion_set=val_exclusion_set,
                                          pattern_sampler=pattern_sampler, matched=matched, labels=labels)
        train_loader = loaders['train']
        val_loader = loaders['val']
        if matched is not None:
            exp_params['matched_train_sets'] = train_loader.batch_sampler.n_sets
    else:
        train_loader,val_loader,_,_= prepare_loaders_PD(worker,prefetch_factor,exp_params,exclusion_set,val_exclusion_set, 
                                                                        grid_dict, transform, 
                                                                        SHARD_PATTERN_train=SHARD_PATTERN_train, SHARD_PATTERN_val=SHARD_PATTERN_val,
                                                                        train_df=train_df, merge_shards=exp_params['merge_shards'],
                                                                        pattern_sampler=pattern_sampler, running_eval=running_eval)
    return train_loader,val_loader

def _resolve_precision(requested: str = "bf16-mixed") -> str:
    if requested != "bf16-mixed":
        return requested
    if not torch.cuda.is_available():
        return "bf16-mixed"  # bf16 autocast also works on CPU
    # including_emulation=False -> only True on GPUs with native bf16 (Ampere / sm_80+)
    try:
        native = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older PyTorch without that argument
        native = torch.cuda.get_device_capability()[0] >= 8
    if native:
        print("Requested bf16, using native bf16 precision (Ampere or newer GPU).", flush=True)
    else:
        print("Requested bf16 but using fp16 (pre-Ampere GPU).", flush=True)
    return "bf16-mixed" if native else "16-mixed"

def override_val_exclusion(train_df, val_exclusion_set, exp_params):
    if exp_params['pre_training']:
        N=exp_params.get('max_val_samples', 2000)  #reduce the number of samples in the validation set to 1000 for pre-training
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

def restore(current_version, exp_params, CHECKPOINT_PATH, define_optimization_groups=None):
    exp_params['timestamp'] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    exp_params['best_epoch'] = "N/A (Cancelled)"
    exp_params['best_val_loss'] = "N/A (Cancelled)"
    exp_params['best_val_acc'] = "N/A (Cancelled)"
    exp_params['best_train_acc'] = "N/A (Cancelled)"
    exp_params['current_version'] = current_version

    exp_params['optimization_groups'] = define_optimization_groups

    # Save normal log
    save_experiment_logs(exp_params)
        
    #save the exp_params dictionary to a pickle file in the checkpoint folder
    with open(os.path.join(CHECKPOINT_PATH,f'v_{current_version}', 'exp_params.pkl'), 'wb') as f:
        pickle.dump(exp_params, f)

def get_memory_usage(grid_dict, train_df, exclusion_set):
    def sizeof_grid_dict(d):
        """Sum numpy buffer sizes + rough python overhead for a (possibly nested) dict."""
        total = 0
        n_objects = 0
        stack = [d]
        while stack:
            obj = stack.pop()
            n_objects += 1
            if isinstance(obj, np.ndarray):
                total += obj.nbytes
            elif isinstance(obj, dict):
                total += sys.getsizeof(obj)
                stack.extend(obj.keys())
                stack.extend(obj.values())
            elif isinstance(obj, (list, tuple, set)):
                total += sys.getsizeof(obj)
                stack.extend(obj)
            else:
                total += sys.getsizeof(obj)
        return total, n_objects

    nbytes, nobjs = sizeof_grid_dict(grid_dict)
    print(f"grid_dict: {nbytes/1e9:.2f} GB across {nobjs:,} python objects")

    print(f"train_df: {train_df.memory_usage(deep=True).sum()/1e9:.2f} GB, "
        f"dtypes:\n{train_df.dtypes.value_counts()}")

    print(f"exclusion_set: {sys.getsizeof(exclusion_set)/1e9:.3f} GB, "
        f"{len(exclusion_set):,} items", flush=True)

def rss_gb(): return psutil.Process(os.getpid()).memory_info().rss / 1e9

def validity_checks(exp_params):
    if exp_params['grouped']==False and 'group' in exp_params['data_folder']:
        raise ValueError("Error: you have selected grouped=False but the data_folder contains 'group' in its name. Please check your settings.")
    

# stopping metrics: names the module actually logs
_MAX_METRICS = {"val/pr_auc", "val/f1_pos", "val/mcc", "val/acc", "val/balanced_acc",
                "val_subject/pr_auc", "val_subject/balanced_accuracy"}
_MIN_METRICS = {"val/loss", "val/loss_unweighted"}
# per-step window labels (step_label_window): every validation step against its own window label
_STEP_WINDOW_METRICS = {"val_step/roc_auc", "val_step/pr_auc"}
# logged rank_zero_only -> missing on ranks > 0 -> MisconfigurationException
_UNMONITORABLE = {"val/balanced_accuracy": "val/balanced_acc"}


def resolve_stopping_mode(metric, lit_model=None):
    """'max' or 'min' for a stopping_metric (without the _smooth suffix); raises for a metric
    the module does not log."""
    # matched_training: val_set/auc|top1|loss, and val_set_<interval>/auc for the risk model
    if metric.startswith("val_set"):
        valid = [f"val_set/{name}" for name in getattr(lit_model, "set_metrics", ())]
        valid += [f"val_set_{name}/auc" for name in getattr(lit_model, "_interval_names", ())]
        if metric not in valid:
            raise ValueError(f"'{metric}' is not logged; " + (f"valid: {valid}" if valid else "it needs matched_training"))
        return "min" if metric.endswith("/loss") else "max"
    # risk model: val_h{H}/roc_auc and val_h{H}/pr_auc, one pair per eval horizon
    if re.fullmatch(r"val_h\d+(\.\d+)?/(roc_auc|pr_auc)", metric):
        return "max"
    # val_at{X}/pr_auc|roc_auc and val_at/pr_auc_mean|roc_auc_mean (val_at_horizons)
    m = re.fullmatch(r"val_at(\d+(?:\.\d+)?)?/(roc_auc|pr_auc)(_mean)?", metric)
    if m and bool(m.group(1)) != bool(m.group(3)):
        horizons = tuple(getattr(lit_model, "at_horizons", ()) or ())
        if not horizons:
            raise ValueError(f"'{metric}' is only logged with val_at_horizons (e.g. [1, 3, 5])")
        if m.group(1) and float(m.group(1)) not in horizons:
            raise ValueError(f"'{metric}': {m.group(1)} is not in val_at_horizons {list(horizons)}")
        return "max"
    if metric in _STEP_WINDOW_METRICS:
        if getattr(lit_model, "step_label_window", None) is None:
            raise ValueError(f"'{metric}' is only logged with step_label_window (per-step window labels)")
        return "max"
    if metric in _UNMONITORABLE:
        raise ValueError(
            f"'{metric}' is logged rank_zero_only and cannot be monitored under "
            f"DDP. Use '{_UNMONITORABLE[metric]}' instead.")
    if metric in _MAX_METRICS:
        return "max"
    if metric in _MIN_METRICS:
        return "min"
    raise ValueError(
        f"Unknown stopping_metric '{metric}'. Valid: "
        f"{sorted(_MAX_METRICS | _MIN_METRICS)}; for the risk model, "
        f"val_h{{H}}/roc_auc or val_h{{H}}/pr_auc for an eval horizon H; with val_at_horizons, "
        f"val_at{{X}}/pr_auc, val_at{{X}}/roc_auc, val_at/pr_auc_mean, val_at/roc_auc_mean; with step_label_window, "
        f"{sorted(_STEP_WINDOW_METRICS)}. Any of them can take the _smooth suffix.")


def trainer_definition(current_version, exp_params, lit_model, shape,eval_cfg, cv=None, pattern_sampler=None,
                       parallel_run_ext="", train_columns=()):
    def _resolve_mode(metric):
        return resolve_stopping_mode(metric, lit_model)


    def _val_runs_per_epoch(lit_model):
        """How many times validation runs per training epoch."""
        v = getattr(lit_model, "val_check_interval", None)
        if v is None:
            return 1
        # val_check_interval counts dataloader batches, not optimizer steps
        batches_per_epoch = ((lit_model.total_steps / lit_model.num_epochs)
                            * lit_model.accumulate_grad_batches)
        if isinstance(v, float):
            return max(1, int(round(1.0 / v)))
        return max(1, math.ceil(batches_per_epoch / int(v)))

    stopping_metric = exp_params['stopping_metric']
    # '<metric>_smooth' (e.g. val/pr_auc_smooth): select and stop on the mean of the last
    # smoothing_window validation checks of <metric>, published by SmoothedMetric
    base_metric, smoothed = split_smoothed_metric(stopping_metric)
    mode = _resolve_mode(base_metric)          # FIX 2/3: no unbound `mode`
    smoothing_callbacks = ([SmoothedMetric(base_metric, window=exp_params.get('smoothing_window', 3))]
                           if smoothed else [])

    # ---- FIX 1: patience is in validation checks, not epochs -----------------
    runs_per_epoch = _val_runs_per_epoch(lit_model)
    patience_checks = exp_params['patience'] * runs_per_epoch

    # ---- logger first, so paths are derived rather than reconstructed --------
    if cv is not None:
        log_root = os.path.join(exp_params['SOURCE_PATH'], f'tensor_board_logging{parallel_run_ext}',
                                exp_params['model'], str(current_version))
        tb_logger = TensorBoardLogger(save_dir=log_root, name='',
                                      log_graph=False, version=f'run_{cv}')
    else:
        log_root = os.path.join(exp_params['SOURCE_PATH'], f'tensor_board_logging{parallel_run_ext}')
        tb_logger = TensorBoardLogger(save_dir=log_root, name=exp_params['model'],
                                      log_graph=False, version=current_version)

    # FIX 5: log_dir is the ground truth; reconstructing it breaks on str versions
    if os.path.exists(tb_logger.log_dir):
        shutil.rmtree(tb_logger.log_dir)

    ckpt_dir = os.path.join(exp_params['CHECKPOINT_PATH'], f'v_{current_version}')
    if exp_params.get('wipe_checkpoints', True) and os.path.isdir(ckpt_dir):
        for f in glob.glob(os.path.join(ckpt_dir, '*.ckpt')):
            os.remove(f)                   

    # ---- checkpointing -------------------------------------------------------
    checkpoint_callback = ModelCheckpoint(
        monitor=stopping_metric,
        dirpath=ckpt_dir,
        # auto_insert_metric_name=False so the '/' in 'val/pr_auc' is NOT turned
        # into a subdirectory — the value is substituted, not the key.
        filename=f"best-{{epoch:02d}}-{{step:06d}}-{{{stopping_metric}:.4f}}",
        auto_insert_metric_name=False,
        # keep a few candidates: the best single check of a noisy metric is often a lucky one
        save_top_k=exp_params.get('save_top_k', 3),
        mode=mode,
        save_last=False,
        save_on_train_epoch_end=False,             # explicit: fire at validation end
    )
    
    periodic_ckpt = ModelCheckpoint(
        dirpath=ckpt_dir,
        save_top_k=0,                    # only last.ckpt
        save_last=True,                  # rewritten at every validation run
        save_on_train_epoch_end=False,   # <- the actual change
        monitor=None,
    )

    early_stop_callback = EarlyStopping(
        monitor=stopping_metric,
        patience=patience_checks,                  # FIX 1
        mode=mode,
        verbose=True,
    )
    metrics_tracker = BestMetricTracker(anchor=(stopping_metric, mode))   # best_epoch follows the monitor

    optional = ['precision', 'gradient_clip_val', 'fast_dev_run']
    extra_kwargs = {k: exp_params[k] for k in optional if exp_params.get(k) is not None}

    # windows shorter than min_window_steps are dropped -> only the tail is logged
    if getattr(lit_model, "align_train_metrics_to_val", False):
        steps_per_window = ((lit_model.total_steps / lit_model.num_epochs)
                            / runs_per_epoch)
        if steps_per_window < lit_model.min_window_steps:
            lit_model.write_log(
                f"[trainer_definition] WARNING: ~{steps_per_window:.0f} optimizer "
                f"steps per validation window < min_window_steps="
                f"{lit_model.min_window_steps}; windowed train metrics will be "
                f"suppressed. Lower min_window_steps or increase val_check_interval.\n")

    extra_callbacks = ([ClearCache(), ThroughputMonitor(), MemMonitor()]
                       if exp_params['debugging_callbacks'] else [])
    sampler = pattern_sampler[0] if pattern_sampler is not None else None
    if sampler is not None and getattr(sampler, "cycling", False):
        extra_callbacks.append(SamplerEpoch(sampler))   # tells the dataloader workers the epoch
    if exp_params.get('save_sequence_patterns', True) and not exp_params.get('unsupervised_pretrain', False):
        # questionnaire patterns that actually reached the model -> CSVs in the checkpoint folder
        extra_callbacks.append(SequencePatternLogger(
            ckpt_dir, epochs=exp_params.get('sequence_pattern_epochs', [0]),
            suffix=f"_run{cv}" if cv is not None else ""))
    n_examples = exp_params.get('tensorboard_example_batches', 2)
    if n_examples and not exp_params.get('unsupervised_pretrain', False):
        # images and variables of the first batches -> TensorBoard, sections examples_train and examples_val
        extra_callbacks.append(ExampleBatchLogger(
            n_examples, exp_params.get('tensorboard_example_subjects', 4), mean=exp_params.get('norm_mu'),
            std=exp_params.get('norm_std'), property_names=property_names(exp_params, list(train_columns))))
    trainer = L.Trainer(
        **trainer_kwargs(shape, eval_cfg),
        max_steps=exp_params.get('max_steps', -1),
        min_epochs=exp_params.get('min_epochs', 1),   # FIX 6: blocks early stop + selection
        logger=tb_logger,
        accelerator="auto",
        # smoothing first: it must publish <metric>_smooth before EarlyStopping reads it
        callbacks=smoothing_callbacks + default_callbacks(exp_params['lr_scheduling']) + [checkpoint_callback,
                   early_stop_callback, metrics_tracker, periodic_ckpt] + extra_callbacks,
        profiler="simple",
        enable_progress_bar=False,
        log_every_n_steps=exp_params.get('log_every_n_steps', 10),
        **extra_kwargs,
    )
    return trainer, metrics_tracker


class SamplerEpoch(Callback):
    """Keeps the pattern sampler's shared epoch counter in step with training
    (random_controls cycling and paired_control, where the case's control rotates across epochs).

    The value is set before the first epoch and at the end of every epoch, so it is in place
    before the dataloader workers start the next pass, whatever order Lightning uses internally.
    """
    def __init__(self, sampler):
        self.sampler = sampler

    def on_train_start(self, trainer, pl_module):
        self.sampler.set_epoch(trainer.current_epoch)

    def on_train_epoch_end(self, trainer, pl_module):
        self.sampler.set_epoch(trainer.current_epoch + 1)


def log_sampler_eliminations(pattern_sampler, train_df, exclusion_set, val_exclusion_set, counts, class_col, folder, write_log):
    """Write pattern_sampler_log.txt and return the class counts without the subjects the sampler never yields."""
    if pattern_sampler is None or class_col not in train_df.columns:
        return counts
    sampler = pattern_sampler[0]
    with open(os.path.join(folder, "pattern_sampler_log.txt"), "w") as f:
        f.write(sampler_report(sampler, train_df, exclusion_set, val_exclusion_set, class_col))
    new_counts = adjust_class_counts(counts, sampler, train_df, exclusion_set, class_col)
    write_log(f"Pattern sampler: class counts {[int(c) for c in counts]} -> {new_counts} (see pattern_sampler_log.txt)")
    if min(new_counts) == 0:
        raise ValueError(f"the pattern sampler leaves a class without training subjects: {new_counts}")
    return new_counts


def setup_paired_sampling(pattern_sampler, train_df, exclusion_set, counts, write_log):
    """paired_control mode: drop excluded subjects from pairing and return the per-epoch class counts.

    In this mode an epoch holds one case and one control per pair, so the counts used for the
    class weights and for the number of optimizer steps become [n_pairs, n_pairs].
    """
    sampler = pattern_sampler[0] if pattern_sampler is not None else None
    if sampler is None or not getattr(sampler, "pairing", False):
        return counts
    sampler.exclude_from_pairing(exclusion_set)
    train_ids = set(train_df.loc[train_df['split'] == 'train', 'unique_id']) - set(exclusion_set)
    n_pairs = sampler.count_pairs(train_ids)
    if n_pairs == 0:
        raise ValueError("paired_control: no training case has a control to pair with")
    write_log(f"Paired sampling: {n_pairs} training pairs per epoch; class counts {list(counts)} -> [{n_pairs}, {n_pairs}]")
    return [n_pairs, n_pairs]


def debug(train_dataloader,val_dataloader,exp_params, parallel_run_ext=""):
    batch = next(iter(train_dataloader))
    debug_print_batch_meta(batch)

    debug_images_PD(mean=exp_params['norm_mu'], std=exp_params['norm_std'], loader=train_dataloader, out_dir=os.path.join(SAVE_DEBUG_PATH+parallel_run_ext,'train'))
    debug_images_PD(mean=exp_params['norm_mu'], std=exp_params['norm_std'], loader=val_dataloader, out_dir=os.path.join(SAVE_DEBUG_PATH+parallel_run_ext,'val'))

def litmodel_initialization(model, counts,write_log, define_optimization_groups,exp_params, exclusion_set, verbose):
    additional_kwargs={
    }
    
    if exp_params['grouped']:
        raise ValueError("grouped: true was replaced by matched_training: classifier (or risk)")
    else:
        write_log(f"Counts of samples per class, used in balancing: {counts}")
        total_units = sum(counts)  # total number of samples in all classes 
        write_log(f"Total units in training set: {total_units}")
        
        #update the count if i am not training on sequences but cross_sectionally
        if exp_params.get('cross_sectional_train', False) and exp_params.get('cross_sectional_steps_per_subject', None) is not None:
            total_units *= exp_params['cross_sectional_steps_per_subject']
            write_log(f"Total units after cross-sectional steps per subject: {total_units}")
        
        batch_size = exp_params['batch_size']
        if exp_params.get('matched_training'): #the loader batches matched sets, not subjects
            total_units, batch_size = exp_params['matched_train_sets'], exp_params.get('matched_sets_per_batch', 8)
            write_log(f"Matched training ({exp_params['matched_training']}): {total_units} sets per epoch, {batch_size} per batch")
        shape = DataShape(total_units=total_units, batch_size=batch_size, world_size=1,
                  accumulate_grad_batches=exp_params['accumulate_grad_batches'], num_epochs=exp_params['num_epochs'])
        eval_cfg = EvalConfig(val_check_interval=exp_params['val_check_interval'], align_train_metrics_to_val=exp_params['align_train_metrics_to_val'],
                              min_window_steps=exp_params['min_window_steps'],
                              subject_level_metrics=exp_params.get('cross_sectional_train', False),
                              subject_agg=exp_params.get('subject_agg', 'mean_logit'),
                              prior_monitor=exp_params.get('prior_monitor', False),
                              prior_prefix_batches=exp_params.get('prior_prefix_batches', 10),
                              prior_len_edges=tuple(exp_params.get('prior_len_edges', (1, 3, 6, 9))),
                              at_horizons=tuple(float(x) for x in (exp_params.get('val_at_horizons') or ())),
                              # columns before the val_at case_dt: the risk columns, then the age (step weights)
                              at_n_risk_columns=len(exp_params.get('risk_columns') or [])
                              + int(bool(exp_params.get('step_time_weighting'))))
        sched = SchedulerConfig(kind=exp_params['lr_scheduling'], warmup_fraction=exp_params['warmup_fraction'], 
                                eta_min=exp_params['eta_min_cosine'], stage1_fraction=exp_params['stage1_fraction'], stage1_lr_names=exp_params['stage1_lr_names'])
        step_label_kwargs = {k: exp_params[k] for k in ('step_label_window', 'step_label_ignore_band',
                                                         'step_label_pos_weight') if exp_params.get(k) is not None}
        if 'step_label_window' in step_label_kwargs and not exp_params.get('risk_columns'):
            raise ValueError("step_label_window needs risk_columns: ['risk_dt_dateq*'] (each step's time to diagnosis)")
        # per-step loss weights by age gap (causal models); the age rides right after the risk columns
        step_weight_kwargs = {k: exp_params[k] for k in ('step_time_weighting', 'step_weight_max_years',
                                                          'step_weight_last_gap') if k in exp_params}
        if exp_params.get('step_time_weighting'):
            step_weight_kwargs['step_weight_age_column'] = len(exp_params.get('risk_columns') or [])
        else:
            step_weight_kwargs.pop('step_time_weighting', None)
        loss_cfg = LossConfig(use_balanced_weights=exp_params['use_balanced_weights'], balanced_data=exp_params['balanced_data'], loss_name=exp_params['loss_name'],
                              **step_label_kwargs, **step_weight_kwargs, **exp_params['loss_kwargs'])
        
        optim_cfg = OptimConfig(lr_backbone=exp_params['lr_backbone'], lr_head=exp_params['lr_classifier_head'],
                                lora_lr_decay=exp_params['lr_decay'], weight_decay=exp_params['weight_decay'],lora_tuning=exp_params['lora_tuning'])
        risk_cfg = build_risk_config(exp_params)
        matched = bool(exp_params.get('matched_training'))
        if risk_cfg is not None:
            lit_model = (PDMatchedRiskModule if matched else PDRiskModule)(model, counts, shape, risk_cfg=risk_cfg, optim_cfg=optim_cfg,
                                     loss_cfg=loss_cfg, sched_cfg=sched, eval_cfg=eval_cfg)
        else:
            lit_model = (PDMatchedClassificationModule if matched else PDClassificationModule)(
                model, counts, shape, num_classes=exp_params['num_classes'],
                optim_cfg=optim_cfg, loss_cfg=loss_cfg, sched_cfg=sched, eval_cfg=eval_cfg,
            )
        check_risk_censoring(exp_params, lit_model)
    
    return lit_model, shape, eval_cfg

def check_risk_censoring(exp_params, lit_model):
    """censor_time='risk_censoring' gives controls their steps after the index date and cases only their
    pre-diagnosis steps. Only a causal (per-step) risk model can use that: each step is predicted from its
    own history, with its own time to diagnosis/exit. A model that reads the whole sequence would learn the
    label from where the sequence ends, and the risk loss would only see the last step's time."""
    if exp_params.get('censor_time') != 'risk_censoring':
        return
    if not exp_params.get('risk_model', False):
        raise ValueError("censor_time='risk_censoring' needs risk_model: true")
    if not getattr(lit_model, 'per_step', False):
        raise ValueError("censor_time='risk_censoring' needs a per-step (causal) sequence model, e.g. causal_gru: "
                         "a model that reads the whole sequence would see that controls' sequences run past the "
                         "index date")
    if not any(str(c).startswith('risk_dt_dateq') for c in exp_params.get('risk_columns') or []):
        print("[WARNING] censor_time='risk_censoring' with risk_columns not built from risk_dt_dateq*: "
              "controls' post-index steps need times to their own exit, not to the index date", flush=True)

def build_risk_config(exp_params):
    """RiskConfig from exp_params, or None when exp_params['risk_model'] is off.

    risk_interval_cuts: interval edges in years before diagnosis (the head gets len + 1 outputs)
    risk_horizon: years; the score in val/ metrics and predictions is the risk within it
    risk_eval_horizons: horizons for the val_h{H}/ metrics (default: [risk_horizon])
    """
    if not exp_params.get('risk_model', False):
        return None
    if exp_params.get('num_classes', 1) != 1 or exp_params.get('label_smoothing', 0.0):
        raise ValueError("risk_model needs num_classes: 1 and label_smoothing: 0.0")
    if not exp_params.get('risk_columns'):
        raise ValueError("risk_model needs risk_columns (e.g. [censoring_dt_dateq*]): "
                         "its first column is the time to diagnosis or censoring")
    if exp_params.get('manage_cases_selected_as_controls', None) is None:
        raise ValueError("risk_model: set manage_cases_selected_as_controls to 'convert' or 'remove'. "
                         "With null, PD subjects used as controls keep label 1 with the time to their "
                         "set's index date, i.e. they would be diagnosed on the matched case's date.")
    return RiskConfig(interval_cuts=exp_params.get('risk_interval_cuts'),
                      horizon=exp_params.get('risk_horizon', 10.0),
                      eval_horizons=exp_params.get('risk_eval_horizons') or ())

def head_outputs(exp_params):
    """Number of outputs of the model head: one per interval for the risk model."""
    risk_cfg = build_risk_config(exp_params)
    return risk_cfg.num_intervals if risk_cfg is not None else exp_params['num_classes']

#model loading
from collections import Counter
def _build_view_groups(modalities):
    return dict(Counter(modalities))

def model_initialization(write_log,exp_params, verbose=True,val=False, n_local=0, n_global=0, **kwargs):
    n_slots = 13  # This is a fixed value based on your description
    lora_tuning = exp_params.get('lora_tuning', False)
    view_groups = _build_view_groups(exp_params['data_modality']) if exp_params['model_parameters'].get('use_view_groups', False) else None
    print("[DEBUG] view_groups:", view_groups, flush=True)
    kwargs['view_groups'] = view_groups

    backbone,transform = get_model(name=exp_params['model'], pretrained=exp_params.get('pretrained', True),
                                   grayscale=exp_params['to_grayscale'], is_lora=lora_tuning)
    print("############# Model backbone loaded! #############")
    transform = get_transforms(exp_params, transform)

    if exp_params.get('representation_dim',None) is not None:
        in_features = exp_params['representation_dim']
        print(f"[INFO] Using representation_dim from loaded file: {in_features}")
    else:
        out=test_output(exp_params['input_size'], backbone, channels=exp_params['num_channels']) #test the output of the backbone to determine the number of features for the classification head
        in_features = out.shape[1]  
        print(f"[INFO] Determined in_features from backbone output: {in_features}")

    if lora_tuning:
        target = getattr(backbone, 'lora_target_modules', None)
        if target is None:
            raise ValueError(f"No LoRA target modules defined for {exp_params['model']}")
        cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                        target_modules=target)
        backbone = get_peft_model(backbone, cfg)
        #model.print_trainable_parameters()
    
    if exp_params['model_structure'] == 'SequenceQuestionnaireModel':
        model = SequenceQuestionnaireModel(backbone,feat_dim=in_features, n_classes=head_outputs(exp_params), n_slots=n_slots, view_agg='attention', 
                                           **kwargs)
    elif exp_params['model_structure'] == 'SetQuestionnaireModel':
        model = SetQuestionnaireModel(backbone,feat_dim=in_features, n_classes=head_outputs(exp_params), view_agg='attention', **kwargs)
    elif exp_params['model_structure'] == 'FlexibleSequenceQuestionnaireModel':

        model = FlexibleSequenceQuestionnaireModel(backbone,feat_dim=in_features, n_classes=head_outputs(exp_params), n_slots=n_slots, 
                                                   n_local=n_local, n_global=n_global, 
                                                   global_fusion=exp_params.get('global_fusion', 'late'), **kwargs)
    elif exp_params['model_structure'] == 'ModularModel':
        model = ModularModel(backbone,feat_dim=in_features, n_classes=head_outputs(exp_params), n_slots=n_slots, 
                                                   n_local=n_local, n_global=n_global, 
                                                   global_fusion=exp_params.get('global_fusion', 'late'), **kwargs)
    else:
        raise ValueError(f"Unknown model_structure: {exp_params['model_structure']}")
    
    model = load_ln_checkpoint(model,exp_params['custom_pre_trained_weights'], load_full_model=exp_params.get('load_full_model', False))

    if val:
        return model, transform
    
    unfreeze_layers(model,layer_names=exp_params['layers_to_unfreeze'], keep_lora = lora_tuning)

    write_log(f"Model weights loaded from {exp_params['custom_pre_trained_weights']}")
    if verbose:
        write_log(f"Size of extracted representation: {in_features}") # <-- ADD THIS LINE
        write_log(f"Device of model after initialization: {next(model.parameters()).device}") # <-- ADD THIS LINE
        trainable_parameters_info = get_trainable_parameters_string(model)
        write_log("Model Architecture and Trainable Parameters right after initialization:")
        write_log(trainable_parameters_info)
    return model, transform

def _selected_properties_get_dims(params, train_df):
    '''
    this function uses the specified conditioning columns and the processed df to return the expected dimensions
    for the conditioning signals
    '''
    from src.utils.tabular_data_utils import _MAP_COLUMNS
    selected_properties = params.get('selected_properties', [])
    if not selected_properties:
        return 0,0

    local_dims=0
    global_dims=0
    all_cols = train_df.columns.tolist()
    for prop in selected_properties:
        #get column type (normalize, one_hot, ..)
        column_type = _MAP_COLUMNS.get(prop)
        #check if local or global
        is_local=False
        if '*' in prop:
            is_local=True
            prop_base = prop.replace('*', '2') # Replace the '*' with '2' -> i will count in how many columns it the q1 expanded, will be the same for qX
            #cannot use 1 because it would match q11:13 also
        else:
            prop_base = prop
        
        #if the column is mapped to a single column in the df i don't have to count
        if column_type in ['normalize']: 
            if is_local:
                local_dims += 1
            else:
                global_dims += 1
            continue
        
        #else i count in how manu columns it was expanded
        n_cols=0
        for col in all_cols:
            if col.startswith('_'+prop_base):
                n_cols += 1
        if is_local:
            local_dims += n_cols
        else:
            global_dims += n_cols

    return local_dims, global_dims

def logging_initialization(checkpoint_path, OUTPUT_PATH):
    #read the current version number (starts from 1)
    current_version=1
    #if it exists open the log file in CHECKPOINT_PATH, else create it 
    log_path = os.path.join(checkpoint_path,"experiments_log.csv")
    if os.path.exists(log_path):
        df = pd.read_csv(log_path)
        #get the maximum version number in the log file and add 1 to it for the current experiment
        current_version = df['current_version'].max() + 1
    print(f"Current experiment version: {current_version}")

    #Create the file to log all relevant information
    log_folder = os.path.join(checkpoint_path,f"v_{current_version}")
    if not os.path.exists(log_folder):
        os.makedirs(log_folder)
    log_file = os.path.join(log_folder,f"training_log.txt")
    with open(log_file,'w') as f:
        f.write("Log file for experiment version: " + str(current_version) + "\n")
    #define a writign function that creates the file if it doesn't exist and append if it exists and write only if TRAIN==True
    def write_log(message):
        with open(log_file, 'a') as f:
            f.write(message + "\n")

    # Automatically use GPU if available
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_path = os.environ["HF_HOME"]
    write_log(f"Hugging Face cache directory: {hf_path}")
    if torch.cuda.is_available():
        device_id = torch.cuda.current_device()
        gpu = torch.cuda.get_device_name(device_id)
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', 'Not Set')
        print(f"--- GPU DIAGNOSTICS ---")
        print(f"Active GPU: {gpu}")
        print(f"CUDA_VISIBLE_DEVICES: {visible}")
        write_log(f"GPU detected: {gpu} (Device ID: {device_id})")
    return write_log, current_version

def compute_unique_groups(exp_params, exclusion_set):
    # Compute unique groups for training 
    train_groups = set()
    
    with open(exp_params['list_of_ids_paths'], 'rb') as f:
        id_list_df = pd.read_parquet(f)
    
    # Filter out excluded IDs for training
    train_df = id_list_df[~id_list_df['unique_id'].isin(exclusion_set)]
    #create group_id column (unique_id = XXXX_YYYY with YYYY the group_id)
    train_df['group_id'] = train_df['unique_id'].str.split('_').str[1]
    # Get number of unique groups in training set
    train_groups = set(train_df['group_id'].unique())
    
    return len(train_groups)

def get_args():
    import argparse
    parser = argparse.ArgumentParser(description="I/O Benchmark for Multi-Tar Dataset")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of DataLoader workers")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for DataLoader")
    parser.add_argument("--batches_to_test", type=int, default=50, help="Number of batches to process for benchmark")
    return parser.parse_args()

def get_trainable_parameters_string(model):
    """Returns a string containing the names and parameter counts of layers that require gradients."""
    output_lines = []
    output_lines.append("\n--- Trainable Parameters ---")
    
    total_trainable_params = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            num_params = param.numel()
            total_trainable_params += num_params
            output_lines.append(f"  - Layer: {name} | Parameters: {num_params:,}")
            
    output_lines.append(f"Total Trainable Parameters: {total_trainable_params:,}")
    output_lines.append("--------------------------\n")
    
    return "\n".join(output_lines)

def save_experiment_logs(params_dict, status_suffix=""):
    """Helper function to write/append dictionary to the CSV log file."""
    log_path = os.path.join(params_dict['CHECKPOINT_PATH'], "experiments_log.csv")
        
    if not os.path.exists(log_path):
        df = pd.DataFrame([params_dict])
        df.to_csv(log_path, index=False)
    else:
        df = pd.read_csv(log_path)
        new_row = pd.DataFrame([params_dict])
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(log_path, index=False)
    print(f"Experiment parameters successfully logged to {log_path}")

def check_incompatible_params(exp_params):
    return 

    assert not (exp_params['num_tiles'] > 1 and exp_params['data_modality'] == 'all'), \
    "Error: Data modality = 'all' and num_tiles > 1 are incompatible"

    assert not (exp_params['data_modality'] == 'all' and exp_params['use_grid']), \
    "Error: Data modality = 'all' and USE_GRID=True are incompatible"

if __name__ == "__main__":
    main()
    