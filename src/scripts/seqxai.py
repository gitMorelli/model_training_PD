"""Single-file entry point: model, data and settings all live here.

    python main.py                                   # all stages
    python main.py --stages spatial,report           # re-run some stages
    python main.py --predictions other.csv --out xai_run2 --device cuda:1

Fill in the TODO blocks; nothing else needs a separate setup file.
"""
import argparse
import os
import shutil
import pandas as pd

import numpy as np
import torch

from src.utils.data_loading import prepare_exclusion_sets_PD, load_grid_dict, build_pattern_sampler
from src.utils.image_processing import  get_mu_std
from src.utils.seqxai.seqxai import STAGES, Config, Pipeline, SelectionRule, SequenceSample, TorchDatasetAdapter
from src.utils.file_utils import get_last_best_checkpoint
from src.scripts.train_PD_model import model_initialization, load_and_modify_train_df, _selected_properties_get_dims
from src.scripts.PD_model_evaluation import litmodel_initialization_from_checkpoint, force_pattern_sampler
from src.utils.data_loading.map_style_dataset.pd_indexed import build_pd_dataset, make_pd_collate, make_seqxai_adapter
from src.utils.evaluation.analysis import get_threshold_from_results_df
from src.utils.tabular_data_utils import preprocess_PD_csv


VERBOSE = True

# ---------------------------------------------------------------- run
def main():
    delete_folder = False
    cl_args = get_args()
    args = {
        'workers': cl_args.num_workers,
        'model_name': 'convnext_tiny',
        'parallel_run': 3, # same meaning as in PD_model_evaluation: 1 -> checkpoints/, n -> checkpoints_n/
        'version': '3',
        'split': 'val', # or 'test': which evaluation_on_<split> folder (written by PD_model_evaluation) to explain
        'test_on': 'pre', # 'pre' -> each subject's steps up to diagnosis, 'all' -> all the steps

        'strategy_threshold': 'youden',  # or 'youden' or 'target_sensitivity'
        'threshold_target': 0.9,  # used only if strategy_threshold == 'target_sensitivity'
        'fixed_threshold': None,  # used only if strategy_threshold == 'fixed'
    }
    parallel_run_ext = f"_{args['parallel_run']}" if args['parallel_run'] > 1 else ""
    args['checkpoint_dir'] = f"/home/a_morelli/models/model_training_logs/PD/{args['model_name']}_model_results/checkpoints{parallel_run_ext}"
    args['checkpoint_file'] = os.path.join(args['checkpoint_dir'],get_last_best_checkpoint(args['checkpoint_dir'], args['version']))
    version_dir = os.path.join(args['checkpoint_dir'], f"v_{args['version']}")
    suffix_pre_all = '_pre' if args['test_on'] == 'pre' else ''
    #new folder on purpose: the cache in the old v_*/xai_results* was computed on other sequences and would be reused
    args['out_dir'] = os.path.join(version_dir, f"evaluation_on_{args['split']}", f"xai_results{suffix_pre_all}")
    if delete_folder:
        shutil.rmtree(args['out_dir'], ignore_errors=True)
    os.makedirs(args['out_dir'], exist_ok=True)
    args['stages'] = STAGES
    args['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'

    params_path = os.path.join(args['checkpoint_dir'],f"v_{args['version']}", "exp_params.pkl")
    with open(params_path, 'rb') as f:
        exp_params = pd.read_pickle(f) 
    args['index_csv']= '/home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_id_to_shard_offsets.csv'
    VAL_PREFIX = args['split'] + '/'     # the folder of the shards to explain, relative to data_folder path

    check_supported(exp_params)
    #the sequences to explain, whatever censor_time the model was trained with (as PD_model_evaluation does with 'all')
    print(f"[INFO] Censor time during training was: {exp_params['censor_time']}", flush=True)
    exp_params['censor_time'] = {'pre': 'pre_diagnosis', 'all': 'all'}[args['test_on']]
    exp_params = force_pattern_sampler(exp_params, True)

    #load grid_files for selecting chunks from the images during the dataloading
    grid_dict = load_grid_dict(exp_params)
    #load pattern sampler
    pattern_sampler = build_pattern_sampler(exp_params, legacy=False) #pattern sampler is a tuple (sampler, chunk_lookup), built as in eval
    if pattern_sampler is None:
        raise ValueError("seqxai needs the pattern sampler: set time_axis, case_pattern_matching and filter_modality in exp_params")

    #one row per subject, from the per-step predictions of PD_model_evaluation
    args['prediction_file'] = os.path.join(args['out_dir'], f"predictions{suffix_pre_all}.csv")
    predictions = subject_predictions(version_dir, args['split'], pattern_sampler)
    predictions.to_csv(args['prediction_file'], index=False)

    exp_params['norm_mu'],exp_params['norm_std'] = get_mu_std(exp_params, verbose=VERBOSE)

    val_exclusion_set, exclusion_set = set(), set()
    csv_data, exclusion_set, val_exclusion_set = load_and_modify_train_df(exp_params, exclusion_set, val_exclusion_set)

    n_local, n_global = _selected_properties_get_dims(exp_params, csv_data)
    print(f"n_local: {n_local}, n_global: {n_global}", flush=True)
    model, transform = model_initialization(None,exp_params,verbose=VERBOSE,val=True, **exp_params['model_parameters'],
                                                n_local=n_local, n_global=n_global)

    adapter = build_adapter(args,exp_params, transform, grid_dict, set(), csv_data,
                            args['prediction_file'], id_col='unique_id', val_prefix=VAL_PREFIX, pattern_sampler=pattern_sampler)
    #i can leave set empty because i will call only the data i have in the predictions csv 
    
    #the threshold is always chosen on val, also when explaining test
    val_predictions = predictions if args['split'] == 'val' else subject_predictions(version_dir, 'val', pattern_sampler)
    args['threshold'] = get_threshold_from_results_df(val_predictions, split='val', 
                                                      strategy=args['strategy_threshold'], target=args['threshold_target'], 
                                                      pos_label=1, threshold=args['fixed_threshold'])
    print(f"[INFO] Using threshold: {args['threshold']}", flush=True)
    pipe = Pipeline(build_model(model, exp_params, args), adapter, args['prediction_file'],
                    build_config(args))
    pipe.run(args['stages'])


# ---------------------------------------------------------------- model
def build_model(model,exp_params, args):
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    lit_model = litmodel_initialization_from_checkpoint(model, args['checkpoint_file'], exp_params)
    net = lit_model.model                               # attribute name inside PDClassificationModule
    net.eval()
    if exp_params.get('risk_model', False):
        #the head has one logit per interval: ModelRunner turns them into the risk within the horizon, as eval does
        net.risk_score_intervals = lit_model.score_intervals

    # strict=False and the legacy path can both skip weights silently: list what stayed at init
    after = net.state_dict()
    unchanged = [k for k, v in before.items()
                 if v.is_floating_point() and torch.equal(v, after[k].cpu())]
    if unchanged:
        print(f'[warning] {len(unchanged)}/{len(before)} tensors still equal their random init, e.g.:')
        print('   ', unchanged[:10])
    return net


# ---------------------------------------------------------------- data
def check_supported(exp_params):
    if exp_params.get('cross_sectional_train', False):
        raise NotImplementedError("cross_sectional_train models predict one questionnaire at a time: the dataloader yields one "
                                  "item per step and seqxai explains one sequence per subject")
    if exp_params.get('representation_file_path', None) is not None:
        raise NotImplementedError("models trained on a representation file have no backbone: seqxai needs the images")
    if exp_params['model_structure'] != 'ModularModel':
        raise NotImplementedError(f"seqxai only supports ModularModel, got {exp_params['model_structure']}")

def subject_predictions(version_dir, split, pattern_sampler):
    """One row per subject from evaluation_on_<split>/all/per_step_predictions.csv.

    A per-step prediction sees the subject's steps up to that slot, so the prediction for the sequence the sampler
    gives to seqxai is the one at its last step. Subjects without any step in the sampler are left out."""
    path = os.path.join(version_dir, f"evaluation_on_{split}", "all", "per_step_predictions.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run PD_model_evaluation with RUN_ON = '{split}' on this version first")
    steps = pd.read_csv(path, dtype={'unique_id': str}).dropna(subset=['predicted_label'])
    sampler = pattern_sampler[0]
    rows, no_steps, not_prefix = [], [], []
    for uid, g in steps.groupby('unique_id'):
        mask = sampler.sample(uid, 'val') if uid in sampler else None
        seen = g[mask[g['slot'].to_numpy()]] if mask is not None else g.iloc[:0]
        if seen.empty:
            no_steps.append(uid)
            continue
        last = seen.loc[seen['slot'].idxmax()]
        if (g['slot'] <= last['slot']).sum() != len(seen):
            not_prefix.append(uid)     #eval used other steps before this one: its prediction is for another sequence
            continue
        rows.append(last)
    print(f"[INFO] {split}: {len(rows)} subjects to explain; left out {len(no_steps)} with no step in the selected period "
          f"and {len(not_prefix)} whose steps differ from the evaluation {not_prefix[:5]}", flush=True)
    return pd.DataFrame(rows).assign(split=split).reset_index(drop=True)

def build_adapter(args,exp_params, transform, grid_dict, val_exclusion_set, train_df,
                  predictions_csv, id_col, val_prefix, pattern_sampler=None):
    # serve exactly the subjects that have a prediction
    predictions_df = pd.read_csv(predictions_csv, dtype={id_col: str})
    split_data = predictions_df[predictions_df['split'] == val_prefix[:-1]]  # remove trailing slash
    #remove rows with predicted_label NaN and print a warning if any were dropped
    if split_data['predicted_label'].isna().any():
        num_dropped = split_data['predicted_label'].isna().sum()
        print(f"[warning] Dropping {num_dropped} rows with NaN predicted_label from {predictions_csv}")
    split_data = split_data.dropna(subset=['predicted_label'])
    ids = (split_data[id_col].drop_duplicates().tolist())

    ds = build_pd_dataset(args['index_csv'], exp_params['data_folder'], exp_params, transform, grid_dict,
                          exclusion_set=val_exclusion_set, train_df=train_df,
                          shard_prefix=val_prefix, ids=ids, pattern_sampler=pattern_sampler)
    collate = make_pd_collate(exp_params)

    def to_display(img):
        # TODO: check one figure; this assumes input_range='ink_pm1' with ink = +1
        x = img.detach().float().cpu().numpy()
        x = x[0] if x.shape[0] == 1 else x.transpose(1, 2, 0) if x.shape[0] == 3 else x.mean(0)
        return np.clip(1 - (x + 1) / 2, 0, 1)      # ink dark on white

    return make_seqxai_adapter(ds, collate, to_display=to_display)

# ---------------------------------------------------------------- settings
def build_config(args):
    return Config(
        out_dir=args['out_dir'],
        device=args['device'],
        id_col='unique_id',          
        label_col='true_label',
        prob_cols='probability_1',             # binary: P(class 1); multiclass: ['p0', 'p1', ...]
        threshold=args['threshold'],
        target_layer=None,            # e.g. 'layer4'; None = last Conv2d of vision_model
        pixel_baseline='blur',        # or the normalized value of a blank page
        selection=SelectionRule(n_per_cell=8, n_random=20, n_clusters=8, margin_hi = None, margin_lo = None, 
                                n_outliers=8, pick='extreme', seed=42),
        num_workers=args['workers'],
        # metadata_csv='subjects_meta.csv',
        # concepts_csv='concepts.csv',
    )

def get_args():
    import argparse
    parser = argparse.ArgumentParser(description="I/O Benchmark for Multi-Tar Dataset")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of DataLoader workers")
    return parser.parse_args()

if __name__ == '__main__':
    main()