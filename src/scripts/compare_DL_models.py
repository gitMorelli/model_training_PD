import os
import copy
from pathlib import Path
import yaml
import hashlib
import json

from src.scripts.PD_model_evaluation import main as PD_eval_main
from src.scripts.train_PD_model import main as PD_train_main
from src.scripts.post_hoc_analysis import main as post_hoc_main

# Every config file defines its runs as:
#   0           the `experiment` section as it is (always run)
#   1, 2, ...   the `experiment` section updated with explore[1], explore[2], ...
BASE_CONFIG = 0


def _is_base(cfg_key):
    return str(cfg_key) == str(BASE_CONFIG)


def _read_explore(data, file_path):
    """`explore` as a dict ({} if missing or empty); 0 is reserved for the base experiment."""
    explore = data.get("explore") or {}
    if not isinstance(explore, dict):
        raise ValueError(f"'explore' in {file_path} must map config numbers to overrides, "
                         f"got {type(explore).__name__}")
    if any(_is_base(k) for k in explore):
        raise ValueError(f"'explore' in {file_path} has key {BASE_CONFIG}: config {BASE_CONFIG} is the "
                         f"`experiment` section itself; number the explored configs 1, 2, ...")
    return explore

def main():
    args = get_args()
    # results of every run (checkpoints, evaluation, post-hoc) and progress.json go here
    # The comparison directory is where all the results will be stored
    comparison_dir = args.comparison_dir
    os.makedirs(comparison_dir, exist_ok=True)
    progress_file = os.path.join(comparison_dir, "progress.json")
    exception_file = os.path.join(comparison_dir, "exceptions.txt")
    config_folder = args.configs_folder
    # post_hoc_params.yaml lives in the configs folder, next to the experiment configs
    post_hoc_params_file = os.path.join(config_folder, "post_hoc_params.yaml")
    post_hoc_params = load_post_hoc_params(post_hoc_params_file)

    run_ids = get_experiment_version_association(
        config_folder, exclude_files=[post_hoc_params_file]
    )[1] #dict of entries like "3f9a1c0b7e2d": ("/home/you/comparison/exp_a.yaml", 1),
    run_ids_keys = run_ids.keys()
    progress, unprocessed = load_progress(progress_file, run_ids=run_ids_keys)

    exception_list = []
    for i, (uid, last_step) in enumerate(unprocessed):
        this_step = last_step 
        print(f"Processing {uid} (step: training)")
        full_path, cfg = run_ids[uid]
        print(f"  Config file: {full_path}, config key: {cfg}")
        #add the cfg keys to the args to pass to the training and evaluation functions
        this_args = prepare_args(full_path, cfg, args, post_hoc_params=post_hoc_params)

        try:
            # Resuming after training: restore the version saved when training finished
            if this_step is not None:
                saved_version = progress.get(uid, {}).get("current_version")
                if saved_version is None:
                    print(f"  No saved version for {uid}, restarting from training")
                    this_step = None
                else:
                    this_args['version'] = saved_version
                    print(f"  Resuming from step '{this_step}' with version {saved_version}")

            # Step 1: Train the model
            # every step reads/writes <comparison_dir>/<model>_model_results/checkpoints{_parallel_run}/v_<version>
            if this_step is None:
                current_version = int(PD_train_main(cfg=this_args, source_path=comparison_dir))
                update_progress(progress_file, uid, step='train', current_version=current_version)
                this_step = 'train'  # Update last_step to reflect that training has been completed
                this_args['version'] = current_version  # Update the version in this_args for subsequent steps

            # Step 2: Evaluate the model
            if this_step == 'train':
                print(f"Processing {uid} (step: evaluation)")
                PD_eval_main(this_args, source_path=comparison_dir)
                update_progress(progress_file, uid, step='val')
                this_step = 'val'  # Update last_step to reflect that evaluation has been completed
            
            # Step 3: Post-hoc analysis
            if this_step == 'val':
                print(f"Processing {uid} (step: post-hoc analysis)")
                post_hoc_main(source_path=comparison_dir, cfg=this_args)
                update_progress(progress_file, uid, step='post', finished=True)
        except Exception as e:
            print(f"Error processing {uid} at step '{this_step}': {e}")
            exception_list.append((uid, this_step, str(e)))

        #every 10 runs print the progress and the exceptions, save the text of the exceptions to a file (owerwrite if it exists)
        if (i + 1) % 10 == 0:
            print(f"Progress: {i + 1} runs completed out of {len(unprocessed)}")
            print(f"Exceptions encountered so far: {len(exception_list)}, saving exceptions to file")
            with open(exception_file, "w") as f:
                for error_uid, step, error in exception_list:
                    f.write(f"{error_uid} (step: {step}): {error}\n")

    

    return

def load_post_hoc_params(cfg_path):
    if not os.path.exists(cfg_path):
        print(f"Warning: {cfg_path} not found, post-hoc step will get empty parameters")
        return {}

    with open(cfg_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    return data

def prepare_args(cfg_path, cfg_key, args, post_hoc_params=None):
    def _deep_update(base, overrides):
        """Recursively update base with overrides (nested dicts are merged, not replaced)."""
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                _deep_update(base[k], v)
            else:
                base[k] = v
        return base
    def load_experiment_config(file_path, cfg_key):
        with open(file_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        explore = _read_explore(data, file_path)
        experiment = copy.deepcopy(data.get("experiment") or {})
        if _is_base(cfg_key):
            return experiment                       # config 0: the experiment section as it is

        # Accept 1 or "1" (keys read from the YAML are ints, ones from JSON or a CLI are strings)
        if cfg_key not in explore and str(cfg_key).isdigit() and int(cfg_key) in explore:
            cfg_key = int(cfg_key)
        if cfg_key not in explore:
            raise KeyError(f"Configuration {cfg_key!r} not found in 'explore' of {file_path}")

        overrides = explore[cfg_key] or {}         # `1:` with nothing under it = the base experiment

        return _deep_update(experiment, overrides)

    cfg = {}
    cfg['experiment'] = load_experiment_config(cfg_path, cfg_key)
    cfg['parallel_run'] = args.parallel_run
    cfg['num_workers'] = args.num_workers
    # Copy so changes made inside one run don't leak into the next
    cfg['post_hoc_analysis'] = copy.deepcopy(post_hoc_params or {})

    return cfg

def load_progress(progress_file, run_ids):
    """
    Returns:
        progress:   {uid: {"finished": bool, "step": str | None, "current_version": ...}} as saved in the file
        unprocessed: list of (uid, last_step) for every id in run_ids that isn't finished;
                     last_step is None if the id was never started
    """
    progress_file = Path(progress_file)

    if progress_file.exists():
        with open(progress_file, "r", encoding="utf-8") as f:
            progress = json.load(f)
    else:
        progress = {}

    unprocessed = [
        (uid, progress.get(uid, {}).get("step"))
        for uid in run_ids                      # keeps the fixed order of run_ids
        if not progress.get(uid, {}).get("finished", False)
    ]

    return progress, unprocessed


def update_progress(progress_file, uid, step=None, finished=False, current_version=None):
    """
    Creates the file if it doesn't exist, adds uid if it's new,
    or updates its step / finished status if it's already there.
    current_version is saved when given and kept untouched otherwise.
    """
    progress_file = Path(progress_file)
    progress_file.parent.mkdir(parents=True, exist_ok=True)

    if progress_file.exists():
        with open(progress_file, "r", encoding="utf-8") as f:
            progress = json.load(f)
    else:
        progress = {}

    entry = progress.get(uid, {"finished": False, "step": None})
    if step is not None:
        entry["step"] = step
    if current_version is not None:
        entry["current_version"] = int(current_version)   # may be a numpy int (read from experiments_log.csv)
    entry["finished"] = finished
    progress[uid] = entry

    # Write to a temporary file, then swap it in, so a crash mid-write can't corrupt the file
    tmp_file = progress_file.with_suffix(progress_file.suffix + ".tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2, sort_keys=True)
    os.replace(tmp_file, progress_file)

def get_experiment_version_association(folder_path, exclude_files=None):

    def _config_sort_key(k):
        # Numeric keys (1, 2, 10) sort as numbers; any other keys go after them, as text
        return (0, k) if isinstance(k, int) else (1, str(k))

    def _stable_id(rel_path, cfg):
        # Same file + same configuration key -> same ID, whatever else is in the folder
        return hashlib.sha1(f"{rel_path}::{cfg}".encode("utf-8")).hexdigest()[:12]

    folder = Path(folder_path).resolve()
    excluded = {Path(f).resolve() for f in (exclude_files or [])}

    yaml_files = sorted(
        p.resolve()
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".yaml", ".yml"}
        and p.resolve() not in excluded
    )

    n_configs = {}   # full file_path -> number of configurations (base + explore)
    run_ids = {}     # stable id -> (full file_path, configuration number)

    for p in yaml_files:
        full_path = str(p)
        rel_path = p.relative_to(folder).as_posix()  # same on Windows and Linux

        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        if not isinstance(data, dict) or not data.get("experiment"):
            print(f"[WARNING] {full_path}: no 'experiment' section, not an experiment config - skipped")
            continue
        explore = _read_explore(data, full_path)
        # config 0 (the experiment section) always runs, then the explored ones
        config_keys = [BASE_CONFIG] + sorted(explore.keys(), key=_config_sort_key)
        n_configs[full_path] = len(config_keys)

        for cfg in config_keys:
            uid = _stable_id(rel_path, cfg)
            if uid in run_ids:
                raise ValueError(f"ID collision for {uid}: {run_ids[uid]} vs {(full_path, cfg)}")
            run_ids[uid] = (full_path, cfg)

    for path, n in n_configs.items():
        print(f"{path}: {n} configurations (0 = experiment, {n - 1} from explore)")

    return n_configs, run_ids

def get_args():
    import argparse
    parser = argparse.ArgumentParser(description="I/O Benchmark for Multi-Tar Dataset")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of DataLoader workers")
    parser.add_argument("--configs_folder", type=str, default="configs/comparison_DL", help="Folder containing configuration files")
    parser.add_argument("--parallel_run", type=int, default=1, help="Number of parallel run ")
    parser.add_argument("--comparison_dir", type=str,
                        default="/home/a_morelli/models/model_training_logs/PD/comparisons_DL/comparison_16_12_26",
                        help="Folder for the results of every run and progress.json")
    return parser.parse_args()

if __name__ == "__main__":
    main()