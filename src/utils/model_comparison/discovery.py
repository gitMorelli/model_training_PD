"""Find the runs of a comparison folder and compare each run with its YAML's config 0.

A comparison folder (compare_DL_models.py --comparison_dir) holds
    <dir>/<model>_model_results/checkpoints{_N}/v_<version>/exp_params.pkl
for every trained configuration.
"""
import copy
import glob
import os
from pathlib import Path
import pickle
import re

import pandas as pd
import yaml


def _changes(base, overrides, prefix=""):
    """Walk only overridden leaves, following the launcher's recursive merge."""
    changes = {}
    for key, value in overrides.items():
        name = f"{prefix}{key}"
        original = base.get(key)
        if isinstance(value, dict) and (value or isinstance(original, dict)):
            nested = original if isinstance(original, dict) else {}
            changes.update(_changes(nested, value, name + "."))
        elif key not in base or value != original or type(value) is not type(original):
            changes[name] = value
    return changes


def _yaml_settings(path):
    from src.scripts.compare_DL_models import _read_explore, merge_experiment

    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    base = data["experiment"]
    settings = {"0": ({}, base)}
    for key, overrides in _read_explore(data, path).items():
        settings[str(key)] = (_changes(base, overrides or {}),
                              merge_experiment(copy.deepcopy(base), overrides or {}))
    return settings


def _load_exp_params(run_dir):
    path = os.path.join(run_dir, "exp_params.pkl")
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:                       # old runs may pickle objects we can't import
        print(f"[WARNING] could not read {path}: {e}")
        return {}


def _run_configs(comparison_dir, configs_folder):
    """Match saved folders to YAML paths and keys, including pre-metadata runs."""
    from src.scripts.compare_DL_models import (
        get_experiment_version_association, load_progress, run_dir_for,
    )

    progress, _ = load_progress(Path(comparison_dir) / "progress.json", [])
    root = Path(configs_folder).resolve()
    legacy = {}
    if root.is_dir() and any("config_key" not in entry for entry in progress.values()):
        _, legacy = get_experiment_version_association(
            root, exclude_files=[root / "post_hoc_params.yaml"], verbose=False)

    configs = {}
    by_file = {}
    for uid, entry in progress.items():
        folder = entry.get("run_dir")
        if not folder and entry.get("current_version") is not None:
            folder = run_dir_for(entry.get("parallel_run"), entry["current_version"])
        if not folder:
            continue
        config = entry.get("config")
        key = entry.get("config_key")
        if key is None and uid in legacy:
            path, key = legacy[uid]
            config = Path(path).relative_to(root).as_posix()
        # A group can itself be the training root, leaving only a bare YAML name.
        source = entry.get("configs_file")
        if not config and source:
            config = Path(source).name
        if config and not Path(config).parent.name:
            group = Path(source).parent.name if source else root.name
            if group:
                config = (Path(group) / config).as_posix()
        differences = {} if str(key) == "0" else None
        settings = None
        if config and key is not None:
            # Support both a collection root and a single group as --configs_folder.
            candidates = [root / config]
            if Path(config).parent.name == root.name:
                candidates.append(root / Path(config).name)
            if source:
                candidates.append(Path(source))
            yaml_path = next((p for p in candidates if p.is_file()), candidates[0])
            if yaml_path not in by_file:
                try:
                    by_file[yaml_path] = _yaml_settings(yaml_path)
                except (OSError, yaml.YAMLError, KeyError, ValueError) as exc:
                    print(f"[WARNING] cannot compare with config 0 in {yaml_path}: {exc}")
                    by_file[yaml_path] = {}
            differences, settings = by_file[yaml_path].get(str(key), (differences, None))
        path = (Path(comparison_dir) / folder).resolve()
        if path in configs:
            print(f"[WARNING] multiple progress entries for {folder}, omitting configuration")
            configs[path] = (None, None, None, None)
        else:
            configs[path] = (config, key, differences, settings)
    return configs


def find_runs(comparison_dir, max_label_keys=None, configs_folder="configs/comparison_DL", *, posthoc_only=False):
    """One row per run: run (id), label, config_group, config, config_key, model, checkpoints, version, run_dir,
    differences ({key: value} of the YAML overrides that differ from config 0)
    and exp_params. Sorted by model, checkpoints folder and version."""
    configs = _run_configs(comparison_dir, configs_folder)
    rows = []
    for run_dir in glob.glob(os.path.join(comparison_dir, "*_model_results", "checkpoints*", "v_*")):
        if posthoc_only:
            if not glob.glob(os.path.join(run_dir, "evaluation_on_*", "*", "posthoc_analysis*")):
                continue
        elif not os.path.isfile(os.path.join(run_dir, "exp_params.pkl")):
            continue
        m = re.fullmatch(r"v_(\d+)", os.path.basename(run_dir))
        if m is None:
            continue
        ckpt = os.path.basename(os.path.dirname(run_dir))
        model = os.path.basename(os.path.dirname(os.path.dirname(run_dir)))[:-len("_model_results")]
        config, key, changes, settings = configs.get(Path(run_dir).resolve(), (None, None, None, None))
        rows.append(dict(settings=settings, differences=changes or {}, resolved=changes is not None,
                         config_group=Path(config).parent.name if config else None,
                         config=config, config_key=None if key is None else str(key),
                         run=f"{model}/{ckpt}/v_{m.group(1)}", model=model, checkpoints=ckpt,
                         version=int(m.group(1)), run_dir=run_dir,
                         exp_params={} if posthoc_only else _load_exp_params(run_dir)))
    if not rows:
        return pd.DataFrame(columns=["run", "label", "config_group", "config", "config_key", "model", "checkpoints", "version", "run_dir",
                                     "differences", "settings", "exp_params"])
    runs = pd.DataFrame(rows).sort_values(["model", "checkpoints", "version"]).reset_index(drop=True)

    def label(row):
        head = f"{row['model']} v{row['version']}"
        if row["checkpoints"] != "checkpoints":
            head += f" ({row['checkpoints'].replace('checkpoints_', 'run ')})"
        if row["config"]:
            prefix = row["config"]
            if row["config_key"] is not None:
                prefix += f" [config {row['config_key']}]"
            head = f"{prefix} | {head}"
        if row["config_key"] == "0":
            return head + " (reference)"
        if not row["resolved"]:
            return head + " (changes unavailable)" if row["config"] else head
        diff = [f"{k}={v}" for k, v in row["differences"].items()]
        if not diff:
            return head + " (same as config 0)"
        return head + ": " + ", ".join(diff[:max_label_keys])
    runs["label"] = runs.apply(label, axis=1)
    return runs[["run", "label", "config_group", "config", "config_key", "model", "checkpoints", "version", "run_dir", "differences", "settings", "exp_params"]]
