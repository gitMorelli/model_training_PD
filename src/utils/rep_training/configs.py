"""Run, search-space and model-parameter configs of t_on_representations_cv.

    configs/cross_val/runs/<name>.yaml               # settings of a run (RUN_DEFAULTS);
        search_space_config: <search space name>     # reference_claude.yaml explains them
        ...

    configs/cross_val/search_spaces/<name>.yaml
        model_params: <model_params config name>    # file in model_params/
        data: ...                                    # every other section of the
        preprocessing: ...                           # search space (search.py)
        training: ...
        aggregation: ...

    configs/cross_val/model_params/<name>.yaml
        model: xgb                                   # optional: checked against the
                                                     # model of the run
        params:                                      # the grid: dict of lists, or a
          max_depth: [3, 5]                          # list of such dicts
          ...

A config name may also be a path to a .yaml file.
"""
import copy
import difflib
import os
import re
from pathlib import Path
from typing import Optional, Tuple

import yaml

from .covariates import COVARIATES

CONFIG_ROOT = Path(__file__).resolve().parents[3] / "configs" / "cross_val"

# Every setting of a run and its default. configs/cross_val/runs/reference_claude.yaml has the same
# settings and values, with the explanations (tests/run_config_test.py checks that they agree).
RUN_DEFAULTS = {
    "mode": "cv",
    "resume_dir": None,
    "seed": 42,
    "n_jobs": 4,
    # input data
    "problem": "PD",
    "type_of_repr": "feature",
    "model": "shards",
    "class_col": "diag_park_final1_quest",
    "selected_modalities": ["X", "number", "hand", "hand_sentences_full"],
    "drop_cols": [],
    "selected_properties": [],
    "rep_dtype": "float32",
    # subjects
    "filter_missing": "last_q",
    "grouped": False,
    "balanced_data": False,
    "balance_validation": False,
    "balancing_factor": 3,
    "min_available_steps": None,
    # time windows
    "censor_time": "+5y",
    "validation_censor_time": "pre_diagnosis",
    "per_step_censor_time": "all_matched",
    # pattern sampler
    "mask_features": True,
    "time_axis": "case",
    "filter_modality": "digit_ordered",
    "case_pattern_matching": "random_controls",
    "copies_per_person": 3,
    "copy_col": "copy",
    "match_modality_pattern": False,
    "legacy_pattern_sampling": False,
    # search
    "selected_model": "xgb",
    "search_space_config": "xgb_concat",
    "n_splits": 5,
    "n_repeats": 1,
    "select_by": "mean_pr_auc",
    "person_sep": "_",
    "feature_selection": {
        "by_name": {"groups": None, "families": None, "include": None, "exclude": None,
                    "keep_unmatched": False, "prefix": "hf_", "per_modality": None},
        "data_driven": {"drop_constant": True, "max_corr": 0.95, "top_k": 400,
                        "unit": "modality_property", "corr_values": 100_000},
    },
    # mode "holdout"
    "holdout_config": {
        "data": {"row_level": "subject", "combine": "concat", "add_context": False},
        "preprocessing": {"max_nan_frac": 0.95, "impute": None, "fill_value": None, "knn_neighbors": 5,
                          "add_indicator": False, "scale": True, "use_pca": False, "n_components": 50,
                          "fit_preprocessing_on": "all"},
        "training": {"train_on": "copies", "row_weighting": "subject"},
        "aggregation": {"method": "mean", "threshold": 0.5},
        "model_params": {},
    },
    # predictions and importance
    "eval_splits": ["val"],
    "per_step_mode": "cumulative",
    "importance": False,
    "importance_group_by": "prop",
    "importance_repeats": 10,
    "explore_selection": {"enabled": False, "config_dir": "configs/feature_selection", "row_level": "modality"},
    "debug": {"enabled": False, "frac_persons": 0.2, "n_splits": 2, "max_configs": 6, "importance": False},
}

RUN_OPTIONS = {
    "mode": ("cv", "holdout"),
    "type_of_repr": ("feature", "representation"),
    "rep_dtype": ("float32", "float64"),
    "filter_missing": ("last_q", "all"),
    "time_axis": ("case", "control", None),
    "filter_modality": ("digit", "digit_ordered", "digitOrdered", "text", "X", "sent", "hand_sentences_full"),
    "case_pattern_matching": ("random_controls", "paired_control", "own", None),
    "selected_model": ("xgb", "logreg", "rf", "dt", "lgbm", "gbm", "mlp", "svm"),
    "select_by": ("mean_pr_auc", "pooled_pr_auc"),
    "per_step_mode": ("cumulative", "step"),
    "importance_group_by": ("prop", "key", "column"),
    "explore_selection.row_level": ("modality", "questionnaire", "subject"),
}
_LISTS = {"selected_modalities": None, "drop_cols": None, "selected_properties": COVARIATES,
          "eval_splits": ("val", "test")}
_WINDOWS = ("censor_time", "validation_censor_time", "per_step_censor_time")
_YEARS = r"\+?\d+(\.\d+)?y"
_WINDOW = re.compile(rf"pre_diagnosis|all|all_matched|{_YEARS}|({_YEARS})?:({_YEARS})?")
_CAN_BE_OFF = ("feature_selection", "feature_selection.by_name", "feature_selection.data_driven")
_CHECKED_LATER = ("feature_selection.by_name", "feature_selection.data_driven", "holdout_config.model_params")


def _resolve(name: str, folder: str, root: Path) -> Path:
    p = Path(name)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    p = root / folder / (name if name.endswith((".yaml", ".yml")) else f"{name}.yaml")
    if not p.exists():
        available = sorted(f.stem for f in (root / folder).glob("*.y*ml"))
        raise FileNotFoundError(f"no {folder[:-1].replace('_', ' ')} config {name!r} "
                                f"({p}); available: {available}")
    return p


def load_yaml(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_model_params(name: str, model: Optional[str] = None,
                      root: Path = CONFIG_ROOT) -> Tuple[object, Path]:
    """Grid of configs/cross_val/model_params/<name>.yaml -> (grid, path)."""
    path = _resolve(name, "model_params", root)
    cfg = load_yaml(path)
    unknown = set(cfg) - {"model", "params"}
    if unknown:
        raise KeyError(f"{path}: unknown keys {sorted(unknown)}; use 'model' and 'params'")
    if model is not None and cfg.get("model") not in (None, model):
        raise ValueError(f"{path} is for model {cfg['model']!r}, but the run uses {model!r}")
    grid = cfg.get("params") or {}
    if not isinstance(grid, (dict, list)):
        raise TypeError(f"{path}: 'params' must be a dict or a list of dicts")
    return grid, path


def load_search_space(name: str, model: Optional[str] = None,
                      root: Path = CONFIG_ROOT, verbose: bool = True) -> Tuple[dict, dict]:
    """Search space of configs/cross_val/search_spaces/<name>.yaml with its
    model_params config loaded in -> (search_space, {"search_space": path,
    "model_params": path})."""
    from .search import SECTIONS, expand_search_space
    path = _resolve(name, "search_spaces", root)
    space = load_yaml(path)
    unknown = set(space) - set(SECTIONS)
    if unknown:
        raise KeyError(f"{path}: unknown sections {sorted(unknown)}; use {list(SECTIONS)}")
    paths = {"search_space": path, "model_params": None}
    mp = space.get("model_params")
    if isinstance(mp, str):
        space["model_params"], paths["model_params"] = load_model_params(mp, model, root)
    elif mp is None:
        space["model_params"] = {}
    # inline dict / list of dicts are used as they are
    expand_search_space(copy.deepcopy(space), verbose=False)     # fail early on bad values
    if verbose:
        print(f"[config] search space {path}"
              + (f", model params {paths['model_params']}" if paths["model_params"] else ""))
    return space, paths


def _merge(defaults: dict, given: dict, path: str = "") -> dict:
    """defaults updated with given, block by block; a name that is not in defaults is an error."""
    out = copy.deepcopy(defaults)
    for key, value in given.items():
        name = f"{path}{key}"
        if key not in defaults and path[:-1] not in _CHECKED_LATER:
            close = difflib.get_close_matches(str(key), list(defaults), n=1)
            raise KeyError(f"unknown setting {name!r}" + (f"; did you mean {path + close[0]!r}?" if close else
                                                          f"; use {list(defaults)}"))
        if isinstance(defaults.get(key), dict) and not (value is None and name in _CAN_BE_OFF):
            if not isinstance(value, dict):
                raise TypeError(f"{name!r} must be a block of settings, got {value!r}")
            value = _merge(defaults[key], value, f"{name}.")
        out[key] = value
    return out


def _flat(d: dict, path: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out.update(_flat(v, f"{path}{k}.") if isinstance(v, dict) and v else {f"{path}{k}": v})
    return out


def check_run_config(params: dict):
    """Stop on values that would fail, or be misread, only after the slow data loading."""
    from .selection import check_by_name, check_data_driven
    flat = _flat(params)
    for key, options in RUN_OPTIONS.items():
        if flat[key] not in options:
            raise ValueError(f"{key} = {flat[key]!r}; options: {list(options)}")
    for key in _WINDOWS:
        if not _WINDOW.fullmatch(str(params[key])):
            raise ValueError(f"{key} = {params[key]!r}; options: pre_diagnosis, all_matched, '5y', '+5y', '10y:+2y'")
    for key, options in _LISTS.items():
        if params[key] is not None and not isinstance(params[key], list):
            raise TypeError(f"{key} must be a list, e.g. [{params[key]}]")
        bad = [v for v in (params[key] or []) if options and v not in options]
        if bad:
            raise ValueError(f"{key}: unknown {bad}; options: {list(options)}")
    for key, value in _flat(params["holdout_config"]).items():
        if isinstance(value, list):
            raise TypeError(f"holdout_config.{key} must be one value, not a list: {value}")
    selection = params["feature_selection"] or {}
    check_by_name(selection.get("by_name"))
    check_data_driven(selection.get("data_driven"))


def load_run_config(name: str, root: Path = CONFIG_ROOT, verbose: bool = True) -> dict:
    """Settings of configs/cross_val/runs/<name>.yaml (or of a path); those left out take RUN_DEFAULTS."""
    path = _resolve(str(name), "runs", root)
    try:
        params = _merge(RUN_DEFAULTS, load_yaml(path))
        check_run_config(params)
    except (KeyError, ValueError, TypeError) as e:
        raise type(e)(f"{path}: {e.args[0]}") from None
    if verbose:
        default = _flat(RUN_DEFAULTS)
        changed = {k: v for k, v in _flat(params).items() if k not in default or default[k] != v}
        print(f"[config] run {path}; different from the defaults: {changed or 'nothing'}")
    return params


def save_run_config(params: dict, out_dir: str):
    """run.yaml: every setting used, defaults and command-line options included. It can be used as a
    config for a new run, so resume_dir is null."""
    used = {k: params[k] for k in RUN_DEFAULTS}
    used["resume_dir"] = None
    with open(os.path.join(out_dir, "run.yaml"), "w") as f:
        yaml.safe_dump(used, f, sort_keys=False, default_flow_style=None, width=120)


def save_used_configs(paths: dict, out_dir: str):
    """Copy the YAML files of a run next to its results."""
    for kind, p in paths.items():
        if p is not None:
            text = Path(p).read_text()      # read first: on a resume it may be the same file
            (Path(out_dir) / f"{kind}.yaml").write_text(text)
