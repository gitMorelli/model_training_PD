"""Search-space and model-parameter configs for the cross-validated search.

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
import os
from pathlib import Path
from typing import Optional, Tuple

import yaml

CONFIG_ROOT = Path(__file__).resolve().parents[3] / "configs" / "cross_val"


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


def save_used_configs(paths: dict, out_dir: str):
    """Copy the YAML files of a run next to its results."""
    for kind, p in paths.items():
        if p is not None:
            with open(p) as src, open(os.path.join(out_dir, f"{kind}.yaml"), "w") as dst:
                dst.write(src.read())
