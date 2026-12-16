"""Find the runs of a comparison folder and name them by what differs between them.

A comparison folder (compare_DL_models.py --comparison_dir) holds
    <dir>/<model>_model_results/checkpoints{_N}/v_<version>/exp_params.pkl
for every trained configuration.
"""
import glob
import os
import pickle
import re

import pandas as pd

# exp_params keys that change from run to run but say nothing about the configuration
IGNORED_KEYS = {
    "current_version", "timestamp", "CHECKPOINT_PATH", "OUTPUT_PATH", "SOURCE_PATH",
    "best_checkpoint", "optimization_groups", "debug_imgs", "synthetic_proportions",
}
IGNORED_PREFIXES = ("best_",)


def _flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _load_exp_params(run_dir):
    path = os.path.join(run_dir, "exp_params.pkl")
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:                       # old runs may pickle objects we can't import
        print(f"[WARNING] could not read {path}: {e}")
        return {}


def _short(v, max_len=40):
    s = f"{v:g}" if isinstance(v, float) else str(v)
    return s if len(s) <= max_len else s[:max_len - 1] + "…"


def find_runs(comparison_dir, max_label_keys=4):
    """One row per run: run (id), label, model, checkpoints, version, run_dir,
    differences ({key: value} of the settings that are not the same in every run)
    and exp_params. Sorted by model, checkpoints folder and version."""
    rows = []
    for run_dir in glob.glob(os.path.join(comparison_dir, "*_model_results", "checkpoints*", "v_*")):
        if not os.path.isfile(os.path.join(run_dir, "exp_params.pkl")):
            continue
        m = re.fullmatch(r"v_(\d+)", os.path.basename(run_dir))
        if m is None:
            continue
        ckpt = os.path.basename(os.path.dirname(run_dir))
        model = os.path.basename(os.path.dirname(os.path.dirname(run_dir)))[:-len("_model_results")]
        rows.append(dict(run=f"{model}/{ckpt}/v_{m.group(1)}", model=model, checkpoints=ckpt,
                         version=int(m.group(1)), run_dir=run_dir,
                         exp_params=_load_exp_params(run_dir)))
    if not rows:
        return pd.DataFrame(columns=["run", "label", "model", "checkpoints", "version", "run_dir",
                                     "differences", "exp_params"])
    runs = pd.DataFrame(rows).sort_values(["model", "checkpoints", "version"]).reset_index(drop=True)

    # settings that are not identical in every run (missing counts as a value)
    flat = [_flatten(p) for p in runs["exp_params"]]
    keys = sorted({k for f in flat for k in f
                   if k not in IGNORED_KEYS and not k.startswith(IGNORED_PREFIXES)})
    varying = [k for k in keys if len({repr(f.get(k, "<missing>")) for f in flat}) > 1]
    runs["differences"] = [{k: f.get(k) for k in varying} for f in flat]

    def label(row):
        head = f"{row['model']} v{row['version']}"
        if row["checkpoints"] != "checkpoints":
            head += f" ({row['checkpoints'].replace('checkpoints_', 'run ')})"
        diff = [f"{k.split('.')[-1]}={_short(v)}" for k, v in row["differences"].items()
                if k != "model"][:max_label_keys]
        return head + (": " + ", ".join(diff) if diff else "")
    runs["label"] = runs.apply(label, axis=1)
    return runs[["run", "label", "model", "checkpoints", "version", "run_dir", "differences", "exp_params"]]
