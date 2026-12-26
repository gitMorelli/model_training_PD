"""Run folders: <output_dir>/v_<n>/ with the config, one file per finished stage, and deepscm.pt."""
from __future__ import annotations

import csv
import glob
import os
import pickle
import re
from dataclasses import asdict
from typing import Optional

import torch

from src.utils.deepscm.model import HandwritingSCM, SCMConfig, StagePredictor


def version_folder(output_dir: str, version: Optional[int] = None) -> str:
    """Folder of an existing version, or a new one numbered after the last."""
    if version is None:
        used = [int(m.group(1)) for f in glob.glob(os.path.join(output_dir, "v_*")) if (m := re.search(r"v_(\d+)$", f))]
        folder = os.path.join(output_dir, f"v_{max(used, default=0) + 1}")
        os.makedirs(folder)
        return folder
    folder = os.path.join(output_dir, f"v_{version}")
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"{folder} does not exist")
    return folder


def save_run(folder: str, model: HandwritingSCM, predictors: dict, params: dict, categories: dict) -> str:
    """Everything needed to use the model later."""
    path = os.path.join(folder, "deepscm.pt")
    torch.save({"cfg": asdict(model.cfg), "model": model.state_dict(), "categories": categories,
                "predictors": {k: v.state_dict() for k, v in predictors.items()}}, path)
    with open(os.path.join(folder, "exp_params.pkl"), "wb") as f:
        pickle.dump(params, f)
    return path


def load_run(folder: str, device="cpu"):
    """(model, {"train": predictor, "eval": predictor}, exp_params, categories) of a finished run."""
    path = os.path.join(folder, "deepscm.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: train_deepscm writes it after its last stage")
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = SCMConfig(**ck["cfg"])
    model = HandwritingSCM(cfg)
    model.load_state_dict(ck["model"])
    predictors = {}
    for name, state in ck["predictors"].items():
        predictors[name] = StagePredictor(cfg)
        predictors[name].load_state_dict(state)
        predictors[name].to(device).eval()
    with open(os.path.join(folder, "exp_params.pkl"), "rb") as f:
        params = pickle.load(f)
    return model.to(device).eval(), predictors, params, ck["categories"]


class RunLogger:
    """log(stage, step, values): prints, appends to metrics.csv (stage, step, metric, value) and to TensorBoard."""

    def __init__(self, folder: str):
        from torch.utils.tensorboard import SummaryWriter
        self.path = os.path.join(folder, "metrics.csv")
        self.tb = SummaryWriter(os.path.join(folder, "tensorboard"))
        if not os.path.exists(self.path):
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(["stage", "step", "metric", "value"])

    def __call__(self, stage: str, step: int, values: dict):
        print(f"[{stage} {step}] " + "  ".join(f"{k} {v:.4f}" for k, v in values.items()), flush=True)
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerows([stage, step, k, v] for k, v in values.items())
        for k, v in values.items():
            self.tb.add_scalar(f"{stage}/{k}", v, step)
        self.tb.flush()
