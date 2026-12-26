"""Trains the deep SCM of handwriting on the PD matched set, through the pattern sampler.

    python -m src.scripts.deepscm.train_deepscm --config configs/deepscm/reference.yaml --num_workers 14
    python -m src.scripts.deepscm.train_deepscm --config ... --num_workers 14 experiment.version=3     # continue v_3

Stages, each saved as <stage>.pt in <output_dir>/v_<n>/ and skipped if that file exists:
    warmup           (optional) base model on the unmatched women
    base             base model on the matched controls: age, wave, covariates, writer style
    predictor_train  disease-stage predictor, feature space of the counterfactual loss
    predictor_eval   a second one, only used to evaluate
    disease          disease pathway D * h(tau) on case-control pairs, base model frozen
Then deepscm.pt (model + predictors) and soundness_val.json. A killed job resumes inside its stage
when launched again with experiment.version. To redo a stage, delete its file and those after it.
"""
import json
import os

import lightning as L
import torch
import yaml

from src.scripts.train_PD_model import _resolve_precision
from src.utils.deepscm import (HandwritingSCM, RunLogger, SCMConfig, StagePredictor, evaluate, fit_base, fit_disease,
                               fit_predictor, predictor_metrics, save_run, version_folder)
from src.utils.deepscm.data import PDData, load_matched_df, prepare_params, unmatched_loader
from src.utils.training_utils import load_config


def main(cfg=None):
    cfg = cfg or load_config()
    exp, stages = cfg["experiment"], cfg["stages"]
    num_workers = 4 if cfg.get("num_workers") is None else cfg["num_workers"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and _resolve_precision(exp["precision"]) == "bf16-mixed"
    print(f"[deepscm] device {device}, {'bf16 autocast' if amp else 'full precision'}", flush=True)
    L.seed_everything(exp["seed"], workers=True)

    folder = version_folder(exp["output_dir"], exp.get("version"))
    print(f"[deepscm] run folder: {folder}", flush=True)
    with open(os.path.join(folder, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    log = RunLogger(folder)

    params = prepare_params(exp)
    data = PDData(params, load_matched_df(params), exp["covariates"], num_workers=num_workers)
    val_loader, _ = data.loader("val")

    scm_cfg = SCMConfig(in_channels=len(params["data_modality"]), cat_cardinalities=data.table.cardinalities, **cfg["model"])
    model = HandwritingSCM(scm_cfg)
    predictors = {"train": StagePredictor(scm_cfg), "eval": StagePredictor(scm_cfg)}
    print(f"[deepscm] {sum(p.numel() for p in model.base_parameters()):,} base and "
          f"{sum(p.numel() for p in model.disease_parameters()):,} disease parameters", flush=True)

    common = dict(device=device, amp=amp, log=log, folder=folder, log_every=exp["log_every"], clip=exp["gradient_clip_val"])

    def matched(subjects):
        return lambda batch_size: (*data.loader("train", subjects, batch_size), data.adapt)

    def stage(name, module, fit, make_loader, **kwargs):
        """Runs fit(module, ...) unless <name>.pt exists; settings come from stages[<name>]."""
        path = os.path.join(folder, f"{name}.pt")
        if os.path.exists(path):
            print(f"[deepscm] {name}: already done, loading {path}", flush=True)
            module.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            module.to(device).eval()
            return
        settings = dict(stages["predictor" if name.startswith("predictor") else name])
        loader, on_epoch, adapt = make_loader(settings.pop("batch_size", None))
        fit(module, loader=loader, name=name, adapt=adapt, on_epoch=on_epoch, **settings, **kwargs, **common)
        torch.save(module.state_dict(), path)
        os.remove(os.path.join(folder, f"{name}_last.pt"))

    # 1. base model
    if stages["warmup"]["steps"] > 0:
        stage("warmup", model, fit_base, lambda batch_size: unmatched_loader(params, data, batch_size, exp.get("all_info_path")))
    stage("base", model, fit_base, matched("controls"), val_loader=val_loader)

    # 2. stage predictors
    for i, name in enumerate(("train", "eval")):
        L.seed_everything(exp["seed"] + 1 + i, workers=True)
        if not os.path.exists(os.path.join(folder, f"predictor_{name}.pt")):
            predictors[name] = StagePredictor(scm_cfg)           # its own initialisation
        stage(f"predictor_{name}", predictors[name], fit_predictor, matched("paired"), val_loader=val_loader)
    signal = predictor_metrics(predictors["eval"], val_loader, data.adapt, device)
    log("signal", 0, signal)
    if not signal["auc"] > 0.55:
        print(f"[deepscm] WARNING: the stage predictor barely separates PD from controls on val (per-form AUC "
              f"{signal['auc']:.3f}). The disease pathway has little to learn: expect counterfactuals close to no change, "
              f"and do not interpret them as an absence of effect.", flush=True)

    # 3. disease pathway
    stage("disease", model, fit_disease, matched("paired"), val_loader=val_loader, predictor=predictors["train"])

    path = save_run(folder, model, predictors, params, data.table.categories)
    soundness = evaluate(model, predictors["eval"], val_loader, data.adapt, device)
    log("soundness_val", 0, soundness)
    with open(os.path.join(folder, "soundness_val.json"), "w") as f:
        json.dump({**soundness, **{f"predictor_{k}": v for k, v in signal.items()}}, f, indent=2)
    print(f"[deepscm] done: {path}", flush=True)
    return folder


if __name__ == "__main__":
    main()
