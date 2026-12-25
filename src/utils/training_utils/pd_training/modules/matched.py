"""Training on matched case-control sets (exp_params['matched_training']).

PDMatchedClassificationModule : one score per prediction; the case must score higher than her controls.
PDMatchedRiskModule           : one score per time interval; at every questionnaire the case is compared with
                                her controls on the interval of her time to diagnosis. Needs a causal model.

Only the loss changes: the model, the other metrics and the predictions are those of the parent modules.

Level of the scores. The loss only sees differences inside a set, so it says nothing about the level of the
scores, and the level of one interval against another would be arbitrary. `anchor()` is added to the logits:
it sets the mean score of the controls, in each interval, to the hazard seen in the training sample (share of
cases, spread over the intervals as the cases' questionnaires are). The loss is unchanged, and the hazards,
risk_logit and the thresholds used elsewhere keep a meaning. They are not population risks.

Extra validation metrics (losses/matched.py): val_set/auc, val_set/top1, val_set/loss, and for the risk model
val_set_<interval>/auc, e.g. val_set_5-10y/auc.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from ..batch import PDBatch
from ..config import DataShape, EvalConfig, LossConfig, OptimConfig, RiskConfig, SchedulerConfig
from ..losses.matched import compare_with_controls, mean_over_sets
from ..losses.risk import interval_names
from ..metrics.matched import MatchedSetScore
from .classification import PDClassificationModule
from .risk import PDRiskModule

MATCHED_MODES = ("classifier", "risk")
EMA = 0.95


def matched_set_id(subject_id) -> int:
    """'XX_YY' -> YY, the matched set."""
    try:
        return int(str(subject_id).split("_")[1])
    except (IndexError, ValueError):
        raise ValueError(f"subject id {subject_id!r}: expected XX_YY, with YY the number of the matched set") from None


class _MatchedSets:
    """Mixin, before PDClassificationModule or PDRiskModule."""

    def _setup_matched(self, cuts: Sequence[float]):
        if len(cuts) and not self.per_step:
            raise ValueError("matched_training: risk needs a per-step (causal) model, e.g. causal_gru")
        for name in ("step_label_window", "step_time_weighting"):
            if getattr(self.loss_cfg, name, None) is not None:
                raise ValueError(f"{name} cannot be combined with matched_training")
        self.matched_cuts = tuple(float(c) for c in cuts)
        K = len(self.matched_cuts) + 1
        self.register_buffer("control_mean", torch.zeros(K))              # moving mean of the controls' raw logits
        self.register_buffer("control_seen", torch.zeros(K))              # updates of each, for the start-up bias
        self.register_buffer("case_steps", torch.zeros(K))                # comparisons per interval seen in training
        names = interval_names(self.matched_cuts) if self.matched_cuts else []
        self.set_metrics = nn.ModuleDict({w: MatchedSetScore(w, self.matched_cuts) for w in ("auc", "top1", "loss")})
        self.interval_metrics = nn.ModuleDict({
            n.replace(".", "p"): MatchedSetScore("auc", self.matched_cuts, interval=i) for i, n in enumerate(names)})
        self._interval_names = names

    # ---- level of the scores ---------------------------------------------------------------
    def baseline_hazards(self) -> torch.Tensor:
        """(K,) P(diagnosis in interval j | not before) in the training sample."""
        n0, n1 = self.class_counts
        share = (self.case_steps + 1.0) / (self.case_steps + 1.0).sum()
        p = n1 / (n0 + n1) * share
        return p / (1.0 - (p.cumsum(0) - p))

    def anchor(self) -> torch.Tensor:
        mean = self.control_mean / (1.0 - EMA ** self.control_seen).clamp(min=1.0 - EMA)
        return torch.logit(self.baseline_hazards()) - mean

    def _anchored(self, outputs):
        a = self.anchor()
        return tuple(o.float() + a for o in outputs) if isinstance(outputs, (tuple, list)) else outputs.float() + a

    @torch.no_grad()
    def _track_level(self, raw, case, c):
        ctrl = ~(case.view(-1)[c.rows] > 0.5)
        s, iv = raw[c.rows].float().gather(1, c.row_interval[:, None]).squeeze(1)[ctrl], c.row_interval[ctrl]
        K = self.control_mean.numel()
        n = torch.bincount(iv, minlength=K)
        total = torch.zeros(K, device=s.device).index_add_(0, iv, s)
        has = n > 0
        self.control_mean[has] = EMA * self.control_mean[has] + (1 - EMA) * total[has] / n[has]
        self.control_seen[has] += 1
        self.case_steps += torch.bincount(c.interval, minlength=K)

    # ---- loss --------------------------------------------------------------------------------
    def _split_outputs(self, outputs, b: PDBatch):
        return super()._split_outputs(self._anchored(outputs), b)

    def _matched_rows(self, logits, b: PDBatch):
        sets = torch.tensor([matched_set_id(s) for s in b.subject_ids], device=logits.device)
        case = b.labels.float().view(-1)
        time = self._step_times(b) if self.matched_cuts else None
        if self.per_step:
            case, sets, q = case[b.seq_ids], sets[b.seq_ids], b.slot_ids
        else:
            q = torch.zeros_like(sets)
        if time is None:
            time = torch.zeros(len(case), device=logits.device)
        return logits, case, sets, q, time

    def _loss(self, criterion, logits, targets, b: PDBatch):
        rows = self._matched_rows(logits, b)
        c = compare_with_controls(*rows, torch.tensor(self.matched_cuts, device=logits.device))
        if self.training and torch.is_grad_enabled():
            self._track_level((logits - self.anchor()).detach(), rows[1], c)
        if c.nll.numel() == 0:
            return logits.sum() * 0.0
        return mean_over_sets(c.nll, c.set_ids)

    def _update_extra_metrics(self, b: PDBatch, logits, subject_logits, stage):
        super()._update_extra_metrics(b, logits, subject_logits, stage)
        if stage != "val":
            return
        rows = self._matched_rows(logits, b)
        for name, metric in self.set_metrics.items():
            metric.update(*rows)
            self.log(f"val_set/{name}", metric, on_step=False, on_epoch=True, prog_bar=name == "auc", batch_size=b.size)
        for name in self._interval_names:
            metric = self.interval_metrics[name.replace(".", "p")]
            metric.update(*rows)
            self.log(f"val_set_{name}/auc", metric, on_step=False, on_epoch=True, batch_size=b.size)

    def _pack(self, outputs, b, present=None, tok_present=None, causal=False):
        return super()._pack(self._anchored(outputs), b, present, tok_present, causal)

    def describe(self):
        return super().describe() + ["Matched sets: the loss compares each case with the controls of her set "
                                     "(class weights are not used)"]


class PDMatchedClassificationModule(_MatchedSets, PDClassificationModule):
    def __init__(self, model: nn.Module, class_counts: Sequence[float], data_shape: DataShape,
                 num_classes: int = 1,
                 loss_cfg: LossConfig = LossConfig(),
                 optim_cfg: OptimConfig = OptimConfig(),
                 sched_cfg: SchedulerConfig = SchedulerConfig(),
                 eval_cfg: EvalConfig = EvalConfig(),
                 example_input_array=None):
        if num_classes != 1:
            raise ValueError("matched_training: classifier needs num_classes: 1")
        super().__init__(model, class_counts, data_shape, num_classes=1, loss_cfg=loss_cfg, optim_cfg=optim_cfg,
                         sched_cfg=sched_cfg, eval_cfg=eval_cfg, example_input_array=example_input_array)
        self.save_hyperparameters(ignore=["model", "example_input_array"])
        self._setup_matched(())


class PDMatchedRiskModule(_MatchedSets, PDRiskModule):
    def __init__(self, model: nn.Module, class_counts: Sequence[float], data_shape: DataShape,
                 risk_cfg: RiskConfig,
                 loss_cfg: LossConfig = LossConfig(),
                 optim_cfg: OptimConfig = OptimConfig(),
                 sched_cfg: SchedulerConfig = SchedulerConfig(),
                 eval_cfg: EvalConfig = EvalConfig(),
                 example_input_array=None):
        super().__init__(model, class_counts, data_shape, risk_cfg, loss_cfg=loss_cfg, optim_cfg=optim_cfg,
                         sched_cfg=sched_cfg, eval_cfg=eval_cfg, example_input_array=example_input_array)
        self.save_hyperparameters(ignore=["model", "example_input_array"])
        self._setup_matched(risk_cfg.interval_cuts)


def setup_matched_training(exp_params: dict) -> dict:
    """Check the options that matched_training needs, before the data are loaded; 'risk' turns risk_model on."""
    mode = exp_params.get("matched_training")
    if not mode:
        return exp_params
    if mode not in MATCHED_MODES:
        raise ValueError(f"matched_training = {mode!r}; options: {list(MATCHED_MODES)} or null")
    problems = []
    if not exp_params.get("representation_file_path"):
        problems.append("from_representation_file: a representation file (images are not supported yet)")
    if exp_params.get("case_pattern_matching") != "random_controls" or not exp_params.get("time_axis"):
        problems.append("case_pattern_matching: random_controls and a time_axis (otherwise the case has the longest "
                        "history of her set, and the model can find her from that)")
    if exp_params.get("censor_time") != "pre_diagnosis" and not str(exp_params.get("censor_time")).endswith("y"):
        problems.append("censor_time: pre_diagnosis, or a window in years (5y, +3y, 10y:+2y)")
    if exp_params.get("manage_cases_selected_as_controls") not in ("convert", "remove"):
        problems.append("manage_cases_selected_as_controls: convert (or remove), so that every set has one case")
    for key in ("cross_sectional_train", "balanced_data", "force_deterministic_sampling"):
        if exp_params.get(key):
            problems.append(f"{key}: false")
    if mode == "risk" and not exp_params.get("risk_columns"):
        problems.append("risk_columns: [risk_dt_dateq*]")
    if mode == "classifier" and exp_params.get("risk_model"):
        problems.append("risk_model: false (or matched_training: risk)")
    if exp_params.get("num_classes", 1) != 1:
        problems.append("num_classes: 1")
    if problems:
        raise ValueError("matched_training needs:\n  - " + "\n  - ".join(problems))
    exp_params["risk_model"] = mode == "risk"
    if exp_params.get("prior_monitor"):
        print("[WARNING] prior_monitor is turned off: the matched loss has no prior", flush=True)
        exp_params["prior_monitor"] = False
    if exp_params.get("use_balanced_weights"):
        print("[INFO] use_balanced_weights is not used by matched_training", flush=True)
    return exp_params
