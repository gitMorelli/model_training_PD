"""Risk regime: discrete-time hazard model of the time to diagnosis.

The head has one logit per time interval (RiskConfig.interval_cuts); the loss is
the hazard likelihood with each observation's time to diagnosis (cases) or to the
end of known PD-free follow-up (controls). Everything downstream of the loss reads
a single score, the risk of diagnosis within RiskConfig.horizon years, so the
val/ and val_subject/ metrics, the class stats and predict_step work unchanged.

Targets come from the batch: event = the subject label (1 case, 0 control), and
time = column 0 of `risk_properties` (years from that questionnaire to diagnosis or
censoring; exp_params['risk_columns'] = [censoring_dt_dateq*]). These are never
model inputs.

Extra validation metrics, val_h{H}/roc_auc and val_h{H}/pr_auc for each
eval horizon H, label each row by its own time: positive if diagnosed within H
years of the observation, negative if diagnosed later or known PD-free for at
least H years, left out otherwise (censored earlier, or missing time).
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
from torchmetrics import MetricCollection
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision

from ..batch import PDBatch
from ..config import DataShape, EvalConfig, LossConfig, OptimConfig, RiskConfig, SchedulerConfig
from ..losses import (DiscreteHazardLoss, binary_pos_weight, horizon_index, horizon_tag,
                      horizon_targets, interval_names, risk_logit)
from .classification import PDClassificationModule


class PDRiskModule(PDClassificationModule):
    """Per-subject (or per-token) discrete-time hazard model.

    `class_counts` = [n_controls, n_cases], used for `pos_weight` when
    `loss_cfg.use_balanced_weights` (it scales the event rows' likelihood).
    The model must output RiskConfig.num_intervals logits.
    """

    def __init__(self, model: nn.Module, class_counts: Sequence[float], data_shape: DataShape,
                 risk_cfg: RiskConfig,
                 loss_cfg: LossConfig = LossConfig(),
                 optim_cfg: OptimConfig = OptimConfig(),
                 sched_cfg: SchedulerConfig = SchedulerConfig(),
                 eval_cfg: EvalConfig = EvalConfig(),
                 example_input_array=None):
        if getattr(loss_cfg, "step_label_window", None) is not None:
            raise ValueError("step_label_window is for the classification loss; the risk model already "
                             "labels each step by its own time")
        if loss_cfg.loss_name not in ("standard", "risk"):
            raise ValueError(f"loss_name={loss_cfg.loss_name!r} cannot be combined with the risk model")
        # num_classes=1: the metrics see one logit, the risk within the horizon
        super().__init__(model, class_counts, data_shape, num_classes=1, loss_cfg=loss_cfg,
                         optim_cfg=optim_cfg, sched_cfg=sched_cfg, eval_cfg=eval_cfg,
                         example_input_array=example_input_array)
        self.save_hyperparameters(ignore=["model", "example_input_array"])
        self.risk_cfg = risk_cfg
        self.score_intervals = horizon_index(risk_cfg.interval_cuts, risk_cfg.horizon)

        counts = torch.as_tensor(self.class_counts, dtype=torch.float32)
        pos_weight = (binary_pos_weight(counts, loss_cfg.balancing_factor)
                      if loss_cfg.use_balanced_weights else None)
        self.criterion = DiscreteHazardLoss(risk_cfg.interval_cuts, pos_weight=pos_weight)
        self.criterion_unweighted = DiscreteHazardLoss(risk_cfg.interval_cuts)

        self.eval_horizons = list(risk_cfg.eval_horizons)
        self.horizon_metrics = nn.ModuleDict({
            self._metric_key(h): MetricCollection(
                {"roc_auc": BinaryAUROC(), "pr_auc": BinaryAveragePrecision()},
                prefix=f"{horizon_tag(h)}/")
            for h in self.eval_horizons})

    @staticmethod
    def _metric_key(h: float) -> str:
        return horizon_tag(h).replace(".", "_")      # ModuleDict keys cannot contain '.'

    # ---- targets ---------------------------------------------------------------------------
    def _step_times(self, b: PDBatch) -> torch.Tensor:
        rp = b.risk_properties
        if rp is None or rp.ndim != 2 or rp.shape[1] < 1:
            raise ValueError("the risk model needs the time to diagnosis/censoring in the batch: "
                             "set exp_params['risk_columns'] (e.g. [censoring_dt_dateq*])")
        if rp.shape[0] != b.seq_ids.numel():
            raise ValueError(f"risk_properties has {rp.shape[0]} rows for {b.seq_ids.numel()} steps")
        return rp[:, 0].float()

    def _subject_times(self, b: PDBatch) -> torch.Tensor:
        """Time from each subject's last observation, the one a subject-level prediction is made at."""
        last = self._last_token(b.seq_ids, b.slot_ids, b.size)
        return self._step_times(b)[last]

    def _split_outputs(self, outputs, b: PDBatch):
        if self.per_step:
            logits, subject_logits = outputs
            targets = (b.labels[b.seq_ids].float(), self._step_times(b))
        else:
            logits = subject_logits = outputs
            targets = (b.labels.float(), self._subject_times(b))
        return logits, targets, subject_logits

    def _loss(self, criterion, logits, targets, b: PDBatch):
        event, time = targets
        if self.per_step:
            return criterion(logits, event, time, b.seq_ids, b.size, weights=self._step_weights(b))
        return criterion(logits, event, time)

    # ---- scores ----------------------------------------------------------------------------
    def _score_logits(self, logits):
        return risk_logit(logits, self.score_intervals)

    def _update_extra_metrics(self, b: PDBatch, logits, subject_logits, stage):
        if stage != "val":
            return
        event, time = b.labels.float().view(-1), self._subject_times(b)
        for h in self.eval_horizons:
            labels, keep = horizon_targets(event, time, h)
            score = torch.sigmoid(risk_logit(subject_logits, horizon_index(self.risk_cfg.interval_cuts, h)))
            metrics = self.horizon_metrics[self._metric_key(h)]
            metrics.update(score.view(-1)[keep], labels[keep])
            tag = horizon_tag(h)
            self.log(f"{tag}/n_pos", labels[keep].sum().float(), on_step=False, on_epoch=True,
                     reduce_fx="sum", batch_size=b.size)
            self.log(f"{tag}/n_used", keep.sum().float(), on_step=False, on_epoch=True,
                     reduce_fx="sum", batch_size=b.size)
            self.log_dict(metrics, on_step=False, on_epoch=True, batch_size=b.size)

    # ---- predictions ---------------------------------------------------------------------
    def _pack(self, outputs, b, present=None, tok_present=None, causal=False):
        """Adds the per-interval hazards and the times to the usual prediction outputs:
        hazards (B, K) / tok_hazards (n_tok, K) = sigmoid of the interval logits, and
        risk_time (B,) / tok_risk_time (n_tok,) = years to diagnosis or censoring
        (only when the batch carries risk_properties)."""
        out = super()._pack(outputs, b, present, tok_present, causal)
        token_logits, subject_logits = outputs if (self.per_step or causal) else (None, outputs)
        if token_logits is None and self.predict_cross_sectional:
            token_logits = subject_logits             # one-step sequences: row = step
        out["hazards"] = torch.sigmoid(subject_logits.float()).detach().cpu()
        has_times = b.risk_properties is not None and b.risk_properties.ndim == 2 \
            and b.risk_properties.shape[1] >= 1
        if has_times:
            out["risk_time"] = self._subject_times(b).detach().cpu()
        if token_logits is not None:
            out["tok_hazards"] = torch.sigmoid(token_logits.float()).detach().cpu()
            if has_times:
                out["tok_risk_time"] = self._step_times(b).detach().cpu()
        return out

    def describe(self):
        lines = super().describe()
        cuts = self.risk_cfg.interval_cuts
        return lines + [f"Risk model intervals: {', '.join(interval_names(cuts))}",
                        f"Score: risk of diagnosis within {self.risk_cfg.horizon:g} years; "
                        f"horizon metrics at {', '.join(f'{h:g}' for h in self.eval_horizons)} years"]
