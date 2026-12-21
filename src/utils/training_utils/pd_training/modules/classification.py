"""Flat regime: per-subject classification with BCE (1 logit) or CE (>= 2 logits)."""
from __future__ import annotations

from typing import Optional, Sequence

import torch.nn as nn
import torch
from torchmetrics.functional.classification import binary_average_precision

from ..batch import PDBatch
from ..config import DataShape, EvalConfig, LossConfig, OptimConfig, SchedulerConfig
from ..losses import (ClassificationLoss,SilentPositiveLoss, binary_pos_weight, inverse_frequency_weights,
                      n_stat_classes, validate_class_counts)
from ..metrics import (SubjectAggregator, build_score_metrics, class_stats_payload, logits_to_preds,
                       probs_and_preds, scores_for_metrics)
from ..metrics.prior import PriorMonitor, binary_logit, last_slots, prefix_lengths
from .base import PDModuleBase


def detect_per_step(model: nn.Module) -> bool:
    """Whether the model returns (token_logits, subject_logits).

    Prefer exposing `per_step` on the model itself; the classifier.mixer path
    is kept for models that don't yet."""
    if hasattr(model, "per_step"):
        return bool(model.per_step)
    mixer = getattr(getattr(model, "classifier", None), "mixer", None)
    return bool(getattr(mixer, "per_step", False))


class PDClassificationModule(PDModuleBase):
    """Per-subject classification.

        num_classes == 1 -> single-logit head, BCEWithLogitsLoss; class_counts = [n_neg, n_pos]
        num_classes >= 2 -> CrossEntropyLoss; one count per class
        num_classes None -> inferred from len(class_counts) (CE head)

    With `loss_cfg.use_balanced_weights` the training loss uses inverse-frequency
    class weights (BCE: pos_weight = n_neg / n_pos), interpolated toward
    uniform by `loss_cfg.balancing_factor`. Validation additionally logs the
    unweighted loss as a calibration diagnostic; it is not a selection metric
    (a constant predictor at the base rate minimises it).

    Expects the flat collate; see `PDBatch`.
    """

    def __init__(self, model: nn.Module, class_counts: Sequence[float], data_shape: DataShape,
                 num_classes: Optional[int] = None,
                 loss_cfg: LossConfig = LossConfig(),
                 optim_cfg: OptimConfig = OptimConfig(),
                 sched_cfg: SchedulerConfig = SchedulerConfig(),
                 eval_cfg: EvalConfig = EvalConfig(),
                 example_input_array=None):
        counts, num_classes = validate_class_counts(class_counts, num_classes)
        super().__init__(model, data_shape, num_classes=num_classes, optim_cfg=optim_cfg,
                         sched_cfg=sched_cfg, eval_cfg=eval_cfg,
                         example_input_array=example_input_array)
        self.predict_subsets = None #on which subsets to compute predictions
        self.predict_causal = False # predict_causal          # bool, default False
        self.predict_cross_sectional = False # predict_cross_sectional  # bool, default False
        self.causal_max_cost = 200_000 #causal_max_cost        # e.g. 200_000; lower it if you hit OOM
        self.save_hyperparameters(ignore=["model", "example_input_array"])

        self.class_counts = counts.tolist()
        self.loss_cfg = loss_cfg
        self.per_step = detect_per_step(model)

        if loss_cfg.use_balanced_weights and num_classes == 1:
            if loss_cfg.loss_name == "silent":
                self.criterion = SilentPositiveLoss(
                    pi=loss_cfg.pi,
                    learnable_pi=loss_cfg.learnable_pi,
                    pos_weight=binary_pos_weight(counts, loss_cfg.balancing_factor))
            else:
                self.criterion = ClassificationLoss(
                    num_classes, pos_weight=binary_pos_weight(counts, loss_cfg.balancing_factor))
        elif loss_cfg.use_balanced_weights:
            self.criterion = ClassificationLoss(
                num_classes, class_weights=inverse_frequency_weights(counts, loss_cfg.balancing_factor))
        else:
            self.criterion = ClassificationLoss(num_classes)
        self.criterion_unweighted = ClassificationLoss(num_classes)

        k = n_stat_classes(num_classes)
        self.train_metrics = build_score_metrics(k, "train/", include_pr_auc=not eval_cfg.drop_train_pr_auc)
        self.val_metrics = build_score_metrics(k, "val/")

        # cross-sectional mode: regroup each validation run's steps by subject
        self.subject_agg = None
        if eval_cfg.subject_level_metrics:
            if k != 2:
                raise ValueError("subject_level_metrics supports binary problems only")
            self.subject_agg = SubjectAggregator(eval_cfg.subject_agg)

        # prior diagnostics written to TensorBoard at every validation run (binary only)
        self.prior_monitor = None
        if eval_cfg.prior_monitor:
            if k != 2:
                raise ValueError("prior_monitor supports binary problems only")
            self.prior_monitor = PriorMonitor(
                self.class_counts,
                pos_weight=getattr(self.criterion, "pos_weight", None),
                class_weights=getattr(self.criterion, "weight", None),
                len_edges=eval_cfg.prior_len_edges,
                prefix_batches=eval_cfg.prior_prefix_batches)

    # ---- outputs -> loss inputs --------------------------------------------------------
    def _split_outputs(self, outputs, b: PDBatch):
        """-> (logits for the loss, targets for the loss, subject-level logits)."""
        if self.per_step:
            logits, subject_logits = outputs
            labels = b.labels[b.seq_ids]          # one label per token
        else:
            logits = subject_logits = outputs
            labels = b.labels
        targets = labels.float().unsqueeze(1) if self.num_classes == 1 else labels.long()
        return logits, targets, subject_logits

    def _score_logits(self, logits):
        """Model logits -> the logits metrics and predictions read (num_classes columns).
        Identity here; the risk module turns its per-interval logits into one risk logit."""
        return logits

    def _update_extra_metrics(self, b: PDBatch, logits, subject_logits, stage):
        """Hook for subclasses that log additional metrics; called every train/val step."""

    def _loss(self, criterion, logits, targets, b: PDBatch):
        if self.per_step:
            return criterion(logits, targets, b.seq_ids, b.size)
        return criterion(logits, targets)

    # ---- steps --------------------------------------------------------------------------
    def compute_loss_and_metrics(self, batch, stage):
        b = PDBatch.from_collate(batch)
        bsz = b.size
        outputs = self(*b.model_args(), **b.covariates())
        logits, targets, subject_logits = self._split_outputs(outputs, b)

        if stage == "train" and not self.guard_finite(logits, "outputs"):
            return None
        loss = self._loss(self.criterion, logits, targets, b)
        if stage == "train" and not self.guard_finite(loss, "loss"):
            return None

        labels = b.labels.long().view(-1)
        score_logits = self._score_logits(subject_logits)
        preds = logits_to_preds(score_logits, self.num_classes)
        self.update_class_stats(labels, preds, stage)

        on_step = stage == "train"
        self.log(f"{stage}/loss", loss, on_step=on_step, on_epoch=True, prog_bar=True, batch_size=bsz)
        self.log(f"{stage}/acc", (preds == labels).float().mean(),
                 on_step=on_step, on_epoch=True, prog_bar=True, batch_size=bsz)

        scores = self.train_metrics if stage == "train" else self.val_metrics
        scores.update(scores_for_metrics(score_logits, self.num_classes), labels)
        # In aligned mode the base class computes/resets train_metrics at each
        # window; if Lightning also owned it, it would reset it at epoch end
        # underneath us. Val is always Lightning's (reset per val run).
        if stage == "val" or self.train_window_stats is None:
            self.log_dict(scores, on_step=False, on_epoch=True, batch_size=bsz)
        if stage == "val" and self.subject_agg is not None:
            self.subject_agg.update(b.subject_ids, scores_for_metrics(score_logits, self.num_classes), labels)
        self._update_extra_metrics(b, logits, subject_logits, stage)
        if self.prior_monitor is not None:
            self._update_prior_monitor(b, score_logits, labels, stage)

        if stage == "train":
            self.train_samples_seen += bsz
            return loss

        self.log("val/loss_unweighted", self._loss(self.criterion_unweighted, logits, targets, b),
                 on_epoch=True, batch_size=bsz)
        return None
    
    # ---- prior monitor ------------------------------------------------------------------
    def _update_prior_monitor(self, b: PDBatch, score_logits, labels, stage):
        z = binary_logit(score_logits)
        if z is None:
            return
        self.prior_monitor.update(stage, z, labels, b.lengths,
                                  last_slots(b.seq_ids, b.slot_ids, b.size))

    @torch.no_grad()
    def _update_prior_prefixes(self, batch):
        """Causal-prefix logits of one validation batch (CNN once, head per prefix)."""
        mon = self.prior_monitor
        if not callable(getattr(self.model, "forward_prefixes", None)):
            mon.warn_once("no_prefixes", "prior_monitor: the model has no forward_prefixes; "
                                         "prior_by_prefix is not logged")
            return
        b = PDBatch.from_collate(batch)
        if bool((b.lengths <= 1).all()):
            return                                    # one-step sequences: prefix = the step
        out = self.model.forward_prefixes(*b.model_args(), max_cost=self.causal_max_cost,
                                          **b.covariates())
        z = binary_logit(self._score_logits(out))
        if z is None:
            return
        mon.update_prefix(z, b.labels.long().view(-1)[b.seq_ids],
                          prefix_lengths(b.seq_ids, b.slot_ids))

    def _head_bias(self):
        bias = getattr(getattr(getattr(self.model, "classifier", None), "head", None), "bias", None)
        if bias is None:
            return None
        bias = bias.detach().float().view(-1)
        if bias.numel() == 1:
            return float(bias[0])
        return float(bias[1] - bias[0]) if bias.numel() == 2 else None

    def validation_step(self, batch, batch_idx):
        super().validation_step(batch, batch_idx)
        mon = self.prior_monitor
        if mon is not None and batch_idx < mon.prefix_batches and not self.trainer.sanity_checking:
            self._update_prior_prefixes(batch)

    def _supports_subsets(self):
        return (callable(getattr(self.model, 'forward_subsets', None))
                and getattr(self.model.classifier, 'modality_aware', False))

    def _pack(self, outputs, b, present=None, tok_present=None, causal=False):
        
        token_logits, subject_logits = outputs if (self.per_step or causal) else (None, outputs)
        if token_logits is None and self.predict_cross_sectional:
            if not bool((b.lengths == 1).all()):
                raise ValueError("predict_cross_sectional needs one-step sequences "
                                "(load the data with exp_params['cross_sectional_train'] = True)")
            token_logits = subject_logits
            if tok_present is None:
                tok_present = present

        probs, preds = probs_and_preds(self._score_logits(subject_logits), self.num_classes)
        out = {"probs": probs.detach().cpu(),
               "preds": preds.detach().cpu(),
               "labels": b.labels.detach().cpu().flatten(),
               "subject_ids": b.subject_ids}
        if present is not None:
            out["present"] = present.detach().cpu()
        if token_logits is not None:
            tok_probs, tok_preds = probs_and_preds(self._score_logits(token_logits), self.num_classes)
            out.update(tok_probs=tok_probs.detach().cpu(),
                       tok_preds=tok_preds.detach().cpu(),
                       tok_seq_ids=b.seq_ids.detach().cpu(),
                       tok_slot_ids=b.slot_ids.detach().cpu())
            if tok_present is not None:
                out["tok_present"] = tok_present.detach().cpu()
        return out

    @staticmethod
    def _last_token(seq_ids, slot_ids, B):
        """Index of each subject's last token (max slot; ties -> later index, matching the
        stable sort in forward_prefixes). Its prefix is the whole sequence."""
        N = seq_ids.numel()
        score = slot_ids.long() * N + torch.arange(N, device=seq_ids.device)
        best = torch.full((B,), -1, dtype=torch.long, device=seq_ids.device)
        best = best.scatter_reduce(0, seq_ids.long(), score, 'amax', include_self=True)
        return best % N

    def _predict_causal(self, b):
        if not callable(getattr(self.model, 'forward_prefixes_subsets', None)):
            raise ValueError('predict_causal needs a model with forward_prefixes_subsets')
        args = b.model_args()                     # (frames, seq_ids, slot_ids, lengths)
        seq_ids, slot_ids, lengths = args[1], args[2], args[3]
        subsets = self.predict_subsets or [None]
        outs, present, prefix_present = self.model.forward_prefixes_subsets(
            *args, subsets=subsets, max_cost=self.causal_max_cost, **b.covariates())
        last = self._last_token(seq_ids, slot_ids, lengths.size(0))
        packed = {name: self._pack((tok, tok[last]), b, present[name],
                                   prefix_present[name], causal=True)
                  for name, tok in outs.items()}
        return packed if self.predict_subsets else packed['all']

    def predict_step(self, batch, batch_idx):
        b = PDBatch.from_collate(batch)
        if self.predict_subsets and not self._supports_subsets():
            raise ValueError('predict_subsets needs a model with forward_subsets and view_groups')
        if self.predict_causal:
            return self._predict_causal(b)
        if not self.predict_subsets:
            return self._pack(self(*b.model_args(), **b.covariates()), b)
        outs, present, tok_present = self.model.forward_subsets(
            *b.model_args(), subsets=self.predict_subsets,
            return_token_present=True, **b.covariates())
        return {name: self._pack(o, b, present[name], tok_present[name])
                for name, o in outs.items()}

    # ---- base-class hooks ----------------------------------------------------------------
    def train_score_metrics(self):
        return self.train_metrics

    def on_val_class_stats(self, payload):
        # "val/balanced_acc" is the old name of the same number; kept so existing
        # ModelCheckpoint / EarlyStopping monitors keep working.
        if "val/balanced_accuracy" in payload:
            self.log("val/balanced_acc", payload["val/balanced_accuracy"], prog_bar=True)

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        if self.prior_monitor is not None:
            if self.trainer.sanity_checking:
                self.prior_monitor.reset_val()
            elif self.trainer.is_global_zero:
                self.prior_monitor.write(self.logger, self.trainer.global_step, self._head_bias())
        if self.subject_agg is None:
            return
        if self.trainer.sanity_checking:
            self.subject_agg.reset()
            return
        probs, labels, steps = self.subject_agg.compute()   # collective: every rank calls it
        self.subject_agg.reset()
        if labels.numel() == 0:
            return
        preds = (probs > 0.5).long()
        n = torch.bincount(labels, minlength=2).tolist()
        correct = torch.bincount(labels[preds == labels], minlength=2).tolist()
        # per-class recall, subject counts and balanced accuracy, as for the step level
        payload, _, _ = class_stats_payload(n, correct, "val_subject")
        if min(n) > 0:
            payload["val_subject/pr_auc"] = binary_average_precision(probs, labels).item()
        payload["val_subject/mean_steps"] = steps.mean().item()
        # identical on every rank after compute(), so no sync is needed
        for name, v in payload.items():
            self.log(name, v, prog_bar=(name == "val_subject/balanced_accuracy"))

    def describe(self):
        counts = ", ".join(f"Class {i}: {int(c)}" for i, c in enumerate(self.class_counts))
        c = self.criterion
        weights = c.pos_weight if c.binary else c.weight
        return [f"Samples per class -> {counts}",
                f"Balancing factor: {self.loss_cfg.balancing_factor}",
                f"Balanced data: {self.loss_cfg.balanced_data}, "
                f"use balanced weights: {self.loss_cfg.use_balanced_weights}",
                f"Loss weights ({'pos_weight' if c.binary else 'class weights'}): "
                f"{None if weights is None else weights.tolist()}"]
