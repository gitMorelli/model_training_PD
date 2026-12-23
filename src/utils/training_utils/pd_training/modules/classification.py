"""Flat regime: per-subject classification with BCE (1 logit) or CE (>= 2 logits)."""
from __future__ import annotations

import inspect
from typing import Optional, Sequence

import torch
import torch.nn as nn
from torchmetrics import MetricCollection
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision
from torchmetrics.functional.classification import binary_average_precision

from ..batch import PDBatch
from ..config import DataShape, EvalConfig, LossConfig, OptimConfig, SchedulerConfig
from ..losses import (ClassificationLoss,SilentPositiveLoss, binary_pos_weight, inverse_frequency_weights,
                      n_stat_classes, validate_class_counts)
from ..metrics import (SubjectAggregator, build_score_metrics, class_stats_payload, logits_to_preds,
                       probs_and_preds, scores_for_metrics)
from ..losses.step_weights import STEP_WEIGHT_MODES, interval_step_weights
from ..metrics.prior import PriorMonitor, binary_logit, last_slots, prefix_lengths
from ..metrics.at_horizon import AtHorizonScore, horizon_tag, last_step_before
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

        # per-step window labels (see LossConfig.step_label_window)
        self.step_label_window = loss_cfg.step_label_window
        self.step_label_ignore_band = float(loss_cfg.step_label_ignore_band or 0.0)
        self._step_pos_sum, self._step_pos_n = 0.0, 0     # subject-weighted share of positive steps (train)
        if self.step_label_window is not None:
            if not self.per_step:
                raise ValueError("step_label_window needs a per-step (causal) model, e.g. causal_gru")
            if num_classes != 1:
                raise ValueError("step_label_window needs num_classes: 1 (single-logit head)")
            if self.step_label_ignore_band < 0:
                raise ValueError("step_label_ignore_band must be >= 0")
            if loss_cfg.step_label_pos_weight is not None:
                if loss_cfg.loss_name != "standard":
                    raise ValueError("step_label_pos_weight is only supported with loss_name: standard")
                self.criterion = ClassificationLoss(
                    num_classes, pos_weight=torch.tensor([float(loss_cfg.step_label_pos_weight)]))
            self.val_step_metrics = MetricCollection(
                {"roc_auc": BinaryAUROC(), "pr_auc": BinaryAveragePrecision()}, prefix="val_step/")
        elif loss_cfg.step_label_pos_weight is not None:
            raise ValueError("step_label_pos_weight is only used with step_label_window")

        # per-step loss weights by the age gap to the next questionnaire (losses/step_weights.py)
        self.step_time_weighting = loss_cfg.step_time_weighting
        if self.step_time_weighting is not None:
            if self.step_time_weighting not in STEP_WEIGHT_MODES:
                raise ValueError(f"step_time_weighting must be one of {STEP_WEIGHT_MODES} or null, "
                                 f"got {self.step_time_weighting!r}")
            if not self.per_step:
                raise ValueError("step_time_weighting needs a per-step (causal) model, e.g. causal_gru")
            if float(loss_cfg.step_weight_last_gap) < 0:
                raise ValueError("step_weight_last_gap must be >= 0")
            if loss_cfg.step_weight_max_years is not None and float(loss_cfg.step_weight_max_years) <= 0:
                raise ValueError("step_weight_max_years must be > 0 (or null for no window)")

        k = n_stat_classes(num_classes)
        self.train_metrics = build_score_metrics(k, "train/", include_pr_auc=not eval_cfg.drop_train_pr_auc)
        self.val_metrics = build_score_metrics(k, "val/")

        # cross-sectional mode: regroup each validation run's steps by subject
        self.subject_agg = None
        if eval_cfg.subject_level_metrics:
            if k != 2:
                raise ValueError("subject_level_metrics supports binary problems only")
            self.subject_agg = SubjectAggregator(eval_cfg.subject_agg)

        # the mask of the missing (imputed) views goes to every model that has an argument for it
        params = inspect.signature(self.model.forward).parameters
        self._takes_view_mask = "view_mask" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())
        if not self._takes_view_mask:
            print(f"[WARNING] {type(self.model).__name__} has no view_mask argument: missing views are read as "
                  f"blank images", flush=True)

        # val_at{X} metrics: prediction at the last questionnaire more than X years before diagnosis
        self.at_horizons = tuple(float(x) for x in (eval_cfg.at_horizons or ()))
        self.at_n_risk_columns = int(eval_cfg.at_n_risk_columns or 0)
        self._at_warned = False
        if self.at_horizons:
            if k != 2:
                raise ValueError("val_at_horizons supports binary problems only")
            n = len(self.at_horizons)
            at = {}
            for i, x in enumerate(self.at_horizons):
                tag = horizon_tag(x).replace(".", "p")
                at[f"pr_{tag}"] = AtHorizonScore(n, "pr", which=i)
                at[f"roc_{tag}"] = AtHorizonScore(n, "roc", which=i)
            at["pr_mean"] = AtHorizonScore(n, "pr")
            at["roc_mean"] = AtHorizonScore(n, "roc")
            self.at_metrics = nn.ModuleDict(at)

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
        """-> (logits for the loss, targets for the loss, subject-level logits).

        With step_label_window the targets are (labels (N, 1), keep (N,) bool)."""
        if self.per_step:
            logits, subject_logits = outputs
            if self.step_label_window is not None:
                labels, keep = self._window_step_labels(b)
                return logits, (labels.unsqueeze(1), keep), subject_logits
            labels = b.labels[b.seq_ids]          # one label per token
        else:
            logits = subject_logits = outputs
            labels = b.labels
        targets = labels.float().unsqueeze(1) if self.num_classes == 1 else labels.long()
        return logits, targets, subject_logits

    # ---- per-step window labels ------------------------------------------------------------
    def _step_times_for_labels(self, b: PDBatch) -> torch.Tensor:
        rp = b.risk_properties
        if rp is None or rp.ndim != 2 or rp.shape[1] < 1 or rp.shape[0] != b.seq_ids.numel():
            raise ValueError("step_label_window needs each step's time to diagnosis in the batch: set "
                             "exp_params['risk_columns'] = ['risk_dt_dateq*']")
        return rp[:, 0].float()

    def _window_step_labels(self, b: PDBatch):
        """Loss labels per step -> (labels (N,) float, keep (N,) bool).

        case step, time <= X:                 1 (diagnosed within X years; post-diagnosis steps too)
        case step, time > X + band:           0
        case step in the band, or no time:    left out of the loss
        control step:                         0"""
        time = self._step_times_for_labels(b)
        case = b.labels.view(-1)[b.seq_ids] > 0.5
        x, band = float(self.step_label_window), self.step_label_ignore_band
        pos = case & (time <= x)
        neg_case = case & (time > x + band)
        keep = ~case | pos | neg_case                   # NaN times fail both comparisons -> left out
        return pos.float(), keep

    def _window_metric_step_labels(self, b: PDBatch) -> torch.Tensor:
        """Labels per step for metrics (no band): 1 for a case step within X years of diagnosis;
        a case step with no time keeps the subject's label."""
        time = self._step_times_for_labels(b)
        case = b.labels.view(-1)[b.seq_ids] > 0.5
        within = torch.where(torch.isnan(time), torch.ones_like(case), time <= float(self.step_label_window))
        return (case & within).long()

    def _metric_labels(self, b: PDBatch) -> torch.Tensor:
        """Subject labels for the val/ and train/ metrics: the subject's label, or with
        step_label_window the window label of its last step (the step subject_logits come from)."""
        if self.step_label_window is None:
            return b.labels.long().view(-1)
        last = self._last_token(b.seq_ids, b.slot_ids, b.size)
        return self._window_metric_step_labels(b)[last]

    def _track_step_pos_share(self, b: PDBatch, targets, stage):
        """Subject-weighted share of positive steps among the kept ones (what the loss balances;
        with step_time_weighting each step counts its loss weight)."""
        labels, keep = targets
        lab = labels.view(-1)[keep]
        sid = b.seq_ids[keep]
        if lab.numel() == 0:
            return
        w = self._step_weights(b)
        if w is None:
            w = torch.ones_like(lab.float())
        else:
            w = w[keep].float()
            w_sum = torch.zeros(b.size, device=w.device).scatter_add_(0, sid, w)
            w = torch.where(w_sum[sid] > 0, w, torch.ones_like(w))   # all-zero subject: equal weights
        n_tok = torch.zeros(b.size, device=lab.device).scatter_add_(0, sid, w)
        n_pos = torch.zeros(b.size, device=lab.device).scatter_add_(0, sid, w * lab.float())
        has = n_tok > 0
        share = (n_pos[has] / n_tok[has])
        if stage == "train":
            self._step_pos_sum += float(share.sum())
            self._step_pos_n += int(has.sum())
            self.log("train/step_pos_share", share.mean(), on_step=False, on_epoch=True, batch_size=b.size)
        else:
            self.log("val/step_pos_share", share.mean(), on_step=False, on_epoch=True, batch_size=b.size)

    def step_label_effective_prior(self) -> Optional[float]:
        """Prior the per-step window loss is calibrated to: w*s / (w*s + 1 - s), with s the
        subject-weighted share of positive steps seen in training and w the pos_weight."""
        if self.step_label_window is None or self._step_pos_n == 0:
            return None
        s = self._step_pos_sum / self._step_pos_n
        pw = getattr(self.criterion, "pos_weight", None)
        w = float(pw.reshape(-1)[0]) if pw is not None else 1.0
        den = w * s + (1.0 - s)
        return w * s / den if den > 0 else None

    def _score_logits(self, logits):
        """Model logits -> the logits metrics and predictions read (num_classes columns).
        Identity here; the risk module turns its per-interval logits into one risk logit."""
        return logits

    def _update_extra_metrics(self, b: PDBatch, logits, subject_logits, stage):
        """Hook for subclasses that log additional metrics; called every train/val step."""

    def _step_weights(self, b: PDBatch) -> Optional[torch.Tensor]:
        """(N,) per-step loss weights with step_time_weighting, else None."""
        if self.step_time_weighting is None:
            return None
        rp = b.risk_properties
        col = int(self.loss_cfg.step_weight_age_column)
        if rp is None or rp.ndim != 2 or rp.shape[0] != b.seq_ids.numel() or rp.shape[1] <= col:
            raise ValueError("step_time_weighting needs each step's age in the batch (column "
                             f"{col} of risk_properties, got {None if rp is None else tuple(rp.shape)}): "
                             "set exp_params['step_time_weighting'] so the loader adds age_q*")
        return interval_step_weights(rp[:, col], b.seq_ids, b.slot_ids, b.size,
                                     max_years=self.loss_cfg.step_weight_max_years,
                                     last_gap=float(self.loss_cfg.step_weight_last_gap))

    def _loss(self, criterion, logits, targets, b: PDBatch):
        w = self._step_weights(b) if self.per_step else None
        if self.per_step and self.step_label_window is not None:
            labels, keep = targets
            if not bool(keep.any()):
                return logits.sum() * 0.0               # keeps the graph; nothing to learn from this batch
            return criterion(logits[keep], labels[keep], b.seq_ids[keep], b.size,
                             weights=None if w is None else w[keep])
        if self.per_step:
            return criterion(logits, targets, b.seq_ids, b.size, weights=w)
        return criterion(logits, targets)

    # ---- steps --------------------------------------------------------------------------
    def _covariates(self, b: PDBatch) -> dict:
        """b.covariates(), without the view mask for the models that cannot use it."""
        cov = b.covariates()
        if "view_mask" in cov and not self._takes_view_mask:
            del cov["view_mask"]
        return cov

    def compute_loss_and_metrics(self, batch, stage):
        b = PDBatch.from_collate(batch)
        bsz = b.size
        outputs = self(*b.model_args(), **self._covariates(b))
        logits, targets, subject_logits = self._split_outputs(outputs, b)

        if stage == "train" and not self.guard_finite(logits, "outputs"):
            return None
        loss = self._loss(self.criterion, logits, targets, b)
        if stage == "train" and not self.guard_finite(loss, "loss"):
            return None

        labels = self._metric_labels(b)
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
        if self.step_label_window is not None:
            self._track_step_pos_share(b, targets, stage)
            if stage == "val":
                tok_labels = self._window_metric_step_labels(b)
                self.val_step_metrics.update(torch.sigmoid(logits.float().view(-1)), tok_labels)
                self.log_dict(self.val_step_metrics, on_step=False, on_epoch=True, batch_size=bsz)
        if self.prior_monitor is not None:
            self._update_prior_monitor(b, score_logits, labels, stage)
        if stage == "val" and self.at_horizons:
            self._update_at_metrics(b, logits, bsz)

        if stage == "train":
            self.train_samples_seen += bsz
            return loss

        self.log("val/loss_unweighted", self._loss(self.criterion_unweighted, logits, targets, b),
                 on_epoch=True, batch_size=bsz)
        return None
    
    # ---- val_at{X} metrics ---------------------------------------------------------------
    def _at_times(self, b: PDBatch):
        """Raw case_dt per step (last column of risk_properties), or None with a one-time warning."""
        rp = b.risk_properties
        expected = self.at_n_risk_columns + 1
        if rp is None or rp.ndim != 2 or rp.shape[0] != b.seq_ids.numel() or rp.shape[1] != expected:
            if not self._at_warned:
                self._at_warned = True
                shape = None if rp is None else tuple(rp.shape)
                print(f"[WARNING] val_at metrics: the batch has no case_dt column (risk_properties {shape}, "
                      f"expected {expected} columns); set val_at_horizons in exp_params so the loader adds it",
                      flush=True)
            return None
        return rp[:, -1].float()

    def _image_features(self, b: PDBatch):
        """(features (N, k, d), view mask) from ModularModel's backbone, so that each val_at horizon
        reruns only the sequence head; None for other models (whole forward per horizon)."""
        net = self.model
        if not (hasattr(net, "_features") and hasattr(getattr(net, "classifier", None), "build_view_mask")):
            return None
        N, k = b.frames.shape[:2]
        mask = net.classifier.build_view_mask(b.view_mask, net.classifier.modalities, N, k, b.frames.device)
        return net._features(b.frames, mask).view(N, k, -1), mask

    @torch.no_grad()
    def _prefix_subject_logits(self, b: PDBatch, keep: torch.Tensor, feats=None):
        """Subject logits of the batch truncated to the kept steps (one row per subject with a kept
        step, in subject order) -> (logits, subject indices). For models that read whole sequences."""
        subj = torch.unique(b.seq_ids[keep])
        remap = torch.full((b.size,), -1, dtype=torch.long, device=b.seq_ids.device)
        remap[subj] = torch.arange(subj.numel(), device=b.seq_ids.device)
        seq = remap[b.seq_ids[keep]]
        lengths = torch.bincount(seq, minlength=subj.numel())
        cov = {}
        for name, val in self._covariates(b).items():
            if val is None:
                cov[name] = None
            elif name == "global_properties":
                cov[name] = val[subj]
            else:                                   # per-step: local_properties, view_mask
                cov[name] = val[keep]
        if feats is not None:                       # backbone already run on the whole batch
            f, mask = feats
            f = f[keep]
            cov["view_mask"] = None if mask is None else mask[keep]
            out = self.model.classifier(f.flatten(0, 1), f.shape[0], f.shape[1], seq, b.slot_ids[keep],
                                        lengths, **cov)
        else:
            out = self(b.frames[keep], seq, b.slot_ids[keep], lengths, **cov)
        if isinstance(out, tuple):                  # per-step models: (token logits, subject logits)
            out = out[1]
        return out, subj


    def _update_at_metrics(self, b: PDBatch, logits, bsz):
        times = self._at_times(b)
        if times is None:
            return
        labels = b.labels.long().view(-1)
        rows_s, rows_y, rows_h = [], [], []
        feats = None
        for i, x in enumerate(self.at_horizons):
            idx = last_step_before(times, b.seq_ids, b.size, -x)
            has = idx >= 0
            if not bool(has.any()):
                continue
            if self.per_step:
                z = binary_logit(self._score_logits(logits[idx[has]]))      # causal: the step's own output
                subj = torch.nonzero(has, as_tuple=True)[0]
            else:
                # prefix ending at that step = the subject's steps up to its slot (same history the
                # causal model and forward_prefixes see, including steps with a missing date)
                cut_slot = torch.full((b.size,), -1, dtype=b.slot_ids.dtype, device=b.slot_ids.device)
                cut_slot[has] = b.slot_ids[idx[has]]
                keep = has[b.seq_ids] & (b.slot_ids <= cut_slot[b.seq_ids])
                if feats is None:
                    feats = self._image_features(b) or False
                sub_logits, subj = self._prefix_subject_logits(b, keep, feats or None)
                z = binary_logit(self._score_logits(sub_logits))
            if z is None:
                return
            rows_s.append(torch.sigmoid(z.float()))
            rows_y.append(labels[subj])
            rows_h.append(torch.full_like(rows_y[-1], i))
        if not rows_s:
            return
        s, y, h = torch.cat(rows_s), torch.cat(rows_y), torch.cat(rows_h)
        for key, metric in self.at_metrics.items():
            metric.update(s, y, h)
        for i, x in enumerate(self.at_horizons):
            tag = horizon_tag(x)
            key = tag.replace(".", "p")
            self.log(f"val_at{tag}/pr_auc", self.at_metrics[f"pr_{key}"], on_step=False, on_epoch=True, batch_size=bsz)
            self.log(f"val_at{tag}/roc_auc", self.at_metrics[f"roc_{key}"], on_step=False, on_epoch=True, batch_size=bsz)
        self.log("val_at/pr_auc_mean", self.at_metrics["pr_mean"], on_step=False, on_epoch=True, batch_size=bsz)
        self.log("val_at/roc_auc_mean", self.at_metrics["roc_mean"], on_step=False, on_epoch=True, batch_size=bsz)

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
                                          **self._covariates(b))
        z = binary_logit(self._score_logits(out))
        if z is None:
            return
        tok_labels = (self._window_metric_step_labels(b) if self.step_label_window is not None
                      else b.labels.long().view(-1)[b.seq_ids])
        mon.update_prefix(z, tok_labels, prefix_lengths(b.seq_ids, b.slot_ids))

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
            *args, subsets=subsets, max_cost=self.causal_max_cost, **self._covariates(b))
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
            return self._pack(self(*b.model_args(), **self._covariates(b)), b)
        outs, present, tok_present = self.model.forward_subsets(
            *b.model_args(), subsets=self.predict_subsets,
            return_token_present=True, **self._covariates(b))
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
            pi = self.step_label_effective_prior()
            if pi is not None:
                self.prior_monitor.set_train_prior(pi)   # window labels: the prior the loss targets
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
                f"{None if weights is None else weights.tolist()}"] + (
               [f"Step time weighting: {self.step_time_weighting} (age gap to the next questionnaire, "
                f"last {self.loss_cfg.step_weight_max_years} years, last step "
                f"{self.loss_cfg.step_weight_last_gap} years)"] if self.step_time_weighting else [])
