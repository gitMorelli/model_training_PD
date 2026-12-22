"""Configuration dataclasses.

They are frozen so they can be used as default arguments safely, and they are
plain data so `save_hyperparameters` can store them in checkpoints.

`DataShape` and `EvalConfig` are read both by the LightningModule and by
`trainer_factory`, which is what keeps the Trainer arguments and the module's
own assumptions from drifting apart.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union


@dataclass(frozen=True)
class DataShape:
    """How much data one epoch contains and how it is batched.

    `total_units` counts whatever the loader batches: subjects for the flat
    loader, groups for the grouped loader.
    """
    total_units: int
    batch_size: int = 32
    world_size: int = 1
    accumulate_grad_batches: int = 1
    num_epochs: int = 10
    # True when the train dataloader has no __len__. Lightning then cannot
    # resolve a fractional val_check_interval or estimate the number of steps,
    # so both are derived from `total_units` instead. True is the safe default:
    # the derived values are also valid for a sized loader.
    iterable_train_dataset: bool = True

    @property
    def batches_per_epoch(self) -> int:
        return math.ceil(self.total_units / (self.batch_size * self.world_size))

    @property
    def steps_per_epoch(self) -> int:
        """Optimizer steps per epoch."""
        return math.ceil(self.batches_per_epoch / self.accumulate_grad_batches)

    @property
    def total_steps(self) -> int:
        return self.num_epochs * self.steps_per_epoch


@dataclass(frozen=True)
class OptimGroup:
    """Explicit optimizer group: every trainable parameter whose lower-cased
    name contains one of `names` gets learning rate `lr`. First match wins."""
    names: Sequence[str]
    lr: float
    lr_name: str


@dataclass(frozen=True)
class OptimConfig:
    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 1e-4
    # Parameter-to-group strategy, checked in this order:
    #   groups non-empty -> explicit groups (unmatched trainable params are an error)
    #   lora_tuning      -> timm layer-wise lr decay on the PEFT encoder + head
    #   otherwise        -> names containing any of `head_keys` are the head
    groups: Sequence[OptimGroup] = ()
    lora_tuning: bool = False
    lora_lr_decay: float = 0.75
    head_keys: Sequence[str] = ("classifier",)


@dataclass(frozen=True)
class SchedulerConfig:
    kind: str = "cosine"              # "cosine" | "two_stage" | "none"
    warmup_fraction: float = 0.1
    eta_min: float = 1e-6
    # two_stage only: train the groups named in `stage1_lr_names` for the first
    # `stage1_fraction` of steps, then everything.
    stage1_fraction: float = 0.2
    stage1_lr_names: Sequence[str] = ("lr_head",)

    def __post_init__(self):
        if self.kind not in ("cosine", "two_stage", "none"):
            raise ValueError(f"unknown scheduler kind {self.kind!r}; "
                             "expected 'cosine', 'two_stage' or 'none'")


@dataclass(frozen=True)
class RiskConfig:
    """Discrete-time hazard model (see losses/risk.py).

    interval_cuts: interval edges in years before diagnosis, e.g. (2, 5, 10, 20)
        -> intervals [0,2), [2,5), [5,10), [10,20), [20,inf); the head has
        len(interval_cuts) + 1 outputs.
    horizon: years; the score used by the val/ metrics, val_subject/ metrics and
        predictions is the risk of diagnosis within this many years. Must be a cut.
    eval_horizons: horizons (each a cut) for the val_h{H}/ metrics, whose labels use
        the time to diagnosis. Empty -> just `horizon`.
    """
    interval_cuts: Sequence[float] = ()
    horizon: float = 10.0
    eval_horizons: Sequence[float] = ()

    def __post_init__(self):
        from .losses.risk import horizon_index, validate_cuts
        cuts = tuple(validate_cuts(self.interval_cuts))
        object.__setattr__(self, "interval_cuts", cuts)
        horizons = tuple(float(h) for h in (self.eval_horizons or (self.horizon,)))
        object.__setattr__(self, "eval_horizons", horizons)
        for h in (self.horizon,) + horizons:
            horizon_index(cuts, h)          # raises if h is not a cut

    @property
    def num_intervals(self) -> int:
        return len(self.interval_cuts) + 1


@dataclass(frozen=True)
class LossConfig:
    loss_name: str = "standard"  # standard | silent
    use_balanced_weights: bool = True
    # 0.0 -> no balancing, 1.0 -> full inverse-frequency balancing
    balancing_factor: float = 1.0
    # informational only (whether the sampler already balances the data)
    balanced_data: bool = False

    #for silent loss
    pi: float = 0.1
    learnable_pi: bool = False

    # Per-step (causal) models only: label each step by its distance from diagnosis instead of
    # copying the subject's label to every step. A case's step is 1 when it is at most
    # `step_label_window` years before diagnosis (or after it), 0 when further; controls' steps are
    # always 0. Each step's time is the first risk column (exp_params['risk_columns'], risk_dt_dateq*).
    step_label_window: Optional[float] = None
    # case steps with window < time <= window + band are left out of the loss (fuzzy boundary)
    step_label_ignore_band: float = 0.0
    # overrides pos_weight when the window labels are on (the subject counts no longer give the
    # share of positive steps); None keeps the pos_weight from the class counts
    step_label_pos_weight: Optional[float] = None

    # Per-step (causal) models only: weight each step's loss by how long its prediction stays the
    # current one (losses/step_weights.py): 'interval' -> the age gap to the next questionnaire,
    # within the last `step_weight_max_years` of the sequence, the last step counting
    # `step_weight_last_gap` years; normalised within each subject. None -> equal weights.
    # The age per step is column `step_weight_age_column` of risk_properties (set by train_PD_model).
    step_time_weighting: Optional[str] = None
    step_weight_max_years: Optional[float] = 10.0
    step_weight_last_gap: float = 2.0
    step_weight_age_column: int = 0


@dataclass(frozen=True)
class EvalConfig:
    """When validation runs and how train metrics are reported against it.

    `val_check_interval` is a Trainer argument; build the Trainer with
    `trainer_factory.trainer_kwargs(...)` so it uses this same value.
      None  -> validate at epoch end
      float -> fraction of an epoch, in (0, 1]
      int   -> every N dataloader batches (not optimizer steps)

    `align_train_metrics_to_val` emits a windowed train metric at every
    validation point ("train_window/..."), so train and val curves share an
    x-axis. It only has an effect when validation runs mid-epoch.
    """
    val_check_interval: Optional[Union[float, int]] = None
    align_train_metrics_to_val: bool = False
    min_window_steps: int = 50        # don't emit a window shorter than this many optimizer steps
    # AveragePrecision keeps every score in memory; skip it on train by default.
    # With windowing on, the buffer is much smaller, so False is often affordable.
    drop_train_pr_auc: bool = True
    # Cross-sectional mode: each batch row is one step, so also log "val_subject/..."
    # metrics after grouping a validation run's steps by subject (binary only).
    subject_level_metrics: bool = False
    subject_agg: str = "mean_logit"   # one of metrics.AGGREGATIONS
    # Prior diagnostics (metrics/prior.py), written to TensorBoard at every validation run:
    # where the outputs sit vs the training prior and the val prevalence, and how the mean
    # probability per class depends on sequence / prefix length. Binary problems only.
    prior_monitor: bool = False
    prior_prefix_batches: int = 10                   # val batches that also get forward_prefixes
    prior_len_edges: Sequence[int] = (1, 3, 6, 9)    # buckets 1-2, 3-5, 6-8, 9+
    # val_at{X}/pr_auc, val_at{X}/roc_auc and their means (metrics/at_horizon.py): the prediction
    # at each subject's last questionnaire more than X years before the index date. The raw
    # case_dt rides as the last column of risk_properties, after `at_n_risk_columns` risk columns.
    at_horizons: Sequence[float] = ()
    at_n_risk_columns: int = 0

    @property
    def aligned(self) -> bool:
        return self.align_train_metrics_to_val and self.val_check_interval is not None
