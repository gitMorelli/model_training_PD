import math

import lightning as L
import torch


SMOOTH_SUFFIX = "_smooth"


def split_smoothed_metric(name):
    """'val/pr_auc_smooth' -> ('val/pr_auc', True); 'val/pr_auc' -> ('val/pr_auc', False)."""
    if name.endswith(SMOOTH_SUFFIX):
        return name[:-len(SMOOTH_SUFFIX)], True
    return name, False


class SmoothedMetric(L.Callback):
    """Running mean of a validation metric over the last `window` validation checks.

    The mean is published as `<metric>_smooth`, so ModelCheckpoint / EarlyStopping can
    monitor it instead of the noisy raw value (e.g. stopping_metric: val/pr_auc_smooth).

    It is computed in on_validation_end, where every validation metric is final, including
    the ones the module logs in its own on_validation_epoch_end (e.g. val_subject/*). It is
    written straight into trainer.callback_metrics, which is what ModelCheckpoint and
    EarlyStopping read in the same hook, so this callback must come BEFORE EarlyStopping in
    the callbacks list (Lightning already moves ModelCheckpoint to the end).

    Under DDP the raw metric is already synced, so every rank computes the same mean.
    NaN values (e.g. a degenerate PR-AUC) are skipped.
    """

    def __init__(self, metric="val/pr_auc", window=3):
        super().__init__()
        if int(window) < 1:
            raise ValueError(f"smoothing window must be >= 1, got {window}")
        self.metric = metric
        self.window = int(window)
        self.name = metric + SMOOTH_SUFFIX
        self.history = []

    @property
    def state_key(self):
        return f"SmoothedMetric[{self.metric},{self.window}]"

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        value = trainer.callback_metrics.get(self.metric)
        if value is None:
            return
        value = float(value)
        if math.isnan(value):
            return
        self.history = (self.history + [value])[-self.window:]
        smooth = sum(self.history) / len(self.history)
        trainer.callback_metrics[self.name] = torch.tensor(smooth)
        if trainer.logger is not None and trainer.is_global_zero:
            trainer.logger.log_metrics({self.name: smooth}, step=trainer.global_step)

    def state_dict(self):
        return {"history": list(self.history)}

    def load_state_dict(self, state_dict):
        self.history = list(state_dict.get("history", []))[-self.window:]
