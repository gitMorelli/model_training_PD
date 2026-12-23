"""Validation metrics at fixed distances before diagnosis ("val_at{X}/...").

For each validation subject, the prediction made at its LAST questionnaire with
case_dt < -X (more than X years before the case's diagnosis date, the index date of
its matched set) is scored against the subject's label (ever diagnosed). That is the
rule post_hoc_analysis uses for its horizons (select_data_n_years_before_diagnosis +
last_row_per_subject), so val_at3/pr_auc is the training-time counterpart of the
summary row at horizon -3.

Logged at every validation run (EvalConfig.at_horizons, e.g. (1, 3, 5)):
    val_at{X}/pr_auc, val_at{X}/roc_auc     one pair per X
    val_at/pr_auc_mean, val_at/roc_auc_mean the mean over the X values that can be scored

Unlike the metrics computed at the end of each validation sequence, these do not depend
on censor_time, and a model whose score only follows time (later -> higher) gains little:
cases and their controls are compared at the same distance from the index date.

Subjects with no questionnaire before -X are left out at that X, so each X has its own
subjects and chance level (its prevalence). A horizon with a single class is skipped in
the mean; if no horizon can be scored, the value is NaN.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
from torchmetrics import Metric
from torchmetrics.functional.classification import binary_auroc, binary_average_precision
from torchmetrics.utilities import dim_zero_cat

AT_TIME_COLUMN = "case_dt_dateq"      # raw per-questionnaire case_dt, appended to risk_properties


def horizon_tag(x: float) -> str:
    return f"{float(x):g}"


def at_metric_names(horizons: Sequence[float]):
    names = []
    for x in horizons:
        names += [f"val_at{horizon_tag(x)}/pr_auc", f"val_at{horizon_tag(x)}/roc_auc"]
    return names + ["val_at/pr_auc_mean", "val_at/roc_auc_mean"]


def last_step_before(times: torch.Tensor, seq_ids: torch.Tensor, n_subjects: int, cut: float):
    """Index of each subject's last step with time < cut (the latest such time), or -1.

    times: (N,) case_dt per step (NaN = unknown, never selected); seq_ids: (N,) subject index."""
    ok = (~torch.isnan(times)) & (times < cut)
    idx = torch.full((n_subjects,), -1, dtype=torch.long, device=times.device)
    if not bool(ok.any()):
        return idx
    tok = torch.nonzero(ok, as_tuple=True)[0]
    # sort the selected steps by (subject, time) and keep the last one of each subject. Each subject is
    # written once: with repeated indices, idx[i] = x keeps an arbitrary value on GPU (not the last one)
    tok = tok[torch.argsort(times[tok], stable=True)]
    tok = tok[torch.argsort(seq_ids[tok], stable=True)]
    subj = seq_ids[tok]
    last = torch.ones_like(subj, dtype=torch.bool)
    last[:-1] = subj[1:] != subj[:-1]
    idx[subj[last]] = tok[last]
    return idx


class AtHorizonScore(Metric):
    """PR AUC or ROC AUC at one horizon (`which` = its index) or their mean (`which` = None),
    from (score, label, horizon index) rows collected over a validation run."""
    full_state_update = False
    higher_is_better = True

    def __init__(self, n_horizons: int, kind: str = "pr", which: Optional[int] = None, **kwargs):
        super().__init__(**kwargs)
        if kind not in ("pr", "roc"):
            raise ValueError("kind must be 'pr' or 'roc'")
        self.n_horizons, self.kind, self.which = n_horizons, kind, which
        self.add_state("scores", default=[], dist_reduce_fx="cat")
        self.add_state("labels", default=[], dist_reduce_fx="cat")
        self.add_state("hidx", default=[], dist_reduce_fx="cat")

    def update(self, scores: torch.Tensor, labels: torch.Tensor, hidx: torch.Tensor):
        self.scores.append(scores.detach().float().view(-1))
        self.labels.append(labels.detach().long().view(-1))
        self.hidx.append(hidx.detach().long().view(-1))

    def _one(self, s, y):
        if y.numel() == 0 or bool((y == y[0]).all()):
            return None                          # a single class: undefined
        fn = binary_average_precision if self.kind == "pr" else binary_auroc
        return fn(s, y)

    def compute(self):
        nan = torch.tensor(float("nan"), device=self.device)
        if not self.scores:
            return nan
        s, y, h = dim_zero_cat(self.scores), dim_zero_cat(self.labels), dim_zero_cat(self.hidx)
        if self.which is not None:
            v = self._one(s[h == self.which], y[h == self.which])
            return nan if v is None else v
        vals = [v for i in range(self.n_horizons)
                if (v := self._one(s[h == i], y[h == i])) is not None]
        return torch.stack(vals).mean() if vals else nan
