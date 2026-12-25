"""Metrics of the matched-set training: each case against the controls of her own set."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
from torchmetrics import Metric
from torchmetrics.utilities import dim_zero_cat

from ..losses.matched import compare_with_controls, mean_over_sets

SCORES = {"loss": "nll", "auc": "concordance", "top1": "top"}


class MatchedSetScore(Metric):
    """`which`: 'auc' (probability that the case scores above a control of her set), 'top1' (share of the
    comparisons in which she scores highest) or 'loss'. interval: only the comparisons of that time interval.

    The rows are collected and compared at the end of the validation run, so the result does not depend on
    how the subjects were batched. NaN when there is nothing to compare."""
    full_state_update = False
    is_differentiable = False

    def __init__(self, which: str, cuts: Sequence[float] = (), interval: Optional[int] = None, **kwargs):
        super().__init__(**kwargs)
        self.which, self.cuts, self.interval = SCORES[which], tuple(cuts), interval
        for name in ("logits", "case", "sets", "q", "time"):
            self.add_state(name, default=[], dist_reduce_fx="cat")

    def update(self, logits, case, sets, q, time):
        self.logits.append(logits.detach().float())
        self.case.append(case.detach().float().view(-1))
        self.sets.append(sets.long())
        self.q.append(q.long())
        self.time.append(time.detach().float().view(-1))

    def compute(self):
        logits, case, sets, q, time = (dim_zero_cat(getattr(self, n)) for n in ("logits", "case", "sets", "q", "time"))
        c = compare_with_controls(logits, case, sets, q, time, torch.tensor(self.cuts, device=logits.device))
        values, set_ids = getattr(c, self.which), c.set_ids
        if self.interval is not None:
            values, set_ids = values[c.interval == self.interval], set_ids[c.interval == self.interval]
        return mean_over_sets(values, set_ids) if values.numel() else torch.tensor(float("nan"), device=logits.device)
