"""Discrete-time hazard ("risk") model for time-to-diagnosis targets.

The time axis (years from an observation to diagnosis, or to the end of known
PD-free follow-up) is split by `cuts` into K = len(cuts) + 1 intervals:

    cuts = [2, 4, 7]  ->  [0, 2), [2, 4), [4, 7), [7, inf)

The head outputs one logit per interval: h_j = P(diagnosis in interval j | no
diagnosis before it), counted from the date of the observation. An observation
with time t in interval k contributes
    case (event = 1):     sum_{j<k} log(1 - h_j) + log h_k
    control (event = 0):  sum_{j<k} log(1 - h_j)
so an image from long before diagnosis is only asked to say "diagnosis far
away", which the per-interval biases can absorb when the image has no signal.
A censoring time inside interval k counts as surviving the intervals before k
only. Times below 0 (after diagnosis / censoring) are clipped to 0.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .criteria import subject_mean


def validate_cuts(cuts: Sequence[float]) -> List[float]:
    """Positive, strictly increasing interval edges in years."""
    if cuts is None:
        raise ValueError("risk_model needs risk_interval_cuts (interval edges in years, e.g. [2, 5, 10])")
    cuts = [float(c) for c in cuts]
    if not cuts:
        raise ValueError("risk_interval_cuts needs at least one cut")
    if cuts[0] <= 0 or any(b <= a for a, b in zip(cuts, cuts[1:])):
        raise ValueError(f"risk_interval_cuts must be positive and strictly increasing, got {cuts}")
    return cuts


def horizon_index(cuts: Sequence[float], horizon: float) -> int:
    """Number of intervals that make up [0, horizon). The horizon must be one of the cuts."""
    for i, c in enumerate(cuts):
        if math.isclose(float(c), float(horizon)):
            return i + 1
    raise ValueError(f"risk horizon {horizon} must be one of risk_interval_cuts {list(cuts)}")


def interval_names(cuts: Sequence[float]) -> List[str]:
    """['0-2y', '2-4y', ..., '7y+'] for logs."""
    fmt = lambda c: f"{c:g}"
    edges = [0.0] + list(cuts)
    names = [f"{fmt(a)}-{fmt(b)}y" for a, b in zip(edges, edges[1:])]
    return names + [f"{fmt(edges[-1])}y+"]


def horizon_tag(horizon: float) -> str:
    """Metric prefix for a horizon: 10 -> 'val_h10', 2.5 -> 'val_h2.5'."""
    return f"val_h{float(horizon):g}"


def log_survival(logits: torch.Tensor, n_intervals: int) -> torch.Tensor:
    """log P(no diagnosis in the first n intervals), shape (N,)."""
    return F.logsigmoid(-logits[:, :n_intervals].float()).sum(1)


def risk_within(logits: torch.Tensor, n_intervals: int) -> torch.Tensor:
    """P(diagnosis within the first n intervals), shape (N,)."""
    return -torch.expm1(log_survival(logits, n_intervals))


def risk_logit(logits: torch.Tensor, n_intervals: int) -> torch.Tensor:
    """logit of risk_within, computed stably, shape (N, 1).

    Lets a K-interval head stand in for a single-logit head: sigmoid of this is
    the risk within the horizon, so the binary metrics and predictions work as is.
    """
    log_s = log_survival(logits, n_intervals).clamp(max=-1e-12)   # log S < 0, so F > 0
    return (torch.log(-torch.expm1(log_s)) - log_s).unsqueeze(1)   # log(F / S)


def horizon_targets(event: torch.Tensor, time: torch.Tensor, horizon: float
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Labels for "diagnosed within `horizon` years of this observation".

    positive: event and time < horizon
    negative: time >= horizon (diagnosed later, or known PD-free for at least that long)
    excluded: censored before the horizon (unknown), or missing time
    -> (labels (N,) long, keep (N,) bool)
    """
    time = time.float().view(-1)
    event = event.view(-1) > 0.5
    valid = torch.isfinite(time)
    pos = valid & event & (time < horizon)
    neg = valid & (time >= horizon)
    return pos.long(), pos | neg


class DiscreteHazardLoss(nn.Module):
    """Negative log-likelihood of the discrete-time hazard model (see module docstring).

    logits: (N, K) with K = len(cuts) + 1; event: (N,) 0/1; time: (N,) years.
    Rows with a missing (non-finite) time are left out. `pos_weight` scales the whole
    contribution of event rows, like oversampling cases; it moves the baseline
    hazards, not the ranking. Call with `seq_ids` and `num_subjects` for per-token
    logits, as with `ClassificationLoss`.
    """
    binary = True   # same interface as the single-logit losses (describe(), pos_weight)

    def __init__(self, cuts: Sequence[float], pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        cuts = validate_cuts(cuts)
        self.num_intervals = len(cuts) + 1
        self.register_buffer("cuts", torch.tensor(cuts, dtype=torch.float32), persistent=False)
        self.register_buffer("pos_weight", pos_weight, persistent=False)

    def interval_index(self, time: torch.Tensor) -> torch.Tensor:
        """Interval of each time, [cuts[i-1], cuts[i]) -> i, with times below 0 in interval 0."""
        return torch.bucketize(time.float().clamp(min=0.0).contiguous(), self.cuts, right=True)

    def elementwise(self, logits: torch.Tensor, event: torch.Tensor, time: torch.Tensor
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """-> (loss per row (N,), valid rows (N,) bool)."""
        if logits.ndim != 2 or logits.shape[1] != self.num_intervals:
            raise ValueError(f"expected logits of shape (N, {self.num_intervals}) for "
                             f"{self.num_intervals - 1} cuts, got {tuple(logits.shape)}")
        logits = logits.float()
        time = time.float().view(-1)
        event = event.float().view(-1)
        valid = torch.isfinite(time)
        k = self.interval_index(torch.where(valid, time, torch.zeros_like(time)))
        j = torch.arange(self.num_intervals, device=logits.device)
        survived = (j[None, :] < k[:, None]).to(logits.dtype)
        ll = (survived * F.logsigmoid(-logits)).sum(1)
        ll = ll + event * F.logsigmoid(logits).gather(1, k[:, None]).squeeze(1)
        loss = -ll
        if self.pos_weight is not None:
            loss = loss * torch.where(event > 0.5, self.pos_weight.to(loss.dtype).view(()),
                                      torch.ones((), dtype=loss.dtype, device=loss.device))
        return loss, valid

    def forward(self, logits, event, time, seq_ids=None, num_subjects=None, weights=None):
        loss, valid = self.elementwise(logits, event, time)
        if not bool(valid.any()):
            return logits.sum() * 0.0        # keeps the graph; nothing to learn from this batch
        if seq_ids is None:
            return loss[valid].mean()
        return subject_mean(loss[valid], seq_ids[valid], num_subjects,
                            None if weights is None else weights.view(-1)[valid])
