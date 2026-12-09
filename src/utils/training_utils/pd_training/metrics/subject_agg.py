"""Subject-level aggregation of per-step binary scores (cross-sectional mode)."""
from __future__ import annotations

import hashlib
from typing import Sequence

import torch
from torchmetrics import Metric
from torchmetrics.utilities import dim_zero_cat

AGGREGATIONS = ("mean_logit", "mean_prob", "max_prob")


def subject_key(sid: str) -> int:
    """Stable 64-bit integer for a subject id (states must be tensors to sync across ranks)."""
    return int.from_bytes(hashlib.blake2b(sid.encode(), digest_size=8).digest(), "little", signed=True)


class SubjectAggregator(Metric):
    """Collects (subject, positive-class probability, label) per step during a
    validation run; compute() returns one score per subject.

    States are "cat" lists, so compute() is a collective (every rank must call it)
    and a subject whose steps were split across ranks is regrouped correctly.
    """
    full_state_update = False
    higher_is_better = None
    is_differentiable = False

    def __init__(self, how: str = "mean_logit", **kwargs):
        super().__init__(**kwargs)
        if how not in AGGREGATIONS:
            raise ValueError(f"how must be one of {AGGREGATIONS}, got {how!r}")
        self.how = how
        self.add_state("ids", default=[], dist_reduce_fx="cat")
        self.add_state("scores", default=[], dist_reduce_fx="cat")
        self.add_state("labels", default=[], dist_reduce_fx="cat")

    def update(self, subject_ids: Sequence[str], scores: torch.Tensor, labels: torch.Tensor):
        scores = scores.detach().float().view(-1)
        self.ids.append(torch.tensor([subject_key(s) for s in subject_ids],
                                     dtype=torch.long, device=scores.device))
        self.scores.append(scores)
        self.labels.append(labels.detach().long().view(-1).to(scores.device))

    def compute(self):
        """-> (probs (S,), labels (S,), steps per subject (S,))."""
        ids, s, y = dim_zero_cat(self.ids), dim_zero_cat(self.scores), dim_zero_cat(self.labels)
        uniq, inv = torch.unique(ids, return_inverse=True)
        S = uniq.numel()
        steps = torch.zeros(S, device=s.device).index_add_(0, inv, torch.ones_like(s))

        if self.how == "max_prob":
            probs = torch.full((S,), -1.0, device=s.device).scatter_reduce(0, inv, s, "amax")
        else:
            v = torch.logit(s.clamp(1e-6, 1 - 1e-6)) if self.how == "mean_logit" else s
            agg = torch.zeros(S, device=s.device).index_add_(0, inv, v) / steps
            probs = torch.sigmoid(agg) if self.how == "mean_logit" else agg

        lab_min = torch.full((S,), 10**9, dtype=torch.long, device=s.device).scatter_reduce(0, inv, y, "amin")
        lab_max = torch.full((S,), -1, dtype=torch.long, device=s.device).scatter_reduce(0, inv, y, "amax")
        if not torch.equal(lab_min, lab_max):
            raise ValueError("a subject has steps with different labels")
        return probs, lab_min, steps
