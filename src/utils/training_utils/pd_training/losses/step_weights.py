"""Per-step loss weights for causal (per-step) models: how long each prefix prediction is "current".

A causal model's step j predicts from questionnaires 1..j. Evaluated at a cut X years before the
end of a sequence (val_at{X}, post_hoc horizons), the scored step is the last one before the cut, so
step j is scored for every cut in [age_j, age_{j+1}). With the cut spread uniformly over the last
`max_years` of the sequence, step j is scored with probability proportional to

    w_j = | [age_j, age_{j+1}) intersected with [end - max_years, end] |,   end = age_last + last_gap

(the last step has no next questionnaire: it stays current for `last_gap` years). Weighting each
step's loss by w_j, normalised within the subject, makes the loss the average over such cuts of the
loss of the prediction available at the cut, instead of an average over questionnaires.

Only age differences are used (age_q{i}, years), never the time to diagnosis, and the same rule
applies to cases and controls. Steps with no age get weight 0 and are skipped in the chain; a
subject whose weights are all 0 falls back to equal weights in `subject_mean`.
"""
from __future__ import annotations

from typing import Optional

import torch

STEP_WEIGHT_MODES = ("interval",)


def interval_step_weights(ages: torch.Tensor, seq_ids: torch.Tensor, slot_ids: torch.Tensor,
                          n_subjects: int, max_years: Optional[float] = 10.0,
                          last_gap: float = 2.0) -> torch.Tensor:
    """(N,) unnormalised weights (years); see the module docstring. Steps are ordered by slot."""
    if last_gap < 0:
        raise ValueError("step_weight_last_gap must be >= 0")
    if max_years is not None and max_years <= 0:
        raise ValueError("step_weight_max_years must be > 0 (or null for no window)")
    ages = ages.float().view(-1)
    out = torch.zeros_like(ages)
    tok = torch.nonzero(torch.isfinite(ages), as_tuple=True)[0]
    if tok.numel() == 0:
        return out
    n_slots = int(slot_ids.max()) + 1
    tok = tok[torch.argsort(seq_ids[tok].long() * n_slots + slot_ids[tok].long())]
    a, s = ages[tok], seq_ids[tok]

    is_last = torch.ones_like(s, dtype=torch.bool)
    is_last[:-1] = s[1:] != s[:-1]
    nxt = torch.empty_like(a)
    nxt[:-1] = a[1:]
    nxt = torch.where(is_last, a + last_gap, nxt)          # the last step stays current last_gap years

    end = torch.full((n_subjects,), float("nan"), device=a.device)
    end[s[is_last]] = a[is_last] + last_gap
    e = end[s]
    lo = a if max_years is None else torch.maximum(a, e - float(max_years))
    out[tok] = (torch.minimum(nxt, e) - lo).clamp(min=0.0)  # ages out of order -> 0
    return out
