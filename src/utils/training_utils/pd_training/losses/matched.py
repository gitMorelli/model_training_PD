"""Comparison of each case with the controls of her own matched set (conditional logistic likelihood).

A row is one prediction: a subject at a questionnaire q (per-step models) or a subject (q = 0). Rows with
the same set and q form a comparison; it counts if it has the case and at least one control. With scores s
    loss = -log( exp(s_case) / sum over the set of exp(s) )
so anything the whole set shares (the matching variables, a constant) cancels out.

Risk model: a prediction has one logit per time interval. The comparison made t years before the case's
diagnosis uses the logit of the interval that holds t, for the case and for her controls: exp(difference)
is the hazard ratio of a diagnosis t years later (a Cox partial likelihood with one coefficient per
interval). t is always the case's time, so no member of the set is treated differently.
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import torch


class Comparisons(NamedTuple):
    nll: torch.Tensor          # (M,) loss of each comparison
    concordance: torch.Tensor  # (M,) share of the controls scored below the case (ties = 1/2)
    top: torch.Tensor          # (M,) 1 if the case has the highest score
    interval: torch.Tensor     # (M,) time interval of the comparison (0 without intervals)
    set_ids: torch.Tensor      # (M,) matched set
    rows: torch.Tensor         # (R,) rows that take part
    row_interval: torch.Tensor # (R,) and the interval each is scored on


def compare_with_controls(logits: torch.Tensor, is_case: torch.Tensor, set_ids: torch.Tensor, q: torch.Tensor,
                          time: Optional[torch.Tensor] = None, cuts: Optional[torch.Tensor] = None) -> Comparisons:
    """logits (N, K); is_case, set_ids, q (N,); time (N,) years to diagnosis (only the cases' are read) and
    cuts (K-1,) are needed when K > 1. Times after diagnosis (< 0) are in the first interval; comparisons
    whose case has no time are left out."""
    logits = logits.float()
    case = is_case.view(-1) > 0.5
    _, key = torch.unique(torch.stack([set_ids.long(), q.long()], 1), dim=0, return_inverse=True)
    M = int(key.max()) + 1 if key.numel() else 0
    count = lambda mask: torch.zeros(M, dtype=torch.long, device=key.device).index_add_(0, key[mask], torch.ones_like(key[mask]))
    n_case, n_ctrl = count(case), count(~case)
    valid = (n_case == 1) & (n_ctrl >= 1)

    interval = torch.zeros(M, dtype=torch.long, device=key.device)
    if logits.shape[1] > 1:
        if time is None or cuts is None:
            raise ValueError("a model with several intervals needs the time to diagnosis and the cuts")
        t = torch.zeros(M, device=key.device).index_add_(0, key[case], time.float().view(-1)[case])   # one case per valid key
        valid &= torch.isfinite(t)
        interval = torch.bucketize(torch.nan_to_num(t).clamp(min=0.0), cuts.to(t), right=True)

    rows = torch.nonzero(valid[key], as_tuple=True)[0]
    new = torch.full((M,), -1, dtype=torch.long, device=key.device)
    M_ok = int(valid.sum())
    new[valid] = torch.arange(M_ok, device=key.device)
    k, c, iv = new[key[rows]], case[rows], interval[key[rows]]
    s = logits[rows].gather(1, iv[:, None]).squeeze(1)

    zeros = lambda: torch.zeros(M_ok, device=s.device, dtype=s.dtype)
    s_case = zeros().index_add(0, k[c], s[c])
    top_score = torch.full((M_ok,), float("-inf"), device=s.device, dtype=s.dtype).scatter_reduce(
        0, k, s.detach(), "amax")
    lse = top_score + zeros().index_add(0, k, torch.exp(s - top_score[k])).log()
    with torch.no_grad():
        d = s_case[k[~c]] - s[~c]
        wins = zeros().index_add(0, k[~c], (d > 0).to(s.dtype) + 0.5 * (d == 0).to(s.dtype))
        conc = wins / n_ctrl[valid].to(s.dtype)
        sets = torch.zeros(M_ok, dtype=torch.long, device=s.device).index_add_(0, k[c], set_ids.long()[rows][c])
    return Comparisons(lse - s_case, conc, (conc == 1).to(s.dtype), interval[valid], sets, rows, iv)


def mean_over_sets(values: torch.Tensor, set_ids: torch.Tensor) -> torch.Tensor:
    """Mean of the comparisons of each set, then of the sets: a set with more questionnaires does not count more."""
    _, inv = torch.unique(set_ids, return_inverse=True)
    S = int(inv.max()) + 1
    total = torch.zeros(S, device=values.device, dtype=values.dtype).index_add(0, inv, values)
    n = torch.zeros(S, device=values.device, dtype=values.dtype).index_add(0, inv, torch.ones_like(values))
    return (total / n).mean()
