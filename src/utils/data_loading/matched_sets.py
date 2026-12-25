"""Batches of whole matched sets, for matched_training.

MatchedSetBatchSampler sits on top of PatternEpochSampler: the patterns of the epoch (which questionnaires
each subject has) are the same, only the grouping into batches changes.
  train : batches of `sets_per_batch` sets, each with its case and up to `controls_per_case` controls; the
          controls rotate over the epochs, so all of them are used. Sets without a case or a control are left out.
  val   : every subject, grouped by set (nobody is left out: the other metrics need them all).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Optional

import numpy as np
from torch.utils.data import Sampler


class MatchedSetBatchSampler(Sampler):
    def __init__(self, sampler, sets_per_batch: int = 8, controls_per_case: Optional[int] = None,
                 train: bool = True, seed: int = 0, verbose: bool = True):
        if int(sets_per_batch) < 1 or (controls_per_case is not None and int(controls_per_case) < 1):
            raise ValueError("matched_sets_per_batch and matched_controls_per_case must be >= 1 (or null for all the controls)")
        self.sampler = sampler                 # Lightning calls set_epoch on it
        self.sets_per_batch, self.controls_per_case = int(sets_per_batch), controls_per_case
        self.train, self.seed = train, int(seed or 0)
        items = sampler.ds.items               # (subject id, label, steps, cells)
        self._set = {i: int(items[i][0].split("_")[1]) for i in sampler._idx}
        self._case = {i: int(items[i][1]) == 1 for i in sampler._idx}
        cases = defaultdict(int)
        for i, s in self._set.items():
            cases[s] += self._case[i]
        several = [s for s, n in cases.items() if n > 1]
        if several:
            raise ValueError(f"{len(several)} matched sets have more than one case, e.g. set {several[0]}: "
                             "use manage_cases_selected_as_controls: convert")
        self.n_sets = len(self._groups(sampler._next_epoch()))
        if train and self.n_sets == 0:
            raise ValueError("no matched set has both its case and a control in the training data")
        if verbose:
            print(f"[MatchedSetBatchSampler:{'train' if train else 'val'}] {self.n_sets} sets, {self.sets_per_batch} per batch, "
                  f"{'all the' if not (train and controls_per_case) else controls_per_case} controls per case", flush=True)

    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)

    def _groups(self, epoch):
        sets = defaultdict(lambda: ([], []))
        for entry in self.sampler._plan(epoch):
            sets[self._set[entry[0]]][0 if self._case[entry[0]] else 1].append(entry)
        if not self.train:
            return [cases + controls for _, (cases, controls) in sorted(sets.items())]
        out, m = [], self.controls_per_case
        for s, (cases, controls) in sorted(sets.items()):
            if not cases or not controls:
                continue
            if m is not None and len(controls) > int(m):
                order = np.random.default_rng([self.seed, s]).permutation(len(controls))
                start = int(epoch) * int(m)
                controls = [controls[order[(start + j) % len(controls)]] for j in range(int(m))]
            out.append(cases + controls)
        return out

    def __iter__(self):
        epoch = self.sampler._next_epoch()
        groups = self._groups(epoch)
        self.sampler._n_iter += 1
        if self.train:
            order = np.random.default_rng([self.seed, int(epoch), 1]).permutation(len(groups))
            groups = [groups[j] for j in order]
        for i in range(0, len(groups), self.sets_per_batch):
            yield [entry for g in groups[i:i + self.sets_per_batch] for entry in g]

    def __len__(self):
        return math.ceil(self.n_sets / self.sets_per_batch)
