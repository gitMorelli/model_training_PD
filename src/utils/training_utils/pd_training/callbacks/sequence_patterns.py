"""Save the questionnaire patterns the model actually received.

The pattern a subject is trained on can differ from its nominal one: after the
pattern sampler or `questionnaires_to_keep`, a questionnaire is still dropped
when it is missing from the shard, when the filter modality is missing, or by
`random_drop`, and these happen independently for each subject. This callback
records, from the batches themselves, which questionnaires reached the model:

    <out_dir>/sequence_patterns_train_epoch<e>.csv   one file per epoch in `epochs` (0-based)
    <out_dir>/sequence_patterns_val.csv              the first validation run after the sanity check
(with `suffix`, e.g. '_run2' for a cross-validation fold, before '.csv')

Columns: unique_id, label, q1..q13 (1 = processed, 0 = not), n_tokens, n_times_seen, then for every
modality (X, digit, text, ...) <modality>_q1..<modality>_q13: 1 = at least one view of that modality was
present at that questionnaire, 0 = the questionnaire was not processed or the modality was missing
(blank images, masked). They come from the view mask of the batch and are absent if it has none.
q5 = 1 with every <modality>_q5 = 0 is a step where the model saw no image.
In cross-sectional mode a subject arrives as several one-step items: they are
OR-ed into one row and n_times_seen counts them.

The callback only reads the batches; it doesn't change training.
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Sequence

import lightning as L
import numpy as np
import pandas as pd
import torch

from ..batch import PDBatch
from ..logging_utils import rank_zero_logger

info, warning = rank_zero_logger(__name__)


def modality_views(b: PDBatch) -> Dict[str, list]:
    """{modality: indices of its views}: ['X_window', 'X_window', 'digit_window'] -> {'X': [0, 1], 'digit': [2]}.
    Empty when the batch has no view mask or no view names."""
    names = b.modalities[0] if b.modalities else None
    if b.view_mask is None or not isinstance(names, (list, tuple)) or len(names) != b.view_mask.shape[1]:
        return {}
    out: Dict[str, list] = {}
    for i, name in enumerate(names):
        out.setdefault(str(name).lstrip("_").split("_")[0], []).append(i)
    return out


class _Patterns:
    def __init__(self, n_slots: int):
        self.n_slots = n_slots
        self.rows: Dict[str, dict] = {}
        self.modalities: list = []

    def add(self, b: PDBatch):
        seq = b.seq_ids.detach().cpu().numpy()
        slots = b.slot_ids.detach().cpu().numpy()
        labels = b.labels.detach().cpu().view(-1).numpy()
        views = modality_views(b)
        self.modalities += [m for m in views if m not in self.modalities]
        mask = b.view_mask.detach().cpu().numpy().astype(bool) if views else None
        for i, sid in enumerate(b.subject_ids):
            row = self.rows.get(str(sid))
            if row is None:
                row = {"label": int(labels[i]), "pattern": np.zeros(self.n_slots, dtype=np.int8),
                       "n_times_seen": 0, "modalities": {}}
                self.rows[str(sid)] = row
            steps = np.flatnonzero((seq == i) & (slots >= 0) & (slots < self.n_slots))
            row["pattern"][slots[steps]] = 1
            for m, idx in views.items():
                present = steps[mask[np.ix_(steps, idx)].any(1)]
                row["modalities"].setdefault(m, np.zeros(self.n_slots, dtype=np.int8))[slots[present]] = 1
            row["n_times_seen"] += 1

    def frame(self) -> pd.DataFrame:
        cols = [f"q{j + 1}" for j in range(self.n_slots)]
        if not self.rows:
            return pd.DataFrame(columns=["unique_id", "label"] + cols + ["n_tokens", "n_times_seen"])
        ids = sorted(self.rows)
        pat = np.stack([self.rows[i]["pattern"] for i in ids])
        df = pd.DataFrame(pat, columns=cols)
        df.insert(0, "label", [self.rows[i]["label"] for i in ids])
        df.insert(0, "unique_id", ids)
        df["n_tokens"] = pat.sum(1)
        df["n_times_seen"] = [self.rows[i]["n_times_seen"] for i in ids]
        empty = np.zeros(self.n_slots, dtype=np.int8)
        per_modality = [pd.DataFrame(np.stack([self.rows[i]["modalities"].get(m, empty) for i in ids]),
                                     columns=[f"{m}_{c}" for c in cols]) for m in self.modalities]
        return pd.concat([df] + per_modality, axis=1)


def summarize_patterns(df: pd.DataFrame) -> str:
    """Per label: subjects, mean tokens, the share of subjects that have each questionnaire and, among the
    processed steps, the share where each modality is present and where none is."""
    if df.empty:
        return "no subjects"
    qcols = [c for c in df.columns if c.startswith("q") and c[1:].isdigit()]
    lines = []
    for label, g in df.groupby("label"):
        share = " ".join(f"{c}:{g[c].mean():.2f}" for c in qcols)
        lines.append(f"label {label}: {len(g)} subjects, {g['n_tokens'].mean():.2f} tokens "
                     f"(median {g['n_tokens'].median():.0f}) | {share}")
        mods = [c[:-len("_q1")] for c in df.columns if c.endswith("_q1")]
        if mods and g["n_tokens"].sum():
            present = {m: g[[f"{m}_{c}" for c in qcols]].to_numpy() for m in mods}
            blank = (g[qcols].to_numpy() == 1) & (sum(present.values()) == 0)
            n = g["n_tokens"].sum()
            lines.append("    steps with " + ", ".join(f"{m}: {p.sum() / n:.1%}" for m, p in present.items())
                         + f" | with no modality: {blank.sum() / n:.1%}")
    return "\n".join(lines)


class SequencePatternLogger(L.Callback):
    """Write the per-subject questionnaire patterns seen in the listed train epochs
    (and in the first validation run) to CSV files in `out_dir`."""

    def __init__(self, out_dir: str, epochs: Sequence[int] = (0,), include_val: bool = True,
                 n_slots: int = 13, suffix: str = ""):
        self.out_dir = out_dir
        self.suffix = suffix
        self.epochs = set(int(e) for e in epochs)
        self.include_val = include_val
        self.n_slots = n_slots
        self._train: Optional[_Patterns] = None
        self._train_epoch: Optional[int] = None
        self._val: Optional[_Patterns] = None
        self._val_done = not include_val
        self._warned = False

    # ---- collection ----------------------------------------------------------------
    def _batch(self, batch) -> Optional[PDBatch]:
        try:
            b = PDBatch.from_collate(batch)
            if b.subject_ids is None or not (torch.is_tensor(b.seq_ids) and torch.is_tensor(b.slot_ids)):
                raise ValueError("no subject_ids / seq_ids / slot_ids")
            return b
        except (ValueError, TypeError) as e:
            if not self._warned:
                self._warned = True
                warning(f"SequencePatternLogger: batch not understood ({e}); patterns not saved")
            return None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        epoch = trainer.current_epoch
        if epoch not in self.epochs:
            return
        if self._train is None or self._train_epoch != epoch:
            self._flush_train(trainer)                   # an epoch that ended without its hook
            self._train, self._train_epoch = _Patterns(self.n_slots), epoch
        b = self._batch(batch)
        if b is not None:
            self._train.add(b)

    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        if self._val_done or trainer.sanity_checking:
            return
        if self._val is None:
            self._val = _Patterns(self.n_slots)
        b = self._batch(batch)
        if b is not None:
            self._val.add(b)

    # ---- writing -----------------------------------------------------------------------
    def _write(self, trainer, patterns: _Patterns, name: str):
        if not trainer.is_global_zero:
            return
        os.makedirs(self.out_dir, exist_ok=True)
        df = patterns.frame()
        path = os.path.join(self.out_dir, name.replace(".csv", f"{self.suffix}.csv"))
        df.to_csv(path, index=False)
        if trainer.world_size > 1:
            warning(f"SequencePatternLogger: {name} holds rank 0's batches only "
                    f"(world_size={trainer.world_size})")
        info(f"[SequencePatternLogger] saved {len(df)} subjects to {path}\n{summarize_patterns(df)}")

    def _flush_train(self, trainer):
        if self._train is not None and self._train.rows:
            self._write(trainer, self._train, f"sequence_patterns_train_epoch{self._train_epoch}.csv")
        self._train, self._train_epoch = None, None

    def on_train_epoch_end(self, trainer, pl_module):
        if self._train_epoch == trainer.current_epoch:
            self._flush_train(trainer)

    def on_validation_epoch_end(self, trainer, pl_module):
        if self._val_done or trainer.sanity_checking or self._val is None:
            return
        self._write(trainer, self._val, "sequence_patterns_val.csv")
        self._val, self._val_done = None, True

    def on_fit_end(self, trainer, pl_module):
        self._flush_train(trainer)                       # e.g. max_steps stopped mid-epoch
