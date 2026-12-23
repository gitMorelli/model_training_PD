"""Show the first batches the model receives in TensorBoard.

For the first `n_batches` of training and of the first validation run (after the sanity check):

    IMAGES tab   examples_<stage>/batch<i>/<class>_<subject>   one figure per subject: columns = questionnaires,
                                                               rows = views, as the model gets them (denormalised)
    TEXT tab     examples_<stage>/batch<i>_subjects            label, questionnaires, global properties
                 examples_<stage>/batch<i>_steps               per step: views present, local properties, times
                 examples_<stage>/batch<i>_tensors             shape, type and range of every tensor of the batch

At most `max_subjects` per batch are drawn, cases first up to half of them. The callback only reads the batches.
The figures and tables contain subject ids and handwriting: the TensorBoard folder is as sensitive as the data.
"""
from __future__ import annotations

from typing import Optional, Sequence

import lightning as L
import torch

from ..batch import PDBatch
from ..logging_utils import rank_zero_logger

info, warning = rank_zero_logger(__name__)


def view_names(b: PDBatch) -> Optional[list]:
    """Name of each of the k views ('X_window', ...), or None when the batch does not carry them."""
    names = b.modalities[0] if b.modalities else None
    return list(names) if isinstance(names, (list, tuple)) and len(names) == b.frames.shape[1] else None


def pick_subjects(labels: Sequence[int], n: int) -> list:
    """Indices of n subjects: up to half of them cases (more only if there are too few controls)."""
    cases = [i for i, y in enumerate(labels) if y == 1]
    controls = [i for i, y in enumerate(labels) if y != 1]
    n_cases = min(len(cases), max(n // 2, n - len(controls)))
    return sorted(cases[:n_cases] + controls[:n - n_cases])


def _table(header, rows) -> str:
    cell = lambda v: (f"{v:.3g}" if isinstance(v, float) else str(v)).replace("|", "\\|")
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows])


def _names(names, width, prefix):
    """The given column names, or numbered ones when their number does not match the tensor."""
    return list(names) if names is not None and len(names) == width else [f"{prefix}{i}" for i in range(width)]


class ExampleBatchLogger(L.Callback):
    """mean, std: normalisation of the images. property_names: {"global" | "local" | "risk": column names}."""

    def __init__(self, n_batches: int = 2, max_subjects: int = 4, mean=None, std=None, property_names=None,
                 n_slots: int = 13):
        self.n_batches, self.max_subjects = int(n_batches), int(max_subjects)
        self.mean, self.std = mean, std
        self.property_names = property_names or {}
        self.n_slots = n_slots
        self._done = {"train": 0, "val": 0}

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._log(trainer, batch, "train")

    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        if not trainer.sanity_checking:
            self._log(trainer, batch, "val")

    def _log(self, trainer, batch, stage):
        i = self._done[stage]
        if i >= self.n_batches or not trainer.is_global_zero:
            return
        self._done[stage] += 1
        writer = getattr(trainer.logger, "experiment", None)
        if not hasattr(writer, "add_figure"):
            return
        try:
            b = PDBatch.from_collate(batch)
            self._write(writer, b, f"examples_{stage}/batch{i}")
        except Exception as e:                       # a display problem must never stop a training
            self._done[stage] = self.n_batches
            warning(f"ExampleBatchLogger: {stage} batch not shown ({type(e).__name__}: {e})")

    # ---- content -------------------------------------------------------------------------
    def _write(self, writer, b: PDBatch, tag: str):
        labels = b.labels.detach().cpu().view(-1).tolist()
        ids = [str(s) for s in b.subject_ids] if b.subject_ids is not None else [str(j) for j in range(b.size)]
        subjects = pick_subjects(labels, min(self.max_subjects, b.size))
        writer.add_text(f"{tag}_subjects", self._subjects_table(b, ids, labels, subjects))
        writer.add_text(f"{tag}_steps", self._steps_table(b, ids, subjects))
        writer.add_text(f"{tag}_tensors", self._tensors_table(b))
        if b.frames.dim() == 5:                      # (N, k, C, H, W); saved representations have no image
            for j in subjects:
                kind = "case" if labels[j] == 1 else "control"
                writer.add_figure(f"{tag}/{kind}_{ids[j]}", self._figure(b, j, ids[j], labels[j]), close=False)

    def _steps_of(self, b, j):
        """Rows of subject j in the batch, in questionnaire order."""
        rows = torch.nonzero(b.seq_ids == j, as_tuple=True)[0]
        return rows[torch.argsort(b.slot_ids[rows])].tolist()

    def _subjects_table(self, b, ids, labels, subjects):
        g = b.global_properties
        names = _names(self.property_names.get("global"), g.shape[1], "global_") if g is not None else []
        rows = [[ids[j], int(labels[j]), int(b.lengths[j]),
                 " ".join(f"q{int(b.slot_ids[r]) + 1}" for r in self._steps_of(b, j))]
                + (g[j].float().tolist() if g is not None else []) for j in subjects]
        return _table(["subject", "label", "steps", "questionnaires"] + names, rows)

    def _steps_table(self, b, ids, subjects):
        views = view_names(b)
        mask = b.view_mask
        header, columns = [], []
        for key, x in (("local", b.local_properties), ("risk", b.risk_properties)):
            if x is not None and x.dim() == 2:
                header += _names(self.property_names.get(key), x.shape[1], f"{key}_")
                columns.append(x.float())
        rows = []
        for j in subjects:
            for r in self._steps_of(b, j):
                present = []
                if mask is not None:
                    names = views or [f"view{v}" for v in range(mask.shape[1])]
                    present = [" ".join(n for n, m in zip(names, mask[r].tolist()) if m) or "none (blank step)"]
                rows.append([ids[j], f"q{int(b.slot_ids[r]) + 1}"] + present
                            + [v for x in columns for v in x[r].tolist()])
        return _table(["subject", "step"] + (["views present"] if mask is not None else []) + header, rows)

    @staticmethod
    def _tensors_table(b):
        rows = []
        for name in b.__dataclass_fields__:
            x = getattr(b, name)
            if not torch.is_tensor(x):
                rows.append([name, "-" if x is None else f"{type(x).__name__}, {len(x)} items", "", "", "", "", ""])
                continue
            v = x.detach().float()
            ok = v[torch.isfinite(v)]
            stats = [ok.min().item(), ok.mean().item(), ok.max().item()] if ok.numel() else ["", "", ""]
            rows.append([name, tuple(x.shape), str(x.dtype).replace("torch.", "")] + stats + [x.numel() - ok.numel()])
        return _table(["field", "shape", "type", "min", "mean", "max", "not finite"], rows)

    def _figure(self, b, j, sid, label):
        from matplotlib.figure import Figure
        rows = self._steps_of(b, j)
        k = b.frames.shape[1]
        names = view_names(b) or [f"view{v}" for v in range(k)]
        fig = Figure(figsize=(1.0 + 1.25 * len(rows), 0.6 + 1.25 * k), dpi=100, layout="constrained")
        axes = fig.subplots(k, len(rows), squeeze=False)
        for c, r in enumerate(rows):
            axes[0, c].set_title(f"q{int(b.slot_ids[r]) + 1}", fontsize=9)
            for v in range(k):
                ax = axes[v, c]
                ax.imshow(self._image(b.frames[r, v]), cmap="gray", vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                if b.view_mask is not None and not bool(b.view_mask[r, v]):
                    ax.text(0.5, 0.5, "masked", transform=ax.transAxes, ha="center", va="center", fontsize=8,
                            color="white", bbox=dict(facecolor="#c0392b", edgecolor="none", pad=2))
                if c == 0:
                    ax.set_ylabel(names[v], fontsize=8)
        fig.suptitle(f"{sid} · label {int(label)}", fontsize=10)
        return fig

    def _image(self, x):
        """(C, H, W) tensor -> array in [0, 1]; without a matching mean and std it is scaled to its own range."""
        x = x.detach().float().cpu()
        if self.mean is not None and self.std is not None and len(self.mean) == len(self.std) == x.shape[0]:
            x = x * torch.tensor(self.std).view(-1, 1, 1) + torch.tensor(self.mean).view(-1, 1, 1)
        else:
            x = (x - x.min()) / (x.max() - x.min()).clamp_min(1e-6)
        x = x.clamp(0, 1).permute(1, 2, 0).numpy()
        return x if x.shape[-1] == 3 else x[..., 0]
