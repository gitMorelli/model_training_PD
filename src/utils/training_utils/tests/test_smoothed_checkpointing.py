"""Checkpoint selection and early stopping on a smoothed validation metric.

A scripted module logs a known `val/pr_auc` per epoch (one spike, then a better
plateau), so the expected smoothed values, the selected checkpoints and the early-stop
epoch can be checked exactly, with the same callback setup as trainer_definition.

    pytest src/utils/training_utils/tests/test_smoothed_checkpointing.py
"""
import importlib.util
import os
import pickle
import sys
import types
from pathlib import Path

import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

from conftest import MemLogger
from pd_training.callbacks.diagnostics import BestMetricTracker
from pd_training.callbacks.smoothing import SmoothedMetric, split_smoothed_metric

# one spike at epoch 2, a better plateau at epochs 4-6
SEQ = [0.50, 0.52, 0.90, 0.55, 0.70, 0.72, 0.74, 0.60, 0.58, 0.56]
WINDOW = 3


def rolling(seq, w=WINDOW):
    return [sum(seq[max(0, i - w + 1):i + 1]) / len(seq[max(0, i - w + 1):i + 1]) for i in range(len(seq))]


class Scripted(L.LightningModule):
    """Logs SEQ[epoch] as val/pr_auc, either per validation step (on_epoch, like the real
    module's torchmetrics) or from the module's own on_validation_epoch_end."""

    def __init__(self, where="step"):
        super().__init__()
        self.lin = torch.nn.Linear(2, 1)
        self.where = where

    def training_step(self, batch, i):
        return self.lin(batch[0]).pow(2).mean()

    def validation_step(self, batch, i):
        if self.where == "step":
            self.log("val/pr_auc", SEQ[self.current_epoch], on_step=False, on_epoch=True)

    def on_validation_epoch_end(self):
        if self.where == "epoch_end":
            self.log("val/pr_auc", SEQ[self.current_epoch])

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def loader():
    return DataLoader(TensorDataset(torch.randn(8, 2)), batch_size=4)


def fit(tmp_path, monitor, max_epochs=len(SEQ), patience=100, where="step", ckpt_path=None,
        logger=None):
    """Same callbacks as trainer_definition (smoothing first, top-3 best + last.ckpt)."""
    base, smoothed = split_smoothed_metric(monitor)
    best = ModelCheckpoint(monitor=monitor, dirpath=tmp_path, mode="max", save_top_k=3,
                           filename=f"best-{{epoch:02d}}-{{step:06d}}-{{{monitor}:.4f}}",
                           auto_insert_metric_name=False, save_on_train_epoch_end=False)
    last = ModelCheckpoint(dirpath=tmp_path, save_top_k=0, save_last=True,
                           save_on_train_epoch_end=False, monitor=None)
    stop = EarlyStopping(monitor=monitor, patience=patience, mode="max")
    tracker = BestMetricTracker(anchor=(monitor, "max"))
    smoothing = [SmoothedMetric(base, window=WINDOW)] if smoothed else []
    trainer = L.Trainer(max_epochs=max_epochs, accelerator="cpu", devices=1,
                        callbacks=smoothing + [best, stop, tracker, last],
                        logger=logger if logger is not None else False,
                        enable_progress_bar=False, enable_model_summary=False,
                        num_sanity_val_steps=2)
    model = Scripted(where)
    trainer.fit(model, loader(), loader(), ckpt_path=ckpt_path)
    return trainer, best, tracker, smoothing


@pytest.mark.parametrize("where", ["step", "epoch_end"])
def test_smoothed_selection(tmp_path, where):
    logger = MemLogger()
    trainer, best, tracker, (smoothing,) = fit(tmp_path, "val/pr_auc_smooth", where=where, logger=logger)
    expected = rolling(SEQ)
    logged = [v for (step, k), v in sorted(logger.records.items()) if k == "val/pr_auc_smooth"]
    assert logged == pytest.approx(expected)
    top = max(range(len(expected)), key=expected.__getitem__)
    assert top == 6 and SEQ.index(max(SEQ)) == 2            # the spike is not selected
    assert float(best.best_model_score) == pytest.approx(expected[top])
    assert os.path.basename(best.best_model_path).startswith(f"best-{top:02d}-")
    kept = sorted(int(p.name.split("-")[1]) for p in Path(tmp_path).glob("best-*.ckpt"))
    assert kept == sorted(sorted(range(len(expected)), key=expected.__getitem__)[-3:])
    assert tracker.best_epoch == top and tracker.best_metrics["best_anchor"] == pytest.approx(expected[top])
    assert smoothing.history == pytest.approx(SEQ[-WINDOW:])
    # what train_PD_model records as exp_params['best_checkpoint']
    best_ckpt = next(cb.best_model_path for cb in trainer.checkpoint_callbacks
                     if cb.monitor is not None and cb.best_model_path)
    assert best_ckpt == best.best_model_path


def test_raw_metric_picks_the_spike(tmp_path):
    _, best, tracker, _ = fit(tmp_path, "val/pr_auc")
    assert os.path.basename(best.best_model_path).startswith("best-02-")
    assert tracker.best_epoch == 2


def test_early_stopping_on_smoothed(tmp_path):
    trainer, _, _, _ = fit(tmp_path / "s", "val/pr_auc_smooth", patience=2)
    assert trainer.current_epoch == 9                       # best smoothed at 6, two worse checks
    trainer, _, _, _ = fit(tmp_path / "r", "val/pr_auc", patience=2)
    assert trainer.current_epoch == 5                       # raw: best at the spike (2), stops early


def test_resume_keeps_the_window(tmp_path):
    fit(tmp_path, "val/pr_auc_smooth", max_epochs=5)
    logger = MemLogger()
    _, _, _, (smoothing,) = fit(tmp_path, "val/pr_auc_smooth", max_epochs=7,
                                ckpt_path=str(tmp_path / "last.ckpt"), logger=logger)
    logged = [v for (step, k), v in sorted(logger.records.items()) if k == "val/pr_auc_smooth"]
    assert logged == pytest.approx(rolling(SEQ)[5:7])        # same as an uninterrupted run
    assert smoothing.history == pytest.approx(SEQ[4:7])


def test_split_smoothed_metric():
    assert split_smoothed_metric("val/pr_auc_smooth") == ("val/pr_auc", True)
    assert split_smoothed_metric("val/pr_auc") == ("val/pr_auc", False)
    with pytest.raises(ValueError):
        SmoothedMetric("val/pr_auc", window=0)


# ---------------- loading the best of several best-*.ckpt files ----------------

def _file_utils():
    path = Path(__file__).resolve().parents[2] / "file_utils.py"
    for name in ("cv2", "h5py"):                            # heavy imports not needed here
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)
    spec = importlib.util.spec_from_file_location("file_utils_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ckpt_dir(tmp_path, names, params):
    d = tmp_path / "v_7"
    d.mkdir()
    for i, n in enumerate(names):
        (d / n).write_bytes(b"")
        os.utime(d / n, (1_000_000 + i, 1_000_000 + i))
    with open(d / "exp_params.pkl", "wb") as f:
        pickle.dump(params, f)
    return d


def test_best_checkpoint_by_score(tmp_path):
    fu = _file_utils()
    names = ["best-00-000010-0.6000.ckpt", "best-03-000040-0.7000.ckpt", "best-05-000060-0.6500.ckpt"]
    _ckpt_dir(tmp_path, names, {"stopping_metric": "val/pr_auc_smooth"})
    assert fu.get_last_best_checkpoint(str(tmp_path), 7) == "v_7/best-03-000040-0.7000.ckpt"


def test_best_checkpoint_loss_is_min(tmp_path):
    fu = _file_utils()
    names = ["best-00-000010-0.3000.ckpt", "best-03-000040-0.2000.ckpt", "best-05-000060-0.2500.ckpt"]
    _ckpt_dir(tmp_path, names, {"stopping_metric": "val/loss"})
    assert fu.get_last_best_checkpoint(str(tmp_path), 7) == "v_7/best-03-000040-0.2000.ckpt"


def test_best_checkpoint_recorded_wins(tmp_path):
    fu = _file_utils()
    names = ["best-00-000010-0.6000.ckpt", "best-03-000040-0.7000.ckpt"]
    _ckpt_dir(tmp_path, names, {"stopping_metric": "val/pr_auc", "best_checkpoint": names[0]})
    assert fu.get_last_best_checkpoint(str(tmp_path), 7) == f"v_7/{names[0]}"


def test_best_checkpoint_old_names_use_newest(tmp_path):
    fu = _file_utils()
    names = ["best-epoch=01-val_loss=0.23.ckpt", "best-epoch=03-val_loss=0.30.ckpt"]
    _ckpt_dir(tmp_path, names, {"stopping_metric": "val/loss"})
    assert fu.get_last_best_checkpoint(str(tmp_path), 7) == f"v_7/{names[1]}"
