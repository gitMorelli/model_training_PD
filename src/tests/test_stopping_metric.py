"""Stopping metrics accepted by train_PD_model (resolve_stopping_mode).

Run from the repository root:  python -m pytest -q src/tests/test_stopping_metric.py
"""
from types import SimpleNamespace

import pytest

from src.scripts.train_PD_model import resolve_stopping_mode
from src.utils.training_utils.pd_training.callbacks.smoothing import split_smoothed_metric

WINDOW, PLAIN = SimpleNamespace(step_label_window=5.0), SimpleNamespace(step_label_window=None)


@pytest.mark.parametrize("metric, model, mode", [
    ("val_step/roc_auc", WINDOW, "max"), ("val_step/pr_auc", WINDOW, "max"),
    ("val_h5/roc_auc", PLAIN, "max"), ("val_h10/pr_auc", PLAIN, "max"),
    ("val/pr_auc", PLAIN, "max"), ("val/loss", PLAIN, "min")])
def test_modes(metric, model, mode):
    assert resolve_stopping_mode(metric, model) == mode


def test_smoothed_window_metric():
    base, smoothed = split_smoothed_metric("val_step/roc_auc_smooth")
    assert smoothed and resolve_stopping_mode(base, WINDOW) == "max"


@pytest.mark.parametrize("metric, model, match", [
    ("val_step/roc_auc", PLAIN, "step_label_window"), ("val_step/pr_auc", None, "step_label_window"),
    ("val/balanced_accuracy", PLAIN, "rank_zero_only"), ("val/nope", PLAIN, "Unknown stopping_metric")])
def test_refused(metric, model, match):
    with pytest.raises(ValueError, match=match):
        resolve_stopping_mode(metric, model)
