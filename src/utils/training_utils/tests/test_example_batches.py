"""Example batches in TensorBoard.

    python -m pytest -q --noconftest src/utils/training_utils/tests/test_example_batches.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.utils.data_loading.pd_shared_helpers import get_properties, get_risk_properties, property_names
from src.utils.training_utils.pd_training.batch import PDBatch
from src.utils.training_utils.pd_training.callbacks.example_batches import ExampleBatchLogger, pick_subjects
from test_sequence_patterns import VIEWS, _subject_batch


class Net(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def training_step(self, batch, i):
        return (self.w * batch.labels.float()).sum()

    def validation_step(self, batch, i):
        pass

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), 0.1)


def _make(name, **fields):
    b = _subject_batch([[0, 4], [2], [7]], [0, 0, 1], [f"{name}k_1", f"{name}l_1", f"{name}c_1"],
                       [[1, 1, 1], [0, 0, 1], [0, 0, 0], [1, 1, 0]])
    return b._replace(risk_properties=torch.tensor([[-9.5], [-1.25], [-4.0], [float("nan")]]), **fields)


def _fit(tmp_path, train, val, **kwargs):
    logger = TensorBoardLogger(str(tmp_path), name="", version="v")
    dl = lambda b: torch.utils.data.DataLoader(b, batch_size=None, collate_fn=lambda x: x)
    L.Trainer(max_epochs=2, accelerator="cpu", logger=logger, enable_checkpointing=False, enable_progress_bar=False,
              enable_model_summary=False, num_sanity_val_steps=1, callbacks=[ExampleBatchLogger(**kwargs)]
              ).fit(Net(), dl(train), dl(val))
    acc = EventAccumulator(logger.log_dir, size_guidance={"images": 0, "tensors": 0})
    acc.Reload()
    return acc


def _text(acc, tag):
    return acc.Tensors(f"{tag}/text_summary")[0].tensor_proto.string_val[0].decode()


def test_events(tmp_path):
    acc = _fit(tmp_path, [_make("a"), _make("b"), _make("c")], [_make("v"), _make("w")], n_batches=1, max_subjects=2,
               mean=[0.4], std=[0.2], property_names={"risk": ["case_dt_dateq*"]})
    # one case and one control, first batch only, and val not taken from the sanity check twice
    assert sorted(acc.Tags()["images"]) == ["examples_train/batch0/case_ac_1", "examples_train/batch0/control_ak_1",
                                            "examples_val/batch0/case_vc_1", "examples_val/batch0/control_vk_1"]
    assert len(acc.Images("examples_val/batch0/case_vc_1")) == 1
    steps = _text(acc, "examples_train/batch0_steps").splitlines()
    assert steps[0] == "| subject | step | views present | case_dt_dateq* |"
    assert steps[2:] == ["| ak_1 | q1 | X_window _X_window digit_window | -9.5 |", "| ak_1 | q5 | digit_window | -1.25 |",
                         "| ac_1 | q8 | X_window _X_window | nan |"]
    assert "| ac_1 | 1 | 1 | q8 |" in _text(acc, "examples_train/batch0_subjects")
    assert "| frames | (4, 3, 1, 24, 24) | float32 |" in _text(acc, "examples_train/batch0_tensors")


def test_representations_have_tables_but_no_images(tmp_path):
    b = _make("a", frames=torch.randn(4, 3, 16))
    acc = _fit(tmp_path, [b], [b], n_batches=1)
    assert not acc.Tags()["images"] and "| ak_1 | q1 |" in _text(acc, "examples_train/batch0_steps")


def test_a_display_problem_does_not_stop_the_training(tmp_path, monkeypatch):
    monkeypatch.setattr(ExampleBatchLogger, "_figure", lambda *a: 1 / 0)
    acc = _fit(tmp_path, [_make("a")], [_make("v")])
    assert not acc.Tags()["images"]


def test_images_are_denormalised():
    x = torch.rand(1, 5, 5)
    np.testing.assert_allclose(ExampleBatchLogger(mean=[0.4], std=[0.2])._image((x - 0.4) / 0.2), x[0], atol=1e-6)
    assert ExampleBatchLogger()._image(x * 9 - 4).max() == pytest.approx(1)         # unknown normalisation


def test_pick_subjects():
    assert pick_subjects([0, 0, 1, 0, 1, 1], 4) == [0, 1, 2, 4]
    assert pick_subjects([0, 0, 0, 0], 2) == [0, 1]
    assert pick_subjects([1, 1, 1, 0], 3) == [0, 1, 3]


def test_property_names_follow_the_loader_order():
    cols = {"_etudegp_1": 10., "_etudegp_2": 11., "_relative_age_0": 12., "age_q2": 70., "case_dt_dateq2": -3.}
    for q in range(1, 14):
        cols[f"_age_q{q}_0"], cols[f"_risk_dt_dateq{q}_0"] = 100. + q, 200. + q
    df = pd.DataFrame([{"unique_id": "a_1", **cols}])
    params = {"selected_properties": ["age_q*", "relative_age", "etudegp"], "risk_columns": ["risk_dt_dateq*"],
              "step_time_weighting": "x", "val_at_horizons": [1]}
    names = property_names(params, df.columns)
    g, l = get_properties("a_1", df, params, [2])
    r = get_risk_properties("a_1", df, params, [2])
    assert dict(zip(names["global"], g.tolist())) == {"relative_age_0": 12., "etudegp_1": 10., "etudegp_2": 11.}
    assert dict(zip(names["local"], l[0].tolist())) == {"age_q*_0": 102.}
    assert dict(zip(names["risk"], r[0].tolist())) == {"risk_dt_dateq*_0": 202., "age_q*": 70., "case_dt_dateq*": -3.}
    assert property_names({}, df.columns) == {"global": [], "local": [], "risk": []}
