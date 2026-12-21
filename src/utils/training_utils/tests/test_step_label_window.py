"""Per-step window labels (LossConfig.step_label_window) for causal classification models.

Run from the repository root:
    python -m pytest -q --noconftest src/utils/training_utils/tests/test_step_label_window.py
"""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger

from src.utils.training_utils.pd_training.batch import PDBatch
from src.utils.training_utils.pd_training.config import DataShape, EvalConfig, LossConfig, RiskConfig
from src.utils.training_utils.pd_training.modules.classification import PDClassificationModule
from src.utils.training_utils.pd_training.modules.risk import PDRiskModule

K, C, H, W, N_SLOTS = 2, 1, 4, 4, 13
NAN = float("nan")


def _model(seq_model="causal_gru", n_classes=1):
    from src.utils.models.joint_models.ModularModel import ModularModel
    vision = nn.Sequential(nn.Flatten(), nn.Linear(C * H * W, 16))
    return ModularModel(vision, feat_dim=16, n_slots=N_SLOTS, n_classes=n_classes,
                        d_model=16, seq_model=seq_model, view_agg="mean")


def _module(window=5.0, band=0.0, pos_weight=None, seq_model="causal_gru", **kw):
    shape = DataShape(total_units=40, batch_size=4, world_size=1, accumulate_grad_batches=1, num_epochs=1)
    loss_cfg = LossConfig(use_balanced_weights=True, step_label_window=window,
                          step_label_ignore_band=band, step_label_pos_weight=pos_weight)
    return PDClassificationModule(_model(seq_model), [20, 20], shape, num_classes=1, loss_cfg=loss_cfg, **kw)


def _batch(times, labels, seed=0):
    """times: one list of per-step times (years to diagnosis/exit) per subject."""
    g = torch.Generator().manual_seed(seed)
    T = torch.tensor([len(t) for t in times])
    seq_ids = torch.repeat_interleave(torch.arange(len(times)), T)
    slot_ids = torch.cat([torch.arange(len(t)) for t in times])
    rp = torch.tensor([v for t in times for v in t], dtype=torch.float32).unsqueeze(1)
    return PDBatch(frames=torch.randn(int(T.sum()), K, C, H, W, generator=g), seq_ids=seq_ids,
                   slot_ids=slot_ids, lengths=T, labels=torch.tensor(labels),
                   subject_ids=[f"s{i}" for i in range(len(times))], risk_properties=rp)


CASE = [12.0, 6.0, 4.5, 2.0, -1.0]          # last step after diagnosis (post training)
CONTROL = [9.0, 3.0, NAN]


def test_window_labels_and_keep():
    m = _module(window=5.0, band=2.0)
    b = _batch([CASE, CONTROL, [NAN, 3.0]], [1, 0, 1])
    labels, keep = m._window_step_labels(b)
    # case: 12 -> 0 (beyond X + band), 6 -> band (left out), 4.5, 2, -1 -> 1
    assert labels.tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 0, 1]
    assert keep.tolist() == [True, False, True, True, True, True, True, True, False, True]
    # no band: the 6-year step is a negative
    _, keep0 = _module(window=5.0)._window_step_labels(b)
    assert keep0[1] and not keep0[8]                    # a case step with no time is always left out


def test_metric_labels_use_last_step():
    m = _module(window=5.0)
    b = _batch([[12.0, 8.0], [12.0, 3.0], CONTROL, [9.0, NAN]], [1, 1, 0, 1])
    # last steps: case at 8 y -> 0; case at 3 y -> 1; control -> 0; case with no time -> its label
    assert m._metric_labels(b).tolist() == [0, 1, 0, 1]
    no_window = PDClassificationModule(_model(), [20, 20], DataShape(total_units=40, batch_size=4),
                                       num_classes=1)
    assert no_window._metric_labels(b).tolist() == [1, 1, 0, 1]


def test_loss_is_masked_subject_mean():
    m = _module(window=5.0, band=2.0, pos_weight=3.0)
    b = _batch([CASE, CONTROL], [1, 0])
    logits = torch.linspace(-1, 1, 8).unsqueeze(1).requires_grad_()
    labels, keep = m._window_step_labels(b)
    loss = m._loss(m.criterion, logits, (labels.unsqueeze(1), keep), b)
    per = F.binary_cross_entropy_with_logits(logits.detach().view(-1), labels, pos_weight=torch.tensor([3.0]),
                                             reduction="none")
    case_mean = per[[0, 2, 3, 4]].mean()                # step 1 is in the band
    ctrl_mean = per[[5, 6, 7]].mean()
    assert float(loss) == pytest.approx(float((case_mean + ctrl_mean) / 2), rel=1e-6)
    # nothing kept -> zero loss, graph kept
    empty = m._loss(m.criterion, logits, (labels.unsqueeze(1), torch.zeros(8, dtype=torch.bool)), b)
    assert float(empty) == 0.0 and empty.requires_grad   # zero, but still connected to the logits


def test_effective_prior():
    m = _module(window=5.0, pos_weight=2.0)
    m._step_pos_sum, m._step_pos_n = 0.6, 4                # s = 0.15
    assert m.step_label_effective_prior() == pytest.approx(2 * 0.15 / (2 * 0.15 + 0.85))


def test_guards():
    with pytest.raises(ValueError, match="per-step"):
        _module(seq_model="gru")
    with pytest.raises(ValueError, match="only used with step_label_window"):
        _module(window=None, pos_weight=2.0)
    with pytest.raises(ValueError, match="risk model"):
        PDRiskModule(_model(n_classes=3), [20, 20], DataShape(total_units=40, batch_size=4),
                     risk_cfg=RiskConfig(interval_cuts=(2.0, 5.0), horizon=5.0),
                     loss_cfg=LossConfig(step_label_window=5.0))
    m = _module(window=5.0)
    b = _batch([CASE], [1])
    b.risk_properties = None
    with pytest.raises(ValueError, match="risk_columns"):
        m._window_step_labels(b)


def test_fit_logs_window_metrics(tmp_path):
    torch.manual_seed(0)

    def batches(n, seed):
        g = torch.Generator().manual_seed(seed)
        out = []
        for i in range(n):
            times, labels = [], []
            for s in range(6):
                T = int(torch.randint(2, 7, (1,), generator=g))
                start = float(torch.rand(1, generator=g) * 15 + 3)
                times.append([start - 2.5 * k for k in range(T)])
                labels.append(1 if s % 2 == 0 else 0)
            out.append(_batch(times, labels, seed=seed * 100 + i))
        return out

    m = _module(window=5.0, band=1.0, eval_cfg=EvalConfig(prior_monitor=True, prior_prefix_batches=1))
    logger = TensorBoardLogger(save_dir=str(tmp_path), name="", version="v")
    loader = lambda bs: torch.utils.data.DataLoader(bs, batch_size=None, collate_fn=lambda x: x)
    L.Trainer(max_epochs=2, accelerator="cpu", logger=logger, enable_checkpointing=False,
              enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=1
              ).fit(m, loader(batches(4, 0)), loader(batches(2, 1)))

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(logger.log_dir); acc.Reload()
    tags = set(acc.Tags()["scalars"])
    assert {"val_step/roc_auc", "val_step/pr_auc", "train/step_pos_share", "val/step_pos_share",
            "val/loss_unweighted", "prior/train_effective"} <= tags
    share = acc.Scalars("train/step_pos_share")[-1].value
    assert 0.0 < share < 0.5                            # cases only have some steps within 5 years
    pi = acc.Scalars("prior/train_effective")[-1].value
    assert pi == pytest.approx(m.step_label_effective_prior(), abs=1e-6)
    assert pi < 0.5
