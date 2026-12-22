"""step_time_weighting: per-step loss weights from the age gap to the next questionnaire.

Run from the repository root:
    python -m pytest -q --noconftest src/utils/training_utils/tests/test_step_time_weighting.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightning as L

from src.utils.data_loading.pd_shared_helpers import get_risk_properties
from src.utils.training_utils.pd_training.batch import PDBatch
from src.utils.training_utils.pd_training.config import DataShape, EvalConfig, LossConfig, RiskConfig
from src.utils.training_utils.pd_training.losses.criteria import subject_mean
from src.utils.training_utils.pd_training.losses.step_weights import interval_step_weights
from src.utils.training_utils.pd_training.modules.classification import PDClassificationModule

K, C, H, W, N_SLOTS = 2, 1, 4, 4, 13
NAN = float("nan")


# MARK: weights
def test_interval_weights_example_and_order():
    # subject 0: ages 50, 53, 55, 60 -> end 62, window [52, 62] -> 1, 2, 5, 2
    # subject 1: ages 40, NaN, 41 -> NaN skipped: 40 -> 41 is 1, last 2 (window [33, 43])
    ages = torch.tensor([55., 41., 50., NAN, 60., 53., 40.])
    seq = torch.tensor([0, 1, 0, 1, 0, 0, 1])
    slot = torch.tensor([2, 2, 0, 1, 3, 1, 0])
    w = interval_step_weights(ages, seq, slot, 2, max_years=10, last_gap=2)
    assert w.tolist() == [5., 2., 1., 0., 2., 2., 1.]
    # no window: the first gap counts in full
    w = interval_step_weights(ages, seq, slot, 2, max_years=None, last_gap=2)
    assert w.tolist() == [5., 2., 3., 0., 2., 2., 1.]
    # short window: only the end of the sequence counts (subject 0: [59, 62]; subject 1: [40, 43])
    w = interval_step_weights(ages, seq, slot, 2, max_years=3, last_gap=2)
    assert w.tolist() == [1., 2., 0., 0., 2., 0., 1.]


def test_interval_weights_edge_cases():
    # single step and last_gap 0 -> weight 0 (subject_mean then falls back to equal weights)
    assert interval_step_weights(torch.tensor([70.]), torch.tensor([0]), torch.tensor([4]), 1,
                                 last_gap=0).tolist() == [0.]
    # ages out of order -> 0 for the negative gap, no NaN
    w = interval_step_weights(torch.tensor([60., 58., 61.]), torch.tensor([0, 0, 0]),
                              torch.tensor([0, 1, 2]), 1, max_years=None, last_gap=1)
    assert w.tolist() == [0., 3., 1.]
    assert interval_step_weights(torch.tensor([NAN, NAN]), torch.tensor([0, 1]),
                                 torch.tensor([0, 0]), 2).tolist() == [0., 0.]
    with pytest.raises(ValueError):
        interval_step_weights(torch.tensor([1.]), torch.tensor([0]), torch.tensor([0]), 1, last_gap=-1)


def test_subject_mean_weighted():
    loss = torch.tensor([1., 2., 3., 10., 20.])
    seq = torch.tensor([0, 0, 0, 1, 1])
    assert float(subject_mean(loss, seq, 2)) == pytest.approx((2 + 15) / 2)
    w = torch.tensor([1., 0., 3., 0., 0.])          # subject 1 all zero -> plain mean
    assert float(subject_mean(loss, seq, 2, w)) == pytest.approx(((1 + 9) / 4 + 15) / 2)
    # an empty subject slot is ignored as before
    assert float(subject_mean(loss, seq, 3, w)) == pytest.approx(((1 + 9) / 4 + 15) / 2)


def test_loader_column_order():
    df = pd.DataFrame({"unique_id": ["a_1"], "_risk_dt_dateq2_0": [4.0], "case_dt_dateq2": [-6.0],
                       "age_q2": [55.0], "age_q5": [np.nan], "case_dt_dateq5": [-1.0],
                       "_risk_dt_dateq5_0": [1.0]})
    params = {"risk_columns": ["risk_dt_dateq*"], "step_time_weighting": "interval", "val_at_horizons": [3]}
    rp = get_risk_properties("a_1", df, params, [2, 5])
    assert rp.shape == (2, 3)
    assert rp[0].tolist() == [4.0, 55.0, -6.0]                   # risk, age, case_dt (last)
    assert math.isnan(float(rp[1, 1])) and rp[1, 2] == -1.0
    assert get_risk_properties("a_1", df, {"step_time_weighting": "interval"}, [2]).tolist() == [[55.0]]


# MARK: module
def _model(seq_model, n_classes=1):
    from src.utils.models.joint_models.ModularModel import ModularModel
    vision = nn.Sequential(nn.Flatten(), nn.Linear(C * H * W, 16))
    return ModularModel(vision, feat_dim=16, n_slots=N_SLOTS, n_classes=n_classes, d_model=16,
                        seq_model=seq_model, view_agg="mean")


SHAPE = DataShape(total_units=40, batch_size=4, world_size=1, accumulate_grad_batches=1, num_epochs=2)


def _loss_cfg(**kw):
    base = dict(use_balanced_weights=True, step_time_weighting="interval",
                step_weight_max_years=10.0, step_weight_last_gap=2.0)
    base.update(kw)
    return LossConfig(**base)


def _batch(ages, labels, risk=None, case_dt=None, seed=0):
    """ages: per subject, the age at each step (time order). Columns: [risk], age, [case_dt]."""
    g = torch.Generator().manual_seed(seed)
    T = torch.tensor([len(a) for a in ages])
    seq_ids = torch.repeat_interleave(torch.arange(len(ages)), T)
    slot_ids = torch.cat([torch.arange(len(a)) for a in ages])
    cols = []
    if risk is not None:
        cols.append(torch.tensor([v for r in risk for v in r], dtype=torch.float32))
    cols.append(torch.tensor([v for a in ages for v in a], dtype=torch.float32))
    if case_dt is not None:
        cols.append(torch.tensor([v for c in case_dt for v in c], dtype=torch.float32))
    frames = torch.randn(int(T.sum()), K, C, H, W, generator=g)
    return PDBatch(frames=frames, seq_ids=seq_ids, slot_ids=slot_ids, lengths=T,
                   labels=torch.tensor(labels), subject_ids=[f"s{i}" for i in range(len(ages))],
                   risk_properties=torch.stack(cols, 1))


AGES = [[50., 53., 55., 60.], [40., 43.], [70.], [61., 62., 66.]]
LABELS = [1, 0, 0, 1]


def _manual(per_token, b, w):
    out = []
    for s in range(b.size):
        m = b.seq_ids == s
        ws = w[m]
        out.append((per_token[m] * ws).sum() / ws.sum() if ws.sum() > 0 else per_token[m].mean())
    return torch.stack(out).mean()


def test_classification_loss_is_the_weighted_mean():
    torch.manual_seed(0)
    m = PDClassificationModule(_model("causal_gru"), [20, 10], SHAPE, num_classes=1, loss_cfg=_loss_cfg())
    b = _batch(AGES, LABELS)
    out = m(*b.model_args())
    logits, targets, _ = m._split_outputs(out, b)
    loss = m._loss(m.criterion, logits, targets, b)
    per_tok = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=m.criterion.pos_weight,
                                                 reduction="none").view(-1)
    w = interval_step_weights(b.risk_properties[:, 0], b.seq_ids, b.slot_ids, b.size, 10.0, 2.0)
    assert w.tolist() == [1., 2., 5., 2., 3., 2., 2., 1., 4., 2.]
    assert float(loss) == pytest.approx(float(_manual(per_tok, b, w)), rel=1e-5)
    off = PDClassificationModule(_model("causal_gru"), [20, 10], SHAPE, num_classes=1,
                                 loss_cfg=LossConfig(use_balanced_weights=True))
    off.load_state_dict(m.state_dict())
    assert float(off._loss(off.criterion, logits, targets, b)) != pytest.approx(float(loss))


def test_with_window_labels_and_val_at_columns():
    """risk_dt in column 0, age in column 1, case_dt last: each feature reads its own column."""
    torch.manual_seed(0)
    risk = [[12., 9., 7., 2.], [30., 30.], [30.], [8., 7., 3.]]
    cdt = [[-12., -9., -7., -2.], [-9., -6.], [-1.], [-8., -7., -3.]]
    lc = _loss_cfg(step_label_window=5.0, step_weight_age_column=1)
    m = PDClassificationModule(_model("causal_gru"), [20, 10], SHAPE, num_classes=1, loss_cfg=lc,
                               eval_cfg=EvalConfig(at_horizons=(1, 3), at_n_risk_columns=2))
    b = _batch(AGES, LABELS, risk=risk, case_dt=cdt)
    out = m(*b.model_args())
    logits, targets, _ = m._split_outputs(out, b)
    labels, keep = targets
    assert labels.view(-1).tolist() == [0., 0., 0., 1., 0., 0., 0., 0., 0., 1.]
    loss = m._loss(m.criterion, logits, targets, b)
    per_tok = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=m.criterion.pos_weight,
                                                 reduction="none").view(-1)
    w = interval_step_weights(b.risk_properties[:, 1], b.seq_ids, b.slot_ids, b.size, 10.0, 2.0)
    assert float(loss) == pytest.approx(float(_manual(per_tok, b, w)), rel=1e-5)
    assert torch.equal(m._at_times(b), b.risk_properties[:, 2])


def test_risk_model_loss_is_weighted():
    from src.utils.training_utils.pd_training.modules.risk import PDRiskModule
    torch.manual_seed(0)
    cuts = (2.0, 5.0, 10.0)
    risk = [[12., 9., 7., 2.], [30., 30.], [30.], [8., 7., 3.]]
    m = PDRiskModule(_model("causal_gru", n_classes=len(cuts) + 1), [20, 10], SHAPE,
                     RiskConfig(interval_cuts=cuts, horizon=5.0), loss_cfg=_loss_cfg(step_weight_age_column=1))
    b = _batch(AGES, LABELS, risk=risk)
    out = m(*b.model_args())
    logits, targets, _ = m._split_outputs(out, b)
    loss = m._loss(m.criterion, logits, targets, b)
    per_tok, valid = m.criterion.elementwise(logits, *targets)
    assert bool(valid.all())
    w = interval_step_weights(b.risk_properties[:, 1], b.seq_ids, b.slot_ids, b.size, 10.0, 2.0)
    assert float(loss) == pytest.approx(float(_manual(per_tok, b, w)), rel=1e-5)


def test_refusals():
    with pytest.raises(ValueError, match="per-step"):
        PDClassificationModule(_model("gru"), [20, 10], SHAPE, num_classes=1, loss_cfg=_loss_cfg())
    with pytest.raises(ValueError, match="step_time_weighting must be"):
        PDClassificationModule(_model("causal_gru"), [20, 10], SHAPE, num_classes=1,
                               loss_cfg=_loss_cfg(step_time_weighting="linear"))
    m = PDClassificationModule(_model("causal_gru"), [20, 10], SHAPE, num_classes=1,
                               loss_cfg=_loss_cfg(step_weight_age_column=3))
    b = _batch(AGES, LABELS)
    out = m(*b.model_args())
    logits, targets, _ = m._split_outputs(out, b)
    with pytest.raises(ValueError, match="needs each step's age"):
        m._loss(m.criterion, logits, targets, b)


def test_short_fit():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    def batches(n, seed):
        out = []
        for i in range(n):
            ages = [list(np.cumsum(rng.uniform(1, 4, int(rng.integers(1, 6)))) + 45) for _ in range(6)]
            out.append(_batch(ages, [1, 0, 1, 0, 0, 1], seed=seed * 100 + i))
        return out

    m = PDClassificationModule(_model("causal_gru"), [20, 10], SHAPE, num_classes=1, loss_cfg=_loss_cfg())
    loader = lambda bs: torch.utils.data.DataLoader(bs, batch_size=None, collate_fn=lambda x: x)
    trainer = L.Trainer(max_epochs=2, accelerator="cpu", logger=False, enable_checkpointing=False,
                        enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(m, loader(batches(4, 0)), loader(batches(2, 1)))
    assert math.isfinite(float(trainer.callback_metrics["val/loss"]))
    assert any("Step time weighting" in line for line in m.describe())
