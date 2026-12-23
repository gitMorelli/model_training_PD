"""val_at{X} metrics: prediction at each subject's last questionnaire more than X years before diagnosis.

Run from the repository root:
    python -m pytest -q --noconftest src/utils/training_utils/tests/test_val_at_horizons.py
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.overrides import TorchFunctionMode

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger

from src.utils.data_loading.pd_shared_helpers import get_risk_properties
from src.utils.training_utils.pd_training.batch import PDBatch
from src.utils.training_utils.pd_training.callbacks.smoothing import SmoothedMetric
from src.utils.training_utils.pd_training.config import DataShape, EvalConfig, LossConfig
from src.utils.training_utils.pd_training.metrics.at_horizon import (AtHorizonScore, at_metric_names,
                                                                    last_step_before)
from src.utils.training_utils.pd_training.modules.classification import PDClassificationModule

K, C, H, W, N_SLOTS = 2, 1, 4, 4, 13
NAN = float("nan")


def _model(seq_model):
    from src.utils.models.joint_models.ModularModel import ModularModel
    vision = nn.Sequential(nn.Flatten(), nn.Linear(C * H * W, 16))
    return ModularModel(vision, feat_dim=16, n_slots=N_SLOTS, n_classes=1, d_model=16,
                        seq_model=seq_model, view_agg="mean")


def _module(seq_model="causal_gru", horizons=(1, 3, 5), n_risk=0):
    shape = DataShape(total_units=40, batch_size=4, world_size=1, accumulate_grad_batches=1, num_epochs=2)
    return PDClassificationModule(_model(seq_model), [20, 20], shape, num_classes=1,
                                  loss_cfg=LossConfig(use_balanced_weights=True),
                                  eval_cfg=EvalConfig(at_horizons=horizons, at_n_risk_columns=n_risk))


def _batch(case_dts, labels, seed=0, risk=None):
    """case_dts: per subject, the case_dt of each step (time order); risk: optional first column."""
    g = torch.Generator().manual_seed(seed)
    T = torch.tensor([len(t) for t in case_dts])
    seq_ids = torch.repeat_interleave(torch.arange(len(case_dts)), T)
    slot_ids = torch.cat([torch.arange(len(t)) for t in case_dts])
    cdt = torch.tensor([v for t in case_dts for v in t], dtype=torch.float32).unsqueeze(1)
    rp = cdt if risk is None else torch.cat([torch.full_like(cdt, risk), cdt], 1)
    frames = torch.randn(int(T.sum()), K, C, H, W, generator=g)
    return PDBatch(frames=frames, seq_ids=seq_ids, slot_ids=slot_ids, lengths=T,
                   labels=torch.tensor(labels), subject_ids=[f"s{i}" for i in range(len(case_dts))],
                   risk_properties=rp)


# MARK: pure parts
def test_last_step_before():
    times = torch.tensor([-12., -6., -2.5, -0.5, -8., NAN, -4., -1., 0.5])
    seq = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2])
    assert last_step_before(times, seq, 3, -3).tolist() == [1, 6, -1]      # strict: -3 itself not taken
    assert last_step_before(times, seq, 3, -1).tolist() == [2, 6, -1]
    assert last_step_before(times, seq, 3, 0).tolist() == [3, 6, 7]
    assert last_step_before(times, seq, 4, -20).tolist() == [-1, -1, -1, -1]


def test_score_matches_sklearn_and_mean_skips_single_class():
    rng = np.random.default_rng(0)
    s = torch.tensor(rng.random(60), dtype=torch.float32)
    y = torch.tensor(rng.integers(0, 2, 60))
    h = torch.tensor([0] * 25 + [1] * 25 + [2] * 10)
    y[50:] = 0                                                       # horizon 2: one class only
    pr0, pr1 = AtHorizonScore(3, "pr", 0), AtHorizonScore(3, "pr", 1)
    roc0, pr2 = AtHorizonScore(3, "roc", 0), AtHorizonScore(3, "pr", 2)
    mean_pr, mean_roc = AtHorizonScore(3, "pr"), AtHorizonScore(3, "roc")
    for m in (pr0, pr1, roc0, pr2, mean_pr, mean_roc):
        m.update(s[:30], y[:30], h[:30]); m.update(s[30:], y[30:], h[30:])
    ap = [average_precision_score(y[h == i], s[h == i]) for i in (0, 1)]
    au = [roc_auc_score(y[h == i], s[h == i]) for i in (0, 1)]
    assert float(pr0.compute()) == pytest.approx(ap[0], abs=1e-5)
    assert float(pr1.compute()) == pytest.approx(ap[1], abs=1e-5)
    assert float(roc0.compute()) == pytest.approx(au[0], abs=1e-5)
    assert math.isnan(float(pr2.compute()))
    assert float(mean_pr.compute()) == pytest.approx(np.mean(ap), abs=1e-5)
    assert float(mean_roc.compute()) == pytest.approx(np.mean(au), abs=1e-5)
    assert math.isnan(float(AtHorizonScore(2, "pr").compute()))
    assert at_metric_names([1, 2.5]) == ["val_at1/pr_auc", "val_at1/roc_auc", "val_at2.5/pr_auc",
                                         "val_at2.5/roc_auc", "val_at/pr_auc_mean", "val_at/roc_auc_mean"]


def test_loader_appends_raw_case_dt_last():
    df = pd.DataFrame({"unique_id": ["a_1"], "_risk_dt_dateq2_0": [4.0], "_risk_dt_dateq5_0": [1.0],
                       "case_dt_dateq2": [-6.0], "case_dt_dateq5": [np.nan],
                       "_case_dt_dateq2_0": [0.3]})                         # normalised copy: not used
    both = get_risk_properties("a_1", df, {"risk_columns": ["risk_dt_dateq*"], "val_at_horizons": [3]}, [2, 5])
    assert both.shape == (2, 2) and both[0].tolist() == [4.0, -6.0]
    assert both[1, 0] == 1.0 and math.isnan(float(both[1, 1]))
    only_at = get_risk_properties("a_1", df, {"val_at_horizons": [3]}, [2])
    assert only_at.tolist() == [[-6.0]]
    only_risk = get_risk_properties("a_1", df, {"risk_columns": ["risk_dt_dateq*"]}, [2])
    assert only_risk.tolist() == [[4.0]]
    assert get_risk_properties("a_1", df, {}, [2]) is None


# MARK: module
CASE_DTS = [[-12., -6., -2.5, -0.5], [-8., -4., -1.], [-0.5], [-15., -9., -7.]]
LABELS = [1, 0, 0, 1]


def _collected(m):
    s = torch.cat(m.at_metrics["pr_mean"].scores)
    y = torch.cat(m.at_metrics["pr_mean"].labels)
    h = torch.cat(m.at_metrics["pr_mean"].hidx)
    return s, y, h


@pytest.mark.parametrize("seq_model,shared_backbone", [("causal_gru", True), ("gru", True), ("gru", False)])
def test_scores_are_the_prefix_predictions(seq_model, shared_backbone):
    torch.manual_seed(0)
    m = _module(seq_model, horizons=(1, 5), n_risk=1)
    m.eval()
    if not shared_backbone:                                            # generic path: whole forward per cut
        m._image_features = lambda b: None
    b = _batch(CASE_DTS, LABELS, risk=9.0)
    m.log = lambda *a, **k: None                                       # no trainer here
    with torch.no_grad():
        out = m.model(*b.model_args())
        tok = out[0] if isinstance(out, tuple) else None
        m._update_at_metrics(b, tok, b.size)
        prefixes = m.model.forward_prefixes(*b.model_args())           # every step's prefix prediction
    s, y, h = _collected(m)
    times = b.risk_properties[:, -1]
    for i, x in enumerate((1, 5)):
        idx = last_step_before(times, b.seq_ids, b.size, -x)
        sel = idx[idx >= 0]
        expected = torch.sigmoid(prefixes[sel].view(-1))
        np.testing.assert_allclose(s[h == i].numpy(), expected.numpy(), rtol=1e-5, atol=1e-6)
        assert y[h == i].tolist() == [LABELS[j] for j in range(4) if idx[j] >= 0]
    # at 5 years: subject 1 (-8) and 3 (-7) and 0 (-6); subject 2 has nothing before -5
    assert int((h == 1).sum()) == 3


def test_missing_column_warns_and_skips(capsys):
    m = _module(n_risk=1)                                              # expects 2 columns
    b = _batch(CASE_DTS, LABELS)                                      # only 1
    m.log = lambda *a, **k: None
    m._update_at_metrics(b, torch.zeros(b.seq_ids.numel(), 1), b.size)
    assert "val_at metrics" in capsys.readouterr().out
    assert not m.at_metrics["pr_mean"].scores


def test_fit_logs_all_tags_and_smooth(tmp_path):
    torch.manual_seed(0)
    rng = np.random.default_rng(1)

    def batches(n, seed):
        out = []
        for i in range(n):
            dts, labels = [], []
            for s in range(6):
                T = int(rng.integers(2, 7))
                start = float(rng.uniform(-20, -6))
                dts.append([start + 2.5 * k for k in range(T)])
                labels.append(1 if s % 2 == 0 else 0)
            out.append(_batch(dts, labels, seed=seed * 100 + i))
        return out

    m = _module("causal_gru", horizons=(1, 3, 5))
    smooth = SmoothedMetric("val_at/pr_auc_mean", window=2)
    logger = TensorBoardLogger(save_dir=str(tmp_path), name="", version="v")
    loader = lambda bs: torch.utils.data.DataLoader(bs, batch_size=None, collate_fn=lambda x: x)
    trainer = L.Trainer(max_epochs=2, accelerator="cpu", logger=logger, enable_checkpointing=False,
                        enable_progress_bar=False, enable_model_summary=False, callbacks=[smooth])
    trainer.fit(m, loader(batches(4, 0)), loader(batches(3, 1)))
    for name in at_metric_names((1, 3, 5)):
        assert name in trainer.callback_metrics, name
    assert "val_at/pr_auc_mean_smooth" in trainer.callback_metrics
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(logger.log_dir); acc.Reload()
    assert set(at_metric_names((1, 3, 5))) <= set(acc.Tags()["scalars"])


def test_stopping_metric_rules():
    from src.scripts.train_PD_model import resolve_stopping_mode
    on, off = SimpleNamespace(at_horizons=(1.0, 3.0, 5.0)), SimpleNamespace(at_horizons=())
    for metric in ("val_at3/pr_auc", "val_at1/roc_auc", "val_at/pr_auc_mean", "val_at/roc_auc_mean"):
        assert resolve_stopping_mode(metric, on) == "max"
    with pytest.raises(ValueError, match="val_at_horizons"):
        resolve_stopping_mode("val_at/pr_auc_mean", off)
    with pytest.raises(ValueError, match="not in val_at_horizons"):
        resolve_stopping_mode("val_at2/pr_auc", on)
    with pytest.raises(ValueError, match="Unknown stopping_metric"):
        resolve_stopping_mode("val_at3/pr_auc_mean", on)


def test_risk_model_scores_the_risk_at_its_horizon():
    """PDRiskModule inherits the metrics; the score is its risk within risk_horizon, column 0 the risk time."""
    from src.utils.models.joint_models.ModularModel import ModularModel
    from src.utils.training_utils.pd_training.config import RiskConfig
    from src.utils.training_utils.pd_training.modules.risk import PDRiskModule
    from src.utils.training_utils.pd_training.losses.risk import risk_logit, horizon_index
    torch.manual_seed(0)
    cuts = (2.0, 5.0, 10.0)
    vision = nn.Sequential(nn.Flatten(), nn.Linear(C * H * W, 16))
    net = ModularModel(vision, feat_dim=16, n_slots=N_SLOTS, n_classes=len(cuts) + 1, d_model=16,
                       seq_model="causal_gru", view_agg="mean")
    shape = DataShape(total_units=40, batch_size=4, world_size=1, accumulate_grad_batches=1, num_epochs=1)
    m = PDRiskModule(net, [20, 20], shape, RiskConfig(interval_cuts=cuts, horizon=5.0),
                     eval_cfg=EvalConfig(at_horizons=(1, 5), at_n_risk_columns=1))
    m.eval(); m.log = lambda *a, **k: None
    b = _batch(CASE_DTS, LABELS, risk=3.0)
    with torch.no_grad():
        tok, _ = m.model(*b.model_args())
        m._update_at_metrics(b, tok, b.size)
    s, y, h = _collected(m)
    idx = last_step_before(b.risk_properties[:, -1], b.seq_ids, b.size, -1)
    expected = torch.sigmoid(risk_logit(tok[idx[idx >= 0]], horizon_index(cuts, 5.0))).view(-1)
    np.testing.assert_allclose(s[h == 0].numpy(), expected.numpy(), rtol=1e-5, atol=1e-6)


# MARK: mask of the missing views
def _masked_batch():
    b = _batch(CASE_DTS, LABELS)
    b.view_mask = torch.ones(b.seq_ids.numel(), K, dtype=torch.bool)
    b.view_mask[1, 0] = b.view_mask[5, 1] = False                      # one missing view
    b.view_mask[9] = False                                             # a step with no view at all
    return b


@pytest.mark.parametrize("seq_model", ["gru", "causal_gru"])
def test_view_mask_reaches_the_model_without_covariates(seq_model):
    """Missing views are ignored whatever their pixels are, and a horizon that keeps every step gives
    exactly the prediction behind val/pr_auc."""
    torch.manual_seed(0)
    m = _module(seq_model, horizons=(-100, 1)); m.eval(); m.log = lambda *a, **k: None
    b = _masked_batch()
    with torch.no_grad():
        out = m(*b.model_args(), **m._covariates(b))
        tok, final = out if isinstance(out, tuple) else (None, out)
        m._update_at_metrics(b, tok, b.size)
        b.frames = b.frames.clone()
        b.frames[~b.view_mask] = 50.0
        again = m(*b.model_args(), **m._covariates(b))
        again = again[1] if isinstance(again, tuple) else again
    torch.testing.assert_close(final, again)
    s, _, h = _collected(m)
    np.testing.assert_allclose(s[h == 0].numpy(), torch.sigmoid(final.view(-1)).numpy(), rtol=1e-5, atol=1e-6)


def test_model_without_view_mask_argument(capsys):
    class Plain(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(1, 1)

        def forward(self, frames, seq_ids, slot_ids, lengths, local_properties=None, global_properties=None):
            return self.lin(lengths.float().unsqueeze(1))
    shape = DataShape(total_units=40, batch_size=4, world_size=1, accumulate_grad_batches=1, num_epochs=2)
    m = PDClassificationModule(Plain(), [20, 20], shape, num_classes=1, loss_cfg=LossConfig(use_balanced_weights=True))
    assert "no view_mask argument" in capsys.readouterr().out
    b = _masked_batch()
    assert m(*b.model_args(), **m._covariates(b)).shape == (4, 1)


# MARK: GPU
class _NoRepeatedWrites(TorchFunctionMode):
    """x[index] = values with repeated indices keeps the last value on CPU but an arbitrary one on GPU:
    here it is an error, so that the tests on CPU see it too."""
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.__setitem__ and isinstance(args[2], torch.Tensor) and args[2].numel() > 1:
            index = args[1] if isinstance(args[1], tuple) else (args[1],)
            if all(isinstance(i, torch.Tensor) and i.dtype != torch.bool for i in index):
                rows = torch.stack([i.reshape(-1) for i in index], 1)
                assert len(torch.unique(rows, dim=0)) == len(rows), "repeated indices in an assignment"
        return func(*args, **(kwargs or {}))


def test_the_guard_sees_repeated_writes():
    with _NoRepeatedWrites(), pytest.raises(AssertionError, match="repeated"):
        torch.zeros(3)[torch.tensor([0, 0, 1])] = torch.tensor([1., 2., 3.])


@pytest.mark.parametrize("cut", [-1.0, -3.0, -5.0, 100.0])
def test_last_step_is_written_once_per_subject(cut):
    g = torch.Generator().manual_seed(0)
    seq = torch.randint(0, 40, (300,), generator=g)                     # steps in any order, some subjects absent
    times = torch.rand(300, generator=g) * 25 - 20
    times[::17] = NAN
    with _NoRepeatedWrites():
        idx = last_step_before(times, seq, 45, cut)
    for s in range(45):
        ok = [(float(times[i]), i) for i in range(300) if seq[i] == s and times[i] < cut]
        assert int(idx[s]) == (max(ok)[1] if ok else -1)


@pytest.mark.parametrize("seq_model", ["gru", "causal_gru"])
def test_validation_has_no_repeated_writes(seq_model):
    m = _module(seq_model, horizons=(1, 5)); m.eval(); m.log = lambda *a, **k: None
    b = _masked_batch()
    with torch.no_grad(), _NoRepeatedWrites():
        out = m(*b.model_args(), **m._covariates(b))
        m._update_at_metrics(b, out[0] if isinstance(out, tuple) else None, b.size)
        m.model.forward_prefixes(*b.model_args(), **m._covariates(b))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_last_step_is_the_same_on_gpu():
    g = torch.Generator().manual_seed(0)
    seq = torch.arange(500).repeat_interleave(10)
    times = torch.rand(5000, generator=g) * 25 - 20
    assert torch.equal(last_step_before(times, seq, 500, -1.0), last_step_before(times.cuda(), seq.cuda(), 500, -1.0).cpu())
