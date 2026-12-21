"""PriorMonitor: the math, and a short fit with the real ModularModel + TensorBoard.

Run from the repository root:  python -m pytest -q src/utils/training_utils/tests/test_prior_monitor.py
"""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger

from src.utils.training_utils.pd_training.config import DataShape, EvalConfig, LossConfig
from src.utils.training_utils.pd_training.metrics.prior import (
    PriorMonitor, base_rate_bce, bucket_labels, bucketize, effective_prior, logistic_calibration,
    logit_offset, prefix_lengths)
from src.utils.training_utils.pd_training.modules.classification import PDClassificationModule

K, C, H, W, N_SLOTS = 2, 1, 4, 4, 13


# MARK: math
def test_effective_prior():
    assert effective_prior([900, 100]) == pytest.approx(0.1)
    assert effective_prior([900, 100], pos_weight=torch.tensor([9.0])) == pytest.approx(0.5)
    assert effective_prior([900, 100], class_weights=torch.tensor([1.0, 9.0])) == pytest.approx(0.5)
    assert effective_prior([50, 50], pos_weight=torch.tensor([1.0])) == pytest.approx(0.5)


def test_logit_offset_recovers_shift():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(20000, generator=g)
    target = float(torch.sigmoid(z - 2.0).mean())
    assert logit_offset(z, target) == pytest.approx(-2.0, abs=1e-3)


def test_logistic_calibration_recovers_parameters():
    g = torch.Generator().manual_seed(1)
    z = torch.randn(50000, generator=g) * 2
    y = (torch.rand(50000, generator=g) < torch.sigmoid(-1.0 + 0.5 * z)).float()
    a, b = logistic_calibration(z, y)
    assert a == pytest.approx(-1.0, abs=0.05)
    assert b == pytest.approx(0.5, abs=0.03)


def test_base_rate_bce():
    assert base_rate_bce(0.108) == pytest.approx(0.3423, abs=1e-4)


def test_buckets_and_prefix_lengths():
    assert bucket_labels([1, 3, 6, 9]) == ["1-2", "3-5", "6-8", "9+"]
    assert bucketize(torch.tensor([1, 2, 3, 8, 9, 12]), [1, 3, 6, 9]).tolist() == [0, 0, 1, 2, 3, 3]
    seq = torch.tensor([1, 0, 0, 1, 0])
    slot = torch.tensor([5, 3, 0, 2, 7])        # subject 0: slots 0,3,7; subject 1: slots 2,5
    assert prefix_lengths(seq, slot).tolist() == [2, 2, 1, 1, 3]


def test_summary_keys_and_values():
    mon = PriorMonitor([100, 100], pos_weight=torch.tensor([1.0]), min_count=1)
    z = torch.tensor([2.0, 1.0, -1.0, 0.5, -0.5, 0.0])
    y = torch.tensor([1, 1, 0, 0, 0, 0])
    mon.update("val", z, y, lengths=torch.tensor([1, 4, 1, 4, 7, 10]),
               last_slot=torch.tensor([0, 3, 0, 3, 6, 9]))
    s = mon.summarize(head_bias=0.3)
    assert s["prior/train_effective"] == pytest.approx(0.5)
    assert s["prior/val_prevalence"] == pytest.approx(2 / 6)
    assert s["prior/head_bias"] == pytest.approx(0.3)
    assert s["prior/expected_offset"] == pytest.approx(math.log(0.5))   # logit(1/3) - logit(1/2)
    assert s["prior_by_len/val_pos_1-2"] == pytest.approx(float(torch.sigmoid(torch.tensor(2.0))))
    assert "prior_by_len/val_neg_9+" in s


# MARK: end to end
def _modular_model():
    from src.utils.models.joint_models.ModularModel import ModularModel
    vision = nn.Sequential(nn.Flatten(), nn.Linear(C * H * W, 16))
    return ModularModel(vision, feat_dim=16, n_slots=N_SLOTS, n_classes=1,
                        d_model=16, seq_model="gru", view_agg="mean")


def _batches(n_batches, batch_size, seed):
    """Subjects with 1..10 questionnaires at random slots; 1 positive in 4."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_batches):
        T = torch.randint(1, 11, (batch_size,), generator=g)
        slots = [torch.sort(torch.randperm(N_SLOTS, generator=g)[:int(t)]).values for t in T]
        seq_ids = torch.repeat_interleave(torch.arange(batch_size), T)
        labels = (torch.rand(batch_size, generator=g) < 0.25).long()
        labels[0] = 1
        labels[1] = 0
        frames = torch.randn(int(T.sum()), K, C, H, W, generator=g)
        frames += labels[seq_ids].view(-1, 1, 1, 1, 1) * 0.3
        out.append((frames, seq_ids, torch.cat(slots), T, labels,
                    torch.ones(batch_size), list(range(batch_size)), ["m"] * batch_size))
    return out


def _events(log_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(log_dir), size_guidance={"images": 0, "histograms": 0, "scalars": 0})
    acc.Reload()
    return acc.Tags()


def test_fit_writes_prior_diagnostics(tmp_path):
    torch.manual_seed(0)
    train, val = _batches(8, 16, seed=0), _batches(3, 16, seed=1)
    counts = [300, 100]
    shape = DataShape(total_units=sum(counts), batch_size=16, world_size=1,
                      accumulate_grad_batches=1, num_epochs=2)
    module = PDClassificationModule(
        _modular_model(), counts, shape, num_classes=1,
        loss_cfg=LossConfig(use_balanced_weights=True, balancing_factor=1.0),
        eval_cfg=EvalConfig(prior_monitor=True, prior_prefix_batches=2))
    assert module.prior_monitor.pi_train == pytest.approx(0.5)

    logger = TensorBoardLogger(save_dir=str(tmp_path), name="", version="v")
    trainer = L.Trainer(max_epochs=2, accelerator="cpu", devices=1, logger=logger,
                        enable_checkpointing=False, enable_progress_bar=False,
                        enable_model_summary=False, num_sanity_val_steps=1)
    def loader(batches):
        return torch.utils.data.DataLoader(batches, batch_size=None, collate_fn=lambda b: b)
    trainer.fit(module, train_dataloaders=loader(train), val_dataloaders=loader(val))

    tags = _events(logger.log_dir)
    scalars = set(tags["scalars"])
    for key in ("prior/train_effective", "prior/val_prevalence", "prior/val_mean_prob_pos",
                "prior/val_mean_prob_neg", "prior/val_logit_offset", "prior/expected_offset",
                "prior/val_calib_slope", "prior/val_bce_minus_base", "prior/head_bias",
                "prior/train_weighted_mean_prob", "prior/train_mean_prob_pos"):
        assert key in scalars, key
    assert any(t.startswith("prior_by_len/val_neg_") for t in scalars)
    assert any(t.startswith("prior_by_prefix/val_neg_") for t in scalars)
    assert {"prior_hist/val_logits_pos", "prior_hist/val_logits_neg"} <= set(tags["histograms"])
    assert "prior_fig/mean_prob_by_length" in tags["images"]

    # one point per validation run (2 epochs), none from the sanity check
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(logger.log_dir); acc.Reload()
    assert len(acc.Scalars("prior/val_logit_offset")) == 2
