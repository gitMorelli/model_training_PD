"""cross_sectional_train with a representation file: the loader must give one-step sequences.

    python -m pytest -q --noconftest src/utils/data_loading/tests/test_rep_cross_sectional.py
"""
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import src.utils.data_loading.pattern_sampling as ps
from src.utils.data_loading.rep_dataloaders import prepare_rep_dataloaders

D, VIEWS = 6, {"X_window": 2, "digit_window": 1}
# subject -> questionnaires with a representation
STEPS = {"c_1": [1, 3, 5], "k1_1": [1, 3, 5, 7], "k2_1": [3], "c_2": [2, 4], "k3_2": [2, 4, 6]}


def loaders(**params):
    rng = np.random.default_rng(0)
    rows = [dict(subject_id=u, label=int(u[0] == "c"), q=q, modality=m, modality_index=i,
                 rep=rng.normal(size=D).astype("float32"), split=split)
            for split in ("train", "val") for u, qs in STEPS.items() for q in qs
            for m, n in VIEWS.items() for i in range(n)]
    bank = np.zeros((len(STEPS), 13), dtype=bool)
    for r, qs in enumerate(STEPS.values()):
        bank[r, [q - 1 for q in qs]] = True
    sampler = ps.PatternSampler(bank, list(STEPS), {})
    train_df = pd.DataFrame({"unique_id": list(STEPS)})
    return prepare_rep_dataloaders(pd.DataFrame(rows), train_df, params, VIEWS, batch_size=4,
                                   splits=("train", "val"), pattern_sampler=(sampler, None))


def steps(loader):
    """[(subject, questionnaire)] and the sequence lengths of one epoch."""
    pairs, lengths = [], []
    for b in loader:
        pairs += [(b.subject_ids[i], int(q)) for i, q in zip(b.seq_ids.tolist(), b.slot_ids.tolist())]
        lengths += b.lengths.tolist()
    return pairs, lengths


ALL = sorted((u, q) for u, qs in STEPS.items() for q in qs)


def test_sequences_without_the_option():
    for split in ("train", "val"):
        pairs, lengths = steps(loaders()[split])
        assert len(lengths) == len(STEPS) and max(lengths) == 4 and len(pairs) == len(ALL)


def test_validation_has_every_step_once():
    ld = loaders(cross_sectional_train=True, cross_sectional_steps_per_subject=1)["val"]
    pairs, lengths = steps(ld)
    assert set(lengths) == {1} and len({q for _, q in pairs}) > 1
    assert len(pairs) == len(ALL) and len(set(pairs)) == len(ALL)


@pytest.mark.parametrize("k", [1, 3])
def test_training_draws_k_steps_per_subject(k):
    ld = loaders(cross_sectional_train=True, cross_sectional_steps_per_subject=k)["train"]
    epochs = []
    for epoch in range(6):
        ld.sampler.set_epoch(epoch)
        pairs, lengths = steps(ld)
        assert set(lengths) == {1}
        assert Counter(u for u, _ in pairs) == {u: k for u in STEPS}
        epochs.append(sorted(pairs))
    assert len({tuple(e) for e in epochs}) > 1              # other steps in other epochs
    ld.sampler.set_epoch(0)
    ld.sampler._cache = (None, None)
    assert sorted(steps(ld)[0]) == epochs[0]                # same epoch -> same draw


def test_evaluation_predicts_on_the_loader():
    """What PD_model_evaluation does with a cross-sectional model (used to raise in _pack)."""
    from src.utils.models.joint_models.ModularModel import ModularModel
    from src.utils.training_utils import PDClassificationModule
    from src.utils.training_utils.pd_training.config import DataShape
    net = ModularModel(nn.Identity(), feat_dim=D, n_slots=14, n_classes=1, d_model=16,
                       view_agg="hierarchical", view_groups=VIEWS, seq_model="mean")
    m = PDClassificationModule(net, [3, 2], DataShape(total_units=5, batch_size=4), num_classes=1).eval()
    m.predict_cross_sectional = True
    n = 0
    with torch.no_grad():
        for i, b in enumerate(loaders(cross_sectional_train=True, cross_sectional_steps_per_subject=1)["val"]):
            n += m.predict_step(b, i)["tok_probs"].shape[0]
    assert n == len(ALL)
