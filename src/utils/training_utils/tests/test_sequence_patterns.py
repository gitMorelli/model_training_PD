"""SequencePatternLogger writes exactly the questionnaire patterns that were in the batches.

Run from the repository root:
    python -m pytest -q --noconftest src/utils/training_utils/tests/test_sequence_patterns.py
"""
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightning as L

from src.utils.training_utils.pd_training.callbacks.sequence_patterns import SequencePatternLogger
from src.utils.training_utils.pd_training.config import DataShape, EvalConfig, LossConfig
from src.utils.training_utils.pd_training.modules.classification import PDClassificationModule
from test_prior_monitor import K, C, H, W, _modular_model

N_SLOTS = 13


def _batch(patterns, labels, ids):
    """patterns: list of slot lists (0-based) per subject."""
    T = torch.tensor([len(p) for p in patterns])
    seq_ids = torch.repeat_interleave(torch.arange(len(patterns)), T)
    slots = torch.tensor([s for p in patterns for s in p])
    return (torch.randn(int(T.sum()), K, C, H, W), seq_ids, slots, T, torch.tensor(labels),
            torch.ones(len(patterns)), list(ids), ["m"] * len(patterns))


def _expected(rows):
    """{id: (label, set of 1-based q)} -> sorted DataFrame like the callback's."""
    out = []
    for sid in sorted(rows):
        label, qs = rows[sid]
        out.append({"unique_id": sid, "label": label,
                    **{f"q{j}": int(j in qs) for j in range(1, N_SLOTS + 1)}})
    return pd.DataFrame(out)


def _fit(tmp_path, train, val, epochs=2, pattern_epochs=(0,)):
    torch.manual_seed(0)
    shape = DataShape(total_units=64, batch_size=4, world_size=1,
                      accumulate_grad_batches=1, num_epochs=epochs)
    module = PDClassificationModule(_modular_model(), [30, 10], shape, num_classes=1,
                                    loss_cfg=LossConfig(use_balanced_weights=True),
                                    eval_cfg=EvalConfig())
    cb = SequencePatternLogger(str(tmp_path / "ckpt"), epochs=pattern_epochs)
    dl = lambda b: torch.utils.data.DataLoader(b, batch_size=None, collate_fn=lambda x: x)
    L.Trainer(max_epochs=epochs, accelerator="cpu", devices=1, logger=False, callbacks=[cb],
              enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
              num_sanity_val_steps=1).fit(module, dl(train), dl(val))
    return tmp_path / "ckpt"


def test_sequence_patterns_match_batches(tmp_path):
    train = [_batch([[0, 1, 3, 5], [0, 1, 3]], [1, 0], ["A_1", "B_1"]),
             _batch([[2, 9, 12], [12]], [0, 1], ["C_1", "D_1"])]
    val = [_batch([[0, 4], [4, 7, 8]], [1, 0], ["V_1", "W_1"])]
    out = _fit(tmp_path, train, val, epochs=2, pattern_epochs=(0, 1))

    tr = pd.read_csv(out / "sequence_patterns_train_epoch0.csv")
    exp = _expected({"A_1": (1, {1, 2, 4, 6}), "B_1": (0, {1, 2, 4}),
                     "C_1": (0, {3, 10, 13}), "D_1": (1, {13})})
    pd.testing.assert_frame_equal(tr[exp.columns], exp)
    assert tr["n_tokens"].tolist() == [4, 3, 3, 1]
    assert tr["n_times_seen"].tolist() == [1, 1, 1, 1]
    assert (out / "sequence_patterns_train_epoch1.csv").exists()

    va = pd.read_csv(out / "sequence_patterns_val.csv")     # not the sanity-check batch twice
    assert va["unique_id"].tolist() == ["V_1", "W_1"]
    assert va["n_times_seen"].tolist() == [1, 1]
    assert va.loc[1, ["q5", "q8", "q9"]].tolist() == [1, 1, 1]


def test_cross_sectional_items_are_merged(tmp_path):
    # one-step items of the same subject, as cross_sectional_train produces them
    train = [_batch([[0], [3], [5]], [1, 1, 0], ["A_1", "A_1", "B_1"]),
             _batch([[6], [2]], [1, 0], ["A_1", "B_1"])]
    val = [_batch([[0]], [1], ["V_1"])]
    out = _fit(tmp_path, train, val, epochs=1)
    tr = pd.read_csv(out / "sequence_patterns_train_epoch0.csv").set_index("unique_id")
    assert tr.loc["A_1", ["q1", "q4", "q7"]].tolist() == [1, 1, 1]
    assert tr.loc["A_1", "n_tokens"] == 3 and tr.loc["A_1", "n_times_seen"] == 3
    assert tr.loc["B_1", ["q3", "q6"]].tolist() == [1, 1]
    assert not (out / "sequence_patterns_train_epoch1.csv").exists()


# MARK: modalities
VIEWS = ["X_window", "_X_window", "digit_window"]


def _subject_batch(patterns, labels, ids, mask, views=VIEWS, **fields):
    """As the loader's collate gives it: view names per step and the (N, k) view mask."""
    from src.utils.data_loading.pd_shared_helpers import SubjectBatch
    frames, seq, slots, T, y, resized, ids, _ = _batch(patterns, labels, ids)
    frames = torch.randn(len(seq), len(views), 1, 24, 24)
    mask = None if mask is None else torch.tensor(mask, dtype=torch.bool)
    return SubjectBatch(frames, seq, slots, T, y, [1.0] * len(seq), ids, [list(views)] * len(seq), view_mask=mask, **fields)


def test_patterns_per_modality():
    from src.utils.training_utils.pd_training.batch import PDBatch
    from src.utils.training_utils.pd_training.callbacks.sequence_patterns import _Patterns, summarize_patterns
    p = _Patterns(N_SLOTS)
    p.add(PDBatch.from_collate(_subject_batch(
        [[0, 4], [2, 7]], [1, 0], ["A_1", "B_1"],
        [[1, 1, 1], [0, 1, 0],                 # A: q1 all, q5 one of the two X views
         [0, 0, 1], [0, 0, 0]])))              # B: q3 digit only, q8 nothing
    p.add(PDBatch.from_collate(_subject_batch([[9]], [1], ["A_1"], [[0, 0, 1]])))    # another item of A
    df = p.frame().set_index("unique_id")
    on = lambda uid, m: [q for q in range(1, 14) if df.loc[uid, f"{m}q{q}"] == 1]
    assert (on("A_1", ""), on("A_1", "X_"), on("A_1", "digit_")) == ([1, 5, 10], [1, 5], [1, 10])
    assert (on("B_1", ""), on("B_1", "X_"), on("B_1", "digit_")) == ([3, 8], [], [3])
    assert list(df.columns[:16]) == ["label"] + [f"q{q}" for q in range(1, 14)] + ["n_tokens", "n_times_seen"]
    text = summarize_patterns(p.frame())
    assert "steps with X: 66.7%, digit: 66.7% | with no modality: 0.0%" in text      # label 1
    assert "steps with X: 0.0%, digit: 50.0% | with no modality: 50.0%" in text      # label 0


def test_no_modality_columns_without_mask():
    from src.utils.training_utils.pd_training.batch import PDBatch
    from src.utils.training_utils.pd_training.callbacks.sequence_patterns import _Patterns
    p = _Patterns(N_SLOTS)
    p.add(PDBatch.from_collate(_subject_batch([[0]], [1], ["A_1"], None)))
    assert p.frame().columns[-1] == "n_times_seen"
