"""matched_training: comparison inside the matched sets, metrics, modules and batches of whole sets.

Run from the repository root:
    python -m pytest -q --noconftest src/utils/training_utils/tests/test_matched_training.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.data_loading.matched_sets import MatchedSetBatchSampler
from src.utils.data_loading.pattern_sampling import PatternSampler
from src.utils.data_loading.rep_dataloaders import PatternEpochSampler
from src.utils.training_utils.pd_training.batch import PDBatch
from src.utils.training_utils.pd_training.config import DataShape, EvalConfig, LossConfig, RiskConfig
from src.utils.training_utils.pd_training.losses.matched import compare_with_controls, mean_over_sets
from src.utils.training_utils.pd_training.metrics.matched import MatchedSetScore
from src.utils.training_utils.pd_training.modules import (PDMatchedClassificationModule, PDMatchedRiskModule,
                                                          PDRiskModule, setup_matched_training)

CUTS = (2., 5., 10.)
N_SLOTS, D = 13, 8


def _rows(seed=0, n_sets=6, n_controls=4, n_q=5, K=4):
    """Rows of n_sets sets, in random order; the case's time to diagnosis is 11, 8.5, 6, 3.5, 1 + set shift."""
    g = torch.Generator().manual_seed(seed)
    case, sets, q, time = [], [], [], []
    for s in range(n_sets):
        for j in range(n_controls + 1):
            for i in range(n_q):
                case.append(float(j == 0)); sets.append(100 + s); q.append(i)
                time.append(11 - 2.5 * i + .3 * s if j == 0 else 40.)        # a control's own time is not used
    p = torch.randperm(len(case), generator=g)
    t = lambda x: torch.tensor(x)[p]
    return torch.randn(len(case), K, generator=g), t(case), t(sets), t(q), t(time)


def _by_hand(logits, case, sets, q, time, cuts):
    out = {}
    for s, i in sorted({(int(a), int(b)) for a, b in zip(sets, q)}):
        m = (sets == s) & (q == i)
        t = float(time[m & (case == 1)][0])
        k = sum(t >= c for c in cuts)
        x, c = logits[m, k], case[m] == 1
        nll = -torch.log(torch.exp(x[c]).sum() / torch.exp(x).sum())
        out[(s, i)] = (float(nll), float((x[c] > x[~c]).float().mean()), k)
    return out


# MARK: comparison
def test_matches_a_loop_and_the_interval_is_the_cases():
    rows = _rows()
    c = compare_with_controls(*rows, torch.tensor(CUTS))
    ref = _by_hand(*rows, CUTS)
    np.testing.assert_allclose(c.nll.numpy(), [v[0] for v in ref.values()], rtol=1e-5)
    np.testing.assert_allclose(c.concordance.numpy(), [v[1] for v in ref.values()], rtol=1e-6)
    assert c.interval.tolist() == [v[2] for v in ref.values()] and set(c.interval.tolist()) == {0, 1, 2, 3}
    assert c.set_ids.tolist() == [k[0] for k in ref]


def test_what_a_set_shares_cancels_and_incomplete_comparisons_are_left_out():
    logits, case, sets, q, time = _rows(1)
    cuts = torch.tensor(CUTS)
    a = compare_with_controls(logits, case, sets, q, time, cuts).nll
    b = compare_with_controls(logits + 3. * (sets[:, None] % 7) + q[:, None], case, sets, q, time, cuts).nll
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    drop = ((sets == 100) & (q == 0) & (case == 1)) | ((sets == 101) & (q == 1) & (case == 0))   # no case / no control
    time = torch.where((sets == 102) & (q == 2), float("nan"), time)                             # no date
    keep = ~drop
    c = compare_with_controls(logits[keep], case[keep], sets[keep], q[keep], time[keep], cuts)
    assert len(c.nll) == len(a) - 3 and torch.isfinite(c.nll).all()


def test_every_set_has_the_same_weight():
    v, s = torch.tensor([1., 1., 1., 5.]), torch.tensor([7, 7, 7, 9])
    assert float(mean_over_sets(v, s)) == 3.0


def test_extreme_scores_have_finite_loss_and_gradient():
    logits, case, sets, q, time = _rows(2)
    logits = (logits * 300).requires_grad_()
    c = compare_with_controls(logits, case, sets, q, time, torch.tensor(CUTS))
    mean_over_sets(c.nll, c.set_ids).backward()
    assert torch.isfinite(c.nll).all() and torch.isfinite(logits.grad).all()


def test_metric_does_not_depend_on_the_batches():
    rows = _rows(3)
    ref = _by_hand(*rows, CUTS)
    def auc(k=None):
        per_set = pd.DataFrame([(s, v[1]) for (s, _), v in ref.items() if k is None or v[2] == k])
        return per_set.groupby(0)[1].mean().mean()
    for kw, expected in (({}, auc()), ({"interval": 1}, auc(1))):
        for parts in (1, 7):
            m = MatchedSetScore("auc", CUTS, **kw)
            for idx in torch.arange(len(rows[0])).chunk(parts):
                m.update(*[r[idx] for r in rows])
            assert float(m.compute()) == pytest.approx(expected, abs=1e-6)
    m = MatchedSetScore("auc", CUTS)
    m.update(*[r[:1] for r in rows])
    assert math.isnan(float(m.compute()))


# MARK: modules
def _model(seq_model, n_out):
    from src.utils.models.joint_models.ModularModel import ModularModel
    return ModularModel(nn.Identity(), feat_dim=D, n_slots=N_SLOTS, n_classes=n_out, d_model=16,
                        seq_model=seq_model, view_agg="mean")


def _module(kind, seq_model="causal_gru", seed=0, **loss):
    torch.manual_seed(seed)
    shape = DataShape(total_units=10, batch_size=4, world_size=1, accumulate_grad_batches=1, num_epochs=2)
    kw = dict(loss_cfg=LossConfig(**loss), eval_cfg=EvalConfig())
    if kind == "classifier":
        return PDMatchedClassificationModule(_model(seq_model, 1), [100, 10], shape, **kw)
    cls = PDMatchedRiskModule if kind == "risk" else PDRiskModule
    return cls(_model(seq_model, len(CUTS) + 1), [100, 10], shape,
               risk_cfg=RiskConfig(interval_cuts=CUTS, horizon=5, eval_horizons=(5,)), **kw)


def _batch(n_sets=4, n_controls=3, T=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = n_sets * (n_controls + 1)
    ids = [f"{i}_{i // (n_controls + 1)}" for i in range(n)]
    labels = torch.tensor([int(i % (n_controls + 1) == 0) for i in range(n)])
    time = torch.tensor([11 - 2.5 * t if labels[i] else 40. for i in range(n) for t in range(T)])
    return PDBatch(frames=torch.randn(n * T, 2, D, generator=g), seq_ids=torch.arange(n).repeat_interleave(T),
                   slot_ids=torch.arange(T).repeat(n), lengths=torch.full((n,), T), labels=labels,
                   subject_ids=ids, risk_properties=time[:, None])


@pytest.mark.parametrize("kind, seq_model", [("risk", "causal_gru"), ("classifier", "causal_gru"), ("classifier", "gru")])
def test_modules_learn_and_the_anchor_does_not_change_the_loss(kind, seq_model):
    m, b = _module(kind, seq_model), _batch()
    b.frames[b.labels[b.seq_ids] == 1] += 1.0
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    def loss():
        logits, targets, _ = m._split_outputs(m.model(*b.model_args()), b)
        return m._loss(None, logits, targets, b)
    m.train()
    first = float(loss().detach())
    for _ in range(40):
        opt.zero_grad(); loss().backward(); opt.step()
    m.eval()
    with torch.no_grad():
        last = float(loss())
        m.control_mean += 5.
        assert float(loss()) == pytest.approx(last, abs=1e-4)
    assert last < 0.5 * first


def test_anchor_puts_the_controls_at_the_baseline():
    m, b = _module("risk"), _batch(n_sets=8)
    for layer in m.modules():
        if isinstance(layer, nn.Dropout):
            layer.p = 0.0
    m.train()
    for _ in range(30):
        logits, targets, _ = m._split_outputs(m.model(*b.model_args()), b)
        m._loss(None, logits, targets, b)
    base = m.baseline_hazards()
    assert float(1 - torch.prod(1 - base)) == pytest.approx(10 / 110, rel=1e-4)        # the share of cases
    rows = m._matched_rows(logits.detach(), b)
    c = compare_with_controls(*rows, torch.tensor(CUTS))
    s = rows[0][c.rows].gather(1, c.row_interval[:, None])[:, 0]
    ctrl = rows[1][c.rows] == 0
    for k in range(len(CUTS) + 1):
        assert float(s[ctrl & (c.row_interval == k)].mean()) == pytest.approx(float(torch.logit(base[k])), abs=0.01)


def test_checkpoint_round_trip(tmp_path):
    import lightning as L
    from torch.utils.data import DataLoader
    m, b = _module("risk"), _batch()
    dl = DataLoader([b], batch_size=None, collate_fn=lambda x: x)
    tr = L.Trainer(max_epochs=2, accelerator="cpu", logger=False, enable_checkpointing=False,
                   enable_progress_bar=False, enable_model_summary=False)
    tr.fit(m, dl, dl)
    for name in ("val_set/auc", "val_set/top1", "val_set/loss", "val_set_2-5y/auc", "val_h5/roc_auc"):
        assert name in tr.callback_metrics, name
    assert float(tr.callback_metrics["val/loss"]) == pytest.approx(float(tr.callback_metrics["val_set/loss"]), abs=1e-4)
    path = str(tmp_path / "m.ckpt")
    tr.save_checkpoint(path)
    torch.serialization.add_safe_globals([DataShape, LossConfig, EvalConfig, RiskConfig])
    r = PDMatchedRiskModule.load_from_checkpoint(path, model=_model("causal_gru", 4), weights_only=False)
    torch.testing.assert_close(r.anchor(), m.anchor())
    torch.testing.assert_close(r.baseline_hazards(), m.baseline_hazards())


def test_a_risk_model_must_be_per_step():
    with pytest.raises(ValueError, match="causal"):
        _module("risk", "gru")


# MARK: options
GOOD = dict(matched_training="risk", representation_file_path="r.parquet", case_pattern_matching="random_controls",
            time_axis="case", censor_time="pre_diagnosis", manage_cases_selected_as_controls="convert",
            risk_columns=["risk_dt_dateq*"], num_classes=1)


def test_options():
    assert setup_matched_training({"censor_time": "all"}) == {"censor_time": "all"}      # off: nothing is touched
    assert setup_matched_training(dict(GOOD))["risk_model"] is True
    assert setup_matched_training(dict(GOOD, matched_training="classifier"))["risk_model"] is False
    for key, bad in (("representation_file_path", None), ("case_pattern_matching", "own"), ("censor_time", "all"),
                     ("manage_cases_selected_as_controls", None), ("risk_columns", None), ("balanced_data", True),
                     ("matched_training", "sets")):
        with pytest.raises(ValueError, match="matched_training"):
            setup_matched_training(dict(GOOD, **{key: bad}))


# MARK: batches
class _DS:
    """What PatternEpochSampler reads of a RepSequenceDataset."""
    names = ["X_window"]

    def __init__(self, items):
        self.items = items


def _sampler(split, n_sets=9, n_controls=5, two_cases=False, no_case=()):
    rows, items = [], []
    for s in range(n_sets):
        for j in range(n_controls + 1):
            uid, case = f"{s * 10 + j}_{s}", j == 0
            qs = range(1, 9) if case else range(1 + j % 3, 9 - j % 2)
            for q in qs:
                rows.append(dict(unique_id=uid, group=str(s), case_control=case, q=q, num_chunks=1, drop=0))
            if case and s in no_case:
                continue
            items.append((uid, int(case or (two_cases and s == 0 and j == 1)), list(qs), {}))
    ps = PatternSampler.from_df(pd.DataFrame(rows), n_q=13)
    ps.enable_cycling(seed=0, epoch=0)
    return PatternEpochSampler(_DS(items), (ps, None), split, shuffle=split == "train", seed=0, verbose=False), ps


def _ids(batches, ds):
    return [[ds.items[e[0]][0] for e in b] for b in batches]


def test_train_batches_have_whole_sets():
    base, ps = _sampler("train", no_case=(3,))
    s = MatchedSetBatchSampler(base, sets_per_batch=2, train=True, verbose=False)
    batches = _ids(s, base.ds)
    assert len(batches) == len(s) == 4 and s.n_sets == 8              # set 3 has no case
    for b in batches:
        sets = pd.Series([i.split("_")[1] for i in b]).value_counts()
        assert len(sets) == 2 and (sets == 6).all()
    s.set_epoch(1)
    assert _ids(s, base.ds) != batches                                 # another order
    s.set_epoch(0)
    assert _ids(s, base.ds) == batches                                 # reproducible


def test_controls_rotate_and_the_case_follows_one_control():
    base, ps = _sampler("train")
    s = MatchedSetBatchSampler(base, sets_per_batch=3, controls_per_case=2, train=True, verbose=False)
    seen = {}
    for epoch in range(5):
        ps.set_epoch(epoch); s.set_epoch(epoch)
        for b in s:
            by_set = {}
            for i, steps, _ in b:
                uid, label = base.ds.items[i][:2]
                by_set.setdefault(uid.split("_")[1], []).append((uid, label, steps))
            for g, members in by_set.items():
                assert [m[1] for m in members] == [1, 0, 0]
                assert len(members[0][2]) < 8                          # not her own, longer, history
                seen.setdefault(g, []).extend(m[0] for m in members[1:])
    assert all(pd.Series(v).value_counts().tolist() == [2] * 5 for v in seen.values())


def test_validation_keeps_everybody_and_two_cases_are_refused():
    base, _ = _sampler("val", no_case=(3,))
    s = MatchedSetBatchSampler(base, sets_per_batch=4, controls_per_case=1, train=False, verbose=False)
    ids = [i for b in _ids(s, base.ds) for i in b]
    assert sorted(ids) == sorted(it[0] for it in base.ds.items) and len(s) == 3
    with pytest.raises(ValueError, match="more than one case"):
        MatchedSetBatchSampler(_sampler("train", two_cases=True)[0], verbose=False)
