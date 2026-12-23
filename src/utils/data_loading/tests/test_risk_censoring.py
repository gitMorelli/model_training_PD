"""censor_time='risk_censoring' in the pattern sampler, on a small synthetic matched set.

Run from the repository root:
    python -m pytest -q src/utils/data_loading/tests/test_risk_censoring.py

Set 1: case c_1 diagnosed at q5 (case_dt = q - 5) and two controls.
    k1_1: PD-free until exit; 'hand' at q1..q8, only 'X' at q9 (no filter modality).
    k2_1: later diagnosed with PD at q7 (risk_dt = 7 - q): steps up to q6 are before its own diagnosis.
Set 2: case c_2 with control k3_2 that shares no modality with its case before the index date,
    so it never enters the case's pool and gets no extension.
"""
import numpy as np
import pandas as pd
import pytest

import src.utils.data_loading.pattern_sampling as ps
from src.utils.data_loading.pd_shared_helpers import questionnaires_to_keep

N_Q = 13


def _pattern_df():
    rows = []

    def add(uid, case_id, is_case, hand_qs, x_qs, inter_qs, dx_q=5, last_q=10):
        for q in range(1, last_q + 1):
            for mod, qs in (("hand", hand_qs), ("X", x_qs)):
                n = 2 if q in qs else 0
                rows.append(dict(unique_id=uid, case_id=case_id, case_control=is_case, q=q, mod=mod,
                                 num_chunks=n, num_intersection=(n if (is_case or q in inter_qs) else 0),
                                 case_dt=float(q - dx_q)))

    case1_hand = set(range(1, 8))                                   # q1..q7 (q6, q7 after diagnosis)
    add("c_1", "c_1", True, case1_hand, case1_hand, set())
    add("k1_1", "c_1", False, set(range(1, 9)), set(range(1, 10)), case1_hand)
    add("k2_1", "c_1", False, set(range(1, 10)), set(range(1, 10)), case1_hand)
    add("c_2", "c_2", True, set(range(1, 6)), set(range(1, 6)), set())
    add("k3_2", "c_2", False, set(range(1, 10)), set(range(1, 10)), set())   # no overlap with its case
    return pd.DataFrame(rows)


def _risk_dt():
    risk = {"c_1": lambda q: 5 - q, "k1_1": lambda q: 15 - q, "k2_1": lambda q: 7 - q,
            "c_2": lambda q: 5 - q, "k3_2": lambda q: 15 - q}
    return pd.DataFrame([{"unique_id": u, **{f"risk_dt_dateq{i}": float(f(i)) for i in range(1, N_Q + 1)}}
                         for u, f in risk.items()])


@pytest.fixture
def build(tmp_path, monkeypatch):
    pattern_path, risk_path = tmp_path / "pattern_df.csv", tmp_path / "risk_dt.parquet"
    _pattern_df().assign(num_to_use=lambda d: d["num_chunks"]).to_csv(pattern_path, index=False)
    _risk_dt().to_parquet(risk_path, index=False)
    monkeypatch.setattr(ps, "return_pattern_df_path", lambda _: str(pattern_path))
    monkeypatch.setattr(ps, "return_risk_dt_path", lambda _: str(risk_path))

    def _build(censor_time, matching="random_controls", **extra):
        params = dict(time_axis="case", censor_time=censor_time, case_pattern_matching=matching,
                      filter_modality="text", list_of_ids_paths="ids.parquet", seed=0,
                      random_controls_iid=True)
        params.update(extra)
        return ps.build_pattern_sampler(params)
    return _build


def qs(row):
    return [i + 1 for i in np.flatnonzero(row)]


def test_banks(build):
    sampler, lookup = build("risk_censoring")
    pre, _ = build("pre_diagnosis")
    r = sampler.row
    # cases and the pre-index bank are exactly pre_diagnosis
    np.testing.assert_array_equal(sampler.bank, pre.bank)
    assert qs(sampler.own_bank[r["c_1"]]) == [1, 2, 3, 4, 5]
    # k1: + q6, q7, q8 (q8 has no overlap with the case but is its own step); q9 has no 'hand'
    assert qs(sampler.own_bank[r["k1_1"]]) == [1, 2, 3, 4, 5, 6, 7, 8]
    # k2 (later PD at q7): only q6 is before its own diagnosis (risk_dt > 0)
    assert qs(sampler.own_bank[r["k2_1"]]) == [1, 2, 3, 4, 5, 6]
    # k3 never entered its case's pool -> no extension
    np.testing.assert_array_equal(sampler.own_bank[r["k3_2"]], sampler.bank[r["k3_2"]])
    # validation unchanged
    np.testing.assert_array_equal(sampler.val_bank, pre.val_bank)
    # extension steps load the control's own chunks
    assert lookup[("k1_1", 8, "hand")] == (2, 2)
    assert lookup[("k1_1", 6, "X")] == (2, 2)


def test_pre_diagnosis_has_no_extension(build):
    sampler, _ = build("pre_diagnosis")
    np.testing.assert_array_equal(sampler.own_bank, sampler.bank)


def test_sampling_random_controls(build):
    sampler, _ = build("risk_censoring")
    for _ in range(20):
        out, src = sampler.sample("c_1", "train", return_source=True)
        assert src in ("k1_1", "k2_1")
        assert qs(out) == [1, 2, 3, 4, 5]                       # a control's pre-index part only
    assert qs(sampler.sample("k1_1", "train")) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert qs(sampler.sample("k1_1", "val")) == qs(sampler.val_bank[sampler.row["k1_1"]])
    batch = sampler.sample(["c_1", "k1_1", "k2_1"], "train")
    assert qs(batch[0]) == [1, 2, 3, 4, 5] and qs(batch[1])[-1] == 8 and qs(batch[2])[-1] == 6
    pools = sampler.all_patterns("c_1", "train")
    assert all(qs(p) == [1, 2, 3, 4, 5] for p in pools)
    assert qs(sampler.all_patterns("k1_1", "train")[0]) == [1, 2, 3, 4, 5, 6, 7, 8]


def test_sampling_cycled_and_paired(build):
    cycled, _ = build("risk_censoring", random_controls_iid=False)
    cycled.set_epoch(0)
    assert qs(cycled.sample("c_1", "train")) == [1, 2, 3, 4, 5]
    assert qs(cycled.sample("k2_1", "train")) == [1, 2, 3, 4, 5, 6]

    paired, _ = build("risk_censoring", matching="paired_control")
    for epoch in range(4):
        paired.set_epoch(epoch)
        picked = paired.control_for("c_1")
        other = "k2_1" if picked == "k1_1" else "k1_1"
        assert qs(paired.sample("c_1", "train")) == [1, 2, 3, 4, 5]
        assert qs(paired.sample(picked, "train")) == qs(paired.own_bank[paired.row[picked]])
        assert paired.sample(other, "train") is None


def test_fallback_path_refuses_risk_censoring():
    with pytest.raises(ValueError, match="pattern sampler"):
        questionnaires_to_keep(5, "risk_censoring", {}, None, "k1_1", {}, "1" * 13, 1)
