"""Filters of build_pattern_sampler, their log, and the validation views.

    python -m pytest -q --noconftest src/utils/data_loading/tests/test_sampler_filters.py
"""
import numpy as np
import pandas as pd
import pytest

import src.utils.data_loading.pattern_sampling as ps
from src.utils.data_loading.sampler_report import adjust_class_counts, sampler_report

ALL_MODS = ("X", "number_random", "hand", "number")
# subject -> {q: modalities with chunks}. case_dt = q - 8, so q <= 8 is before diagnosis
XD = ("X", "number_random")
SUBJECTS = {
    "c_1": {1: XD, 3: XD, 5: XD, 7: ("X",), 9: XD},                    # q7 lacks digit, q9 after diagnosis
    "k1_1": {1: XD, 2: XD, 3: ("number_random",), 5: XD, 6: ("hand",)},  # q2: not answered by the case
    "k2_1": {1: XD, 3: ("X",)},                                        # one step with digit
    "c_2": {1: XD, 9: XD},                                             # one step before diagnosis
    "k3_2": {1: XD, 2: XD, 3: XD, 4: XD},
    "c_3": {9: XD},                                                    # nothing before diagnosis
    "k4_3": {1: XD, 2: XD, 3: XD},
    "k5_1": {4: ("number",)},                                          # only a modality the model does not use
}
VIEWS = ["X_window", "X_window", "digit_window"]


def table():
    rows = []
    for u, steps in SUBJECTS.items():
        case = next(c for c in SUBJECTS if c.startswith("c_") and c.split("_")[1] == u.split("_")[1])
        for q in range(1, 14):
            for mod in ALL_MODS:
                n, nc = 4 * (mod in steps.get(q, ())), 3 * (mod in SUBJECTS[case].get(q, ()))
                nc = n if u == case else nc
                rows.append(dict(unique_id=u, case_id=case, case_control=u == case, q=q, mod=mod, num_chunks=n,
                                 num_intersection=min(n, nc), case_dt=q - 8.0, case_dt_case=q - 8.0))
    return pd.DataFrame(rows).assign(num_to_use=lambda d: d["num_chunks"])


@pytest.fixture
def build(tmp_path, monkeypatch):
    path = tmp_path / "pattern.csv"
    table().to_csv(path, index=False)
    monkeypatch.setattr(ps, "return_pattern_df_path", lambda _: str(path))

    def go(edit=None, **extra):
        if edit is not None:
            edit(table()).to_csv(path, index=False)
        params = dict(time_axis="case", censor_time="pre_diagnosis", case_pattern_matching="random_controls",
                      filter_modality="digit", data_modality=VIEWS, list_of_ids_paths="x", seed=0)
        return ps.build_pattern_sampler({**params, **extra})[0]
    return go


def val_steps(sampler, uid):
    return [q + 1 for q in np.flatnonzero(sampler.sample(uid, "val"))]


def test_used_modalities():
    assert ps.used_modalities(["X_window", "_X_window", "digit_patch", "text"]) == {"X", "number_random", "hand"}
    assert ps.used_modalities(["digitOrdered_window", "digit_ordered_window", "sent_window"]) == {"number", "hand_sentences_full"}
    assert ps.used_modalities(None) is None and ps.used_modalities("all") is None
    # 'mod' values, as in the feature files, with or without a suffix
    mods = {"X", "number", "number_random", "hand", "hand_sentences_full"}
    assert ps.used_modalities(sorted(mods)) == mods
    assert ps.used_modalities([f"{m}_original" for m in mods]) == mods
    with pytest.raises(ValueError, match="pizza"):
        ps.used_modalities(["X_window", "pizza_window"])


def test_unused_modalities_and_steps_without_filter_modality_are_gone(build):
    s = build()
    assert "k5_1" not in s                                 # only had 'number'
    assert val_steps(s, "k1_1") == [1, 2, 3, 5]            # q6 has only 'hand'; q2 is kept in val
    assert val_steps(s, "c_1") == [1, 3, 5]                # q7 has no digit
    assert val_steps(s, "k2_1") == [1]
    train = np.flatnonzero(s.bank[s.row["k1_1"]]) + 1
    assert list(train) == [1, 3, 5]                        # q2 shares nothing with the case: val only


def test_only_available_and_filled_samples_count(build):
    """num_to_use = 0 where num_chunks > 0: the sample does not exist for the sampler, in train and val."""
    def not_usable(df):
        k1 = df["unique_id"] == "k1_1"
        df.loc[k1 & (df["q"] == 2), "num_to_use"] = 0                          # whole questionnaire
        df.loc[k1 & (df["q"] == 5) & (df["mod"] == "X"), "num_to_use"] = 0     # one modality
        return df
    s = build(edit=not_usable)
    assert val_steps(s, "k1_1") == [1, 3, 5]
    def two_left(df):
        df = not_usable(df)
        df.loc[(df["unique_id"] == "k1_1") & (df["q"] == 3), "num_to_use"] = 0
        return df
    s = build(edit=two_left, min_available_steps=3)
    assert "c_1" in s and "k1_1" not in s                  # k1: 4 steps with chunks, 2 usable
    with pytest.raises(ValueError, match="num_to_use"):
        build(edit=lambda df: df.drop(columns="num_to_use"))


def test_filter_modality_that_the_model_does_not_use(build):
    s = build(data_modality=["X_window"])                  # steps still need a digit, but only X counts
    assert val_steps(s, "k1_1") == [1, 2, 5]               # q3 has the digit but no X
    assert val_steps(s, "c_1") == [1, 3, 5]


def test_min_available_steps(build):
    s = build(min_available_steps=2)
    assert {u for u in SUBJECTS if u in s} == {"c_1", "k1_1"}
    # k2: 1 step. c_2: 1 step -> k3 goes too. c_3: no step at all before diagnosis -> k4 goes too
    assert {u for u in SUBJECTS if u in build(min_available_steps=1)} == {"c_1", "k1_1", "k2_1", "c_2", "k3_2"}
    assert {u for u in SUBJECTS if u in build()} == {"c_1", "k1_1", "k2_1", "c_2", "k3_2", "k4_3"}
    assert val_steps(s, "k1_1") == [1, 2, 3, 5]


def test_log_and_class_counts(build):
    s = build(min_available_steps=2)
    df = pd.DataFrame({"unique_id": list(SUBJECTS), "split": "train", "y": [int(u[0] == "c") for u in SUBJECTS]})
    left = {name: (int(s.elimination.is_case[n.index].sum()), int((~s.elimination.is_case[n.index]).sum()))
            for name, n in s.elimination.stages}
    assert list(left.values()) == [(3, 5), (3, 4), (2, 4), (2, 4), (1, 2), (1, 1)]
    text = sampler_report(s, df, set(), set(), "y")
    assert "class 0: 5 (62.5%)  class 1: 3 (37.5%)  total: 8" in text
    assert "class 0: 1 (50.0%)  class 1: 1 (50.0%)  total: 2" in text
    assert adjust_class_counts([5, 3], s, df, set(), "y") == [1, 1]
    # subjects already out of the counts through the exclusion set are not subtracted twice
    assert adjust_class_counts([4, 3], s, df, {"k3_2"}, "y") == [1, 1]


def test_validation_views_are_the_subjects_own():
    import torch
    from src.utils.data_loading.rep_dataloaders import PatternEpochSampler
    ds = type("D", (), {"items": [("k", 0, [1], {})], "names": ["X_window"]})()
    sampler = ps.PatternSampler(np.eye(1, 13, dtype=bool), ["k"], {})
    lookup = {("k", 1, "X"): (4, 0)}                       # 4 chunks, none shared with the case
    blocked = lambda split, lookup=lookup, **p: PatternEpochSampler(
        ds, (sampler, lookup), split, exp_params=p, verbose=False)._blocked("k", [1])
    assert not blocked("val")
    assert blocked("train") == {(1, 0)} and blocked("val", val_own_chunks=False) == {(1, 0)}
    assert blocked("val", {("k", 1, "X"): (0, 0)}) == {(1, 0)}             # not usable


@pytest.mark.parametrize("is_val,own,usable,n_real", [(True, True, 4, 2), (True, False, 4, 1), (False, True, 4, 1),
                                                      (True, True, 0, 1)])
def test_image_loader_matches_views_in_training_only(monkeypatch, is_val, own, usable, n_real):
    """k has X at q1 and q2, her case only at q1: q2 is a blank image unless the subject keeps her own chunks."""
    from PIL import Image
    import src.utils.data_loading.pd_shared_helpers as h
    monkeypatch.setattr(h, "grid_lookup", lambda *a: (4, None))
    monkeypatch.setattr(h, "_set_coords", lambda *a: (None, None, None))
    bank = np.zeros((1, 13), dtype=bool)
    bank[0, :2] = True
    lookup = {("k_1", 1, "X"): (4, 3), ("k_1", 2, "X"): (usable, 0)}
    build = h._make_subject_sequence_builder(
        None, [(None, None)], ["X"], ["X_window"], {}, "pre_diagnosis", "X", False, False, False,
        pd.DataFrame({"unique_id": ["k_1"]}), exp_params={"val_own_chunks": own}, is_val=is_val,
        pattern_sampler=(ps.PatternSampler(bank, ["k_1"], {}), lookup))
    ink = Image.new("RGB", (224, 224), color=(0, 0, 0))     # the size of the blank pages
    info = {str(q): {"rescale_factor": 1.0} for q in range(1, 14)}
    out = build("k_1", None, info, {1: {"x": ink}, 2: {"x": ink}}, None, 1)
    assert out[1] == [1, 2]
    assert out[-1][:, 0].tolist() == [True, n_real == 2]                 # view_mask
    assert [float(f.max()) == 0.0 for f in out[0]] == [True, n_real == 2]  # the ink, or a blank page
