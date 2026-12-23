"""The feature / representation data with the real pattern sampler: used modalities, modality matching,
min_available_steps, log, imputed views.

    python -m pytest -q --noconftest src/utils/rep_training/tests/sampler_filters_test.py
"""
import numpy as np
import pandas as pd
import pytest

import src.utils.data_loading.pattern_sampling as ps
from src.utils.rep_training import data

MODS = ("X", "number", "hand", "number_random")
USED = ["X", "number", "hand"]                              # number_random is not a feature modality
XN, XNH = ("X", "number"), ("X", "number", "hand")
# subject -> {q: modalities}. case_dt = q - 8: q <= 8 is before diagnosis
SUBJECTS = {
    "c_1": {1: XNH, 2: ("X", "number_random"), 3: XN, 5: XNH, 9: XNH},      # q2 has no number
    "k1_1": {1: XNH, 2: ("number", "number_random"), 3: XNH, 5: XN, 6: XNH},
    "k2_1": {1: XNH, 3: ("number", "hand"), 9: XN},
    "c_2": {1: XNH, 9: XNH},                                                # 1 step before diagnosis, 2 in all
    "k3_2": {1: XNH, 2: XNH, 3: XNH, 4: XNH},
    "v_3": {1: XNH, 3: XN, 5: XNH},
    "k4_3": {1: XNH, 3: XNH, 6: XNH},
    "k5_3": {1: XNH},
}
IS_CASE = {u: u[0] in "cv" for u in SUBJECTS}
SPLIT = {u: "val" if u.endswith("_3") else "train" for u in SUBJECTS}


@pytest.fixture
def params(tmp_path, monkeypatch):
    rows = []
    for u, steps in SUBJECTS.items():
        case = next(c for c in SUBJECTS if IS_CASE[c] and c.split("_")[1] == u.split("_")[1])
        for q in range(1, 14):
            for mod in MODS:
                n, nc = 4 * (mod in steps.get(q, ())), 4 * (mod in SUBJECTS[case].get(q, ()))
                rows.append(dict(unique_id=u, case_id=case, case_control=IS_CASE[u], q=q, mod=mod, num_chunks=n,
                                 num_to_use=n, num_intersection=min(n, nc), case_dt=q - 8.0, case_dt_case=q - 8.0))
    pd.DataFrame(rows).to_csv(tmp_path / "pattern.csv", index=False)
    monkeypatch.setattr(ps, "return_pattern_df_path", lambda _: str(tmp_path / "pattern.csv"))
    reference = pd.DataFrame({"unique_id": list(SUBJECTS), "split": list(SPLIT.values()),
                              "y": [int(v) for v in IS_CASE.values()]})
    monkeypatch.setattr(data.pd, "read_parquet", lambda *_a, **_k: reference.copy())
    return dict(list_of_ids_paths="x", time_axis="case", censor_time="pre_diagnosis", mask_features=True,
                validation_censor_time="pre_diagnosis", case_pattern_matching="random_controls",
                filter_modality="digit_ordered", class_col="y", copy_col="copy", seed=0)


def features():
    """One row per modality that the subject has, as reshape_features gives them."""
    return pd.DataFrame([dict(subject_id=u, q=q, modality=m, rep=np.array([1.0, 2.0]), split=SPLIT[u])
                         for u, steps in SUBJECTS.items() for q, mods in steps.items() for m in mods if m in USED])


def left(df, uid, copy=0):
    """{q: modalities} that are not hidden."""
    df = df[(df["subject_id"] == uid) & (df["copy"] == copy)]
    df = df[[not np.isnan(r).all() for r in df["rep"]]]
    return {int(q): set(g["modality"]) for q, g in df.groupby("q")}


def by_source(df, uid):
    return [left(df, uid, c) for c in sorted(df.loc[df["subject_id"] == uid, "copy"].unique()) if c > 0]


def test_only_the_modalities_in_the_data_count(params):
    out, keep = data.mask_features(features(), params)
    # q2 of k1 is linked to the case through number_random only, which is not a feature here
    assert keep[("k1_1", 0)] == [1, 3, 5]
    assert left(out, "k1_1") == {1: set(XNH), 3: set(XNH), 5: set(XN)}


def test_matching_is_off_by_default(params):
    out, _ = data.mask_features(features(), params)
    off, _ = data.mask_features(features(), {**params, "match_modality_pattern": False})
    pd.testing.assert_frame_equal(out, off)
    assert left(out, "k1_1")[3] == set(XNH)                 # the case has no hand at q3


def test_modality_matching(params):
    out, _ = data.mask_features(features(), {**params, "match_modality_pattern": True})
    # controls: only what the case has too, in the original and in the copy
    for copy in (0, 1):
        assert left(out, "k1_1", copy) == {1: set(XNH), 3: set(XN), 5: set(XN)}
        assert left(out, "k2_1", copy) == {1: set(XNH), 3: {"number"}}
    # case: her own data in the original, what she shares with k1 or k2 in the copies
    assert left(out, "c_1") == {1: set(XNH), 3: set(XN), 5: set(XNH)}
    copies = by_source(out, "c_1")
    assert len(copies) == 2
    assert {1: set(XNH), 3: set(XN), 5: set(XN)} in copies and {1: set(XNH), 3: {"number"}} in copies
    # so a case and a control with the same pattern have the same missing blocks
    assert all(c in copies for c in (left(out, "k1_1", 1), left(out, "k2_1", 1)))


def test_matching_never_touches_validation(params):
    for df, kw in ((features(), {}), (features().query("split == 'train'"), {"inference": True})):
        on, _ = data.mask_features(df, {**params, "match_modality_pattern": True}, **kw)
        off, _ = data.mask_features(df, params, **kw)
        if not kw:
            on, off = on[on["split"] == "val"], off[off["split"] == "val"]
            assert left(on, "k4_3") == {1: set(XNH), 3: set(XNH), 6: set(XNH)}      # her own steps and modalities
        assert len(on)
        pd.testing.assert_frame_equal(on, off)


def test_min_available_steps_is_the_same_in_every_window(params):
    p = {**params, "min_available_steps": 2, "censor_time": "all_matched"}
    df = data.drop_short_subjects(features(), p)
    # k5 has one step. c_2 has two in the training window, one before diagnosis: she stays everywhere
    assert set(df["subject_id"]) == set(SUBJECTS) - {"k5_3"}
    for window in ("all_matched", "pre_diagnosis"):
        assert set(data.prepare_window_df(df, p, window, inference=True)["subject_id"]) == set(df["subject_id"])
    # with the shorter training window c_2 is out, and her control with her
    df = data.drop_short_subjects(features(), {**p, "censor_time": "pre_diagnosis"})
    assert set(df["subject_id"]) == set(SUBJECTS) - {"k5_3", "c_2", "k3_2"}
    assert len(data.drop_short_subjects(features(), params)) == len(features())
    with pytest.raises(ValueError, match="pattern sampler"):
        data.drop_short_subjects(features(), {**p, "time_axis": None})


def test_log(params, tmp_path):
    p = {**params, "min_available_steps": 2}
    df = data.drop_short_subjects(features(), p)
    train = data.prepare_window_df(df[df["split"] == "train"], p, p["censor_time"])
    val = data.prepare_window_df(df, p, p["validation_censor_time"], inference=True)
    data.write_sampler_log(str(tmp_path / "log.txt"), p, train, val)
    text = (tmp_path / "log.txt").read_text()
    train_text, val_text = text[:text.index("=== val")], text[text.index("=== val"):]
    assert "initial class 0: 3 (60.0%)  class 1: 2 (40.0%)  total: 5" in train_text
    assert "final   class 0: 2 (66.7%)  class 1: 1 (33.3%)  total: 3" in train_text
    assert "final   class 0: 1 (50.0%)  class 1: 1 (50.0%)  total: 2" in val_text


def test_imputed_views_become_missing():
    reps = pd.DataFrame({"rep": [np.ones(3, np.float32)] * 3, "present": [True, False, None]})
    out = data.blank_imputed_views(reps)
    assert [bool(np.isnan(r).all()) for r in out["rep"]] == [False, True, False]
    assert not np.isnan(np.stack(reps["rep"])).any()        # the input is not changed
    plain = reps.drop(columns="present")
    assert data.blank_imputed_views(plain) is plain
