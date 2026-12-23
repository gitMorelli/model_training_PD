"""python -m pytest -q src/tests/test_calibration.py"""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.utils.evaluation.calibration import (OOF, RAW, apply_platt, calibrate_test, calibrate_val,
                                              calibration_report, fit_platt, logit, shift_prior, sigmoid)


def make_steps(seed=0, n_sets=400, n_controls=10, overconfidence=2.0):
    """1 case + n_controls per set, several questionnaires each; scores of an overconfident
    model trained at 1:1. The true 1:1 log-odds of a row are x (x ~ N(+-d/2, d) given y)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sets):
        for k in range(n_controls + 1):
            y, d = int(k == 0), 1.0
            subject = rng.normal(0, np.sqrt(0.8 * d))
            for q in range(1, rng.integers(1, 10) + 1):
                x = (d / 2 if y else -d / 2) + subject + rng.normal(0, np.sqrt(0.2 * d))
                p = sigmoid(overconfidence * x)
                rows.append((f"{k}_{s}", q, s, -19 + 2.0 * q + rng.normal(0, .3), y, 1 - p, p, int(p > .5), True))
    return pd.DataFrame(rows, columns=["unique_id", "q", "set", "case_dt", "true_label", "probability_0",
                                       "probability_1", "predicted_label", "has_modality_data"])


def test_recovers_prior_shift_and_overconfidence(tmp_path):
    _, cal = calibrate_val(make_steps(), tmp_path)
    assert cal["prevalence"] == pytest.approx(1 / 11, abs=1e-3)
    assert abs(cal["slope"] - 0.5) < 3 * cal["slope_se"]
    assert abs(cal["intercept"] + np.log(10)) < 3 * cal["intercept_se"]


def test_matches_sklearn():
    from sklearn.linear_model import LogisticRegression
    df = make_steps(n_sets=80)
    w = np.random.default_rng(0).uniform(0.1, 1, len(df))
    cal = fit_platt(df.probability_1, df.true_label, w)
    lr = LogisticRegression(C=1e10, tol=1e-10, max_iter=1000).fit(logit(df.probability_1)[:, None], df.true_label, w)
    assert cal["slope"] == pytest.approx(lr.coef_[0, 0], abs=1e-4)
    assert cal["intercept"] == pytest.approx(lr.intercept_[0], abs=1e-4)


def test_subject_weighting_ignores_repeated_rows(tmp_path):
    df = make_steps(n_sets=60)
    twice = pd.concat([df, df[df.set < 20]], ignore_index=True)     # same subjects, more rows
    a, b = calibrate_val(df, tmp_path)[1], calibrate_val(twice, tmp_path)[1]
    assert a["slope"] == pytest.approx(b["slope"]) and a["intercept"] == pytest.approx(b["intercept"])


def test_ranking_unchanged_and_columns_safe(tmp_path):
    df = make_steps(n_sets=100)
    out, _ = calibrate_val(df, tmp_path)
    assert [c for c in out if c.startswith("probability_")] == ["probability_0", "probability_1"]
    assert average_precision_score(out.true_label, out.probability_1) == pytest.approx(
        average_precision_score(df.true_label, df.probability_1))


def test_oof_does_not_see_its_own_set(tmp_path):
    df = make_steps(n_sets=50)
    out, _ = calibrate_val(df, tmp_path)
    flipped = df.copy()
    flipped.loc[flipped.set == 7, "true_label"] = 1 - flipped.loc[flipped.set == 7, "true_label"]
    out2, _ = calibrate_val(flipped, tmp_path)
    assert np.allclose(out.loc[out.set == 7, OOF], out2.loc[out2.set == 7, OOF])
    assert not np.allclose(out.loc[out.set == 7, "probability_1"], out2.loc[out2.set == 7, "probability_1"])


def test_rows_after_reference_or_without_data_not_used(tmp_path):
    df = make_steps(n_sets=60)
    base = calibrate_val(df, tmp_path)[1]
    noise = df.sample(500, random_state=0).assign(probability_1=0.99)
    late = calibrate_val(pd.concat([df, noise.assign(case_dt=3.0)], ignore_index=True), tmp_path)[1]
    blank = calibrate_val(pd.concat([df, noise.assign(has_modality_data=False)], ignore_index=True), tmp_path)[1]
    assert late["slope"] == pytest.approx(base["slope"]) and blank["slope"] == pytest.approx(base["slope"])


def test_shift_prior():
    assert shift_prior(0.5, 0.5, 1 / 11) == pytest.approx(1 / 11)
    assert shift_prior(shift_prior(0.3, 0.1, 0.5), 0.5, 0.1) == pytest.approx(0.3)


def test_val_to_test_and_report(tmp_path):
    calibrate_val(make_steps(seed=1), tmp_path)
    test, cal = calibrate_test(make_steps(seed=2), tmp_path)
    assert cal == json.load(open(tmp_path / "platt.json"))
    assert np.allclose(test.probability_1, apply_platt(test[RAW], cal))
    last = test.loc[test.groupby("unique_id")["q"].idxmax()]
    ids = [f"{k}_{s}" for s in range(400) for k in (0, 1)]
    t = calibration_report({-1: last}, ids, cal, tmp_path).set_index(["cohort", "version"])
    assert t.loc[("full", "platt"), "log_loss"] < t.loc[("full", "prior_shift"), "log_loss"] < t.loc[("full", "raw"), "log_loss"]
    assert t.loc[("matched", "platt"), "log_loss"] < t.loc[("matched", "raw"), "log_loss"]
    assert t.loc[("matched", "platt"), "mean_p"] == pytest.approx(0.5, abs=0.04)


def test_time_column(tmp_path):
    """The fit rows follow time_column, whatever is in case_dt."""
    df = make_steps(n_sets=60)
    renamed = df.rename(columns={"case_dt": "censoring_dt"}).assign(case_dt=np.nan)
    a = calibrate_val(df, tmp_path / "a", reference_dt=-5)[1]
    b = calibrate_val(renamed, tmp_path / "b", reference_dt=-5, time_column="censoring_dt")[1]
    assert b.pop("time_column") == "censoring_dt" and a.pop("time_column") == "case_dt"
    assert a == b


def test_test_split_without_val_calibrator(tmp_path):
    with pytest.raises(FileNotFoundError, match="run the val split first"):
        calibrate_test(make_steps(n_sets=5), tmp_path)
