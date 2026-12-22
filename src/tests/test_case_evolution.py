"""python -m pytest -q src/tests/test_case_evolution.py"""
import numpy as np
import pandas as pd
import pytest

from src.utils.evaluation.calibration import sigmoid
from src.utils.evaluation.case_evolution import case_evolution, plot_case_evolution


def make(seed=0, n_sets=200, slope=0.25, onset=-6.0, drift=0.0, n_controls=5, constant=0.0):
    """logit = subject + drift * years (everybody) + constant * case + slope * years since onset (cases)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sets):
        times = np.arange(-19 + rng.uniform(0, 2.5), 4, 2.5)
        for k in range(n_controls + 1):
            y, subject = int(k == 0), rng.normal(0, 0.8)
            for t in times[rng.random(len(times)) < 0.8]:
                z = subject + drift * (t + 19) + y * (constant + slope * max(0, t - onset)) + rng.normal(0, 0.6)
                rows.append((f"{k}_{s}", s, t, y, sigmoid(z)))
    return pd.DataFrame(rows, columns=["unique_id", "set", "case_dt", "true_label", "probability_1"])


def test_recovers_known_change():
    res = case_evolution(make(n_sets=600), n_boot=300)
    t = res[(res.panel == "within_person_change") & (res.bin_high <= 0)].set_index("bin_low")
    assert t.loc[-2.0, "estimate"] == pytest.approx(0.25 * 5, abs=0.12)      # bin centre -1, 5 years after onset
    assert t.loc[-8.0, "estimate"] == pytest.approx(0, abs=0.12)
    assert -6 <= res.attrs["onset"]["within_person_change"] <= -2


def test_drift_shared_with_controls_is_not_an_onset():
    res = case_evolution(make(slope=0, drift=0.1), n_boot=300)
    t = res[(res.panel == "within_person_change") & (res.bin_high <= 0)]
    assert t["estimate"].iloc[-1] > 0.8                                      # the cases' scores do rise ...
    assert t["reference"].iloc[-1] == pytest.approx(t["estimate"].iloc[-1], abs=0.2)   # ... as expected
    assert res.attrs["onset"] == {"within_person_change": None, "sensitivity": None}


def test_constant_difference_moves_b_but_not_a():
    res = case_evolution(make(slope=0, constant=1.0), n_boot=300)
    assert res.attrs["onset"]["within_person_change"] is None
    assert res.attrs["onset"]["sensitivity"] is not None


def test_false_onsets_are_rare_without_signal():
    onsets = [case_evolution(make(seed=i, slope=0, n_sets=100), n_boot=200, seed=i).attrs["onset"] for i in range(40)]
    for panel in ("within_person_change", "sensitivity"):
        assert sum(o[panel] is not None for o in onsets) <= 4


def test_within_person_ignores_who_is_observed():
    df = make(slope=0, n_sets=400)
    level = df.groupby("unique_id")["probability_1"].transform("mean")
    df = df[(df.case_dt < -10) | (level > 0.5)]                              # only high scorers stay late
    res = case_evolution(df, n_boot=200)
    raw = df[df.true_label == 1].groupby(df.case_dt < -10)["probability_1"].mean()
    assert raw[False] - raw[True] > 0.1                                       # the plain average rises
    t = res[(res.panel == "within_person_change") & (res.bin_high <= 0)]
    assert t["estimate"].abs().max() < 0.2


def test_skips_baseline_panel_and_plots(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    df = make(n_sets=60)
    for d in (df, df[df.case_dt > -8]):
        plot_case_evolution(case_evolution(d, n_boot=50)).savefig(tmp_path / "x.png")


def test_time_column():
    df = make(n_sets=60)
    renamed = df.rename(columns={"case_dt": "censoring_dt"}).assign(case_dt=np.nan)
    pd.testing.assert_frame_equal(case_evolution(df, n_boot=50),
                                  case_evolution(renamed, n_boot=50, time_column="censoring_dt"), check_flags=False)
