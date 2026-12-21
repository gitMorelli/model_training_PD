"""Share of subjects scored above a cut, as post_hoc_analysis computes it per horizon.

Run from the repository root:  python -m pytest -q src/tests/test_share_above_threshold.py
"""
import numpy as np
import pandas as pd
import pytest

from src.scripts.post_hoc_analysis import extract_probs_labels_from_results_df, select_data_n_years_before_diagnosis
from src.utils.evaluation.share_above_threshold import (plot_share_above_threshold, positive_probability,
                                                        share_above_threshold, share_table, wilson_interval)


def _per_step(seed=0, n_sets=150):
    """Per-step predictions like per_step_predictions.csv after load_external_data:
    one case and three controls per set, several questionnaires each."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sets):
        for k, label in enumerate((1, 0, 0, 0)):
            n_q = rng.integers(1, 10)
            for q in range(1, n_q + 1):
                case_dt = -15 + 2.0 * q + rng.normal(0, 0.5)
                p1 = 1 / (1 + np.exp(-(rng.normal(0.2, 1) + 1.2 * label * (q / 9))))
                rows.append(dict(unique_id=f"{k}_{s}", q=q, case_dt=case_dt, true_label=label,
                                 predicted_label=int(p1 >= 0.5), probability_0=1 - p1, probability_1=p1))
    return pd.DataFrame(rows)


def test_wilson_interval():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.35
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert np.isnan(wilson_interval(0, 0)[0])


def test_positive_probability_picks_probability_1():
    probs = np.array([[0.2, 0.8], [0.7, 0.3]])
    assert positive_probability(probs, ["probability_0", "probability_1"]).tolist() == [0.8, 0.3]
    assert positive_probability(probs[:, ::-1], ["probability_1", "probability_0"]).tolist() == [0.8, 0.3]
    assert positive_probability(np.array([[0.9], [0.1]])).tolist() == [0.9, 0.1]


def test_shares_match_sensitivity_specificity_per_horizon():
    df = _per_step()
    rows = []
    for cens in [-5, -3, -1, 0, 5, "inf"]:
        c = np.inf if cens == "inf" else float(cens)
        src = select_data_n_years_before_diagnosis(df, dt_years=c, time_column="case_dt")
        probs, _, labels = extract_probs_labels_from_results_df(src, time_column="case_dt")
        prob_cols = [col for col in src.columns if col.startswith("probability_")]
        out = share_above_threshold(positive_probability(probs, prob_cols), labels, threshold=0.5)

        # independent computation: last row per subject before the horizon
        last = src.sort_values("case_dt").groupby("unique_id").tail(1)
        pred = last["probability_1"] >= 0.5
        sens = pred[last.true_label == 1].mean()
        spec = 1 - pred[last.true_label == 0].mean()
        prev = (last.true_label == 1).mean()
        assert out["n"] == len(last)
        assert out["share_pos"] == pytest.approx(sens)
        assert out["share_neg"] == pytest.approx(1 - spec)
        # the identity used to read it off the summary tables
        assert out["share_all"] == pytest.approx(prev * sens + (1 - prev) * (1 - spec))
        assert out["share_all_lo"] <= out["share_all"] <= out["share_all_hi"]
        rows.append({"horizon": cens, **out})

    table = share_table(rows)
    assert [str(h) for h in table["horizon"]] == ["-5", "-3", "-1", "0", "5", "inf"]
    assert table["n"].is_monotonic_increasing          # later horizons include more subjects


def test_share_table_sorts_test_split_horizons():
    # on test, the horizons come from folder names in listdir order, as strings
    rows = [{"horizon": h, **share_above_threshold(np.array([0.6, 0.4]), np.array([1, 0]))}
            for h in ["inf", "0", "-5", "5", "-1"]]
    assert [str(h) for h in share_table(rows)["horizon"]] == ["-5", "-1", "0", "5", "inf"]


def test_plot(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    df = _per_step(seed=1)
    rows = []
    for cens in [-5, -1, 0, "inf"]:
        c = np.inf if cens == "inf" else float(cens)
        src = select_data_n_years_before_diagnosis(df, dt_years=c, time_column="case_dt")
        probs, _, labels = extract_probs_labels_from_results_df(src, time_column="case_dt")
        rows.append({"horizon": cens, **share_above_threshold(probs[:, 1], labels)})
    fig = plot_share_above_threshold(share_table(rows), title="val · synthetic")
    path = tmp_path / "share_above_0.5.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    assert path.stat().st_size > 10_000


def test_interval_contains_share_at_0_and_1(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    for k, n in [(10, 10), (37, 37), (0, 12), (1, 1)]:
        lo, hi = wilson_interval(k, n)
        assert lo <= k / n <= hi
    # every positive above the cut (e.g. a risk model re-scored at a long horizon): plots without error
    rows = [{"horizon": h, **share_above_threshold(np.array([0.9] * 10 + [0.2, 0.7, 0.4]),
                                                    np.array([1] * 10 + [0, 0, 0]))} for h in [-5, 0, "inf"]]
    table = share_table(rows)
    assert (table["share_pos"] == 1.0).all()
    fig = plot_share_above_threshold(table)
    fig.savefig(tmp_path / "all_positives_above.png")
