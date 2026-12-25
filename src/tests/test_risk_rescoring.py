"""Re-scoring a risk model's per-step predictions at another horizon (post_hoc_analysis risk_score_horizon).

Run from the repository root:  python -m pytest -q src/tests/test_risk_rescoring.py
"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.utils.evaluation.risk_rescoring import (horizon_tag, load_baseline, load_cuts, n_intervals_for,
                                                  rescore_risk_horizon, rescore_time_matched)
from src.utils.training_utils.pd_training.losses.risk import risk_logit

CUTS = [1, 2, 3, 5, 7, 10, 15, 20]
K = len(CUTS) + 1


def _per_step(n=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, K, generator=g) - 2.0
    haz = torch.sigmoid(logits).numpy()
    df = pd.DataFrame({"unique_id": [f"{i}_{i % 3}" for i in range(n)], "slot": np.arange(n) % 5,
                       "true_label": np.arange(n) % 2})
    for k in range(K):
        df[f"hazard_{k}"] = haz[:, k]
    p5 = torch.sigmoid(risk_logit(logits, 4)).numpy().reshape(-1)     # training horizon 5 -> 4 intervals
    df["probability_1"], df["probability_0"] = p5, 1 - p5
    df["predicted_label"] = (p5 > 0.5).astype(float)
    return df, logits


def test_same_horizon_reproduces_the_model_scores():
    df, _ = _per_step()
    out = rescore_risk_horizon(df, 5, cuts=CUTS)
    np.testing.assert_allclose(out["probability_1"], df["probability_1"], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(out["predicted_label"], df["predicted_label"])


@pytest.mark.parametrize("horizon, n", [(20, 8), (10, 6), ("inf", K), (float("inf"), K)])
def test_other_horizons_match_risk_logit(horizon, n):
    df, logits = _per_step(seed=1)
    out = rescore_risk_horizon(df, horizon, cuts=CUTS)
    expected = torch.sigmoid(risk_logit(logits, n)).numpy().reshape(-1)
    np.testing.assert_allclose(out["probability_1"], expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out["probability_0"], 1 - expected, rtol=1e-5, atol=1e-6)
    assert (out["probability_1"] >= df["probability_1"] - 1e-9).all()   # longer horizon -> higher risk
    assert (df.drop(columns=["probability_0", "probability_1", "predicted_label"])
            .equals(out.drop(columns=["probability_0", "probability_1", "predicted_label"])))


def test_rows_without_prediction_stay_nan():
    df, _ = _per_step()
    df.loc[3, [f"hazard_{k}" for k in range(K)]] = np.nan
    df.loc[3, ["probability_0", "probability_1", "predicted_label"]] = np.nan
    out = rescore_risk_horizon(df, "inf", cuts=CUTS)
    assert out.loc[3, ["probability_0", "probability_1", "predicted_label"]].isna().all()
    assert out.drop(index=3)["predicted_label"].notna().all()


def test_errors_and_tags():
    df, _ = _per_step()
    with pytest.raises(ValueError, match="one of the cuts"):
        rescore_risk_horizon(df, 4, cuts=CUTS)
    with pytest.raises(ValueError, match="cuts are needed"):
        rescore_risk_horizon(df, 20, cuts=None)
    assert rescore_risk_horizon(df, "ever", cuts=None)["probability_1"].notna().all()   # inf needs no cuts
    with pytest.raises(ValueError, match="hazard_k"):
        rescore_risk_horizon(df.drop(columns=[f"hazard_{k}" for k in range(K)]), 20, cuts=CUTS)
    with pytest.raises(ValueError, match="hazard columns"):
        n_intervals_for(20, CUTS[:-1], K)
    assert horizon_tag(20) == "20" and horizon_tag(2.5) == "2.5" and horizon_tag("inf") == "inf"


def test_load_cuts(tmp_path):
    assert load_cuts(str(tmp_path)) is None
    (tmp_path / "risk_intervals.json").write_text(json.dumps({"interval_cuts": CUTS, "horizon": 5.0}))
    assert load_cuts(str(tmp_path)) == [float(c) for c in CUTS]


def test_compare_binned_metrics_reads_rescored_folder():
    from src.scripts.analysis.compare_binned_metrics import candidate_paths
    default = candidate_paths("/r/v_1", "val", "M", "case_dt", "youden", 0)
    rescored = candidate_paths("/r/v_1", "val", "M", "case_dt", "youden", 0,
                               posthoc_folder="posthoc_analysis_risk20")
    assert all("/posthoc_analysis/" in p for p in default)
    assert all("/posthoc_analysis_risk20/" in p for p in rescored)
    assert rescored[0] == default[0].replace("/posthoc_analysis/", "/posthoc_analysis_risk20/")


def test_evaluation_records_the_checkpoint_horizon(capsys):
    from src.scripts.PD_model_evaluation import sync_risk_config
    lit = SimpleNamespace(risk_cfg=SimpleNamespace(interval_cuts=(1.0, 2.0, 5.0), horizon=5.0, eval_horizons=()))
    exp_params = {"risk_horizon": 20, "risk_interval_cuts": [1, 2, 5, 20]}
    sync_risk_config(exp_params, lit)
    assert exp_params["risk_horizon"] == 5.0 and exp_params["risk_interval_cuts"] == [1.0, 2.0, 5.0]
    assert exp_params["risk_eval_horizons"] == [5.0]
    assert "risk_score_horizon" in capsys.readouterr().out
    untouched = {"risk_horizon": 3}
    sync_risk_config(untouched, SimpleNamespace())          # classification model: nothing changes
    assert untouched == {"risk_horizon": 3}


# MARK: time_matched (matched_training: risk)
def _matched_steps():
    df = pd.DataFrame([dict(unique_id=f"{j}_{s}", q=q, true_label=int(j == 0), case_dt=-(12. - 3 * q) if j == 0 else -(12.4 - 3 * q))
                       for s in (1, 2) for j in range(3) for q in (1, 2, 3, 5)])
    rng = np.random.default_rng(0)
    for k in range(4):
        df[f"hazard_{k}"] = rng.uniform(.01, .3, len(df))
    return df


def test_time_matched_uses_the_interval_of_the_case():
    cuts, base = [2, 5, 10], [.01, .02, .03, .04]
    df = _matched_steps()
    out = rescore_time_matched(df, cuts, base)
    k = df["q"].map({1: 2, 2: 2, 3: 1, 5: 0}).to_numpy()               # 9, 6, 3 and -3 years before diagnosis
    logit = lambda p: np.log(p / (1 - p))
    prior = 1 - np.prod(1 - np.array(base))
    haz = df[[f"hazard_{i}" for i in range(4)]].to_numpy()[np.arange(len(df)), k]
    np.testing.assert_allclose(logit(out["probability_1"]), logit(haz) - logit(np.array(base)[k]) + logit(prior), rtol=1e-6)
    # a person with the baseline hazards scores the prior in every interval
    flat = df.assign(**{f"hazard_{i}": base[i] for i in range(4)})
    np.testing.assert_allclose(rescore_time_matched(flat, cuts, base)["probability_1"], prior, rtol=1e-6)


def test_time_matched_members_share_the_interval_near_an_edge():
    df = _matched_steps()
    df["case_dt"] = np.where(df["true_label"] == 1, -4.9, -5.1)        # either side of the cut at 5
    df[[f"hazard_{k}" for k in range(4)]] = [.1, .2, .3, .4]
    p = rescore_time_matched(df, [2, 5, 10], [.1] * 4)["probability_1"]
    assert p.nunique() == 1
    no_case = rescore_time_matched(df[df["true_label"] == 0], [2, 5, 10], [.1] * 4)["probability_1"]
    assert no_case.nunique() == 1 and no_case.iloc[0] > p.iloc[0]      # controls only: their own time


def test_time_matched_needs_a_matched_model(tmp_path):
    (tmp_path / "risk_intervals.json").write_text(json.dumps({"interval_cuts": [2, 5, 10], "horizon": 5}))
    assert load_baseline(str(tmp_path)) is None and horizon_tag("time_matched") == "_time_matched"
    with pytest.raises(ValueError, match="matched_training"):
        rescore_time_matched(_matched_steps(), [2, 5, 10], load_baseline(str(tmp_path)))
