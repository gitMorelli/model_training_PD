"""Re-score a risk model's per-step predictions at another horizon.

PD_model_evaluation writes, for a risk model, per_step_predictions.csv with each step's
per-interval hazards (hazard_0 .. hazard_{K-1}) and risk_intervals.json with the interval
cuts. probability_1 in that file is the risk of diagnosis within the training horizon
(RiskConfig.horizon). `rescore_risk_horizon` recomputes probability_1, probability_0 and
predicted_label as the risk within another horizon, so post_hoc_analysis (or anything that
reads probability_1) can be run on it without evaluating the model again:

    risk within H = 1 - prod over the intervals ending at or before H of (1 - h_j)

"time_matched" (models trained with matched_training: risk) scores every questionnaire on the interval of
its own distance from the diagnosis of the case, as in training: see rescore_time_matched.

H must be one of the cuts, or "inf" for every interval, including the open last one (the
closest score to "ever diagnosed"). As with the training horizon, these are rankings, not
population risks (case-control sampling and pos_weight shift the hazards).
"""
from __future__ import annotations

import json
import math
import os
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

INF_NAMES = ("inf", "ever", "all")
TIME_MATCHED = "time_matched"


def hazard_columns(df: pd.DataFrame):
    cols = [c for c in df.columns if c.startswith("hazard_") and c.split("_", 1)[1].isdigit()]
    return sorted(cols, key=lambda c: int(c.split("_", 1)[1]))


def is_inf_horizon(horizon) -> bool:
    if isinstance(horizon, str):
        return horizon.strip().lower() in INF_NAMES
    return horizon is not None and math.isinf(float(horizon))


def horizon_tag(horizon) -> str:
    """Folder tag: 'inf', 'time_matched' or the number of years ('20', '2.5')."""
    if horizon == TIME_MATCHED:
        return f"_{TIME_MATCHED}"
    return "inf" if is_inf_horizon(horizon) else f"{float(horizon):g}"


def n_intervals_for(horizon, cuts: Optional[Sequence[float]], n_hazards: int) -> int:
    """Number of leading intervals that make up `horizon`."""
    if is_inf_horizon(horizon):
        return n_hazards
    if not cuts:
        raise ValueError(f"risk_score_horizon={horizon}: the interval cuts are needed "
                         "(risk_intervals.json next to per_step_predictions.csv)")
    if len(cuts) + 1 != n_hazards:
        raise ValueError(f"{n_hazards} hazard columns for {len(cuts)} cuts (expected {len(cuts) + 1})")
    for i, c in enumerate(cuts):
        if math.isclose(float(c), float(horizon)):
            return i + 1
    raise ValueError(f"risk_score_horizon={horizon} must be one of the cuts {list(cuts)} or 'inf'")


def load_cuts(folder: str) -> Optional[list]:
    path = os.path.join(folder, "risk_intervals.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return [float(c) for c in json.load(f).get("interval_cuts", [])]


def rescore_risk_horizon(df: pd.DataFrame, horizon: Union[float, str],
                         cuts: Optional[Sequence[float]] = None) -> pd.DataFrame:
    """Copy of `df` with probability_1 = risk within `horizon`, probability_0 = 1 - it and
    predicted_label = (risk > 0.5), the same rule as the model's own predictions.
    Rows without hazards (steps with no prediction) keep NaN everywhere."""
    cols = hazard_columns(df)
    if not cols:
        raise ValueError("risk_score_horizon needs the hazard_k columns of a risk model's "
                         "per_step_predictions.csv")
    n = n_intervals_for(horizon, cuts, len(cols))
    haz = df[cols[:n]].to_numpy(dtype=float)
    risk = 1.0 - np.prod(1.0 - haz, axis=1)           # NaN when any hazard is NaN

    out = df.copy()
    out["probability_1"] = risk
    out["probability_0"] = 1.0 - risk
    pred = (risk > 0.5).astype(float)
    pred[np.isnan(risk)] = np.nan
    out["predicted_label"] = pred
    return out


def load_baseline(folder: str) -> Optional[list]:
    """Baseline hazard of each interval, saved for the models trained with matched_training: risk."""
    path = os.path.join(folder, "risk_intervals.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f).get("baseline_hazards")


def rescore_time_matched(df: pd.DataFrame, cuts: Sequence[float], baseline: Sequence[float],
                         time_column: str = "case_dt") -> pd.DataFrame:
    """Copy of `df` with probability_1 = score on the interval that holds the time from that questionnaire
    to the diagnosis of the set's case; the baseline of the interval is removed, so that the level does not
    jump from one interval to the next.

    Every member of a set gets the same interval at a questionnaire (the case's time when she has it, else
    the median of the controls), so cases and controls are treated alike. It uses the date of diagnosis: it
    is for comparing cases and controls at a given time before diagnosis, not a prediction for a new person.
    Questionnaires after diagnosis are scored on the first interval. time_column: negative before diagnosis."""
    cols = hazard_columns(df)
    if not cols or not baseline or cuts is None:
        raise ValueError("risk_score_horizon: time_matched needs a model trained with matched_training: risk "
                         "(hazard_k columns, and baseline_hazards in risk_intervals.json)")
    if not len(cols) == len(baseline) == len(cuts) + 1:
        raise ValueError(f"{len(cols)} hazard columns, {len(baseline)} baseline hazards, {len(cuts)} cuts")
    logit = lambda p: np.log(p) - np.log1p(-p)
    sets = df["unique_id"].astype(str).str.split("_").str[1]
    years = -df[time_column].astype(float)
    group = [sets, df["q"]]
    of_case = years.where(df["true_label"] == 1).groupby(group).transform("mean")
    t = of_case.fillna(years.groupby(group).transform("median"))
    k = np.searchsorted(np.asarray(cuts, float), t.fillna(0).clip(lower=0).to_numpy(), side="right")

    haz = np.clip(df[cols].to_numpy(dtype=float), 1e-12, 1 - 1e-12)[np.arange(len(df)), k]
    base = np.asarray(baseline, float)
    prior = 1.0 - np.prod(1.0 - base)
    z = logit(haz) - logit(base)[k] + logit(prior)
    p = np.where(t.notna(), 1.0 / (1.0 + np.exp(-z)), np.nan)
    out = df.copy()
    out["probability_1"], out["probability_0"] = p, 1.0 - p
    out["predicted_label"] = np.where(np.isnan(p), np.nan, (p > 0.5).astype(float))
    return out
