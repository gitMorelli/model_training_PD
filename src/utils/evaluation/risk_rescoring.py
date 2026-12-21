"""Re-score a risk model's per-step predictions at another horizon.

PD_model_evaluation writes, for a risk model, per_step_predictions.csv with each step's
per-interval hazards (hazard_0 .. hazard_{K-1}) and risk_intervals.json with the interval
cuts. probability_1 in that file is the risk of diagnosis within the training horizon
(RiskConfig.horizon). `rescore_risk_horizon` recomputes probability_1, probability_0 and
predicted_label as the risk within another horizon, so post_hoc_analysis (or anything that
reads probability_1) can be run on it without evaluating the model again:

    risk within H = 1 - prod over the intervals ending at or before H of (1 - h_j)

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


def hazard_columns(df: pd.DataFrame):
    cols = [c for c in df.columns if c.startswith("hazard_") and c.split("_", 1)[1].isdigit()]
    return sorted(cols, key=lambda c: int(c.split("_", 1)[1]))


def is_inf_horizon(horizon) -> bool:
    if isinstance(horizon, str):
        return horizon.strip().lower() in INF_NAMES
    return horizon is not None and math.isinf(float(horizon))


def horizon_tag(horizon) -> str:
    """Folder tag: 'inf' or the number of years ('20', '2.5')."""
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
