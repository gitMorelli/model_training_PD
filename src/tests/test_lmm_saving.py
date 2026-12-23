"""python -m pytest -q src/tests/test_lmm_saving.py"""
import os
from functools import partial

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

import src.utils.longitudinal_analysis.LMM.analysis as analysis
import src.utils.longitudinal_analysis.LMM.fit as fit
from src.utils.longitudinal_analysis.LMM.difference import difference_curve
from src.utils.longitudinal_analysis.LMM.helpers import simulate_data
from src.utils.longitudinal_analysis.LMM.saving import draw_all, load_model, load_plot_data

COMMON = {"trajectories", "gap", "gap_growth", "changepoint_profile", "changepoint_bend"}
MODELS = {"full_ml", "null_ml", "full_reml", "changepoint_both", "changepoint_class_A", "changepoint_class_B"}
CASES = {None: (set(), set()),
         "slot": ({"adjustment_mix"}, {"slot_slopes_ml"}),
         "slot_add": ({"adjustment_mix"}, {"slot_interaction_ml"}),
         "n_quest_int": ({"adjustment_mix", "gap_at_fixed_n_quest"}, {"n_quest_additive_ml", "n_quest_interaction_ml"})}


@pytest.fixture(params=list(CASES), ids=str)
def run(request, tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "FIT_METHODS", (["lbfgs", "powell"],))
    grid = np.linspace(2, 8, 4)
    monkeypatch.setattr(analysis, "changepoint_profile", partial(analysis.changepoint_profile, tau_grid=grid))
    monkeypatch.setattr(analysis, "changepoint_by_class", partial(analysis.changepoint_by_class, tau_grid=grid))
    df = simulate_data()
    df["split"] = np.clip(df["time"] // 3.4, 0, 2).astype(int) + 1
    df["n_quest"] = df.groupby("subject").cumcount() + 1
    df["y"] = 1 / (1 + np.exp(-(df["y"] - 3)))
    analysis.run_analysis(df, columns={c: c for c in df.columns}, path=str(tmp_path / "x.png"),
                          adjust=request.param, n_form="linear")
    return request.param, tmp_path / "x"


def test_saved_files_and_models(run):
    adjust, folder = run
    panels, models = CASES[adjust]
    assert {f[:-4] for f in os.listdir(folder / "figures")} == COMMON | panels
    assert {f[:-4] for f in os.listdir(folder / "models") if f.endswith(".pkl")} == MODELS | models

    # a model loaded from disk gives the saved curve
    m = load_model(folder / "models" / "full_reml.pkl")
    curve, _, _ = difference_curve(m, m.data, model_split=adjust)
    pd.testing.assert_frame_equal(curve, load_plot_data(folder)["gap"])
    coef = pd.read_csv(folder / "models" / "full_reml.csv", index_col="term")
    assert np.allclose(coef["estimate"], m.fe_params) and (coef["ci_low"] < coef["ci_high"]).all()
    cp = load_model(folder / "models" / "changepoint_both.pkl")
    assert cp.llf == pytest.approx(load_plot_data(folder)["changepoint"]["profile"]["llf"].max())

    # the figures can be redrawn from the points alone
    before = {p: open(p, "rb").read() for p in draw_all(load_plot_data(folder), str(folder))}
    for p in before:
        os.remove(p)
    draw_all(load_plot_data(folder), str(folder))
    assert all(open(p, "rb").read() == content for p, content in before.items())
