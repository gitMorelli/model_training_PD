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
from src.utils.longitudinal_analysis.LMM.changepoint import changepoint_by_class, changepoint_profile
from src.utils.longitudinal_analysis.LMM.difference import difference_curve
from src.utils.longitudinal_analysis.LMM.helpers import simulate_data
from src.utils.longitudinal_analysis.LMM.saving import draw_folder, load_model, load_plot_data

CASES = {None: (set(), set()),
         "slot": ({"adjustment_mix"}, {"slot_slopes_ml"}),
         "slot_add": ({"adjustment_mix"}, {"slot_interaction_ml"}),
         "n_quest_int": ({"adjustment_mix", "gap_at_fixed_n_quest"}, {"n_quest_additive_ml", "n_quest_interaction_ml"})}
GRID = np.linspace(2, 8, 4)


def data():
    df = simulate_data()
    df["split"] = np.clip(df["time"] // 3.4, 0, 2).astype(int) + 1
    df["n_quest"] = df.groupby("subject").cumcount() + 1
    return df.assign(y=1 / (1 + np.exp(-(df["y"] - 3))))


def names(folder, ext):
    return {f[:-4] for f in os.listdir(folder) if f.endswith(ext)}


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "FIT_METHODS", (["lbfgs", "powell"],))
    monkeypatch.setattr(analysis, "changepoint_profile", partial(changepoint_profile, tau_grid=GRID))
    monkeypatch.setattr(analysis, "changepoint_by_class", partial(changepoint_by_class, tau_grid=GRID))

    def go(adjust, **kwargs):
        df = data()
        analysis.run_analysis(df, columns={c: c for c in df.columns}, path=str(tmp_path / "x.png"),
                              adjust=adjust, n_form="linear", n_jobs=1, **kwargs)
        return tmp_path / "x"
    return go


@pytest.mark.parametrize("adjust", list(CASES), ids=str)
def test_saved_files_and_models(run, adjust):
    folder = run(adjust)
    stat, cp = folder / "statistical_analysis", folder / "changepoint"
    panels, models = CASES[adjust]
    assert names(stat / "figures", ".png") == {"trajectories", "gap", "gap_growth"} | panels
    assert names(stat / "models", ".pkl") == {"full_ml", "null_ml", "full_reml"} | models
    assert names(cp / "figures", ".png") == {"profile_likelihood", "bend"}
    assert names(cp / "models", ".pkl") == {"both_classes", "class_A", "class_B"}

    # a model loaded from disk gives the saved curve
    m = load_model(stat / "models" / "full_reml.pkl")
    curve, _, _ = difference_curve(m, m.data, model_split=adjust)
    pd.testing.assert_frame_equal(curve, load_plot_data(stat)["gap"])
    coef = pd.read_csv(stat / "models" / "full_reml.csv", index_col="term")
    assert np.allclose(coef["estimate"], m.fe_params) and (coef["ci_low"] < coef["ci_high"]).all()
    # the saved change-point models are those at the best tau
    saved = load_plot_data(cp)
    for name, r in {"both_classes": saved, "class_A": saved["by_class"]["A"], "class_B": saved["by_class"]["B"]}.items():
        assert load_model(cp / "models" / f"{name}.pkl").llf == pytest.approx(r["profile"]["llf"].max())

    # the figures can be redrawn from the points alone
    for part in (stat, cp):
        before = {p: open(p, "rb").read() for p in draw_folder(str(part))}
        for p in before:
            os.remove(p)
        draw_folder(str(part))
        assert all(open(p, "rb").read() == content for p, content in before.items())


def test_skip_changepoint(run, monkeypatch):
    monkeypatch.setattr(analysis, "changepoint_profile", None)       # calling it would fail
    folder = run("slot_add", run_changepoint=False)
    assert os.listdir(folder) == ["statistical_analysis"]


def test_parallel_gives_the_same_results():
    df = data()
    one, two = (changepoint_profile(df, "time", tau_grid=GRID, n_jobs=n) for n in (1, 2))
    assert one[0] == two[0] and one[1] == two[1]
    pd.testing.assert_frame_equal(one[2], two[2])
    one, two = (changepoint_by_class(df, tau_grid=GRID, n_jobs=n) for n in (1, 2))
    for g in one:
        pd.testing.assert_frame_equal(one[g]["profile"], two[g]["profile"])
