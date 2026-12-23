"""python -m pytest -q src/tests/test_longitudinal_columns.py

load_external_data adds a "split" column (val/test); the analyses rename the questionnaire
column to "split". The two must not end up side by side."""
import numpy as np
import pytest

import src.utils.longitudinal_analysis.LMM.analysis as analysis
from src.tests.test_case_evolution import make
from src.utils.longitudinal_analysis.time_resolved_discrimination import prepare

COLUMNS = {"subject": "unique_id", "time": "censoring_dt", "y": "probability_1", "group": "true_label",
           "set": "set", "n_quest": "n_quest", "split": "q"}


def data():
    df = make(n_sets=20).rename(columns={"case_dt": "censoring_dt"}).sort_values(["unique_id", "censoring_dt"])
    df["q"] = df["n_quest"] = df.groupby("unique_id").cumcount() + 1
    return df.assign(split="val", time=0.0)      # "time" is also in the risk models' files


class Reached(Exception):
    pass


def capture_first_fit(monkeypatch, run):
    """The dataframe given to the first model fit."""
    seen = {}

    def stop(formula, df, *args, **kwargs):
        seen["df"] = df
        raise Reached
    for name in ("fit_mixed", "fit_full_and_null", "_fit"):
        monkeypatch.setattr(analysis, name, lambda *a, **k: stop(None, next(x for x in a if hasattr(x, "columns"))))
    with pytest.raises(Reached):
        run()
    return seen["df"]


@pytest.mark.parametrize("run", [
    lambda df: analysis.run_analysis(df, columns=COLUMNS, adjust="slot_add"),
    lambda df: analysis.compare_models(df, columns=COLUMNS),
    lambda df: analysis.compare_range(df, columns=COLUMNS, train_intervals=[(None, None)], eval_interval=(-12, 0),
                                      adjust="slot_add")])
def test_models_get_the_questionnaire_not_the_data_split(monkeypatch, run):
    raw = data()
    df = capture_first_fit(monkeypatch, lambda: run(raw))
    assert df.columns.is_unique
    assert np.array_equal(df["split"], raw.loc[df.index, "q"])
    assert np.allclose(df["time"], raw.loc[df.index, "censoring_dt"])


def test_time_resolved_prepare():
    df = prepare(data(), columns=COLUMNS, time_sign=-1)
    df = df[0] if isinstance(df, tuple) else df
    assert df.columns.is_unique and set(df["split"]) <= set(range(1, 14))
