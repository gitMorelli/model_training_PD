"""Files written by run_analysis(path=".../<name>.png"), all in the folder .../<name>/ :

    models/<model>.pkl    fitted model -> load_model
    models/<model>.csv    its fixed effects (estimate, SE, 95% CI)
    plot_data.pkl         every point drawn in the figures -> load_plot_data
    plot_data/*.csv       the same tables, readable without python
    figures/*.png         one image per panel

Redraw the figures after a change in plot.py, without fitting anything:

    python -m src.utils.longitudinal_analysis.LMM.saving <folder> [<folder> ...]

The files contain subject ids and per-subject values: treat them like the predictions.
"""
import os
import pickle
import sys

import pandas as pd
import patsy

from .plot import plot_changepoints, plot_panels, plot_results


# MARK: models
def save_model(result, folder, name):
    """Save a result of fit_mixed. patsy's design_info cannot be pickled, so it is left out and
    rebuilt by load_model from the formula and the data, which are stored with the model."""
    folder = os.path.join(folder, "models")
    os.makedirs(folder, exist_ok=True)
    design_info = result.__dict__.pop("design_info")
    try:
        with open(os.path.join(folder, f"{name}.pkl"), "wb") as f:
            pickle.dump(result, f)
    finally:
        result.design_info = design_info
    ci = result.conf_int().loc[result.fe_params.index]
    pd.DataFrame({"estimate": result.fe_params, "se": result.bse_fe, "ci_low": ci[0], "ci_high": ci[1]}
                 ).to_csv(os.path.join(folder, f"{name}.csv"), index_label="term")


def load_model(path):
    """The statsmodels result as returned by fit_mixed; it works with difference_curve & co.
    `result.formula` and `result.data` hold the formula and the data of the fit."""
    with open(path, "rb") as f:
        result = pickle.load(f)
    _, X = patsy.dmatrices(result.formula, result.data, return_type="dataframe")
    result.design_info = X.design_info
    return result


# MARK: plot data
def save_plot_data(data, folder):
    os.makedirs(os.path.join(folder, "plot_data"), exist_ok=True)
    with open(os.path.join(folder, "plot_data.pkl"), "wb") as f:
        pickle.dump(data, f)
    for name, value in _tables(data):
        value.to_csv(os.path.join(folder, "plot_data", f"{name}.csv"), index=False)


def _tables(data):
    for name, value in data.items():
        if isinstance(value, pd.DataFrame):
            yield name, value
    if data["by_value"]:
        yield "by_value", pd.concat([cv.assign(value=v) for v, cv in data["by_value"].items()])
    cp = data["changepoint"]
    yield "changepoint_profile", pd.concat(
        [cp["profile"].assign(model="both")]
        + [r["profile"].assign(model=f"class_{g}") for g, r in cp["by_class"].items()])
    yield "changepoint_tau", pd.DataFrame(
        [{"model": "both", "tau": cp["tau"], "ci_low": cp["ci"][0], "ci_high": cp["ci"][1]}]
        + [{"model": f"class_{g}", "tau": r["tau"], "ci_low": r["ci"][0], "ci_high": r["ci"][1]}
           for g, r in cp["by_class"].items()])


def load_plot_data(folder):
    with open(os.path.join(folder, "plot_data.pkl"), "rb") as f:
        return pickle.load(f)


# MARK: figures
def draw_all(data, folder):
    """The two combined figures next to `folder`, and one image per panel in folder/figures."""
    folder = os.path.normpath(folder)
    return [plot_results(data, folder + ".png"),
            plot_changepoints(data["changepoint"], folder + "_changepoint.png"),
            *plot_panels(data, os.path.join(folder, "figures"))]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m src.utils.longitudinal_analysis.LMM.saving <folder> [<folder> ...]")
    for folder in sys.argv[1:]:
        print("\n".join(draw_all(load_plot_data(folder), folder)))
