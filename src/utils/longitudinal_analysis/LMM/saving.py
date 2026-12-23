"""Files written by run_analysis(path=".../<name>.png"), in two subfolders of .../<name>/ :
statistical_analysis (mixed models, gap between the classes) and changepoint. Each one has

    models/<model>.pkl    fitted model -> load_model
    models/<model>.csv    its fixed effects (estimate, SE, 95% CI)
    plot_data.pkl         every point drawn in the figures -> load_plot_data
    plot_data/*.csv       the same tables, readable without python
    combined.png          all the panels
    figures/*.png         one image per panel

Redraw the figures after a change in plot.py, without fitting anything:

    python -m src.utils.longitudinal_analysis.LMM.saving .../<name> [...]

The files contain subject ids and per-subject values: treat them like the predictions.
"""
import os
import pickle
import sys

import pandas as pd
import patsy

from .plot import changepoint_panels, plot_changepoints, plot_panels, plot_results, result_panels

STATISTICAL, CHANGEPOINT = "statistical_analysis", "changepoint"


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
    if "tau" in data:
        fits = {"both": data, **{f"class_{g}": r for g, r in data["by_class"].items()}}
        yield "profile", pd.concat([r["profile"].assign(model=m) for m, r in fits.items()])
        yield "tau", pd.DataFrame([{"model": m, "tau": r["tau"], "ci_low": r["ci"][0], "ci_high": r["ci"][1]}
                                   for m, r in fits.items()])
        return
    for name, value in data.items():
        if isinstance(value, pd.DataFrame):
            yield name, value
    if data["by_value"]:
        yield "by_value", pd.concat([cv.assign(value=v) for v, cv in data["by_value"].items()])


def load_plot_data(folder):
    with open(os.path.join(folder, "plot_data.pkl"), "rb") as f:
        return pickle.load(f)


# MARK: figures
def draw_folder(folder):
    """Draw combined.png and figures/*.png of one subfolder from its plot_data.pkl."""
    data = load_plot_data(folder)
    combined, panels = ((plot_changepoints, changepoint_panels) if "tau" in data else (plot_results, result_panels))
    return [combined(data, os.path.join(folder, "combined.png")),
            *plot_panels(panels(data), os.path.join(folder, "figures"))]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m src.utils.longitudinal_analysis.LMM.saving .../<name> [...]")
    for run in sys.argv[1:]:
        parts = [p for p in (os.path.join(run, STATISTICAL), os.path.join(run, CHANGEPOINT))
                 if os.path.exists(os.path.join(p, "plot_data.pkl"))]
        if not parts:
            sys.exit(f"no saved results in {run}")
        for part in parts:
            print("\n".join(draw_folder(part)))
