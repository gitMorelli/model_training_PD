"""Selection per (modality, property) pair and per-modality name rules (synthetic data).

    python -m src.utils.rep_training.tests.modality_units_test
"""
import warnings

import numpy as np

from src.utils.rep_training import cross_validate_search, fit_and_evaluate
from src.utils.rep_training.selection import (PropertySelector, apply_name_selection,
                                              parse_block)
from src.utils.rep_training.tests.selection_predictions_test import hf_names, synthetic_long
from src.utils.rep_training.tests.smoke_test import sk_factory


def selector_units():
    assert parse_block("hand_sentences_full_q12") == ("hand_sentences_full", "q12")
    assert parse_block("X") == ("X", "") and parse_block("mean") == (None, "mean")
    rng = np.random.default_rng(0)
    n = 2000
    y = (rng.random(n) < 0.2).astype(int)
    mods = ["X", "number", "hand_sentences_full"]
    cols, names = [], []
    for m in mods:
        for q in (1, 2, 3):
            for p in range(5):
                v = rng.normal(size=n)
                if p == 0 and m == "X":
                    v += 1.2 * y                 # informative only in X
                if p == 1:
                    v += 0.6 * y                 # informative everywhere
                cols.append(v)
                names.append(f"{m}_q{q}|p{p}")
    X = np.column_stack(cols)
    sel = PropertySelector(names=names, unit="modality_property", top_k=4).fit(X, y)
    kept = set(sel.report_.loc[sel.report_.kept, "unit"])
    assert kept == {"X|p0", "X|p1", "number|p1", "hand_sentences_full|p1"}, kept
    assert sel.transform(X).shape[1] == 12 and sel.n_selected_properties_ == 2
    sel = PropertySelector(names=names, unit="property", top_k=1).fit(X, y)
    assert set(sel.report_.loc[sel.report_.kept, "unit"]) == {"p1"}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s2 = PropertySelector(names=[f"rep|p{p}" for p in range(5)], unit="modality_property",
                              top_k=1).fit(X[:, :5], y)
    assert s2.unit_used_ == "property" and any("modality_property" in str(x.message) for x in w)
    X2 = X.copy()
    for q in (1, 2, 3):
        X2[:, names.index(f"number_q{q}|p3")] = X2[:, names.index(f"X_q{q}|p3")] * 3 + 0.01
    r = PropertySelector(names=names, unit="modality_property", max_corr=0.95).fit(X2, y).report_
    r = r.set_index("unit")
    assert r.loc["number|p3", "reason"].startswith("corr") or \
        r.loc["X|p3", "reason"].startswith("corr")
    print("selector: p0 kept for X only, p1 for every modality; fallback on pooled "
          "columns; correlation across modalities")


def per_modality_names():
    names, n_pd = hf_names(n_pd=6, n_generic=10)
    df = synthetic_long(names)
    out, kept = apply_name_selection(df, names, {"per_modality": {"number": {"groups": ["pd"]}}},
                                     verbose=False)
    assert kept == names                                   # no top-level rule: same length
    num = np.stack(out.loc[out.modality == "number", "rep"].to_numpy())
    x = np.stack(out.loc[out.modality == "X", "rep"].to_numpy())
    assert np.isnan(num[:, n_pd:]).all() and np.isfinite(num[:, :n_pd]).any()
    assert np.isfinite(x[:, n_pd:-1]).any()
    assert np.stack(df["rep"].to_numpy()).shape == np.stack(out["rep"].to_numpy()).shape
    for bad in ({"per_modality": {"digit": {"groups": ["pd"]}}},
                {"per_modality": {"number": {"group": ["pd"]}}}):
        try:
            apply_name_selection(df, names, bad, verbose=False)
            raise AssertionError(f"not refused: {bad}")
        except (KeyError, ValueError):
            pass
    print("per-modality rules: non-pd properties blanked in number only; typos refused")
    return df, names, n_pd


def cv_with_pairs(df, names, n_pd):
    fs = {"drop_constant": True, "top_k": 3, "unit": "modality_property"}
    space = {"model_params": {"C": [1.0], "class_weight": ["balanced"]},
             "data": {"row_level": ["subject"], "combine": ["concat"]},
             "preprocessing": {"impute": ["median"]}}
    res = cross_validate_search(df, model="logreg", search_space=space, class_col="label",
                                prop_names=names, n_splits=3, model_factory=sk_factory,
                                feature_selection=fs, verbose=False)
    r = res.results.iloc[0]
    assert r["selected_units_mean"] == 3 and 1 <= r["selected_properties_mean"] <= 3
    fin = fit_and_evaluate(df, res.best_config, model="logreg", class_col="label",
                           layout=res.layout, model_factory=sk_factory, feature_selection=fs,
                           verbose=False)
    rep = fin.selection_report
    assert set(rep.columns) >= {"unit", "modality", "property"}
    kept = rep[rep["kept"]]
    assert len(kept) == 3 and set(kept["modality"]) <= {"X", "number"}
    assert set(kept["property"]) <= set(names[:2]), kept      # the informative ones
    print("CV with unit=modality_property: 3 pairs per fold;", sorted(kept["unit"]))


def main():
    selector_units()
    df, names, n_pd = per_modality_names()
    cv_with_pairs(df, names, n_pd)
    print("\nmodality units test passed")


if __name__ == "__main__":
    main()
