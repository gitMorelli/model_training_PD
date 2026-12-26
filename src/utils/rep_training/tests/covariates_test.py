"""Covariates (selected_properties) in the design matrix, the selection, the PCA and the search.

    python -m pytest -q --noconftest src/utils/rep_training/tests/covariates_test.py
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import src.utils.tabular_data_utils as tab
from src.utils.rep_training import (RowLayout, build_pipeline, build_rows, column_groups, cross_validate_search,
                                    fit_and_evaluate)
from src.utils.rep_training.configs import load_run_config
from src.utils.rep_training.covariates import COVARIATES, Covariates, load_covariates
from src.utils.rep_training.predictions import per_step_predictions
from src.utils.rep_training.tests.smoke_test import add_copies, synthetic

ALL = list(COVARIATES)


def factory(name, **kw):
    return LogisticRegression(max_iter=2000)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Features without signal; relative_age separates the classes."""
    d = tmp_path_factory.mktemp("ids")
    rng = np.random.default_rng(0)
    df, props = synthetic(n_groups=60, controls_per_group=3)
    df["rep"] = [r - np.r_[0.25 * y, np.zeros(5)] for r, y in zip(df["rep"], df["label"])]
    df["rep"] = [np.full(6, np.nan) if q > 11 and u < "P02" else r for r, q, u in zip(df["rep"], df["q"], df["subject_id"])]
    df = add_copies(df, n_copies=2)
    ids = df.drop_duplicates("subject_id")[["subject_id", "split", "label"]].rename(columns={"subject_id": "unique_id"})
    n = len(ids)
    ids = ids.assign(etudegp=rng.integers(1, 4, n).astype(float), profq2=rng.integers(0, 2, n), lateralite=0,
                     relative_age=1.5 * ids["label"] + rng.normal(size=n)).reset_index(drop=True)
    ids.loc[0, "etudegp"] = np.nan
    ids.to_parquet(d / "ids.parquet")
    person = ids["unique_id"].str.split("_").str[0]
    age0 = person.map({p: a for p, a in zip(person.unique(), rng.uniform(45, 60, person.nunique()))})
    q = range(1, 14)
    pd.DataFrame({"ident_projet": person, **{f"age_q{i}": age0 + 2.5 * i for i in q}}).drop_duplicates(
        "ident_projet").to_parquet(d / "age.parquet")
    for name in ("case_dt", "censoring_dt", "risk_dt"):
        pd.DataFrame({"unique_id": ids["unique_id"], **{f"{name}_dateq{i}": 2.5 * i - 25 for i in q}}).to_parquet(
            d / f"{name}.parquet")
    mp = pytest.MonkeyPatch()
    for fn, name in (("return_dt_path", "case_dt"), ("return_age_path", "age"),
                     ("return_censoring_dt_path", "censoring_dt"), ("return_risk_dt_path", "risk_dt")):
        mp.setattr(tab, fn, lambda _, name=name: str(d / f"{name}.parquet"))
    params = {"list_of_ids_paths": str(d / "ids.parquet"), "selected_properties": ALL}
    yield df, props, ids.set_index("unique_id"), params, load_covariates(params)
    mp.undo()


def _layout(df, props, cov):
    layout = RowLayout.from_df(df, props)
    layout.covariates = cov
    return layout


def test_values_are_those_of_the_ids_file_and_of_the_dl_encoding(data):
    df, props, ids, params, cov = data
    names = [c for c in cov.subject if c.startswith("etudegp")]
    assert names[:3] == ["etudegp=1.0", "etudegp=2.0", "etudegp=3.0"] and len(names) == 4      # and missing
    assert (cov.subject[names].sum(axis=1) == 1).all()
    assert (cov.subject["etudegp=2.0"] == (ids["etudegp"] == 2).astype(int)).all()
    np.testing.assert_allclose(cov.subject["relative_age"], ids["relative_age"])
    dl, *_ = tab.preprocess_PD_csv(pd.read_parquet(params["list_of_ids_paths"]), ALL, train_df_path=params["list_of_ids_paths"])
    np.testing.assert_array_equal(cov.subject[names].to_numpy(), dl[[f"_etudegp_{i}" for i in range(4)]].to_numpy())
    # age: the same values, in years instead of standardised
    assert np.corrcoef(cov.steps["age_q*"][3], dl["_age_q3_0"])[0, 1] == pytest.approx(1)
    assert load_covariates({**params, "selected_properties": []}) is None


@pytest.mark.parametrize("level, combine", [("subject", "concat"), ("subject", "mod"), ("subject", "mean"),
                                            ("questionnaire", "concat"), ("questionnaire", "mean"), ("modality", "none")])
def test_rows_only_gain_columns_and_steps_follow_the_data(data, level, combine):
    df, props, ids, params, cov = data
    kw = dict(row_level=level, combine=combine, add_context=True, class_col="label")
    a, b = build_rows(df, _layout(df, props, None), **kw), build_rows(df, _layout(df, props, cov), **kw)
    k = a.X.shape[1]
    np.testing.assert_array_equal(a.X, b.X[:, :k])
    assert (a.uid == b.uid).all() and list(b.names[:k]) == list(a.names) and all(n.startswith("cov|") for n in b.names[k:])
    C = pd.DataFrame(b.X[:, k:].astype(float), columns=b.names[k:])
    np.testing.assert_allclose(C["cov|relative_age"], ids["relative_age"].loc[b.uid])

    has = df.assign(has=[not np.isnan(r).all() for r in df["rep"]]).groupby(["subject_id", "copy", "q"])["has"].any()
    age = cov.steps["age_q*"]
    for i in np.random.default_rng(0).choice(len(b.uid), 60, replace=False):
        u, c = b.uid[i], b.copy[i]
        if level != "subject":
            assert C["cov|age_q*"][i] == pytest.approx(age.loc[u, b.q[i]])
            continue
        want = age.loc[u].where(has.loc[u, c].reindex(age.columns))
        if combine == "concat":
            np.testing.assert_allclose(C.loc[i, [f"cov|age_q*=q{q}" for q in range(1, 14)]].astype(float), want)
        else:
            assert C["cov|age_q*"][i] == pytest.approx(want.mean())


def test_selection_keeps_them_and_pca_leaves_them_out(data):
    df, props, _, _, cov = data
    rs = build_rows(df[df["split"] == "train"], _layout(df, props, cov), "subject", "mod", class_col="label")
    n_cov = sum(n.startswith("cov|") for n in rs.names)
    sel = {"drop_constant": True, "max_corr": 0.5, "top_k": 2, "unit": "property"}
    for prep in ({"impute": "median"}, {"impute": "median", "use_pca": True, "n_components": 3}):
        p = build_pipeline("logreg", {}, {**prep, "max_nan_frac": .95}, model_factory=factory, feature_names=rs.names,
                           feature_selection=sel).fit(rs.X, rs.y)
        n = 3 if "use_pca" in prep else len(p["select"].keep_cols_) - n_cov
        Z = p[:-1].transform(rs.X)
        assert Z.shape[1] == n + n_cov and p["select"].n_selected_ == 2
        j = n + [str(x) for x in rs.names if x.startswith("cov|")].index("cov|relative_age")
        x = rs.X[:, list(rs.names).index("cov|relative_age")].astype(float)
        np.testing.assert_allclose(Z[:, j], (x - x.mean()) / x.std(), atol=1e-4)


def test_importance_has_one_group_per_covariate(data):
    df, props, _, _, cov = data
    names = build_rows(df, _layout(df, props, cov), class_col="label").names
    for by in ("prop", "key"):
        g = {k: len(v) for k, v in column_groups(names, by).items() if k.startswith("cov|")}
        assert g == {"cov|etudegp": 4, "cov|profq2": 2, "cov|lateralite": 1, "cov|relative_age": 1, "cov|age_q*": 13,
                     "cov|case_dt_dateq*": 13}


def test_search_final_fit_per_step_and_resume(data, tmp_path):
    df, props, _, params, cov = data
    space = {"model_params": {"C": [1.0]}, "data": {"combine": ["mean"]}, "preprocessing": {"impute": ["median"]},
             "training": {"train_on": ["copies"], "row_weighting": ["subject"]}}
    kw = dict(model="logreg", search_space=space, class_col="label", prop_names=props, n_splits=3, model_factory=factory,
              verbose=False)
    plain = cross_validate_search(df, layout=_layout(df, props, None), **kw)
    layout = _layout(df, props, cov)
    res = cross_validate_search(df, layout=layout, checkpoint_dir=str(tmp_path), **kw)
    assert res.results["mean_pr_auc"][0] > plain.results["mean_pr_auc"][0] + 0.2
    final = fit_and_evaluate(df, res.best_config, model="logreg", class_col="label", layout=layout, model_factory=factory,
                             verbose=False)
    assert final.metrics["pr_auc"] > final.metrics["prevalence"] + 0.2
    steps = per_step_predictions(final, df, "val", verbose=False)
    assert steps["probability_1"].notna().all() and steps["slot"].nunique() == 13

    cross_validate_search(df, layout=layout, checkpoint_dir=str(tmp_path), **kw)                  # same: resumes
    other = Covariates(cov.subject[["relative_age"]], {})
    for c in (None, other):
        with pytest.raises(RuntimeError, match="covariates"):
            cross_validate_search(df, layout=_layout(df, props, c), checkpoint_dir=str(tmp_path), **kw)


@pytest.mark.parametrize("value, message", [("etudegp", "must be a list"), ("[age]", "options"),
                                            ("[risk_dt_dateq*]", "options"), ("[diag_park_final1_quest]", "options")])
def test_wrong_names_stop_the_run(tmp_path, value, message):
    (tmp_path / "r.yaml").write_text(f"selected_properties: {value}\n")
    with pytest.raises((TypeError, ValueError), match=message):
        load_run_config(str(tmp_path / "r.yaml"), verbose=False)
