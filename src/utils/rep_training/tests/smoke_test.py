"""Synthetic end-to-end check of rep_training (no project data, no torch).

    python -m src.utils.rep_training.tests.smoke_test
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.utils.rep_training import (aggregate_to_subject, build_rows, check_copies,
                                    cross_validate_search, expand_search_space,
                                    fit_and_evaluate, make_subject_folds, RowLayout,
                                    subject_permutation_importance, subject_table)
from src.utils.rep_training.search import _subject_weights

MODS = ["X_original", "digit_original", "text_original"]


def sk_factory(name, **kw):
    assert name == "logreg"
    return LogisticRegression(max_iter=2000)


def synthetic(n_groups=120, controls_per_group=4, n_persons=400, D=6, seed=0):
    """Matched case-control groups; controls can be reused across groups."""
    rng = np.random.default_rng(seed)
    persons = np.array([f"P{i:04d}" for i in range(n_persons)])
    cases = rng.choice(persons, n_groups, replace=False)
    pool = np.setdiff1d(persons, cases)
    n_train_groups = int(0.75 * n_groups)
    pools = {"train": pool[: int(0.75 * len(pool))], "val": pool[int(0.75 * len(pool)):]}
    rows, labels = [], {}
    for g in range(n_groups):
        split = "train" if g < n_train_groups else "val"
        controls = rng.choice(pools[split], controls_per_group, replace=False)
        members = [(cases[g], 1)] + [(c, 0) for c in controls]
        for pid, y in members:
            uid = f"{pid}_{g:03d}"
            labels[uid] = (y, split)
            for q in range(1, 14):
                for m in MODS:
                    rep = rng.normal(size=D)
                    rep[0] += 0.25 * y
                    if rng.random() < 0.3:  # missing / masked block
                        rep[:] = np.nan
                    rows.append((uid, q, m, rep))
    df = pd.DataFrame(rows, columns=["subject_id", "q", "modality", "rep"])
    df["split"] = df["subject_id"].map(lambda u: labels[u][1])
    df["label"] = df["subject_id"].map(lambda u: labels[u][0])
    return df, [f"p{j}" for j in range(D)]


def main():
    df, props = synthetic()
    layout = RowLayout.from_df(df[df.split == "train"], props)

    # Row levels: shapes and no all-NaN rows below the subject level.
    for level, comb, ctx, width in [("subject", "concat", False, 13 * 3 * 6),
                                    ("subject", "mod", False, 3 * 6),
                                    ("subject", "mean", False, 6),
                                    ("questionnaire", "concat", True, 3 * 6 + 13),
                                    ("questionnaire", "mean", False, 6),
                                    ("modality", "none", True, 6 + 13 + 3)]:
        rs = build_rows(df, layout, level, comb, ctx, class_col="label")
        assert rs.X.shape[1] == width, (level, comb, rs.X.shape)
        if level != "subject":
            feat = ~np.char.startswith(rs.names.astype(str), "ctx|")
            assert not np.isnan(rs.X[:, feat]).all(axis=1).any()
        assert set(rs.uid) <= set(rs.subjects.uid)

    # Folds never split a person.
    subj = subject_table(df[df.split == "train"], "label")
    folds = make_subject_folds(subj, 5, 2, seed=1, verbose=False)
    for r in range(2):
        assert (folds.groupby("person")[f"fold_r{r}"].nunique() == 1).all()

    # Aggregation.
    s = pd.DataFrame({"uid": ["a", "b", "c"], "y": [1, 0, 1]})
    fr = aggregate_to_subject(["a", "a", "a", "b"], [0.9, 0.6, 0.2, 0.1], s, "majority", 0.5, 0.3)
    assert np.allclose(fr.probability_1, [2 / 3, 0.0, 0.3]) and list(fr.n_rows) == [3, 1, 0]
    fr = aggregate_to_subject(["a", "a", "b"], [0.9, 0.5, 0.1], s, "mean", fallback=0.2)
    assert np.allclose(fr.probability_1, [0.7, 0.1, 0.2])

    space = {
        "model_params": {"C": [0.1, 1.0], "class_weight": ["balanced"]},
        "data": {"row_level": ["subject", "questionnaire", "modality"],
                 "combine": ["concat", "mod", "mean"], "add_context": [False, True]},
        "preprocessing": [{"impute": [None, "mean"], "use_pca": [False], "max_nan_frac": [0.95]},
                          {"impute": ["median"], "use_pca": [True], "n_components": [3]}],
        "training": {"row_weighting": ["none", "subject"]},
        "aggregation": {"method": ["mean", "majority", "logit_mean"], "threshold": [0.5]},
    }
    res = cross_validate_search(df, model="logreg", search_space=space, class_col="label",
                                prop_names=props, n_splits=4, n_repeats=1, seed=0,
                                model_factory=sk_factory, n_jobs=2)
    # impute=None + logreg fails (NaN input): recorded, not fatal.
    assert res.results["error"].notna().any() and res.results["mean_pr_auc"].notna().any()
    assert res.best_oof["unique_id"].is_unique

    final = fit_and_evaluate(df, res.best_config, model="logreg", class_col="label",
                             layout=res.layout, model_factory=sk_factory)
    val_uids = set(df.loc[df.split == "val", "subject_id"])
    assert set(final.results_df.unique_id) == val_uids
    assert final.metrics["pr_auc"] > final.metrics["prevalence"]

    imp = subject_permutation_importance(final.pipeline, final.rows_eval, final.config,
                                         fallback=0.2, n_repeats=3)
    print(imp.head())
    assert imp.iloc[0]["group"] == "p0"
    copies_checks(df, props)
    imputation_checks(df, props)
    print("\nsmoke test passed")


def add_copies(df, n_copies=2, labels=(1,), drop_q=4, splits=("train",), seed=0):
    """Copies of the chosen subjects with `drop_q` extra questionnaires masked."""
    rng = np.random.default_rng(seed)
    df = df.assign(copy=0)
    who = df[df["label"].isin(labels) & df["split"].isin(splits)]["subject_id"].unique()
    out = [df]
    for c in range(1, n_copies + 1):
        for uid in who:
            sub = df[df["subject_id"] == uid].copy()
            drop = rng.choice(np.arange(1, 14), drop_q, replace=False)
            sub["rep"] = [np.full_like(r, np.nan) if q in drop else r
                          for q, r in zip(sub["q"], sub["rep"])]
            sub["copy"] = c
            out.append(sub)
    return pd.concat(out, ignore_index=True)


def copies_checks(df, props):
    print("\n===== augmented copies =====")
    aug = add_copies(df, n_copies=2, splits=("train", "val"))
    tr = df[df.split == "train"]
    layout = RowLayout.from_df(tr, props)

    info = check_copies(aug, "label")
    assert info["copy_blocks_missing_in_original"] == 0
    assert info["copies_outside_train"] > 0

    # Below the subject level copies change nothing.
    for level, comb in [("questionnaire", "concat"), ("modality", "none")]:
        a = build_rows(aug, layout, level, comb, True, class_col="label")
        b = build_rows(df, layout, level, comb, True, class_col="label")
        assert np.array_equal(a.X, b.X, equal_nan=True) and not a.has_copies

    # Subject level: one row per (subject, copy).
    a = build_rows(aug[aug.split == "train"], layout, "subject", "mean", class_col="label")
    n_cases = tr.drop_duplicates("subject_id")["label"].sum()
    assert a.n_rows == tr["subject_id"].nunique() + 2 * n_cases
    assert a.subjects.loc[a.subjects.y == 1, "n_rows"].eq(3).all()
    w = _subject_weights(a.uid)
    assert np.allclose(pd.Series(w).groupby(a.uid).sum(), w.sum() / a.subjects.shape[0])

    # Copy options collapse when they cannot matter.
    space = {"data": {"row_level": ["subject", "modality"], "combine": ["mean"]},
             "preprocessing": {"impute": ["mean"], "fit_preprocessing_on": ["all", "original"]},
             "training": {"row_weighting": ["none", "subject"]}}
    assert len(expand_search_space(space, False, has_copies=False)[0]) == 1 + 2
    assert len(expand_search_space(space, False, has_copies=True)[0]) == 4 + 2

    space = {"model_params": {"C": [1.0], "class_weight": ["balanced"]},
             "data": {"row_level": ["subject", "questionnaire"], "combine": ["mean"]},
             "preprocessing": {"impute": ["mean"], "max_nan_frac": [0.5],
                               "fit_preprocessing_on": ["all", "original"]},
             "training": {"row_weighting": ["none", "subject"]}}
    res = cross_validate_search(aug, model="logreg", search_space=space, class_col="label",
                                prop_names=props, n_splits=4, model_factory=sk_factory,
                                verbose=False)
    n_train = tr["subject_id"].nunique()
    assert res.results["error"].isna().all()
    assert res.best_oof["unique_id"].is_unique and len(res.best_oof) == n_train

    for cfg in [{"data": {"row_level": "subject", "combine": "concat"},
                 "preprocessing": {"impute": "mean", "max_nan_frac": 0.5,
                                   "fit_preprocessing_on": fit_on}}
                for fit_on in ("all", "original")]:
        fin = fit_and_evaluate(aug, cfg, model="logreg", class_col="label", layout=layout,
                               model_factory=sk_factory, verbose=False)
        assert fin.results_df["unique_id"].is_unique
        assert set(fin.results_df.unique_id) == set(df.loc[df.split == "val", "subject_id"])
        nf = fin.pipeline.named_steps["nan_filter"].nan_frac_
        orig_rows = fin.rows_train.X[fin.rows_train.is_original]
        expect = np.isnan(orig_rows if fin.config["preprocessing"]["fit_preprocessing_on"]
                          == "original" else fin.rows_train.X).mean(0)
        assert np.allclose(nf, expect)
        print(f"fit_preprocessing_on={fin.config['preprocessing']['fit_preprocessing_on']}: "
              f"val PR-AUC {fin.metrics['pr_auc']:.3f}, "
              f"columns kept {fin.pipeline.named_steps['nan_filter'].keep_.sum()}")


def imputation_checks(df, props):
    print("\n===== constant imputation / missing indicators =====")
    from src.utils.rep_training import build_pipeline
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 6)); X[rng.random(X.shape) < 0.2] = np.nan
    X[:, 5] = rng.normal(size=200)                      # one column without NaN
    y = (rng.random(200) < 0.3).astype(int)

    pipe = build_pipeline("logreg", {}, {"impute": "constant", "fill_value": -5.0, "scale": False},
                          model_factory=sk_factory).fit(X, y)
    assert np.allclose(pipe.named_steps["impute"].statistics_, -5.0)
    pipe = build_pipeline("logreg", {}, {"impute": "constant"}, model_factory=sk_factory).fit(X, y)
    assert np.allclose(pipe.named_steps["impute"].statistics_, -999.0)
    pipe = build_pipeline("logreg", {}, {"impute": "median", "add_indicator": True},
                          model_factory=sk_factory).fit(X, y)
    assert pipe[:-1].transform(X).shape[1] == 6 + 5     # indicators only for NaN columns

    space = {"preprocessing": {"impute": ["constant", None, "median"],
                               "fill_value": [-999.0, None, "x"],
                               "add_indicator": [False, True]}}
    cfgs, skipped = expand_search_space(space, False)
    # constant(-999) x ind 2 + None x 1 + median x ind 2; fill_value "x" is invalid
    assert len(cfgs) == 5, [c["preprocessing"] for c in cfgs]
    assert skipped and all("fill_value" in r for _, r in skipped)

    space = {"model_params": {"C": [1.0], "class_weight": ["balanced"]},
             "data": {"row_level": ["subject"], "combine": ["mean"]},
             "preprocessing": [{"impute": ["constant"], "fill_value": [-999.0]},
                               {"impute": ["median"], "add_indicator": [True]}]}
    res = cross_validate_search(df, model="logreg", search_space=space, class_col="label",
                                prop_names=props, n_splits=4, model_factory=sk_factory,
                                verbose=False)
    assert res.results["error"].isna().all() and len(res.results) == 2
    print(res.results[["mean_pr_auc", "preprocessing.impute", "preprocessing.fill_value",
                       "preprocessing.add_indicator"]].to_string())


if __name__ == "__main__":
    main()
