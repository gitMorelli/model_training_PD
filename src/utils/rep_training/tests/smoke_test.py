"""Synthetic end-to-end check of rep_training (no project data, no torch).

    python -m src.utils.rep_training.tests.smoke_test
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.utils.rep_training import (aggregate_to_subject, build_rows, cross_validate_search,
                                    fit_and_evaluate, make_subject_folds, RowLayout,
                                    subject_permutation_importance, subject_table)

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
    print("\nsmoke test passed")


if __name__ == "__main__":
    main()
