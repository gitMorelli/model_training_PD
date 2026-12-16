"""Feature selection (by name, data driven) and saved predictions (synthetic data).

    python -m src.utils.rep_training.tests.selection_predictions_test
"""
import os
import pickle
import shutil
import tempfile

import numpy as np
import pandas as pd

import src.utils.rep_training.selection as selection
from src.utils.handwriting_features.extract import output_columns
from src.utils.rep_training import (apply_name_selection, cross_validate_search,
                                    fit_and_evaluate)
from src.utils.rep_training.predictions import (per_step_predictions, predict_split,
                                                save_evaluation, save_exp_params)
from src.utils.rep_training.tests.smoke_test import sk_factory

MODS = ["X", "number"]


def hf_names(n_pd=6, n_generic=10):
    """Real column names: some from the pd group, some generic, plus hf_status."""
    pd_cols = [c for cs in output_columns(groups=("pd",), reductions=("mean", "std")).values()
               for c in cs][:n_pd]
    gen_cols = [c for cs in output_columns(groups=("generic",), reductions=("mean", "std")).values()
                for c in cs][:n_generic]
    return ["hf_" + c for c in pd_cols + gen_cols] + ["hf_status"], len(pd_cols)


def synthetic_long(names, n_inf=2, n_subjects=300, seed=0):
    """Long df; the first n_inf entries of rep carry the signal; q 1..5, random gaps."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_subjects):
        y = int(i % 5 == 0)
        split = "train" if i < 220 else "val"
        last_q = rng.integers(2, 6)
        for q in range(1, last_q + 1):
            for m in MODS:
                r = rng.normal(size=len(names)).astype(np.float32)
                r[:n_inf] += 0.9 * y
                r[-1] = np.nan                                  # hf_status: not numeric
                if rng.random() < 0.15:
                    r[:] = np.nan
                rows.append((f"P{i:03d}_{i % 9:02d}", q, m, split, y, r))
    return pd.DataFrame(rows, columns=["subject_id", "q", "modality", "split", "label", "rep"])


def main():
    names, n_pd = hf_names()
    df = synthetic_long(names)

    # ---- by name ----------------------------------------------------------
    d2, p2 = apply_name_selection(df, names, {"groups": ["pd"]}, verbose=False)
    assert p2 == names[:n_pd] and len(d2["rep"].iloc[0]) == n_pd
    d3, p3 = apply_name_selection(df, names, {"exclude": ["pd_pp_peaks"]}, verbose=False)
    assert "hf_status" not in p3 and len(p3) < len(names) - 1
    d4, p4 = apply_name_selection(df, names, None, verbose=False)
    assert d4 is df and p4 == names
    print(f"by name: pd group -> {len(p2)} of {len(names)} columns; hf_status dropped")

    # ---- data driven, inside every fold ---------------------------------------
    seen = []
    orig_fit = selection.PropertySelector.fit

    def spy(self, X, y=None):
        seen.append(len(X))
        return orig_fit(self, X, y)

    selection.PropertySelector.fit = spy
    fs = {"drop_constant": True, "max_corr": 0.95, "top_k": 3}
    space = {"model_params": {"C": [1.0], "class_weight": ["balanced"]},
             "data": {"row_level": ["subject", "questionnaire"], "combine": ["mean"]},
             "preprocessing": {"impute": ["median"]}}
    tmp = tempfile.mkdtemp()
    try:
        res = cross_validate_search(df, model="logreg", search_space=space, class_col="label",
                                    prop_names=names, n_splits=4, model_factory=sk_factory,
                                    feature_selection=fs, checkpoint_dir=os.path.join(tmp, "ck"),
                                    verbose=False)
        from src.utils.rep_training import build_rows
        full = {lvl: build_rows(df[df.split == "train"], res.layout, lvl, "mean",
                                class_col="label").n_rows for lvl in ("subject", "questionnaire")}
        subj_fits = [n for n in seen if n < full["subject"]]
        q_fits = [n for n in seen if n >= full["subject"]]
        assert subj_fits and all(n < full["subject"] for n in subj_fits), (seen, full)
        assert q_fits and all(n < full["questionnaire"] for n in q_fits), (seen, full)
        assert (res.results["selected_properties_mean"] == 3).all()
        print(f"data driven: fitted {len(seen)} times, each on a training fold only "
              f"({seen} rows; all training rows: {full}), 3 properties kept per fold")

        # resume with other selection settings is refused
        try:
            cross_validate_search(df, model="logreg", search_space=space, class_col="label",
                                  prop_names=names, n_splits=4, model_factory=sk_factory,
                                  feature_selection={**fs, "top_k": 2},
                                  checkpoint_dir=os.path.join(tmp, "ck"), verbose=False)
            raise AssertionError("resume with changed feature selection should fail")
        except RuntimeError as e:
            assert "feature_selection" in str(e)

        final = fit_and_evaluate(df, res.best_config, model="logreg", class_col="label",
                                 layout=res.layout, model_factory=sk_factory,
                                 feature_selection=fs, verbose=False)
        rep = final.selection_report
        kept = set(rep.loc[rep["kept"], "property"])
        assert set(names[:2]) <= kept and len(kept) == 3, kept
        assert rep.loc[rep["property"] == "hf_status", "reason"].item() == "constant"
        print("final fit keeps the 2 informative properties:", sorted(kept))
        selection.PropertySelector.fit = orig_fit

        # ---- predictions ------------------------------------------------------
        for row_level in ("subject", "questionnaire"):
            cfg = {"data": {"row_level": row_level, "combine": "mean"},
                   "preprocessing": {"impute": "median"},
                   "model_params": {"C": 1.0, "class_weight": "balanced"}}
            fin = fit_and_evaluate(df, cfg, model="logreg", class_col="label",
                                   prop_names=names, model_factory=sk_factory, verbose=False)
            preds = predict_split(fin, df, "val")
            steps = per_step_predictions(fin, df, "val", mode="cumulative", verbose=False)
            assert list(steps.columns) == ["unique_id", "slot", "true_label", "predicted_label",
                                           "probability_0", "probability_1", "has_modality_data"]
            assert steps["slot"].between(0, 4).all()
            # at the last questionnaire with data, the cumulative prediction = full data
            last = steps.sort_values("slot").groupby("unique_id").tail(1).set_index("unique_id")
            full = preds.set_index("unique_id").loc[last.index]
            assert np.allclose(last["probability_1"], full["probability_1"])
            # step mode differs from cumulative after the first questionnaire
            st = per_step_predictions(fin, df, "val", mode="step", verbose=False)
            assert len(st) == len(steps)
            # every per-step row is a questionnaire with data
            v = df[(df.split == "val")]
            has = v[[not np.isnan(r).all() for r in v["rep"]]][["subject_id", "q"]].drop_duplicates()
            assert len(has) == len(steps)
            print(f"{row_level}: per-step rows = (subject, questionnaire) pairs with data; "
                  "last cumulative step = full-data prediction")

        run = os.path.join(tmp, "v_1")
        os.makedirs(run)
        params = {"list_of_ids_paths": "x", "class_col": "label"}
        save_exp_params(run, params)
        gdir = save_evaluation(run, "val", preds, steps, metadata=params)
        exp = pickle.load(open(os.path.join(run, "exp_params.pkl"), "rb"))
        eval_path = os.path.join(run, "evaluation_on_val")
        # what post_hoc_analysis does with per_modality=["all_combinations"]
        sub = [f for f in os.listdir(eval_path) if os.path.isdir(os.path.join(eval_path, f))
               and any(f.startswith(m) for m in set(exp["data_modality"]))]
        assert sub == ["all"]
        assert sorted(os.listdir(gdir)) == ["per_step_predictions.csv", "predictions.csv"]
        assert os.path.exists(os.path.join(eval_path, "predictions_metadata.pkl"))
        back = pd.read_csv(os.path.join(gdir, "per_step_predictions.csv"))
        assert len(back) == len(steps)
        print("files in the PD_model_evaluation layout:", os.path.relpath(gdir, tmp))
    finally:
        selection.PropertySelector.fit = orig_fit
        shutil.rmtree(tmp)
    print("\nselection / predictions test passed")


if __name__ == "__main__":
    main()
