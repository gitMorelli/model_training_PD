"""Interrupt a checkpointed search and resume it (synthetic data, no torch).

    python -m src.utils.rep_training.tests.resume_test
"""
import os
import shutil
import tempfile

import numpy as np
import pandas as pd

import src.utils.rep_training.checkpoint as ck
import src.utils.rep_training.search as search
from src.utils.rep_training import cross_validate_search
from src.utils.rep_training.tests.smoke_test import add_copies, sk_factory, synthetic

SPACE = {
    "model_params": {"C": [0.1, 1.0], "class_weight": ["balanced"]},
    "data": {"row_level": ["subject", "questionnaire"], "combine": ["mean", "concat"]},
    "preprocessing": {"impute": ["mean", "median"], "max_nan_frac": [0.95]},
    "aggregation": {"method": ["mean", "majority"]},
}
KW = dict(model="logreg", search_space=SPACE, class_col="label", n_splits=3,
          model_factory=sk_factory, fits_per_batch=6, verbose=False)


class Interrupt(Exception):
    pass


def run(df, props, ckpt_dir, **kw):
    """Search, counting the fold fits actually run."""
    n = {"fits": 0}
    orig = search._fit_predict_fold

    def counting(*a, **k):
        n["fits"] += 1
        return orig(*a, **k)

    search._fit_predict_fold = counting
    try:
        res = cross_validate_search(df, prop_names=props, checkpoint_dir=ckpt_dir, **{**KW, **kw})
    finally:
        search._fit_predict_fold = orig
    return res, n["fits"]


def scores(res):
    return {r.config_json: (round(r.mean_pr_auc, 10), round(r.pooled_pr_auc, 10))
            for r in res.results.itertuples()}


def main():
    df, props = synthetic(seed=7)
    df = add_copies(df, n_copies=1, labels=(0, 1))
    tmp = tempfile.mkdtemp()
    try:
        # 1. uninterrupted reference run
        ref, n_ref = run(df, props, os.path.join(tmp, "ref"))
        n_cfg = len(ref.results)
        print(f"reference: {n_cfg} configs, {n_ref} fold fits")

        # 2. interrupt after 7 saved configs
        d = os.path.join(tmp, "run")
        orig_append = ck.SearchCheckpoint.append
        calls = {"n": 0}

        def append_then_stop(self, key, rec, oof):
            orig_append(self, key, rec, oof)
            calls["n"] += 1
            if calls["n"] == 7:
                raise Interrupt()

        ck.SearchCheckpoint.append = append_then_stop
        try:
            run(df, props, d)
            raise AssertionError("should have been interrupted")
        except Interrupt:
            pass
        finally:
            ck.SearchCheckpoint.append = orig_append

        # simulate a kill in the middle of a write: a cut result line and
        # prediction rows of a config whose result line is missing
        with open(os.path.join(d, ck.RESULTS), "a") as f:
            f.write('{"config_key": "cut')
        with open(os.path.join(d, ck.OOF), "a") as f:
            f.write("X_1,0,0,0.5,0.5,1,0,0,deadbeefdeadbeef\nY_2,1,0,0.")

        # 3. resume: only the remaining configs run, results identical
        res, n_fits = run(df, props, d)
        assert len(res.results) == n_cfg
        assert scores(res) == scores(ref), "resumed scores differ from the reference"
        assert res.best_config == ref.best_config
        assert 0 < n_fits < n_ref, (n_fits, n_ref)
        print(f"resumed: {n_fits} of {n_ref} fold fits run again")

        # 4. resume a finished run: nothing to fit, best OOF read from disk
        res2, n2 = run(df, props, d)
        assert n2 == 0 and scores(res2) == scores(ref)
        a = ref.best_oof.sort_values(["unique_id", "repeat"]).reset_index(drop=True)
        b = res2.best_oof.sort_values(["unique_id", "repeat"]).reset_index(drop=True)
        assert np.allclose(a["probability_1"], b["probability_1"])
        assert (a["unique_id"].astype(str) == b["unique_id"].astype(str)).all()

        # 5. a larger search space reuses what is done and runs only the new configs
        bigger = {**SPACE, "model_params": {"C": [0.1, 1.0, 10.0], "class_weight": ["balanced"]}}
        res3, n3 = run(df, props, d, search_space=bigger)
        assert len(res3.results) == n_cfg * 3 // 2 and 0 < n3 < n_ref
        print(f"bigger space: {len(res3.results)} configs, {n3} new fold fits")

        # 6. changes that make scores incomparable stop the resume
        for what, kw, data in [
            ("n_splits", {"n_splits": 4}, df),
            ("seed", {"seed": 1}, df),
            ("data", {}, df.assign(rep=[r + 1e-3 for r in df["rep"]])),
            ("subjects", {}, df[df.subject_id != df.subject_id.iloc[0]]),
        ]:
            try:
                run(data, props, d, **kw)
                raise AssertionError(f"resume with changed {what} should fail")
            except RuntimeError as e:
                assert "cannot resume" in str(e)
        print("changed settings / data are refused")

        # 7. parallel workers with batches
        res4, _ = run(df, props, os.path.join(tmp, "par"), n_jobs=2)
        assert scores(res4) == scores(ref)
        print("parallel run with checkpoint matches")
    finally:
        shutil.rmtree(tmp)
    print("\nresume test passed")


if __name__ == "__main__":
    main()
