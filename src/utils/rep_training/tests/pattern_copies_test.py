"""Pattern-sampler copies: mask_features + train_on="copies" (no project data, no torch).

    python -m src.utils.rep_training.tests.pattern_copies_test
"""
import importlib.util
import pathlib
import sys
import types

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

ROOT = pathlib.Path(__file__).resolve().parents[4]


def _load_pattern_sampler():
    sys.modules.setdefault("torch", types.SimpleNamespace(initial_seed=lambda: 0))
    sys.modules.setdefault("src.utils.data_loading.absolute_path_helpers",
                           types.SimpleNamespace(return_pattern_df_path=None,
                                                 return_risk_dt_path=None))
    spec = importlib.util.spec_from_file_location(
        "pattern_sampling", ROOT / "src/utils/data_loading/pattern_sampling.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PatternSampler


def _load_data_module(sampler, original_data):
    stub = types.ModuleType("src.utils.data_loading")
    stub.build_pattern_sampler = lambda params: (sampler, None) if sampler else None
    stub.questionnaires_to_keep = lambda *a: list(range(1, 11))
    sys.modules["src.utils.data_loading"] = stub
    import src.utils.rep_training.data as data
    data.build_pattern_sampler = stub.build_pattern_sampler
    data.questionnaires_to_keep = stub.questionnaires_to_keep
    data.pd = types.SimpleNamespace(**{k: getattr(pd, k) for k in dir(pd) if not k.startswith("__")})
    data.pd.read_parquet = lambda p: original_data
    return data


class Recorder(BaseEstimator, ClassifierMixin):
    """Logistic regression that remembers how many rows it was fitted on."""
    def fit(self, X, y, sample_weight=None):
        self.n_fit_ = len(y)
        self.m_ = LogisticRegression(max_iter=500).fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.m_.classes_
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba(X)


def main():
    PatternSampler = _load_pattern_sampler()
    rng = np.random.default_rng(0)

    # 30 groups: 1 case + 3 controls; groups 0..23 train, 24..29 val
    recs, ids = [], []
    for g in range(30):
        for i, cc in enumerate([True, False, False, False]):
            uid = f"P{g:02d}{i}_{g:02d}"
            split = "train" if g < 24 else "val"
            # cases: q1..q8 (shorter, censored); controls: random patterns over q1..q13
            qs = range(1, 9) if cc else sorted(rng.choice(np.arange(1, 14), 9, replace=False))
            for q in qs:
                recs.append({"unique_id": uid, "q": int(q), "group": f"{g:02d}",
                             "case_control": cc, "num_chunks": 1})
            ids.append((uid, split, int(cc)))
    pdf = pd.DataFrame(recs)
    sampler = PatternSampler.from_df(pdf, n_q=13, case_pattern_matching="random_controls")
    sampler.row  # noqa

    # all_patterns semantics
    case = ids[0][0]
    m_val = sampler.all_patterns(case, "val")
    m_tr, src = sampler.all_patterns(case, "train", return_source=True)
    assert isinstance(sampler.all_patterns([case, case], "train"), list)
    assert m_val.shape == (1, 13) and m_tr.shape == (3, 13) and case not in set(src)

    # long df: every subject has data for all q, 2 modalities; unknown subject dropped
    rows = []
    for uid, split, y in ids + [("ZZZ_99", "train", 0)]:
        for q in range(1, 14):
            for mod in ("number", "hand"):
                rep = rng.normal(size=3)
                rep[0] += 0.8 * y
                rows.append((uid, q, mod, rep))
    df = pd.DataFrame(rows, columns=["subject_id", "q", "modality", "rep"])
    ref = pd.DataFrame([{"unique_id": u, "split": s, "label": y} for u, s, y in ids])

    data = _load_data_module(sampler, ref)
    params = {"list_of_ids_paths": "x", "filter_modality": "digit", "copy_col": "copy"}
    out, keep = data.mask_features(df, params)

    assert "ZZZ_99" not in set(out.subject_id)
    lab = dict(zip(ref.unique_id, ref.label)); spl = dict(zip(ref.unique_id, ref.split))
    for uid in ref.unique_id:
        n_cp = out.loc[out.subject_id == uid, "copy"].nunique()
        if spl[uid] == "val":
            assert n_cp == 1
        else:
            assert n_cp == (4 if lab[uid] == 1 else 2), (uid, n_cp)   # case: own + 3 controls
    assert keep[(case, 0)] == list(range(1, 9))
    assert {tuple(keep[(case, c)]) for c in (1, 2, 3)} == \
        {tuple(np.flatnonzero(m) + 1) for m in m_tr}
    # a control: copy 1 == copy 0 (its own pattern)
    ctrl = ids[1][0]
    assert keep[(ctrl, 0)] == keep[(ctrl, 1)]

    # with a sampler the modality gate is left to the sampler
    out2, _ = data.mask_features(df, {**params, "filter_modality": "anything"})
    assert len(out2) == len(out)
    # without a sampler, a gate modality absent from the data fails loudly
    data.build_pattern_sampler = lambda params: None
    try:
        data.mask_features(df, {**params, "filter_modality": "nope"})
        raise AssertionError("should have raised")
    except ValueError as e:
        assert "nope" in str(e)
    data.build_pattern_sampler = lambda params: (sampler, None)

    long = out.merge(ref, left_on="subject_id", right_on="unique_id")
    from src.utils.rep_training import RowLayout, build_rows, check_copies
    from src.utils.rep_training.search import fit_pipeline, canonicalize, DEFAULTS, SECTIONS
    from src.utils.rep_training import cross_validate_search, fit_and_evaluate

    info = check_copies(long[long.split == "train"], "label")
    print(info["missing_fraction_by_label"])
    tr = long[long.split == "train"]
    layout = RowLayout.from_df(tr, ["a", "b", "c"])
    rs = build_rows(tr, layout, "subject", "concat", class_col="label")
    n_sub = tr.subject_id.nunique()
    n_case = tr.drop_duplicates("subject_id").label.sum()
    assert rs.n_rows == n_sub + 3 * n_case + (n_sub - n_case)
    assert rs.copy_rows.sum() == 3 * n_case + (n_sub - n_case)       # copies only

    fac = lambda name, **kw: Recorder()
    for train_on, expect in (("copies", rs.copy_rows.sum()), ("all", rs.n_rows)):
        cfg = canonicalize({s: {**DEFAULTS[s]} for s in SECTIONS}, has_copies=True)
        cfg["training"]["train_on"] = train_on
        cfg["preprocessing"].update(impute="mean", fit_preprocessing_on="original")
        pipe = fit_pipeline(rs.X, rs.y, rs.uid, "rec", cfg, 0, fac, None,
                            is_original=rs.is_original, copy_rows=rs.copy_rows)
        assert pipe.steps[-1][1].n_fit_ == expect, (train_on, pipe.steps[-1][1].n_fit_)
        # preprocessing fitted on the originals
        assert np.allclose(pipe.named_steps["impute"].statistics_,
                           np.nanmean(rs.X[rs.is_original], axis=0))

    space = {"model_params": {},
             "data": {"row_level": ["subject", "modality"], "combine": ["mean"]},
             "preprocessing": {"impute": ["mean"]},
             "training": {"train_on": ["copies", "all"], "row_weighting": ["subject"]}}
    res = cross_validate_search(long, model="rec", search_space=space, class_col="label",
                                prop_names=["a", "b", "c"], n_splits=4, model_factory=fac,
                                verbose=False)
    assert res.results["error"].isna().all()
    assert len(res.results) == 3                      # subject x 2 train_on + modality x 1
    assert len(res.best_oof) == n_sub and res.best_oof.unique_id.is_unique
    fin = fit_and_evaluate(long, {"data": {"row_level": "subject", "combine": "mean"},
                                  "preprocessing": {"impute": "mean"},
                                  "training": {"train_on": "copies"}},
                           model="rec", class_col="label", layout=res.layout,
                           model_factory=fac, verbose=False)
    assert fin.config["training"]["train_on"] == "copies"
    assert fin.pipeline.steps[-1][1].n_fit_ == rs.copy_rows.sum()
    assert len(fin.results_df) == ref[ref.split == "val"].shape[0]
    print(res.results[["mean_pr_auc", "data.row_level", "training.train_on"]].to_string())
    print("\npattern copies test passed")


if __name__ == "__main__":
    main()
