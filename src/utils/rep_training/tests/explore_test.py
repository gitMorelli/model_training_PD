"""Feature-selection exploration on synthetic data with real feature names.

    python -m src.utils.rep_training.tests.explore_test
"""
import os
import shutil
import tempfile

import numpy as np

from src.utils.rep_training.explore import (explore_feature_selection, load_selection_options,
                                            save_exploration)
from src.utils.rep_training.tests.selection_predictions_test import hf_names, synthetic_long


def main():
    names, n_pd = hf_names(n_pd=8, n_generic=30)
    df = synthetic_long(names).assign(copy=0)
    # a near-copy of the first generic property, for the correlation pruning
    j = n_pd
    noise = np.random.default_rng(1)
    df["rep"] = [np.r_[r[:j + 1], r[j] * 2 + 0.01 * noise.normal(), r[j + 2:]].astype(np.float32)
                 for r in df["rep"]]

    options = load_selection_options()                    # the shipped option files
    summary, details = explore_feature_selection(df, names, options, class_col="label",
                                                 verbose=False)
    s = summary.set_index("option")
    assert "error" not in s or s["error"].isna().all(), s.get("error")
    left = s["after_by_name"] - s["dropped_constant"] - s["dropped_corr"] - s["dropped_top_k"]
    assert (left == s["properties_kept"]).all()
    assert s.loc["01_pd_only", "kept_pd"] == s.loc["01_pd_only", "properties_kept"] == n_pd
    assert s.loc["02_generic_only"].get("kept_pd", 0) in (0, np.nan) or \
        np.isnan(s.loc["02_generic_only"].get("kept_pd", np.nan))
    assert s.loc["00_all", "dropped_constant"] >= 1       # hf_status
    assert s.loc["03_corr_095", "dropped_corr"] >= 1      # the near-copy
    for name, det in details.items():
        assert det["kept"].sum() == s.loc[name, "properties_kept"]

    out = tempfile.mkdtemp()
    try:
        path = save_exploration(out, summary, details, options, {"features": "synthetic"})
        text = open(path).read()
        assert "Properties kept" in text and "Kept by family" in text
        assert sorted(os.listdir(os.path.join(out, "details"))) == sorted(f"{n}.csv" for n in options)
        assert sorted(os.listdir(os.path.join(out, "configs"))) == sorted(f"{n}.yaml" for n in options)
    finally:
        shutil.rmtree(out)
    print(summary[["option", "properties_kept", "features_kept", "concat_columns"]].to_string(index=False))
    print("\nexplore test passed")


if __name__ == "__main__":
    main()
