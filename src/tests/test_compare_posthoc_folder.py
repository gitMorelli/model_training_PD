"""python -m pytest -q src/tests/test_compare_posthoc_folder.py"""
import pickle

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from src.utils.evaluation.binned_metrics import binned_metrics, save_binned_metrics
from src.utils.model_comparison import binned_metrics_path, compare_models, find_posthoc_folder

RAW, CAL = "posthoc_analysis", "posthoc_analysis_calibrated"
MOD = "X_window"


def add(root, version, folder, auc, axis="censoring_dt", summary=True):
    run = root / "identity_model_results" / "checkpoints" / f"v_{version}"
    path = run / "evaluation_on_val" / MOD / folder / f"axis_{axis}"
    path.mkdir(parents=True)
    if summary:
        with open(path / "summary.pkl", "wb") as f:
            pickle.dump({-5: {"youden": {"roc_auc": auc, "pr_auc": auc}}}, f)
    return run


def compare(root, **kw):
    out = compare_models(str(root), modality=MOD, axis=kw.pop("axis", "censoring_dt"),
                         configs_folder=str(root / "no_configs"), **kw)
    return out, dict(zip(out["table"]["run"].str[-3:], out["table"]["roc_auc@-5"]))


@pytest.mark.parametrize("axis", ["censoring_dt", "case_dt"])
def test_calibrated_only(tmp_path, axis):
    add(tmp_path, 1, CAL, 0.8, axis)
    assert compare(tmp_path, axis=axis)[1] == {"v_1": 0.8}


def test_uncalibrated_only_still_works(tmp_path, capsys):
    add(tmp_path, 1, RAW, 0.7)
    assert compare(tmp_path)[1] == {"v_1": 0.7}
    assert "mixed" not in capsys.readouterr().out


def test_calibrated_preferred_and_mix_reported(tmp_path, capsys):
    add(tmp_path, 1, RAW, 0.7)
    add(tmp_path, 1, CAL, 0.8)
    add(tmp_path, 2, RAW, 0.6)
    assert compare(tmp_path)[1] == {"v_1": 0.8, "v_2": 0.6}
    assert "mixed" in capsys.readouterr().out


def test_explicit_folder(tmp_path):
    add(tmp_path, 1, RAW, 0.7)
    add(tmp_path, 1, CAL, 0.8)
    add(tmp_path, 2, CAL, 0.9)
    out, auc = compare(tmp_path, posthoc_folder=RAW)
    assert auc == {"v_1": 0.7}
    assert [r[-3:] for r, _ in out["missing"] if _ == "no post-hoc results"] == ["v_2"]
    assert out["out_dir"].endswith(RAW)


def test_other_axis_or_interrupted_calibrated_falls_back(tmp_path):
    run = add(tmp_path, 1, RAW, 0.7)
    add(tmp_path, 1, CAL, 0.8, axis="age")
    assert find_posthoc_folder(run, "val", MOD, "censoring_dt") == RAW
    add(tmp_path, 1, CAL, 0.8, summary=False)
    assert find_posthoc_folder(run, "val", MOD, "censoring_dt") == RAW
    assert find_posthoc_folder(run, "val", MOD, "case_dt") is None


def test_binned_curves_read_from_the_same_folder(tmp_path):
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 300)
    df = pd.DataFrame({"true_label": y, "case_dt": rng.uniform(-10, 0, 600),
                       "probability_1": 1 / (1 + np.exp(-(y + rng.normal(size=600))))})
    run = add(tmp_path, 1, CAL, 0.8, axis="case_dt")
    res = binned_metrics(df, group_column=None, n_steps=5, n_boot=50)
    save_binned_metrics(res, binned_metrics_path(str(run), "val", MOD, "case_dt", "youden", 0, CAL))
    out, _ = compare(tmp_path, axis="case_dt")
    assert np.isfinite(out["table"]["binned_roc_auc_mean_pre"]).all()
    assert not out["missing"]


def test_run_files_lists_calibrated_summaries(tmp_path):
    from src.scripts.compare_DL_models import _run_files
    run = add(tmp_path, 1, CAL, 0.8)
    assert len(_run_files(str(run))["post_hoc"]) == 1
    add(tmp_path, 1, RAW, 0.7)
    assert len(_run_files(str(run))["post_hoc"]) == 2


@pytest.mark.parametrize("axis", ["case_dt", "censoring_dt", "age"])
def test_full_report_for_years_from_diagnosis(tmp_path, capsys, axis):
    add(tmp_path, 1, CAL, 0.8, axis=axis)
    add(tmp_path, 2, CAL, 0.9, axis=axis)
    dest = tmp_path / "out"
    compare(tmp_path, axis=axis, out_dir=str(dest), score_window=(-5, 0))
    made = axis != "age"
    assert (dest / "report.html").is_file() == made
    assert (dest / "groups").is_dir() == made
    assert (dest / "leaderboard.csv").is_file() == made
    assert ("only made for" in capsys.readouterr().out) != made
    if made:
        assert f"Time axis: {axis}" in (dest / "report.html").read_text(encoding="utf-8")
