"""Run files of t_on_representations_cv: the reference files, the defaults, the checks.

    python -m pytest -q --noconftest src/utils/rep_training/tests/run_config_test.py
"""
import copy

import pytest
import yaml

from src.utils.rep_training.configs import (CONFIG_ROOT, RUN_DEFAULTS, _flat, load_run_config, load_search_space,
                                            save_run_config, save_used_configs)
from src.utils.rep_training.search import DEFAULTS, expand_search_space


@pytest.fixture
def load(tmp_path):
    def go(text):
        path = tmp_path / "my_run.yaml"
        path.write_text(text)
        return load_run_config(str(path), verbose=False)
    return go


def test_reference_run_has_every_setting_with_its_default():
    reference = yaml.safe_load((CONFIG_ROOT / "runs" / "reference_claude.yaml").read_text())
    assert reference == RUN_DEFAULTS
    assert load_run_config("reference_claude", verbose=False) == RUN_DEFAULTS


def test_reference_search_space_has_every_setting_with_its_default():
    reference = yaml.safe_load((CONFIG_ROOT / "search_spaces" / "reference_claude.yaml").read_text())
    assert reference.pop("model_params") == "xgb"
    assert reference == {s: {k: [v] for k, v in d.items()} for s, d in DEFAULTS.items() if s != "model_params"}
    space, _ = load_search_space("reference_claude", model="xgb", verbose=False)
    grid_only, _ = expand_search_space({"model_params": space["model_params"]}, verbose=False)
    assert expand_search_space(space, verbose=False)[0] == grid_only


def test_left_out_settings_take_the_default_and_null_switches_off(load):
    p = load("censor_time: 5y\nfeature_selection: {data_driven: {top_k: null}}\nholdout_config: {model_params: {max_depth: 2}}")
    expected = copy.deepcopy(RUN_DEFAULTS)
    expected["censor_time"] = "5y"
    expected["feature_selection"]["data_driven"]["top_k"] = None
    expected["holdout_config"]["model_params"] = {"max_depth": 2}
    assert p == expected
    assert load("") == RUN_DEFAULTS
    assert load("feature_selection: null")["feature_selection"] is None
    assert load("feature_selection: {by_name: null}")["feature_selection"]["by_name"] is None
    p["debug"]["enabled"] = True                             # the defaults are not shared between runs
    assert RUN_DEFAULTS["debug"]["enabled"] is False


@pytest.mark.parametrize("text, message", [
    ("censor_tme: 5y", "did you mean 'censor_time'"),
    ("debug: {n_split: 2}", "did you mean 'debug.n_splits'"),
    ("feature_selection: {data_driven: {topk: 3}}", "topk"),
    ("feature_selection: {by_name: {group: [pd]}}", "group"),
    ("selected_model: catboost", "options"),
    ("explore_selection: {row_level: rows}", "explore_selection.row_level"),
    ("censor_time: 5", "censor_time"), ("censor_time: 5years", "censor_time"), ("censor_time: null", "censor_time"),
    ("eval_splits: val", "must be a list"), ("eval_splits: [vall]", "vall"),
    ("debug: null", "block of settings"), ("debug: true", "block of settings"),
    ("holdout_config: {preprocessing: {impute: [median]}}", "one value"),
])
def test_mistakes_are_reported_with_the_file(load, text, message):
    with pytest.raises((KeyError, ValueError, TypeError), match=message) as e:
        load(text)
    assert "my_run.yaml" in str(e.value)


@pytest.mark.parametrize("window", ["pre_diagnosis", "all_matched", "all", "5y", "+5y", "10y:+2y", ":2.5y", "10y:"])
def test_time_windows(load, window):
    assert load(f'censor_time: "{window}"')["censor_time"] == window


def test_saved_run_can_be_loaded_again(tmp_path):
    p = load_run_config("reference_claude", verbose=False)
    p.update(n_jobs=7, resume_dir="/somewhere/v_3", input_file_path="added by the script")
    save_run_config(p, str(tmp_path))
    again = load_run_config(str(tmp_path / "run.yaml"), verbose=False)
    assert again == {**RUN_DEFAULTS, "n_jobs": 7}
    assert list(_flat(again)) == list(_flat(RUN_DEFAULTS))


def test_configs_of_the_run_folder_survive_a_resume(tmp_path):
    path = tmp_path / "search_space.yaml"
    path.write_text("data: {}\n")
    save_used_configs({"search_space": path, "model_params": None}, str(tmp_path))
    assert path.read_text() == "data: {}\n"
