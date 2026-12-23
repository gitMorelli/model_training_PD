"""prepare_loaders_PD: force_val from the caller or force_deterministic_sampling from the config.

    python -m pytest -q --noconftest src/utils/data_loading/tests/test_force_val.py
"""
from collections import defaultdict

import pytest

import src.utils.data_loading.pd_dataloaders as pdl


@pytest.mark.parametrize("argument, config, expected", [
    (True, {}, True), (True, {"force_deterministic_sampling": False}, True),
    (False, {"force_deterministic_sampling": True}, True), (False, {}, False)])
def test_force_val(monkeypatch, argument, config, expected):
    seen = []
    monkeypatch.setattr(pdl, "prepare_PD_dataset", lambda *a, is_val, **k: seen.append(is_val))
    monkeypatch.setattr(pdl, "DataLoader", lambda *a, **k: None)
    monkeypatch.setattr(pdl, "get_augmentation_transform", lambda *_: None)

    class Params(defaultdict):                    # any other setting: None
        pass
    params = Params(lambda: None, config)
    pdl.prepare_loaders_PD(0, None, params, set(), set(), None, None, "train", "val", one_only=True, force_val=argument)
    assert seen == [expected]
