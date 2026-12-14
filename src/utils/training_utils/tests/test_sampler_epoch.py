"""SamplerEpoch keeps the pattern sampler's epoch in step with training, including the
batches that persistent dataloader workers prefetch before on_train_start.

    pytest src/utils/training_utils/tests/test_sampler_epoch.py
"""
import importlib
import importlib.util
import sys
import types
from pathlib import Path

import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from pd_training.callbacks.sampler_epoch import SamplerEpoch

REPO = Path(__file__).resolve().parents[4]
N_ITEMS = 8


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sampler():
    try:                                    # pattern_sampling only needs it to build from a csv
        importlib.import_module("src.utils.data_loading.absolute_path_helpers")
    except Exception:
        sys.modules["src.utils.data_loading.absolute_path_helpers"] = types.SimpleNamespace(
            return_pattern_df_path=None)
    ps = _load("pattern_sampling_under_test", REPO / "src/utils/data_loading/pattern_sampling.py")
    toy = _load("epoch_sampling_test_data", REPO / "src/utils/data_loading/tests/epoch_sampling_test.py")
    s = ps.PatternSampler.from_df(toy._toy_df(), n_q=13, case_pattern_matching="random_controls")
    s.enable_cycling(seed=1)
    return s


class Stream(IterableDataset):
    """Each item records the epoch the worker read from the sampler when it drew a control."""

    def __init__(self, sampler, case):
        self.sampler, self.case = sampler, case

    def __iter__(self):
        w = get_worker_info()
        for i in range(N_ITEMS):
            if w is None or i % w.num_workers == w.id:
                self.sampler.sample(self.case, "train")
                yield torch.tensor([float(self.sampler._epoch.value)])


class Recorder(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(1, 1)
        self.seen = []                      # (trainer epoch, sampler epoch seen by the worker)

    def training_step(self, batch, i):
        self.seen += [(self.current_epoch, int(v)) for v in batch.view(-1)]
        return self.lin(batch).pow(2).mean()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def _fit(sampler, max_epochs, callbacks, ckpt_dir, ckpt_path=None):
    case = next(u for u in sampler.uids if str(u)[3] == "0" and sampler.control_for(u) is not None)
    loader = DataLoader(Stream(sampler, case), batch_size=2, num_workers=2, persistent_workers=True)
    model = Recorder()
    last = ModelCheckpoint(dirpath=ckpt_dir, save_top_k=0, save_last=True, monitor=None)
    L.Trainer(max_epochs=max_epochs, callbacks=callbacks + [last], logger=False, accelerator="cpu",
              enable_progress_bar=False, enable_model_summary=False).fit(model, loader, ckpt_path=ckpt_path)
    return model.seen


def test_fresh_run_every_batch_sees_its_epoch(sampler, tmp_path):
    sampler.set_epoch(-1)                   # as built by build_pattern_sampler
    seen = _fit(sampler, 3, [SamplerEpoch(sampler)], tmp_path)
    assert len(seen) == 3 * N_ITEMS
    assert all(e == s for e, s in seen), seen


def test_without_early_set_prefetch_sees_unset(sampler, tmp_path):
    # the bug this guards against: only on_train_start / on_train_epoch_end
    class Late(SamplerEpoch):
        def __init__(self, s):
            L.Callback.__init__(self)
            self.sampler = s
    sampler.set_epoch(-1)
    seen = _fit(sampler, 2, [Late(sampler)], tmp_path)
    assert any(s == -1 for e, s in seen if e == 0)
    assert all(e == s for e, s in seen if e > 0)


def test_resumed_run_every_batch_sees_its_epoch(sampler, tmp_path):
    sampler.set_epoch(-1)
    _fit(sampler, 2, [SamplerEpoch(sampler)], tmp_path)
    sampler.set_epoch(-1)                   # a new process would start unset
    seen = _fit(sampler, 4, [SamplerEpoch(sampler)], tmp_path, ckpt_path=str(tmp_path / "last.ckpt"))
    assert {e for e, _ in seen} == {2, 3}
    assert all(e == s for e, s in seen), seen
