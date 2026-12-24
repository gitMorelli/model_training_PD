"""The scripts and the project's dataloaders on synthetic shards (about two minutes on two CPU cores).

    python -m pytest -q src/utils/deepscm/tests/test_pipeline.py
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.scripts.deepscm import run_counterfactuals, train_deepscm
from src.utils.deepscm import load_run
from src.utils.deepscm import data as D
from src.utils.deepscm.tests import synthetic_shards as syn

CONFIG = os.path.join(os.path.dirname(__file__), "../../../../configs/deepscm/reference.yaml")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("pd") / "data")
    return syn.make(path)


@pytest.fixture
def cfg(root, monkeypatch, tmp_path):
    """The reference config, with a small model and few steps."""
    syn.patch(monkeypatch, root)
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    cfg["num_workers"] = 0
    cfg["experiment"].update(output_dir=str(tmp_path / "runs"), input_size=32, batch_size=8, log_every=10, all_info_path=None)
    cfg["model"].update(widths=[8, 16, 32], z_channels=4, ctx_dim=32, style_dim=16, disease_dim=8)
    for s in cfg["stages"].values():
        s.update(steps=12, val_every=6)
    cfg["stages"]["warmup"]["steps"] = 0
    return cfg


@pytest.fixture
def data(cfg):
    params = D.prepare_params(cfg["experiment"])
    return D.PDData(params, D.load_matched_df(params), cfg["experiment"]["covariates"], num_workers=0)


def batches(data, *args):
    loader, on_epoch = data.loader(*args)
    if on_epoch:
        on_epoch(0)
    return [(raw, data.adapt(raw), data.adapt.ids(raw)) for raw in loader]


def test_controls_loader_has_no_pd(data):
    out = batches(data, "train", "controls")
    ids = set(pd.concat(i for *_, i in out)["unique_id"])
    df = data.df.set_index("unique_id")
    assert len(ids) > 60 and (df.loc[list(ids), "diag_park_final1_quest"] == 0).all()
    assert not any(u.startswith(syn.LATE_CASE) for u in ids)
    assert all((b["D"] == 0).all() for _, b, _ in out)


def test_paired_loader_and_batch_contents(data):
    out = batches(data, "train", "paired")
    forms = pd.concat([i.assign(D=b["D"].numpy(), tau=b["tau"].numpy(), age=b["age"].numpy()) for _, b, i in out],
                      ignore_index=True)
    per_set = forms.drop_duplicates("unique_id").groupby(forms["unique_id"].str[-4:])["D"].agg(["sum", "count"])
    assert ((per_set["count"] <= 2) & (per_set["sum"] <= 1)).all() and (per_set["count"] == 2).mean() > 0.7
    # tau and age are those of that woman at that questionnaire, in years
    df = data.df.set_index("unique_id")
    for r in forms.sample(50, random_state=0).itertuples():
        assert np.isclose(r.tau, df.loc[r.unique_id, f"case_dt_dateq{r.q}"], atol=1e-3)
        assert np.isclose(r.age, df.loc[r.unique_id, f"age_q{r.q}"], atol=1e-3)
    assert forms["tau"].between(-20, 20).all()
    # images: ink = 1 on paper = 0, one channel per view, imputed views blank and masked
    raw, b, _ = out[0]
    assert raw.frames.shape[1:3] == (3, 1) and b["x"].shape[1:] == (3, 32, 32)
    assert b["x"].min() >= 0 and b["x"].max() <= 1 and b["x"].median() == 0 and b["x"].max() > 0.8
    assert all((x[~m] == 0).all() for x, m in ((b["x"], b["mod_mask"]) for _, b, _ in out))
    assert any((~b["mod_mask"]).any() for _, b, _ in out)
    # the pair shares the questionnaires of the control
    pattern = forms.groupby("unique_id")["q"].apply(set)
    for _, pair in pattern.groupby(pattern.index.str[-4:]):
        assert len(pair) == 1 or len(pair.iloc[0] & pair.iloc[1]) / len(pair.iloc[0] | pair.iloc[1]) > 0.5


def test_questionnaires_filled_by_someone_else_are_dropped(data):
    raws = batches(data, "train", "controls")
    seen = pd.concat(i for *_, i in raws)
    helped = seen[seen["unique_id"].str.startswith(syn.HELPED)]
    assert len(helped) and helped["q"].max() <= 11 and seen["q"].max() > 11


def test_val_is_deterministic_and_complete(data):
    a, b = (pd.concat(i.assign(s=x["x"].flatten(1).sum(1).numpy()) for _, x, i in batches(data, "val")) for _ in range(2))
    key = ["unique_id", "q"]
    pd.testing.assert_frame_equal(a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True))
    assert a["unique_id"].nunique() == 40


def test_covariate_codes(data):
    t = data.table
    assert t.categories["profq2"] == [0, 1]                               # 9 = unknown
    df = data.df.drop_duplicates("unique_id").reset_index(drop=True)
    assert (t.cat[df["lateralite"].isna(), 2] == 0).all() and (t.cat[df["lateralite"] == 1, 2] == 2).all()
    assert t.cardinalities == [4, 3, 3]


def test_unmatched_loader(cfg, data, root):
    loader, _, adapt = D.unmatched_loader(data.params, data, 4)
    ids = pd.concat(adapt.ids(raw) for raw in loader)["unique_id"].unique()
    assert set(ids) <= {f"U{i:03d}" for i in range(2, 12)} and len(ids) >= 8     # not S000a (matched), not U001 (q11)
    b = adapt(next(iter(loader)))
    assert b["tau"].isnan().all() and (b["cat"] == 0).all() and b["age"].isfinite().all() and b["cat"].shape[1] == 3


def test_train_resume_and_use(cfg, root, monkeypatch):
    cfg["stages"]["warmup"].update(steps=4, val_every=4, batch_size=4)
    folder = train_deepscm.main(cfg)
    assert {"warmup.pt", "base.pt", "predictor_train.pt", "predictor_eval.pt", "disease.pt", "deepscm.pt",
            "soundness_val.json", "metrics.csv"} <= set(os.listdir(folder))
    assert not [f for f in os.listdir(folder) if f.endswith("_last.pt")]

    # the disease stage changed only the disease pathway
    model, *_ = load_run(folder)
    base = torch.load(os.path.join(folder, "base.pt"), weights_only=True)
    disease = {id(p) for p in model.disease_parameters()}
    for name, p in model.named_parameters():
        assert (id(p) in disease) or torch.equal(p, base[name]), name
    assert any(not torch.equal(p, base[n]) for n, p in model.named_parameters())

    # redo one stage of the same version; the others are not run again
    os.remove(os.path.join(folder, "disease.pt"))
    cfg["experiment"]["version"] = 1
    stamp = os.path.getmtime(os.path.join(folder, "base.pt"))
    assert train_deepscm.main(cfg) == folder and os.path.getmtime(os.path.join(folder, "base.pt")) == stamp

    argv = ["--version", "1", "--num_workers", "0", "--output_dir", cfg["experiment"]["output_dir"], "--n_boot", "50",
            "--n_examples", "1", "--index_csv", os.path.join(root, "index.csv")]
    out = run_counterfactuals.main(run_counterfactuals.get_args(argv + ["--save_images", "--taus", "-10", "0", "5"]))
    ink = pd.read_csv(os.path.join(out, "ink_per_form.csv"))
    assert {"real", "no_pd", "pd_-10y", "pd_+5y"} <= set(ink.columns) and ink["unique_id"].nunique() == 40
    controls = ink[ink["D"] == 0]
    assert np.allclose(controls["no_pd"], controls["reconstruction"])     # removing PD from a control changes nothing
    assert np.isfinite(list(json.load(open(os.path.join(out, "soundness.json"))).values())).all()
    assert len(os.listdir(os.path.join(out, "examples"))) == 2 and os.path.exists(os.path.join(out, "effect_by_stage.png"))
    z = np.load(os.path.join(out, "images", "batch_00000.npz"))
    assert z["no_pd"].shape == (len(z["q"]), 3, 32, 32)

    uid = controls["unique_id"].iloc[0]
    run_counterfactuals.main(run_counterfactuals.get_args(argv + ["--ids", uid]))
    assert any(uid in f for f in os.listdir(os.path.join(out, "examples")))


def test_killed_job_resumes_inside_a_stage(cfg, monkeypatch):
    real = train_deepscm.fit_base

    def killed(module, **kw):
        real(module, **{**kw, "steps": 6})                                # leaves base_last.pt at step 6
        raise KeyboardInterrupt
    monkeypatch.setattr(train_deepscm, "fit_base", killed)
    with pytest.raises(KeyboardInterrupt):
        train_deepscm.main(cfg)
    monkeypatch.setattr(train_deepscm, "fit_base", real)
    folder = train_deepscm.main({**cfg, "experiment": {**cfg["experiment"], "version": 1}})
    log = pd.read_csv(os.path.join(folder, "metrics.csv"))
    assert list(log[log["stage"] == "base_val"]["step"].unique()) == [6, 12]
