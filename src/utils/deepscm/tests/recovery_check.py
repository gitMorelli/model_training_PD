"""Does the whole pipeline recover a known disease effect? Synthetic shards, real scripts.

    python -m src.utils.deepscm.tests.recovery_check /tmp/deepscm_check      (~40 minutes on two CPU cores)

PD shrinks the strokes along a sigmoid in tau (synthetic_shards.shrink): no effect 15 years before
diagnosis, half the length some years after it. Compare the three curves of effect_by_stage.png, and
look at the example figures.
"""
import os
import sys

import pandas as pd
import pytest
import yaml

from src.scripts.deepscm import run_counterfactuals, train_deepscm
from src.utils.deepscm.tests import synthetic_shards as syn


def main(out, version=None, num_workers=2):
    root = os.path.join(out, "data")
    if not os.path.exists(root):
        syn.make(root, n_sets=(("train", 80), ("val", 30), ("test", 2)))
    with open(os.path.join(os.path.dirname(__file__), "../../../../configs/deepscm/reference.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["num_workers"] = num_workers
    cfg["experiment"].update(version=version, output_dir=os.path.join(out, "runs"), input_size=32, prefetch_factor=2, all_info_path=None)
    cfg["model"].update(widths=[16, 32, 64], z_channels=4, ctx_dim=64, style_dim=32, disease_dim=16)
    cfg["stages"]["base"].update(steps=600, lr=1e-3, warmup=20, kl_warmup_steps=200, val_every=200)
    cfg["stages"]["predictor"].update(steps=400, lr=1e-3, warmup=20, val_every=100)
    cfg["stages"]["disease"].update(steps=400, lr=1e-3, warmup=20, val_every=100)
    with pytest.MonkeyPatch.context() as mp:
        syn.patch(mp, root)
        folder = train_deepscm.main(cfg)
        res = run_counterfactuals.main(run_counterfactuals.get_args(
            ["--version", folder.rsplit("_", 1)[1], "--num_workers", str(num_workers), "--n_examples", "3",
             "--output_dir", cfg["experiment"]["output_dir"], "--taus", "-15", "-5", "0", "5", "10"]))
    effect = pd.read_csv(os.path.join(res, "effect_by_stage.csv"))
    print(effect.pivot_table(index=["view", "tau_from"], columns="estimate", values="ratio").round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:3]))
