"""Run every analysis and write PNGs, CSVs and the HTML summary to `out_dir`."""

import os
import time
import warnings

import pandas as pd

from . import config as C
from . import balance, integrity, observation_pattern, pd_development, report
from .loading import load, Notes
from .plotting import set_style


def run_matching_eda(out_dir, paths=None, sections=("integrity", "balance", "pd", "obs")):
    paths = {**C.DEFAULT_PATHS, **(paths or {})}
    os.makedirs(out_dir, exist_ok=True)
    set_style()
    t0 = time.time()
    tables = load(paths, Notes())
    res = {}
    steps = [("integrity", integrity.run), ("balance", balance.run), ("pd", pd_development.run),
             ("obs", observation_pattern.run)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)       # empty slices -> NaN, expected
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)
        for name, fn in steps:
            if name in sections:
                print(f"--- {name} ---")
                res[name] = fn(tables, out_dir)
    path = report.build(tables, res, out_dir, paths) if set(sections) >= {"integrity", "balance", "pd", "obs"} \
        else None
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}")
    if path:
        print(f"summary: {path}")
    return tables, res
