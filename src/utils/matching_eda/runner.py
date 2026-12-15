"""Run every analysis and write PNGs, CSVs and the HTML summary to `out_dir`."""

import os
import time
import warnings

import pandas as pd

from . import config as C
from . import balance, cohort_flow, integrity, observation_pattern, pd_development, report
from .loading import load, Notes
from .plotting import set_style


def write_logs(tables, out_dir, paths, time_axis):
    """columns_used.log / .csv: every column read, its file and its use. run_notes.log: the data notes."""
    prov = tables["provenance"].frame()
    prov.to_csv(os.path.join(out_dir, "columns_used.csv"), index=False)
    with open(os.path.join(out_dir, "columns_used.log"), "w", encoding="utf-8") as f:
        f.write(f"matching_eda run {time.strftime('%Y-%m-%d %H:%M:%S')}, time axis = {time_axis}\n\nFiles\n")
        for k, v in paths.items():
            f.write(f"  {k:<10} {v}\n")
        f.write("\nColumns (grouped by source file)\n")
        for src, d in prov.groupby("source", sort=False):
            f.write(f"\n[{src}] {d['file'].iloc[0]}\n")
            for r in d.itertuples():
                f.write(f"  {r.column:<36} {r.used_for}" + (f"  ({r.how})" if r.how else "") + "\n")
    with open(os.path.join(out_dir, "run_notes.log"), "w", encoding="utf-8") as f:
        for level, msg in tables["notes"]:
            f.write(f"[{level}] {msg}\n")


def run_matching_eda(out_dir, paths=None, sections=("cohort", "integrity", "balance", "pd", "obs"),
                     time_axis=C.DEFAULT_TIME_AXIS):
    """time_axis: "case_dt" (default, dt file) or "censoring_dt" (censoring file, calendar time relative
    to the case's diagnosis date). It decides which waves are "before diagnosis" and the years before
    diagnosis used everywhere."""
    paths = {**C.DEFAULT_PATHS, **(paths or {})}
    os.makedirs(out_dir, exist_ok=True)
    set_style()
    t0 = time.time()
    tables = load(paths, Notes(), time_axis)
    res = {}
    steps = [("cohort", cohort_flow.run), ("integrity", integrity.run), ("balance", balance.run),
             ("pd", pd_development.run),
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
    write_logs(tables, out_dir, paths, time_axis)
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}")
    print(f"columns used: {os.path.join(out_dir, 'columns_used.log')}")
    if path:
        print(f"summary: {path}")
    return tables, res
