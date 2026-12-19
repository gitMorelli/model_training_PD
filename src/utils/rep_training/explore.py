"""How many features each feature-selection option keeps (no training).

Every YAML file of a folder (default configs/feature_selection/) is one option:

    description: PD features, without near-duplicates      # optional
    by_name:                     # as params["feature_selection"]["by_name"]
      groups: [pd]
    data_driven:                 # as params["feature_selection"]["data_driven"]
      drop_constant: true
      max_corr: 0.95
      top_k: null
    data:                        # matrix the data-driven steps look at (optional)
      row_level: modality        # modality (default): one row per (subject, q, modality)
      combine: none              # subject / questionnaire levels as in the search space

All options are applied to the same data: the training split (copy 0) prepared with
the script's current parameters. The data-driven steps are fitted once on all those
rows; in training they are fitted again in every fold, so counts there can differ a
little (top_k is fixed; max_corr / drop_constant can vary by fold).

Output, in a new folder (e.g. <features folder>/feature_selection/v_N/):
    summary.txt                 readable tables: counts per option, kept features by
                                group and by family
    summary.csv                 the per-option counts
    details/<option>.csv        every property: feature, group, family, missing
                                fraction, score, kept, why it was dropped
    configs/<option>.yaml       copies of the option files
"""
import json
import os
import shutil
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from .rows import RowLayout, build_rows, originals
from .selection import (BY_NAME_KEYS, PropertySelector, by_name_active, check_data_driven,
                        data_driven_active, property_of, resolve_feature_columns,
                        select_by_name)

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "feature_selection"
OPTION_KEYS = ("description", "by_name", "data_driven", "data")


def load_selection_options(folder=None) -> dict:
    """{option name: config} for every .yaml file in the folder (sorted by name)."""
    folder = Path(folder) if folder else CONFIG_DIR
    if not folder.is_dir():
        raise FileNotFoundError(f"no feature-selection config folder {folder}")
    options = {}
    for path in sorted(folder.glob("*.y*ml")):
        cfg = yaml.safe_load(open(path)) or {}
        unknown = set(cfg) - set(OPTION_KEYS)
        if unknown:
            raise KeyError(f"{path}: unknown keys {sorted(unknown)}; use {list(OPTION_KEYS)}")
        bad = set(cfg.get("by_name") or {}) - set(BY_NAME_KEYS)
        if bad:
            raise KeyError(f"{path}: by_name: unknown keys {sorted(bad)}; use {BY_NAME_KEYS}")
        check_data_driven(cfg.get("data_driven"))
        options[path.stem] = {**cfg, "_path": str(path)}
    if not options:
        raise FileNotFoundError(f"no .yaml files in {folder}")
    return options


def _describe(d: Optional[dict]) -> str:
    d = {k: v for k, v in (d or {}).items() if v not in (None, False, [], {})}
    return ", ".join(f"{k}={v}" for k, v in d.items()) if d else "-"


def explore_feature_selection(df: pd.DataFrame, prop_names, options: dict, *, class_col: str,
                              id_col: str = "subject_id", copy_col: str = "copy",
                              split: str = "train", default_row_level: str = "modality",
                              seed: int = 0, verbose: bool = True):
    """Apply every option to the same rows -> (summary DataFrame, {option: details})."""
    part = originals(df[df["split"] == split], copy_col)
    if part.empty:
        raise ValueError(f"no rows in split {split!r}")
    layout = RowLayout.from_df(part, prop_names)
    props = list(layout.prop_names)
    registry = resolve_feature_columns(props).set_index("column")
    n_blocks = len(layout.qs) * len(layout.modalities)

    matrices = {}

    def matrix(row_level, combine):
        key = (row_level, combine)
        if key not in matrices:
            t0 = time.time()
            rs = build_rows(part, layout, row_level, combine, False, class_col=class_col,
                            id_col=id_col, copy_col=copy_col)
            prop_of_col = np.array([property_of(n) for n in rs.names], dtype=object)
            miss = pd.Series(np.isnan(rs.X).mean(axis=0)).groupby(prop_of_col).mean()
            matrices[key] = (rs, prop_of_col, miss)
            if verbose:
                print(f"[explore] {row_level}/{combine} matrix: {rs.X.shape[0]} rows x "
                      f"{rs.X.shape[1]} columns ({time.time() - t0:.0f}s)")
        return matrices[key]

    rows, details = [], {}
    for name, opt in options.items():
        t0 = time.time()
        by_name = opt.get("by_name") or {}
        dd = opt.get("data_driven") or {}
        data = opt.get("data") or {}
        row_level = data.get("row_level", default_row_level)
        combine = data.get("combine", "none" if row_level == "modality" else "concat")
        rec = {"option": name, "description": opt.get("description", ""),
               "by_name": _describe(by_name), "data_driven": _describe(dd),
               "matrix": f"{row_level}/{combine}", "properties_total": len(props),
               "features_total": int(registry["feature"].nunique())}
        try:
            # by name
            if by_name_active(by_name):
                keep, _ = select_by_name(props, verbose=False,
                                         **{k: v for k, v in by_name.items() if k in BY_NAME_KEYS})
            else:
                keep = np.ones(len(props), dtype=bool)
            after_name = [p for p, k in zip(props, keep) if k]
            det = pd.DataFrame({"property": props})
            det = det.join(registry[["feature", "group", "family"]], on="property")
            det["kept"] = keep
            det["reason"] = np.where(keep, "", "by_name")
            det["score"] = np.nan

            # data driven, on the chosen matrix
            rs, prop_of_col, miss = matrix(row_level, combine)
            det["missing_frac"] = det["property"].map(miss)
            rec.update(after_by_name=len(after_name), dropped_constant=0, dropped_corr=0,
                       dropped_top_k=0)
            if data_driven_active(dd):
                cols = np.flatnonzero(np.isin(prop_of_col, after_name) | pd.isna(prop_of_col))
                sel = PropertySelector(names=rs.names[cols], random_state=seed, **dd)
                sel.fit(rs.X[:, cols], rs.y)
                r = sel.report_.set_index("property")
                det = det.set_index("property")
                det.loc[r.index, "score"] = r["score"]
                dropped = r.index[~r["kept"]]
                det.loc[dropped, "kept"] = False
                det.loc[dropped, "reason"] = r.loc[dropped, "reason"]
                det = det.reset_index()
                reasons = r.loc[~r["kept"], "reason"]
                rec.update(dropped_constant=int((reasons == "constant").sum()),
                           dropped_corr=int(reasons.str.startswith("corr").sum()),
                           dropped_top_k=int((reasons == "top_k").sum()))
            kept = det[det["kept"]]
            rec.update(properties_kept=len(kept),
                       features_kept=int(kept["feature"].nunique()),
                       unmatched_kept=int(kept["feature"].isna().sum()),
                       concat_columns=len(kept) * n_blocks,
                       seconds=round(time.time() - t0, 1))
            for g, n in kept["group"].fillna("unmatched").value_counts().items():
                rec[f"kept_{g}"] = int(n)
            details[name] = det.sort_values(["kept", "score"], ascending=[False, False])
        except Exception as e:                    # one bad option does not stop the others
            rec["error"] = f"{type(e).__name__}: {e}"
            if verbose:
                print(f"[explore] {name}: {rec['error']}")
        rows.append(rec)
        if verbose and "error" not in rec:
            print(f"[explore] {name}: {rec['properties_kept']} of {len(props)} properties "
                  f"({rec['features_kept']} features) kept")
    return pd.DataFrame(rows), details


def save_exploration(out_dir: str, summary: pd.DataFrame, details: dict, options: dict,
                     context: dict) -> str:
    """Write summary.txt / summary.csv / details/*.csv / configs/*.yaml -> summary.txt path."""
    os.makedirs(os.path.join(out_dir, "details"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "configs"), exist_ok=True)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    for name, det in details.items():
        det.to_csv(os.path.join(out_dir, "details", f"{name}.csv"), index=False)
    for name, opt in options.items():
        shutil.copy(opt["_path"], os.path.join(out_dir, "configs", f"{name}.yaml"))

    count_cols = [c for c in ["option", "properties_total", "after_by_name", "dropped_constant",
                              "dropped_corr", "dropped_top_k", "properties_kept",
                              "features_kept", "concat_columns", "error"] if c in summary]
    group_cols = ["option"] + sorted(c for c in summary if c.startswith("kept_"))
    by_family = (pd.DataFrame({n: d[d["kept"]]["family"].fillna("(unmatched)").value_counts()
                               for n, d in details.items()}).fillna(0).astype(int))
    by_family.index.name = "family"
    lines = [
        "Feature selection exploration",
        "=" * 29,
        f"written      : {time.strftime('%Y-%m-%d %H:%M:%S')}",
        *[f"{k:<13}: {v}" for k, v in context.items()],
        "",
        "Counts are properties (entries of the feature vector, e.g. hf_cell_pd_pdad_x_mean).",
        "In the subject-level concat matrix each property gives one column per",
        "questionnaire x modality block (concat_columns).",
        "Data-driven steps here are fitted once on all training rows; in training they",
        "are fitted again in every fold.",
        "",
        "Options",
        "-------",
        summary[["option", "description", "by_name", "data_driven", "matrix"]]
        .to_string(index=False),
        "",
        "Properties kept",
        "---------------",
        summary[count_cols].to_string(index=False),
        "",
        "Kept by group",
        "-------------",
        summary[group_cols].fillna(0).astype({c: int for c in group_cols[1:]})
        .to_string(index=False),
        "",
        "Kept by family (properties)",
        "---------------------------",
        by_family.to_string(),
        "",
        "Per-property details (feature, group, family, missing fraction, score = |Cohen's d|,",
        "kept, reason): details/<option>.csv",
    ]
    path = os.path.join(out_dir, "summary.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path
