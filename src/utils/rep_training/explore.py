"""How many features each feature-selection option keeps (no training).

Every YAML file of a folder (default configs/feature_selection/) is one option:

    description: PD features, without near-duplicates      # optional
    by_name:                     # as params["feature_selection"]["by_name"]
      groups: [pd]
      per_modality:              # optional extra rules for single modalities
        number: {groups: [pd]}
    data_driven:                 # as params["feature_selection"]["data_driven"]
      drop_constant: true
      max_corr: 0.95
      top_k: null
      unit: property             # or modality_property
    data:                        # matrix the data-driven steps look at (optional)
      row_level: modality        # default: modality for unit=property,
      combine: none              # questionnaire/concat for unit=modality_property

Each option goes through the same steps as in training: the by-name rules on the
training split (copy 0) prepared with the script's current parameters, the design
matrix, then the data-driven steps, fitted once on all those rows (in training they
are refitted in every fold, so counts there can differ a little).

Units: a property (all its modalities together) or, when an option uses
unit=modality_property or per-modality rules, a (modality, property) pair.

Output, in a new folder (e.g. <features folder>/feature_selection/v_N/):
    summary.txt                 readable tables: counts per option, kept by group, by
                                modality and by family
    summary.csv                 the per-option counts
    details/<option>.csv        every unit: modality, property, feature, group, family,
                                missing fraction, score, kept, why it was dropped
    configs/<option>.yaml       copies of the option files
"""
import json
import os
import shutil
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from .rows import RowLayout, build_rows, originals
from .selection import (PropertySelector, apply_name_selection, by_name_active, check_by_name,
                        check_data_driven, data_driven_active,
                        name_selection_units, resolve_feature_columns)

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "feature_selection"
OPTION_KEYS = ("description", "by_name", "data_driven", "data")
PAIR_UNIT = "modality x property"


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
        try:
            check_by_name(cfg.get("by_name"))
            check_data_driven(cfg.get("data_driven"))
        except (KeyError, ValueError, TypeError) as e:
            raise type(e)(f"{path}: {e}") from None
        options[path.stem] = {**cfg, "_path": str(path)}
    if not options:
        raise FileNotFoundError(f"no .yaml files in {folder}")
    return options


def _describe(d: Optional[dict]) -> str:
    d = {k: v for k, v in (d or {}).items() if v not in (None, False, [], {})}
    return ", ".join(f"{k}={v}" for k, v in d.items()) if d else "-"


def _missing(df: pd.DataFrame, props) -> dict:
    """Missing fraction of every property, per modality ({(mod, prop)}) and overall ({"*"})."""
    out, total = {}, []
    for m, g in df.groupby("modality", sort=False):
        R = np.isnan(np.stack(g["rep"].to_numpy()).astype(float))
        total.append(R)
        out.update({(m, p): float(v) for p, v in zip(props, R.mean(axis=0))})
    out["*"] = dict(zip(props, np.vstack(total).mean(axis=0).tolist()))
    return out


def explore_feature_selection(df: pd.DataFrame, prop_names, options: dict, *, class_col: str,
                              id_col: str = "subject_id", copy_col: str = "copy",
                              split: str = "train", default_row_level: str = "modality",
                              seed: int = 0, verbose: bool = True):
    """Apply every option to the same rows -> (summary DataFrame, {option: details})."""
    part = originals(df[df["split"] == split], copy_col)
    if part.empty:
        raise ValueError(f"no rows in split {split!r}")
    props = list(prop_names)
    base_layout = RowLayout.from_df(part, props)
    modalities = list(base_layout.modalities)
    n_q = len(base_layout.qs)
    registry = resolve_feature_columns(props).set_index("column")[["feature", "group", "family"]]

    cache = {}

    def matrix(by_name, row_level, combine):
        key = (json.dumps(by_name or {}, sort_keys=True, default=str), row_level, combine)
        if key not in cache:
            t0 = time.time()
            dfo, po = (apply_name_selection(part, props, by_name, verbose=False)
                       if by_name_active(by_name) else (part, props))
            rs = build_rows(dfo, RowLayout.from_df(dfo, po), row_level, combine, False,
                            class_col=class_col, id_col=id_col, copy_col=copy_col)
            cache[key] = (rs, _missing(dfo, po))
            if verbose:
                print(f"[explore] {row_level}/{combine} matrix: {rs.X.shape[0]} rows x "
                      f"{rs.X.shape[1]} columns ({time.time() - t0:.0f}s)")
        return cache[key]

    rows, details = [], {}
    for name, opt in options.items():
        t0 = time.time()
        by_name = opt.get("by_name") or {}
        dd = dict(opt.get("data_driven") or {})
        unit = dd.get("unit", "property")
        data = opt.get("data") or {}
        row_level = data.get("row_level", "questionnaire" if unit == "modality_property"
                             else default_row_level)
        combine = data.get("combine", "none" if row_level == "modality" else "concat")
        pairs = unit == "modality_property" or bool(by_name.get("per_modality"))
        rec = {"option": name, "description": opt.get("description", ""),
               "by_name": _describe(by_name), "data_driven": _describe(dd),
               "matrix": f"{row_level}/{combine}",
               "unit": PAIR_UNIT if pairs else "property",
               "properties_total": len(props),
               "features_total": int(registry["feature"].nunique())}
        try:
            # by name: which units survive the name rules
            units = name_selection_units(props, modalities, by_name)
            if not pairs:            # same answer for every modality: one row per property
                units = units.drop_duplicates("property").assign(modality="*")
            units["unit"] = np.where(units["modality"] == "*", units["property"],
                                     units["modality"] + "|" + units["property"])
            det = units.join(registry, on="property").reset_index(drop=True)
            det["kept"] = det["kept_by_name"].astype(bool)
            det["reason"] = np.where(det["kept"], "", "by_name")
            det["score"] = np.nan

            # the matrix and the missing fraction of every unit
            rs, miss = matrix(by_name, row_level, combine)
            if pairs:
                det["missing_frac"] = [miss.get((m, p_), np.nan)
                                       for m, p_ in zip(det["modality"], det["property"])]
            else:
                det["missing_frac"] = det["property"].map(miss["*"])

            # data driven
            rec.update(units_total=len(det), after_by_name=int(det["kept"].sum()),
                       dropped_constant=0, dropped_corr=0, dropped_top_k=0)
            if data_driven_active(dd):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sel = PropertySelector(names=rs.names, random_state=seed, **dd)
                    sel.fit(rs.X, rs.y)
                if sel.unit_used_ != unit:
                    rec["note"] = (f"unit={unit} needs columns per modality; {row_level}/"
                                   f"{combine} shares them, selected by {sel.unit_used_}")
                r = sel.report_.set_index("unit")
                key = det["unit"] if (pairs and sel.unit_used_ == "modality_property") \
                    else det["property"]
                kept_dd = key.map(r["kept"]).fillna(False).astype(bool).to_numpy()
                det["score"] = key.map(r["score"]).to_numpy()
                newly = det["kept"].to_numpy() & ~kept_dd
                det.loc[newly, "kept"] = False
                det.loc[newly, "reason"] = key.map(r["reason"]).fillna("").to_numpy()[newly]
                dropped = det.loc[newly, "reason"]
                rec.update(dropped_constant=int((dropped == "constant").sum()),
                           dropped_corr=int(dropped.str.startswith("corr").sum()),
                           dropped_top_k=int((dropped == "top_k").sum()))
            kept = det[det["kept"]]
            rec.update(units_kept=len(kept),
                       properties_kept=int(kept["property"].nunique()),
                       features_kept=int(kept["feature"].nunique()),
                       unmatched_kept=int(kept.drop_duplicates("property")["feature"].isna().sum()),
                       concat_columns=(len(kept) * n_q if pairs
                                       else len(kept) * n_q * len(modalities)),
                       seconds=round(time.time() - t0, 1))
            for g, n in kept["group"].fillna("unmatched").value_counts().items():
                rec[f"kept_{g}"] = int(n)
            if pairs:
                for m, n in kept["modality"].value_counts().items():
                    rec[f"kept_in_{m}"] = int(n)
            details[name] = (det[["unit", "modality", "property", "feature", "group", "family",
                                  "missing_frac", "score", "kept", "reason"]]
                             .sort_values(["kept", "score"], ascending=[False, False]))
        except Exception as e:                    # one bad option does not stop the others
            rec["error"] = f"{type(e).__name__}: {e}"
            if verbose:
                print(f"[explore] {name}: {rec['error']}")
        rows.append(rec)
        if verbose and "error" not in rec:
            msg = (f"[explore] {name}: {rec['properties_kept']} of {len(props)} properties "
                   f"({rec['features_kept']} features)")
            if pairs:
                msg += f", {rec['units_kept']} of {rec['units_total']} (modality, property) pairs"
            print(msg + (f" | {rec['note']}" if rec.get("note") else ""))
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

    def ints(df):
        return df.fillna(0).astype({c: int for c in df.columns if c not in ("option", "unit")})

    count_cols = [c for c in ["option", "unit", "units_total", "after_by_name", "dropped_constant",
                              "dropped_corr", "dropped_top_k", "units_kept", "properties_kept",
                              "features_kept", "concat_columns"] if c in summary]
    group_cols = ["option"] + sorted(c for c in summary if c.startswith("kept_")
                                     and not c.startswith("kept_in_"))
    mod_cols = ["option"] + sorted(c for c in summary if c.startswith("kept_in_"))
    by_family = (pd.DataFrame({n: d[d["kept"]].drop_duplicates("property")["family"]
                               .fillna("(unmatched)").value_counts()
                               for n, d in details.items()}).fillna(0).astype(int))
    by_family.index.name = "family"
    ok = summary[~summary["option"].isin(summary.get("option")[summary["error"].notna()])] \
        if "error" in summary else summary
    lines = [
        "Feature selection exploration",
        "=" * 29,
        f"written      : {time.strftime('%Y-%m-%d %H:%M:%S')}",
        *[f"{k:<13}: {v}" for k, v in context.items()],
        "",
        "A property is one entry of the feature vector (e.g. hf_cell_pd_pdad_x_mean); a",
        "feature (e.g. pd_pdad) has many properties. Units are what the selection keeps",
        "or drops: a property for every modality, or a (modality, property) pair when",
        "the option uses unit=modality_property or per-modality rules.",
        "concat_columns = columns of the subject-level concat matrix (one per questionnaire",
        "and modality of every kept unit).",
        "Data-driven steps here are fitted once on all training rows; in training they",
        "are refitted in every fold.",
        "",
        "Options",
        "-------",
        summary[["option", "description", "by_name", "data_driven", "matrix"]]
        .to_string(index=False),
        "",
        "Kept",
        "----",
        ints(ok[count_cols]).to_string(index=False),
        "",
        "Kept units by group",
        "-------------------",
        ints(ok[group_cols]).to_string(index=False),
    ]
    if len(mod_cols) > 1:
        lines += ["", "Kept (modality, property) pairs by modality",
                  "--------------------------------------------",
                  ints(ok.loc[ok["unit"] == PAIR_UNIT, mod_cols]).to_string(index=False)]
    lines += ["", "Kept properties by family", "-------------------------", by_family.to_string()]
    for col, title in (("note", "Notes"), ("error", "Errors")):
        if col in summary and summary[col].notna().any():
            lines += ["", title, "-" * len(title),
                      summary.loc[summary[col].notna(), ["option", col]].to_string(index=False)]
    lines += ["", "Per-unit details (modality, property, feature, group, family, missing",
              "fraction, score = |Cohen's d|, kept, reason): details/<option>.csv"]
    path = os.path.join(out_dir, "summary.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path
