"""Data preparation shared by the representation-training scripts.

Same logic as the helpers in ``src/scripts/archive/t_on_representations.py``, with the
experiment parameters passed in explicitly instead of read from a module-level
``params`` dict. Heavy project imports are done inside the functions.
"""
import os
import pickle
import re

import numpy as np
import pandas as pd

from src.utils.data_loading import build_pattern_sampler, questionnaires_to_keep


def load_file(params):
    if params["type_of_repr"] == "representation":
        return pd.read_parquet(os.path.join(params["source_path"],
                                            f"representations_{params['problem']}.parquet"))
    if params["type_of_repr"] == "feature":
        return pd.read_csv(os.path.join(params["source_path"], f"statistics_{params['problem']}.csv"))
    raise ValueError(f"unknown type_of_repr {params['type_of_repr']!r}")


def balance_data(df, params, verbose=True, column="subject_id"):
    from src.utils.data_loading import prepare_exclusion_sets_PD
    exclusion_set, val_exclusion_set, _ = prepare_exclusion_sets_PD(
        params, verbose=verbose, class_col=params["class_col"])
    before_tr = df[df["split"] == "train"][column].nunique()
    before_va = df[df["split"] == "val"][column].nunique()
    df = df[~df[column].isin(exclusion_set.union(val_exclusion_set))]
    if verbose:
        print(f"unique ids train: {before_tr} -> {df[df['split'] == 'train'][column].nunique()}")
        print(f"unique ids val:   {before_va} -> {df[df['split'] == 'val'][column].nunique()}")
    return df


def check_available_subjects(df, class_col, column="subject_id"):
    for split in ("train", "val", "test"):
        for c in (0, 1):
            n = df[(df["split"] == split) & (df[class_col] == c)][column].nunique()
            print(f"[TEST] unique {column} in {split} with {class_col} == {c}: {n}")


def _long_to_rep(df, modalities, id_col, keep_cols, feature_prefix, q_col, modality_col, verbose):
    """Already one row per (subject, q, modality): pack the feature columns into `rep`."""
    feat = sorted(c for c in df.columns if str(c).startswith(feature_prefix))
    if not feat:
        raise ValueError(f"no feature columns starting with {feature_prefix!r}")

    in_mod = df[modality_col].isin(modalities)
    if verbose and (~in_mod).any():
        print(f"dropping {(~in_mod).sum()} rows with modality not in {list(modalities)}")
    df = df[in_mod]

    structural = set(feat) | {q_col, modality_col}
    keep = ([c for c in df.columns if c not in structural] if keep_cols is None
            else list(keep_cols))
    if id_col not in keep:
        keep.insert(0, id_col)

    key = [id_col, q_col, modality_col] + [c for c in keep if c == "copy"]
    n_dup = int(df.duplicated(key).sum())
    if n_dup:
        print(f"[WARNING] {n_dup} duplicated {key} rows (only the first is used downstream)")

    X = df[feat].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    long_df = df[keep].reset_index(drop=True)
    long_df["q"] = df[q_col].astype(int).to_numpy()
    long_df["modality"] = df[modality_col].astype(str).to_numpy()
    long_df["rep"] = list(X)
    long_df = long_df.sort_values([id_col, "modality", "q"]).reset_index(drop=True)
    #rename id column to subject_id for consistency with the rest of the code
    long_df = long_df.rename(columns={id_col: "subject_id"})
    if verbose:
        print(f"{len(feat)} feature columns ({feature_prefix}*) -> {len(long_df)} rows, "
              f"rep dim {len(feat)}")
    return long_df, feat

def reshape_features(df,modalities=("text_original", "digit_original", "X_original"),
                     id_col="subject_id", keep_cols=None, verbose=True,
                     input_format="auto", feature_prefix="hf",
                     q_col="q", modality_col="modality"):
    """Features -> long df [kept cols, q, modality, rep]. Returns (long_df, props).

    input_format
      "wide" : one row per subject, columns q{N}_{modality}_{property}
      "long" : one row per (subject, q, modality); the columns starting with
               `feature_prefix` are the features, `q_col` / `modality_col` say
               which block a row is
      "auto" : "long" if both q_col and modality_col are columns, else "wide"
    props gives the property of every rep position (sorted names in both cases).
    """
    if "mod" in df.columns:
        modality_col = "mod"
    elif "modality" in df.columns:
        modality_col = "modality"

    if "subject_id" in df.columns:
        id_col = "subject_id"
    elif "unique_id" in df.columns:
        id_col = "unique_id"
    
    if input_format == "auto":
        input_format = "long" if {q_col, modality_col} <= set(df.columns) else "wide"
    if input_format == "long":
        #use odalities given in input
        return _long_to_rep(df, modalities, id_col, keep_cols, feature_prefix,
                            q_col, modality_col, verbose)
    if input_format != "wide":
        raise ValueError(f"input_format must be 'auto', 'wide' or 'long', got {input_format!r}")


    modalities=("text_original", "digit_original", "X_original")

    pat = re.compile(r"^q(\d+)_(" + "|".join(map(re.escape, modalities)) + r")_(.+)$")
    parsed = {c: (int(m.group(1)), m.group(2), m.group(3))
              for c in df.columns for m in [pat.match(c)] if m}
    if not parsed:
        raise ValueError(f"no columns matched - check `modalities`: {list(modalities)}")
    unmatched = [c for c in df.columns if c not in parsed]
    keep = unmatched if keep_cols is None else list(keep_cols)
    if id_col not in keep:
        keep.insert(0, id_col)

    meta = pd.DataFrame(parsed.values(), index=parsed.keys(), columns=["q", "modality", "prop"])
    props = sorted(meta["prop"].unique())
    meta_df = df[keep].reset_index(drop=True)

    frames = []
    for (q, mod), grp in meta.groupby(["q", "modality"]):
        cols = pd.Series(grp.index.values, index=grp["prop"].values).reindex(props)
        block = pd.DataFrame(index=range(len(df)), columns=props, dtype=float)
        present = cols.dropna()
        block[present.index] = df[present.values].apply(pd.to_numeric, errors="coerce").to_numpy()
        frames.append(pd.concat([meta_df, pd.DataFrame({
            "q": q, "modality": mod, "rep": list(block.to_numpy(dtype=float))})], axis=1))

    long_df = (pd.concat(frames, ignore_index=True)
                 .sort_values([id_col, "modality", "q"]).reset_index(drop=True))
    long_df = long_df[[c for c in long_df.columns if c != "rep"] + ["rep"]]
    if verbose:
        print(f"{len(parsed)} feature columns -> {len(long_df)} rows, rep dim {len(props)}")
    return long_df, props


def mask_features(df_source, params):
    """Set to NaN the blocks excluded by the modality gate and by the
    questionnaire keep-list (censor_time). Returns (df, keep_dict).

    With augmented copies (params["copy_col"] in df) the modality gate is
    evaluated per copy; the keep-list applies to every copy of a subject."""

    pattern_sampler = build_pattern_sampler(params) #pattern sampler is a tuple (sampler, chunk_lookup)
    df = df_source.copy()
    if pattern_sampler is not None:
        #add the copy column
        df["copy"] = 0

    original_data = pd.read_parquet(params["list_of_ids_paths"])

    reps = np.stack(df["rep"].to_numpy()).astype(float)
    row_missing = np.isnan(reps).all(axis=1)

    is_req = (df["modality"] == params["filter_modality"]).to_numpy()
    gate_keys = [df["subject_id"], df["q"]]
    
    req_present = (pd.Series(is_req & ~row_missing, index=df.index)
                    .groupby(gate_keys).transform("any").to_numpy())
    gate_mask = ~req_present & ~is_req

    per_subject = dict(tuple(original_data.groupby("unique_id", sort=False)))
    keep_set, keep_dict = set(), {}
    for sid in df["subject_id"].unique():
        sub = per_subject[sid]
        r = sub.iloc[0]
        info = {q: {"case_dt_dateq": r[f"case_dt_dateq{q}"]} for q in range(1, 14)}
        if pattern_sampler is None:
            keep = questionnaires_to_keep(r["last_avail_q"], params["censor_time"], info, sub, sid,
                                        list(range(1, 14)), r["case_grid_pattern"],
                                        r["rempli_seulq12"])
        else:
            sampler,chunk_lookup = pattern_sampler
            masks, _ = sampler.all_patterns(sid, split="train")
            keep = [i for i in range(1, 14) if mask[i-1]]
        keep_set.update((sid, q) for q in keep)
        keep_dict[sid] = keep

    kept = np.fromiter(((s, q) in keep_set for s, q in zip(df["subject_id"], df["q"])),
                    dtype=bool, count=len(df))
    final_mask = gate_mask | ~kept
    print(f"gate masked {gate_mask.sum()}, keep-list masked {(~kept).sum()}, "
        f"total {final_mask.sum()}/{len(df)}")

    reps[final_mask] = np.nan
    df["rep"] = list(reps)
    return df, keep_dict


def add_info_to_df(df, params, additional_cols=()):
    original_data = pd.read_parquet(params["list_of_ids_paths"])
    cols = ["unique_id", params["class_col"], 'split', *additional_cols]
    return df.merge(original_data[cols].drop_duplicates("unique_id"),
                    left_on="subject_id", right_on="unique_id", how="left")


def prepare_long_df(params, verbose=True):
    """load -> balance -> (reshape) -> (mask) -> add label. Returns (df, prop_names, keep_dict)."""
    reference_df = pd.read_parquet(params["list_of_ids_paths"])
    reference_df = balance_data(reference_df, params, verbose, column="unique_id")
    check_available_subjects(reference_df, params["class_col"], column="unique_id")

    df = balance_data(load_file(params), params, verbose)
    prop_names = None
    if params["type_of_repr"] == "feature":
        keep_cols = [] 
        modalities = [params["selected_modalities"]]
        df, prop_names = reshape_features(df, keep_cols=keep_cols, verbose=verbose, modalities=modalities)
    keep_dict = None
    if params.get("mask_features"):
        df, keep_dict = mask_features(df, params)
    df = add_info_to_df(df, params) #add class_col and split col
    check_available_subjects(df, params["class_col"], column="subject_id")
    return df, prop_names, keep_dict


def next_version_dir(base_dir):
    os.makedirs(base_dir, exist_ok=True)
    nums = [int(f.split("_")[1]) for f in os.listdir(base_dir)
            if f.startswith("v_") and os.path.isdir(os.path.join(base_dir, f))
            and f.split("_")[1].isdigit()]
    path = os.path.join(base_dir, f"v_{max(nums, default=0) + 1}")
    os.makedirs(path, exist_ok=True)
    return path


def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)
