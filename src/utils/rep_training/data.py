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

from .selection import apply_name_selection, by_name_active, check_by_name

from src.utils.data_loading import build_pattern_sampler, questionnaires_to_keep

def _add_split_col_and_rename_id_col(reference_df, df_source):
    """Add a 'split' column to df based on the split of each subject in the original data."""
    if 'subject_id' in df_source.columns:
        id_col = 'subject_id'
    elif 'unique_id' in df_source.columns:
        id_col = 'unique_id'
    else:
        raise ValueError("df_source must have either 'subject_id' or 'unique_id' column")
    df = df_source.copy()
    df = df.rename(columns={id_col: 'subject_id'})
    split_of = reference_df.drop_duplicates("unique_id").set_index("unique_id")["split"]
    df["split"] = df['subject_id'].map(split_of)
    return df

DEFAULT_REP_DTYPE = "float32"


def _rep_dtype(params):
    """dtype of the `rep` vectors (params["rep_dtype"], default float32).

    float32 halves the memory of the long df and of every design matrix built
    from it; XGBoost works in float32 anyway. Use "float64" for the old behaviour.
    """
    return np.dtype(params.get("rep_dtype", DEFAULT_REP_DTYPE))


def to_rep_dtype(df, dtype, verbose=True):
    """Cast every `rep` vector to `dtype` (no copy for vectors already in it)."""
    dtype = np.dtype(dtype)
    first = next((r for r in df["rep"] if isinstance(r, (np.ndarray, list))), None)
    if isinstance(first, np.ndarray) and first.dtype == dtype:
        return df
    df = df.copy()
    df["rep"] = [np.asarray(r, dtype=dtype) if isinstance(r, (np.ndarray, list)) else r
                 for r in df["rep"]]
    if verbose:
        print(f"[data] rep vectors cast to {dtype}")
    return df


def load_file(params):
    input_path = params.get("input_file_path")
    #get file extension
    ext = os.path.splitext(input_path)[1]
    if ext == ".parquet":
        df = pd.read_parquet(input_path)
    elif ext == ".csv":
        df = pd.read_csv(input_path)
    else:   
        raise ValueError(f"unknown file extension {ext!r} for input_file_path {input_path!r}")
    return df

def _drop_aggregate_cols(df_source, params):
    """Drop columns that are aggregates of the features, e.g. median, mean, std."""
    df = df_source.copy()
    drop_cols = params.get("drop_cols")
    if drop_cols is None or not isinstance(drop_cols, list) or drop_cols == []:
        return df
    all_cols = set(df.columns)
    to_drop = []
    for c in drop_cols:
        #check which cols end with _{c} and drop them
        to_drop.extend([col for col in all_cols if col.endswith(f"_{c}")])
    to_drop = list(set(to_drop))
    print(f"[drop_aggregate_cols] dropping {len(to_drop)} aggregate columns: {drop_cols}")
    df = df.drop(columns=to_drop)
    return df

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


def _long_to_rep(df, modalities, id_col, keep_cols, feature_prefix, q_col, modality_col, verbose,
                 dtype=np.float32):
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

    X = df[feat].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=dtype)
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
                     q_col="q", modality_col="modality", dtype=np.float32):
    """Features -> long df [kept cols, q, modality, rep]. Returns (long_df, props).

    input_format
      "wide" : one row per subject, columns q{N}_{modality}_{property}
      "long" : one row per (subject, q, modality); the columns starting with
               `feature_prefix` are the features, `q_col` / `modality_col` say
               which block a row is
      "auto" : "long" if both q_col and modality_col are columns, else "wide"
    props gives the property of every rep position (sorted names in both cases).
    dtype: dtype of the rep vectors (float32 by default, see _rep_dtype).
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
                            q_col, modality_col, verbose, dtype=dtype)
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
            "q": q, "modality": mod, "rep": list(block.to_numpy(dtype=dtype))})], axis=1))

    long_df = (pd.concat(frames, ignore_index=True)
                 .sort_values([id_col, "modality", "q"]).reset_index(drop=True))
    long_df = long_df[[c for c in long_df.columns if c != "rep"] + ["rep"]]
    if verbose:
        print(f"{len(parsed)} feature columns -> {len(long_df)} rows, rep dim {len(props)}")
    return long_df, props


def _time_keep_lists(reference_df, censor_time):
    """Questionnaires with a known case-relative time inside the requested window."""
    from src.utils.data_loading.pattern_sampling import filter_by_censor_time

    times = reference_df.filter(regex=r"^case_dt_dateq[0-9]+$").copy()
    if times.shape[1] == 0:
        raise ValueError("case-relative questionnaire times are required for censoring")
    times.columns = [int(col.removeprefix("case_dt_dateq")) for col in times]
    times = times.rename_axis("subject_id").reset_index().melt(
        id_vars="subject_id", var_name="q", value_name="time_axis")
    times = filter_by_censor_time(times, censor_time)
    return times.groupby("subject_id")["q"].agg(list).to_dict()


def mask_features(df_source, params, *, inference=False, enforce_window=False):
    """Set to NaN the blocks excluded by the modality gate and by the
    questionnaire keep-list. Returns (df, keep_dict) with keep_dict keyed by
    (subject_id, copy).

    Without a pattern sampler the keep-list comes from questionnaires_to_keep
    (censor_time) and every subject has copy 0 only.
    With a pattern sampler (which already applies the censoring):
      - every subject: copy 0 = its own pattern, all_patterns(sid, "val");
      - train subjects also get copies 1..k, one per pattern of
        all_patterns(sid, "train") (for a case the patterns of its group's
        controls, for a control its own pattern again). With
        training.train_on="copies" the model is trained on copies 1..k and copy 0
        is only used to score held-out folds and val.
      - subjects the sampler does not know (removed by its filters) are dropped.

    Inference always uses the subject's own evaluation pattern and creates no
    copies. With enforce_window, the case-relative time filter also runs when
    pattern sampling is disabled.
    """
    copy_col = params.get("copy_col", "copy")
    
    use_patterns = params.get("mask_features", True)
    pattern_sampler = build_pattern_sampler(_sampler_params(params, df_source)) if use_patterns else None
    match_modalities = bool(params.get("match_modality_pattern", False)) and pattern_sampler is not None
    original_data = pd.read_parquet(params["list_of_ids_paths"])
    ref = original_data.drop_duplicates("unique_id").set_index("unique_id")

    df = df_source.reset_index(drop=True)
    if pattern_sampler is not None:
        sampler, chunk_lookup = pattern_sampler
        known = df["subject_id"].map(lambda u: u in sampler).to_numpy()
        if not known.all():
            lost = df.loc[~known, "subject_id"].unique()
            print(f"[mask] {len(lost)} subjects are not in the pattern sampler and are "
                  f"dropped, e.g. {list(lost[:5])}")
            df = df[known].reset_index(drop=True)

    if df.empty:
        return df.assign(**{copy_col: np.int64(0)}), {}
    reps0 = np.stack(df["rep"].to_numpy()).astype(_rep_dtype(params), copy=False)
    row_missing = np.isnan(reps0).all(axis=1)

    # Modality gate on the real rows. A pattern hides whole questionnaires, so the
    # gate is the same for every copy and is carried along when rows are copied.
    req_mod = params.get("filter_modality", "digit") if pattern_sampler is None and use_patterns else None
    if req_mod is not None:
        type_of_file = params.get("model", "shards")
        if type_of_file == "shards":
            map_names = {
                #'X', 'hand', 'hand_sentences_full', 'number'
                "digit": "number_random",
                "digit_ordered": "number",
                "text": "hand",
                "X": "X",
            }
            req_mod = map_names.get(req_mod, req_mod)
        elif type_of_file == "dataloader":
            req_mod += "_original"
        else:
            raise ValueError(f"unknown type_of_file {type_of_file!r}")
        if req_mod not in set(df["modality"].astype(str)):
            # otherwise every non-required block would be masked without a warning
            raise ValueError(f"gate modality {req_mod!r} not in the data modalities "
                             f"{sorted(df['modality'].astype(str).unique())}")
        is_req = (df["modality"].astype(str) == req_mod).to_numpy()
        req_present = (pd.Series(is_req & ~row_missing)
                    .groupby([df["subject_id"], df["q"]]).transform("any").to_numpy())
        gate_mask0 = ~req_present & ~is_req
    else:
        #no need to mask the gate modality, the pattern sampler already does it
        gate_mask0 = np.zeros(len(df), dtype=bool)

    # split may not be in df yet (it is added by add_info_to_df)
    if "split" in df.columns:
        split_of = df.drop_duplicates("subject_id").set_index("subject_id")["split"]
    else:
        split_of = ref["split"]

    keep_dict = {}
    source_of = {}                 # training rows: (subject, copy) -> subject whose pattern it has
    n_empty = 0
    if pattern_sampler is None:
        if enforce_window:
            within_window = _time_keep_lists(ref, params["censor_time"])
        else:
            per_subject = dict(tuple(original_data.groupby("unique_id", sort=False)))
    for sid in df["subject_id"].unique():
        if pattern_sampler is None:
            if enforce_window:
                if sid in within_window:
                    keep_dict[(sid, 0)] = within_window[sid]
                continue
            sub = per_subject[sid]
            r = sub.iloc[0]
            info = {q: {"case_dt_dateq": r[f"case_dt_dateq{q}"]} for q in range(1, 14)}
            keep_dict[(sid, 0)] = list(questionnaires_to_keep(
                r["last_avail_q"], params["censor_time"], info, sub, sid, list(range(1, 14)),
                r["case_grid_pattern"], r["rempli_seulq12"]))
            continue

        if sid not in sampler:
            #it may happen that there is an id but the filtering removed all of its steps -> i have to skip it
            continue
        is_train = not inference and split_of[sid] == "train"
        own = sampler.all_patterns(sid, split="train" if is_train else "val")
        own = np.atleast_2d(np.asarray(own, dtype=bool))
        if is_train:
            own = sampler.bank[sampler.row[sid]][None, :]   # own drop==0 pattern, not a control's
        if not own[0].any():
            n_empty += 1
            continue                                          # nothing left for this subject
        keep_dict[(sid, 0)] = [q for q in range(1, 14) if own[0, q - 1]]
        if is_train:
            source_of[(sid, 0)] = sid

        if not is_train:
            continue
        masks, sources = sampler.all_patterns(sid, split="train", return_source=True)  # (P, 13), P = pool size
        c = 0
        copies = params.get("copies_per_person", None)
        if copies is None:
            copies = len(masks)
        masks = np.atleast_2d(np.asarray(masks, dtype=bool))[:copies]
        if enforce_window:
            # A matched control's pattern must respect this subject's own time window.
            masks = masks & sampler.val_bank[sampler.row[sid]]
        for m, source in zip(masks, sources):
            keep = [q for q in range(1, 14) if m[q - 1]]
            if not keep:
                n_empty += 1
                continue
            c += 1
            source_of[(sid, c)] = source
            keep_dict[(sid, c)] = keep   # duplicates kept: same weights as sampling the pool

    # One copy of every row per (subject, copy) entry.
    if not keep_dict:
        return df.iloc[:0].assign(**{copy_col: np.int64(0)}), keep_dict
    copies = pd.DataFrame(list(keep_dict.keys()), columns=["subject_id", copy_col])
    df = (df.assign(_row=np.arange(len(df)))
            .merge(copies, on="subject_id", how="inner", sort=False))
    rows = df.pop("_row").to_numpy()
    reps = reps0[rows]
    gate_mask = gate_mask0[rows]

    keep_set = {(s, c, q) for (s, c), qs in keep_dict.items() for q in qs}
    kept = np.fromiter(((s, c, q) in keep_set
                        for s, c, q in zip(df["subject_id"], df[copy_col], df["q"])),
                       dtype=bool, count=len(df))
    final_mask = gate_mask | ~kept

    if match_modalities and source_of:
        # training only: a modality is kept if the subject whose pattern is used shares it with the case at that
        # questionnaire (num_intersection > 0, as update_num_chunks does for the images)
        from src.utils.data_loading.pattern_sampling import table_modality
        mod_of = {m: table_modality(m) for m in df["modality"].astype(str).unique()}
        shared = {key for key, (_, n) in chunk_lookup.items() if n > 0}
        unmatched = np.fromiter(
            ((s, c) in source_of and (source_of[(s, c)], q, mod_of[str(m)]) not in shared
             for s, c, q, m in zip(df["subject_id"], df[copy_col], df["q"], df["modality"])),
            dtype=bool, count=len(df))
        print(f"[mask] modality matching: {(unmatched & ~final_mask & ~row_missing[rows]).sum()} blocks of the "
              f"training rows hidden")
        final_mask |= unmatched

    n_copies = sum(1 for (_, c) in keep_dict if c > 0)
    gate_txt = (f"gate modality {req_mod!r}" if req_mod else
                "pattern sampler" if pattern_sampler is not None else "time window only")
    print(f"[mask] {gate_txt}; {n_copies} pattern copies"
          + (f" ({n_empty} empty patterns skipped)" if n_empty else "")
          + f": {len(df_source)} -> {len(df)} rows")
    print(f"[mask] gate masked {gate_mask.sum()}, keep-list masked {(~kept).sum()}, "
          f"total {final_mask.sum()}/{len(df)}")

    reps[final_mask] = np.nan
    df["rep"] = list(reps)
    return df, keep_dict


def add_info_to_df(df, params, additional_cols=()):
    original_data = pd.read_parquet(params["list_of_ids_paths"])
    cols = ["unique_id", params["class_col"], *additional_cols]
    if "split" not in df.columns:  # e.g. dropped by reshape_features(keep_cols=[])
        cols.append("split")
    return df.merge(original_data[cols].drop_duplicates("unique_id"),
                    left_on="subject_id", right_on="unique_id", how="left")


def blank_imputed_views(df):
    """Representations: a view imputed with a blank page has a vector like any other, and present = False.
    Its vector becomes NaN, i.e. missing, as in the DL loader."""
    if "rep" not in df.columns or "present" not in df.columns:
        return df
    imputed = ~df["present"].fillna(True).astype(bool).to_numpy()
    if not imputed.any():
        return df
    df = df.copy()
    df["rep"] = [np.full(len(r), np.nan, dtype=np.float32) if gone else r for r, gone in zip(df["rep"], imputed)]
    print(f"[data] {imputed.sum()} imputed views (present = False) set to missing")
    return df


def _load_long_features(params, verbose):
    """Load, balance and reshape features once, before applying time windows."""
    reference_df = pd.read_parquet(params["list_of_ids_paths"])
    reference_df = balance_data(reference_df, params, verbose, column="unique_id")
    check_available_subjects(reference_df, params["class_col"], column="unique_id")

    df = load_file(params)
    df = blank_imputed_views(df)
    df = _drop_aggregate_cols(df, params) #drop aggregate columns with the names specified in params["drop_cols"]
    df = _add_split_col_and_rename_id_col(reference_df, df) #add split and rename the id col of the input file to subject_id
    df = balance_data(df, params, verbose)

    prop_names = None
    if params["type_of_repr"] == "feature":
        keep_cols = [] 
        modalities = list(params["selected_modalities"])
        df, prop_names = reshape_features(df, keep_cols=keep_cols, verbose=verbose,
                                          modalities=modalities, dtype=_rep_dtype(params))
    # feature selection by name (handwriting_features groups / families / names);
    # the data-driven selection runs later, inside every fold
    by_name = (params.get("feature_selection") or {}).get("by_name")
    check_by_name(by_name)               # typos fail even when no rule is active
    if by_name_active(by_name):
        if prop_names is None:
            print("[feature selection] by_name ignored: representations have no feature names")
        else:
            df, prop_names = apply_name_selection(df, prop_names, by_name, verbose=verbose)
    return df, prop_names


def _sampler_params(params, df, **changes):
    """params for build_pattern_sampler: it only considers the modalities that are in the data."""
    return {**params, "data_modality": sorted(df["modality"].astype(str).unique()), **changes}


def drop_short_subjects(df, params):
    """Remove the subjects with fewer than params["min_available_steps"] steps, and the controls of a removed case.

    The steps are counted once, in the training window (params["censor_time"]) and for every split, so a
    subject is either in all the windows (training, validation, per step) or in none."""
    if not params.get("min_available_steps") or not params.get("mask_features", True):
        return df
    built = build_pattern_sampler(_sampler_params(params, df))
    if built is None:
        raise ValueError("min_available_steps needs the pattern sampler: set time_axis, case_pattern_matching "
                         "and filter_modality")
    known = df["subject_id"].map({u: u in built[0] for u in df["subject_id"].unique()}).to_numpy(dtype=bool)
    print(f"[min_available_steps={params['min_available_steps']}] {df.loc[~known, 'subject_id'].nunique()} of "
          f"{df['subject_id'].nunique()} subjects removed")
    return df[known].reset_index(drop=True)


def load_long_df(params, verbose=True):
    df, prop_names = _load_long_features(params, verbose)
    df = drop_short_subjects(df, params)
    df = add_info_to_df(df, params)
    return to_rep_dtype(df, _rep_dtype(params), verbose=verbose), prop_names


def prepare_window_df(df, params, censor_time, *, inference=False):
    """Apply a time window to loaded features, with training copies only for fitting.
    min_available_steps is not applied here: load_long_df did it, once for all the windows."""
    window_params = {**params, "censor_time": censor_time, "min_available_steps": None}
    return mask_features(df, window_params, inference=inference, enforce_window=True)[0]


def write_sampler_log(path, params, train_df, validation_df):
    """What every filter of the pattern sampler removes and the class counts before and after, as in the
    training of the DL models: train in the training window, val in the validation window."""
    if not params.get("mask_features", True):
        return
    from src.utils.data_loading.sampler_report import sampler_report
    reference = pd.read_parquet(params["list_of_ids_paths"])
    label = "not in the data (class balancing, min_available_steps, no features)"
    text = []
    for split, df, window in (("train", train_df, params["censor_time"]),
                              ("val", validation_df, params["validation_censor_time"])):
        # the minimum number of steps is counted in the training window only (see drop_short_subjects)
        minimum = params.get("min_available_steps") if split == "train" else None
        built = build_pattern_sampler(_sampler_params(params, df, censor_time=window, min_available_steps=minimum))
        if built is None:
            return
        df = df[df["split"] == split]
        used = {u for u, r in zip(df["subject_id"], df["rep"]) if not np.isnan(r).all()}
        missing = set(reference.loc[reference["split"] == split, "unique_id"]) - used
        report = sampler_report(built[0], reference, missing, missing, params["class_col"], splits=(split,),
                                excluded_label=label)
        text.append(report if not text else report[report.index("==="):])      # the header only once
    with open(path, "w") as f:
        f.write("\n".join(text))
    print(f"[data] pattern sampler log saved to {path}")


def prepare_long_df(params, verbose=True):
    """load -> balance -> (reshape) -> (mask) -> add label. Returns (df, prop_names, keep_dict)."""
    df, prop_names = _load_long_features(params, verbose)
    keep_dict = None
    if params.get("mask_features"):
        df, keep_dict = mask_features(df, params)
    df = add_info_to_df(df, params) #add class_col and split col
    # every path ends with the same rep dtype (e.g. representations read from parquet)
    df = to_rep_dtype(df, _rep_dtype(params), verbose=verbose)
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
