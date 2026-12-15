"""
Load and harmonise the input files into three analysis tables.

matched  one row per unique_id (subject x matched set) of the training file, with
         covariates, dt columns, ages at each q, set weights and the set's diagnosis
         timeline. Control weight = 1 / (number of controls in the set), case weight = 1,
         so every matched set contributes equally to post-matching statistics.
obs      long table, one row per (unique_id, q), with observation availability
         (rempli, grid, usable per modality, chunks) and the set / timeline info.
pool     one row per ident_projet of matched + unmatched subjects (the pre-matching
         population). `is_case` = the subject is the case of some set; every other
         subject is a potential control.
"""

import os
import warnings

import numpy as np
import pandas as pd

from . import config as C


class Notes(list):
    """Collects data-quality messages; printed and copied into the HTML report."""

    def add(self, msg, level="info"):
        print(f"[{level}] {msg}")
        self.append((level, msg))


class Provenance(list):
    """Which column is used, from which file, and for what. Saved as columns_used.log / .csv."""

    def add(self, column, source, path, used_for, how=""):
        self.append({"column": column, "source": source, "file": path or "", "used_for": used_for,
                     "how": how})

    def frame(self):
        return pd.DataFrame(self, columns=["column", "source", "file", "used_for", "how"])


def _qrange(cols):
    """case_dt_dateq1 ... case_dt_dateq13 -> 'case_dt_dateq1..13'."""
    cols = list(cols)
    if len(cols) > 2:
        stem = cols[0].rstrip("0123456789")
        if all(c.startswith(stem) and c[len(stem):].isdigit() for c in cols):
            return f"{stem}{cols[0][len(stem):]}..{cols[-1][len(stem):]}"
    return ", ".join(cols)


def _read(path, usecols=None):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".parquet":
        df = pd.read_parquet(path)
        return df[[c for c in df.columns if usecols(c)]] if usecols else df
    if ext in (".csv", ".txt"):     # ids as text: keeps leading zeros
        for enc in C.CSV_ENCODINGS:  # cohort exports are cp1252 (accents), others utf-8
            try:
                return pd.read_csv(path, low_memory=False, usecols=usecols, dtype={C.PID: str, C.UID: str},
                                   encoding=enc)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Could not decode {path} with any of {C.CSV_ENCODINGS}")
    raise ValueError(f"Unsupported file type: {path}")


def _to01(s):
    """Booleans / 'True' / 1.0 / NaN -> float 0/1 (NaN -> 0)."""
    if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        s = s.map(lambda v: {"true": 1, "false": 0}.get(str(v).strip().lower(), v))
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(float).clip(0, 1)


def _resolve(df, aliases, required=True):
    for a in aliases:
        if a in df.columns:
            return a
    if required:
        raise KeyError(f"None of the columns {aliases} found. Available: {list(df.columns)}")
    return None


def split_uid(uid):
    parts = uid.astype(str).str.rsplit("_", n=1)
    return parts.str[0], parts.str[1]


def recode_missing(df, notes=None):
    for c in C.MISSING9_COLS:
        if c in df.columns:
            num = pd.to_numeric(df[c], errors="coerce")
            n9 = int((num == C.MISSING_CODE).sum())
            df[c] = num.where(num != C.MISSING_CODE)
            if notes is not None and n9:
                notes.add(f"{c}: {n9} values coded {C.MISSING_CODE} recoded to missing")
    return df


def add_birth_year(df, notes=None):
    if "birth_date" not in df.columns:
        df["birth_year"] = np.nan
        return df
    b = df["birth_date"]
    if pd.api.types.is_numeric_dtype(b):
        med = b.median()
        if 1850 < med < 2050:
            df["birth_year"] = b.astype(float)
        else:
            df["birth_year"] = np.nan
            if notes is not None:
                notes.add("birth_date is numeric but not a year; birth_year left missing", "warning")
        return df
    d = pd.to_datetime(b, errors="coerce")
    df["birth_year"] = d.dt.year + (d.dt.dayofyear - 1) / 365.25
    return df


def _first_non_null(df, by, cols):
    cols = [c for c in cols if c in df.columns]
    return df.groupby(by)[cols].first()


def _mode(s):
    m = s.dropna().mode()
    return m.iloc[0] if len(m) else np.nan


# ----------------------------------------------------------------------------
def load_inputs(paths=None, notes=None, time_axis=C.DEFAULT_TIME_AXIS):
    paths = {**C.DEFAULT_PATHS, **(paths or {})}
    notes = notes if notes is not None else Notes()
    raw = {}
    for k in ["training", "dt", "pattern", "unmatched", "age"]:
        raw[k] = _read(paths[k])
        notes.add(f"loaded {k}: {raw[k].shape[0]} rows x {raw[k].shape[1]} cols ({os.path.basename(paths[k])})")
    raw["censoring"] = None
    if paths.get("censoring"):
        wanted = {C.UID, C.INDEX_DATE} | (set(C.CENSORING_DT_COLS) if time_axis == "censoring_dt" else set())
        raw["censoring"] = _read(paths["censoring"], usecols=lambda c: c in wanted)
        notes.add(f"loaded censoring: {raw['censoring'].shape[0]} rows (case's diagnosis date {C.INDEX_DATE}"
                  + (" and censoring_dt_dateq* as time axis)" if time_axis == "censoring_dt" else ")"))
    raw["all_info"] = None
    if paths.get("all_info"):
        wanted = {C.PID, C.UID, C.EXCLUDE_COL, C.PREVALENT_COL, *C.ALL_INFO_COVARIATES, *C.ALL_INFO_PD_COLS}
        raw["all_info"] = _read(paths["all_info"], usecols=lambda c: c in wanted)
        notes.add(f"loaded all_info: {raw['all_info'].shape[0]} rows, columns "
                  f"{sorted(raw['all_info'].columns)} ({os.path.basename(paths['all_info'])})")
    raw["paths"] = paths
    return raw, notes


def preprocess_all_info(ai, notes):
    """Same preprocessing as for the matched files. Keeps code 9 (needed by the exclusion rule);
    recode_missing turns it into NaN later for the covariate statistics."""
    ai = ai.copy()
    if C.PID not in ai.columns and C.UID in ai.columns:
        ai[C.PID], _ = split_uid(ai[C.UID])
    ai[C.PID] = ai[C.PID].astype(str)
    n_dup = int(ai[C.PID].duplicated().sum())
    if n_dup:
        notes.add(f"all_info has {n_dup} duplicated ident_projet rows; keeping the first", "warning")
    ai = ai.drop_duplicates(C.PID).set_index(C.PID)
    if "profq2" in ai.columns:
        if not pd.api.types.is_numeric_dtype(ai["profq2"]):
            ai["profq2"] = ai["profq2"].apply(
                lambda x: 1 if isinstance(x, str) and x.startswith("ENE") else (9 if pd.isna(x) else 0)
            ).astype(int)
        else:
            notes.add("all_info profq2 is already numeric: used as is (no ENE mapping)", "warning")
            ai["profq2"] = ai["profq2"].fillna(9)
    for c in C.ALL_INFO_COVARIATES:
        if c in ai.columns and c != "profq2":
            ai[c] = pd.to_numeric(ai[c], errors="coerce").fillna(9)
    for c in C.ALL_INFO_COVARIATES:
        if c in ai.columns:
            vc = ai[c].value_counts().sort_index()
            notes.add(f"all_info {c} after preprocessing: " + ", ".join(f"{int(k)}: {v}" for k, v in vc.items()))
    for c in [C.EXCLUDE_COL, C.PREVALENT_COL] + C.ALL_INFO_PD_COLS:
        if c in ai.columns:
            ai[c] = pd.to_numeric(ai[c], errors="coerce")
    return ai


def exclusion_masks(ai):
    """Selection criteria on the preprocessed all_info (codes 9 kept), indexed by ident_projet:
    aexclure == 1; filling rule (q11 == 9 & q12 == 0) | q11 == 0, among the non-aexclure subjects."""
    idx = ai.index
    excl = ai[C.EXCLUDE_COL].eq(1) if C.EXCLUDE_COL in ai.columns else pd.Series(False, index=idx)
    q11 = ai["rempli_seulq11"] if "rempli_seulq11" in ai.columns else pd.Series(np.nan, index=idx)
    q12 = ai["rempli_seulq12"] if "rempli_seulq12" in ai.columns else pd.Series(np.nan, index=idx)
    rule_a = q11.eq(9) & q12.eq(0)
    rule_b = q11.eq(0)
    fill = ~excl & (rule_a | rule_b)
    return {"aexclure": excl, "rule_a": rule_a, "rule_b": rule_b, "fill": fill, "ineligible": excl | fill}


def fill_from_all_info(df, ai_cov, cols, who, notes, rows_per_subject=False):
    """Fill covariates absent or missing in df from all_info (by ident_projet). Returns df and,
    per column, how it was sourced. Values already in df are kept and compared with all_info."""
    how = {}
    for c in cols:
        if c not in ai_cov.columns:
            continue
        src = df[C.PID].astype(str).map(ai_cov[c])
        if c not in df.columns:
            df[c] = src
            how[c] = "all_info"
            notes.add(f"{who}: {c} not in the file, taken from all_info "
                      f"({int(src.notna().sum())} of {len(df)} {'rows' if rows_per_subject else 'subjects'} non-missing)")
            continue
        cur = pd.to_numeric(df[c], errors="coerce")
        both = cur.notna() & src.notna()
        n_bad = int((cur[both] != src[both]).sum())
        n_fill = int((cur.isna() & src.notna()).sum())
        df[c] = cur.fillna(src)
        how[c] = "file" + (", missing filled from all_info" if n_fill else "")
        notes.add(f"{who}: {c} file vs preprocessed all_info differ for {n_bad} of {int(both.sum())} "
                  f"{'rows' if rows_per_subject else 'subjects'}; {n_fill} missing values filled from all_info",
                  "warning" if n_bad else "info")
    return df, how


def _fill(df, src, cols):
    """Fill missing values of `cols` in df from src (both keyed by ident_projet)."""
    df = df.set_index(C.PID)
    for c in cols:
        if c not in src.columns:
            continue
        if c not in df.columns:
            df[c] = np.nan if c != "birth_date" else pd.NaT
        df[c] = df[c].combine_first(src[c].reindex(df.index))
    return df.reset_index()


def add_age_at_index(tr, cens, notes):
    """Each set member's age at the case's diagnosis date (censoring file), and its follow-up after it."""
    tr[C.AGE_AT_INDEX] = np.nan
    if cens is None or C.INDEX_DATE not in cens.columns:
        notes.add(f"no censoring file with {C.INDEX_DATE}: age at the case's diagnosis and follow-up after "
                  "it are not available", "warning")
    else:
        idx = cens[[C.UID, C.INDEX_DATE]].drop_duplicates(C.UID).rename(columns={C.INDEX_DATE: "index_date"})
        idx["index_date"] = pd.to_datetime(idx["index_date"], errors="coerce")
        tr = tr.drop(columns=["index_date"], errors="ignore").merge(idx, on=C.UID, how="left")
        n_miss = int(tr["index_date"].isna().sum())
        if n_miss:
            notes.add(f"{n_miss} training rows have no case diagnosis date in the censoring file", "warning")
        n_multi = int(tr.groupby(C.SET)["index_date"].nunique().gt(1).sum())
        if n_multi:
            notes.add(f"{n_multi} matched sets have more than one case diagnosis date in the censoring file",
                      "warning")
        d = tr["index_date"]
        tr[C.AGE_AT_INDEX] = d.dt.year + (d.dt.dayofyear - 1) / 365.25 - tr["birth_year"]
        cs = tr[C.CASE] == 1
        err = (tr.loc[cs, C.AGE_AT_INDEX] - tr.loc[cs, C.AGE_DX]).abs().dropna()
        n_bad = int((err > 0.02).sum())
        notes.add(f"cases: age at diagnosis from the censoring file vs {C.AGE_DX} differ by > 1 week for "
                  f"{n_bad} of {len(err)} cases", "warning" if n_bad else "info")
    tr[C.FU_AFTER_INDEX] = tr[C.AGE_CENSOR] - tr[C.AGE_AT_INDEX]
    return tr


def use_censoring_time_axis(tr, cens, notes):
    """Replace case_dt_dateq* with -censoring_dt_dateq* (calendar time relative to the case's diagnosis
    date, negative before it), so the rest of the analysis is unchanged."""
    cols = [c for c in C.CENSORING_DT_COLS if cens is not None and c in cens.columns]
    if len(cols) != len(C.CENSORING_DT_COLS):
        raise ValueError("time_axis='censoring_dt' needs paths['censoring'] with columns censoring_dt_dateq1..13")
    cd = cens[[C.UID] + cols].drop_duplicates(C.UID).set_index(C.UID)
    new = -cd.reindex(tr[C.UID]).to_numpy(dtype=float)
    old = tr[C.DT_COLS].to_numpy(dtype=float)
    both = np.isfinite(new) & np.isfinite(old)
    diff = np.abs(new - old)[both]
    notes.add(f"time axis = censoring_dt: case_dt replaced by -censoring_dt for every wave. Over the "
              f"{both.sum()} (row, q) with both values, |difference| median = "
              f"{np.median(diff) if diff.size else np.nan:.3f} y, p95 = "
              f"{np.quantile(diff, 0.95) if diff.size else np.nan:.3f} y", "warning")
    n_gain = int((np.isfinite(new) & ~np.isfinite(old)).sum())
    if n_gain:
        notes.add(f"censoring_dt has a value for {n_gain} (row, q) where case_dt is missing "
                  "(questionnaire date known but case_dt not computed)")
    tr[C.DT_COLS] = new
    return tr


def build_tables(raw, notes, time_axis=C.DEFAULT_TIME_AXIS):
    covs = list(dict.fromkeys(C.CATEGORICAL_COVARIATES + ["relative_age", "follow_up_time", "birth_date"]))

    # ---------------- matched (training) table ----------------
    tr = raw["training"].copy()
    tr[C.PID], tr[C.SET] = split_uid(tr[C.UID])
    if tr[C.UID].duplicated().any():
        notes.add(f"training file has {tr[C.UID].duplicated().sum()} duplicated unique_id rows; keeping first",
                  "warning")
        tr = tr.drop_duplicates(C.UID)
    for c in [C.CASE, C.PD, C.AT_LEAST]:
        if c in tr.columns:
            tr[c] = pd.to_numeric(tr[c], errors="coerce").fillna(0).astype(int)
        else:
            notes.add(f"column {c} missing from the training file; set to 0", "warning")
            tr[c] = 0
    ai = preprocess_all_info(raw["all_info"], notes) if raw.get("all_info") is not None else None
    cov_source = {"training": {c: "file" for c in C.CATEGORICAL_COVARIATES if c in tr.columns},
                  "unmatched": {}}
    if ai is not None:
        ai_cov = recode_missing(ai[[c for c in C.ALL_INFO_COVARIATES if c in ai.columns]].copy())
        tr = recode_missing(tr, notes)
        tr, how = fill_from_all_info(tr, ai_cov, C.ALL_INFO_COVARIATES, "training", notes, rows_per_subject=True)
        cov_source["training"].update(how)
    tr = recode_missing(tr, notes)
    tr = add_birth_year(tr, notes)

    dt = raw["dt"].copy()
    keep = [C.UID] + [c for c in C.DT_COLS + [C.AGE_DX, C.AGE_CENSOR] if c in dt.columns]
    missing_dt = [c for c in C.DT_COLS + [C.AGE_DX, C.AGE_CENSOR] if c not in dt.columns]
    if missing_dt:
        notes.add(f"dt file lacks columns {missing_dt}", "warning")
    dt = dt[keep].drop_duplicates(C.UID)
    n_no_dt = (~tr[C.UID].isin(dt[C.UID])).sum()
    if n_no_dt:
        notes.add(f"{n_no_dt} training rows have no entry in the dt file", "warning")
    tr = tr.merge(dt, on=C.UID, how="left", suffixes=("", "_dt"))
    for c in [C.AGE_DX, C.AGE_CENSOR]:
        if c not in tr.columns:
            tr[c] = np.nan
    if time_axis == "censoring_dt":
        tr = use_censoring_time_axis(tr, raw.get("censoring"), notes)

    age = raw["age"].copy()
    if C.PID not in age.columns and C.UID in age.columns:
        age[C.PID], _ = split_uid(age[C.UID])
    age_cols = [c for c in C.AGE_COLS if c in age.columns]
    age_cov = [c for c in C.AGE_FILE_COVARIATES if c in age.columns]
    age = age.drop_duplicates(C.PID)
    age_extra = age.set_index(C.PID)[age_cov].copy()
    if "birth_date" in age_extra.columns and not pd.api.types.is_numeric_dtype(age_extra["birth_date"]):
        age_extra["birth_date"] = pd.to_datetime(age_extra["birth_date"], errors="coerce")
    if age_cov:
        notes.add(f"age file provides {age_cov} for {age_extra.index.size} subjects")
    else:
        notes.add(f"age file has none of {C.AGE_FILE_COVARIATES}", "warning")
    # consistency with the training file
    for c in age_cov:
        if c in tr.columns:
            a = tr[[C.PID, c]].drop_duplicates(C.PID).set_index(C.PID)[c]
            b = age_extra[c].reindex(a.index)
            if c == "birth_date":
                a = pd.to_datetime(a, errors="coerce")
                diff = (a - b).abs().dt.days > 1
            else:
                diff = (pd.to_numeric(a, errors="coerce") - pd.to_numeric(b, errors="coerce")).abs() > 1e-3
            both = a.notna() & b.notna()
            n_bad = int((diff & both).sum())
            notes.add(f"{c}: training file vs age file differ for {n_bad} of {int(both.sum())} subjects",
                      "warning" if n_bad else "info")
    if "birth_date" in age_extra.columns:      # several rows per subject: map, don't align on index
        from_age = tr[C.PID].map(age_extra["birth_date"])
        if "birth_date" not in tr.columns:
            tr["birth_date"] = from_age
        elif not pd.api.types.is_numeric_dtype(tr["birth_date"]):
            tr["birth_date"] = pd.to_datetime(tr["birth_date"], errors="coerce").fillna(from_age)
        tr = add_birth_year(tr, notes)
    tr = add_age_at_index(tr, raw.get("censoring"), notes)
    age = age[[C.PID] + age_cols]
    tr = tr.merge(age, on=C.PID, how="left")
    n_no_age = tr[age_cols].isna().all(axis=1).sum()
    if n_no_age:
        notes.add(f"{n_no_age} training rows have no age_q information", "warning")

    # set weights
    n_ctrl = tr[tr[C.CASE] == 0].groupby(C.SET).size()
    tr["n_controls_in_set"] = tr[C.SET].map(n_ctrl).fillna(0).astype(int)
    tr["weight"] = np.where(tr[C.CASE] == 1, 1.0, 1.0 / tr["n_controls_in_set"].clip(lower=1))

    # set-level diagnosis timeline: median over set members of case_dt_dateq (all members'
    # dates are relative to the same case diagnosis, and case_dt is NaN when a questionnaire
    # is missing, so the median recovers the wave timing for the whole set)
    dtc = [c for c in C.DT_COLS if c in tr.columns]
    set_dt = tr.groupby(C.SET)[dtc].median()
    set_dt.columns = [f"set_dt_q{int(c.split('dateq')[1])}" for c in dtc]
    tr = tr.merge(set_dt, left_on=C.SET, right_index=True, how="left")

    # ---------------- observation table ----------------
    pat = raw["pattern"].copy()
    col = {k: _resolve(pat, v, required=(k != "num_chunks")) for k, v in C.PATTERN_ALIASES.items()}
    pat = pat.rename(columns={v: k for k, v in col.items() if v is not None})
    pat = pat[~pat["mod"].isin(C.MODALITIES_EXCLUDE)]
    pat["q"] = pd.to_numeric(pat["q"], errors="coerce").astype("Int64")
    for c in ["rempli", "grid", "avail"]:
        pat[c] = _to01(pat[c])
    if "num_chunks" in pat.columns:
        pat["num_chunks"] = pd.to_numeric(pat["num_chunks"], errors="coerce")
    not_in_tr = (~pat[C.UID].isin(tr[C.UID])).sum()
    if not_in_tr:
        notes.add(f"{not_in_tr} pattern rows refer to unique_ids not in the training file; dropped", "warning")
    pat = pat[pat[C.UID].isin(tr[C.UID])]
    mods = sorted(pat["mod"].dropna().unique())
    notes.add(f"modalities analysed: {mods}")

    base = pat.groupby([C.UID, "q"]).agg(rempli=("rempli", "max"), grid_any=("grid", "max"),
                                         usable_any=("avail", "max")).reset_index()
    wide_vals = ["grid", "avail"] + (["num_chunks"] if "num_chunks" in pat.columns else [])
    wide = pat.pivot_table(index=[C.UID, "q"], columns="mod", values=wide_vals, aggfunc="max")
    wide.columns = [f"{v}_{m}" for v, m in wide.columns]
    obs = base.merge(wide.reset_index(), on=[C.UID, "q"], how="left")

    # complete the (unique_id, q) grid: absent combinations = not observed
    full = pd.MultiIndex.from_product([tr[C.UID].unique(), C.QS], names=[C.UID, "q"]).to_frame(index=False)
    obs["q"] = obs["q"].astype(int)
    obs = full.merge(obs, on=[C.UID, "q"], how="left")
    for c in obs.columns:
        if c.startswith(("rempli", "grid", "usable", "avail")):
            obs[c] = obs[c].fillna(0)
    n_no_pat = (~tr[C.UID].isin(pat[C.UID])).sum()
    if n_no_pat:
        notes.add(f"{n_no_pat} training rows have no rows in the pattern file (treated as never observed)",
                  "warning")

    # attach row info + per-q timeline / age
    info_cols = [C.UID, C.PID, C.SET, C.SPLIT, C.CASE, C.PD, C.AT_LEAST, "weight", "n_controls_in_set"]
    obs = obs.merge(tr[[c for c in info_cols if c in tr.columns]], on=C.UID, how="left")
    long_parts = {}
    for prefix, cols in [("case_dt", dtc), ("set_dt", [f"set_dt_q{q}" for q in C.QS]),
                         ("age", age_cols)]:
        sub = tr[[C.UID] + [c for c in cols if c in tr.columns]].melt(id_vars=C.UID, var_name="col",
                                                                        value_name=prefix)
        sub["q"] = sub["col"].str.extract(r"(\d+)$")[0].astype(int)
        long_parts[prefix] = sub.drop(columns="col")
    for prefix, sub in long_parts.items():
        obs = obs.merge(sub, on=[C.UID, "q"], how="left")
    # wave before the case's diagnosis: own date if the questionnaire exists, else the set timeline
    obs["pre_dx"] = np.where(obs["case_dt"].notna(), obs["case_dt"] < 0, obs["set_dt"] < 0).astype(int)
    obs["tbd"] = -obs["case_dt"]                              # years before diagnosis (own date)

    # ---------------- pool (pre-matching) table ----------------
    subj = _first_non_null(tr, C.PID, [c for c in covs if c in tr.columns])
    subj[C.PD] = tr.groupby(C.PID)[C.PD].max()
    subj["is_case"] = tr.groupby(C.PID)[C.CASE].max()
    subj[C.SPLIT] = tr.groupby(C.PID)[C.SPLIT].agg(_mode)
    subj["source"] = "training"
    subj = subj.reset_index()
    subj = _fill(subj, age_extra, age_cov)
    subj = add_birth_year(subj, notes)

    um = raw["unmatched"].copy()
    if C.PID not in um.columns and C.UID in um.columns:
        um[C.PID], _ = split_uid(um[C.UID])
    um = um.drop_duplicates(C.PID)
    overlap = um[C.PID].isin(subj[C.PID])
    n_overlap = int(overlap.sum())
    if overlap.any():
        notes.add(f"{overlap.sum()} subjects are in BOTH the unmatched and the training file; "
                  "kept as training subjects in the pre-matching pool", "warning")
        um = um[~overlap]
    um[C.PID] = um[C.PID].astype(str)
    cov_source["unmatched"] = {c: "file" for c in C.CATEGORICAL_COVARIATES if c in um.columns}
    um = recode_missing(um, notes)
    if ai is not None:
        um, how = fill_from_all_info(um, ai_cov, C.ALL_INFO_COVARIATES, "unmatched", notes)
        cov_source["unmatched"].update(how)
    n_ineligible = 0
    if ai is not None and C.POOL_ELIGIBLE_ONLY:
        inel = exclusion_masks(ai)["ineligible"]
        drop = um[C.PID].map(inel).fillna(False).astype(bool)
        n_ineligible = int(drop.sum())
        pd_col = next((c for c in C.ALL_INFO_PD_COLS if c in ai.columns), None)
        n_pd = int(um.loc[drop, C.PID].map(ai[pd_col]).eq(1).sum()) if pd_col else 0
        notes.add(f"pre-matching pool: {n_ineligible} unmatched-file subjects left out because they meet an "
                  f"exclusion criterion (aexclure or filling rule; {n_pd} of them PD). "
                  "Set config.POOL_ELIGIBLE_ONLY = False to keep them")
        um = um[~drop]
    if ai is not None:
        pd_col = next((c for c in C.ALL_INFO_PD_COLS if c in ai.columns), None)
        if pd_col:
            n_pd_um = int(um[C.PID].map(ai[pd_col]).eq(1).sum())
            if n_pd_um:
                notes.add(f"{n_pd_um} subjects of the unmatched pool are PD in all_info but are treated as "
                          "potential (non-PD) controls", "warning")
    um = _fill(um, age_extra, age_cov)
    um = add_birth_year(um, notes)
    um[C.PD] = 0
    um["is_case"] = 0
    um["source"] = "unmatched"
    keep = [C.PID, C.SPLIT, C.PD, "is_case", "source"] + [c for c in covs + ["birth_year"] if c in um.columns]
    pool = pd.concat([subj, um[keep]], ignore_index=True, sort=False)
    pool = pool.merge(age, on=C.PID, how="left")
    pool["weight"] = 1.0
    for c in ["relative_age", "follow_up_time", "birth_year"] + C.CATEGORICAL_COVARIATES:
        if c in pool.columns:
            miss = pool.loc[pool["source"] == "unmatched", c].isna().mean()
            if miss > 0.5:
                notes.add(f"{c} is missing for {miss:.0%} of unmatched subjects: its pre-matching statistics "
                          "use only subjects where it is available", "warning")

    tr = tr.copy()
    prov = provenance(raw, time_axis, col, age_cols, age_cov, cov_source)
    return {"matched": tr, "obs": obs, "pool": pool, "modalities": mods,
            "has_chunks": "num_chunks" in pat.columns, "n_overlap_unmatched_training": n_overlap,
            "all_info": ai, "provenance": prov, "n_unmatched_ineligible": n_ineligible}


def provenance(raw, time_axis, pat_cols, age_cols, age_cov, cov_source):
    p, P = Provenance(), raw["paths"]
    tr = raw["training"]
    p.add(C.UID, "training", P["training"], "subject x matched set id",
          f"split into {C.PID} (subject) and {C.SET} (matched set)")
    for c, u in [(C.SPLIT, "train / val / test split"), (C.CASE, "case (1) or control (0) of the set"),
                 (C.PD, "PD status"), (C.AT_LEAST, "control selected with the relaxed 'at least' rule")]:
        if c in tr.columns:
            p.add(c, "training", P["training"], u)
    for c in ["relative_age", "follow_up_time", "birth_date"]:
        if c in tr.columns:
            p.add(c, "training", P["training"], "covariate, matched rows",
                  "birth_year derived from birth_date" if c == "birth_date" else "")
    for c, how in cov_source["training"].items():
        p.add(c, "training" if how.startswith("file") else "all_info",
              P["training"] if how.startswith("file") else P.get("all_info"), "covariate, matched rows",
              "9 / NaN = missing" + ("" if how == "file" else f"; {how}"))
    dt = raw["dt"]
    dtc = [c for c in C.DT_COLS if c in dt.columns]
    p.add(_qrange(dtc), "dt", P["dt"], "time of each questionnaire relative to the case's diagnosis"
          + (" (replaced, see censoring)" if time_axis == "censoring_dt" else " (time axis)"),
          "< 0 = before diagnosis; NaN = questionnaire missing")
    for c, u in [(C.AGE_DX, "the case's age at diagnosis"), (C.AGE_CENSOR, "the subject's age at censoring")]:
        if c in dt.columns:
            p.add(c, "dt", P["dt"], u)
    for k, v in pat_cols.items():
        if v is not None:
            p.add(v, "pattern", P["pattern"], {"mod": "modality (number_random excluded)",
                                               "rempli": "questionnaire filled",
                                               "grid": "grid file exists",
                                               "avail": "usable image (> 0 chunks)",
                                               "num_chunks": "text chunks per image"}[k])
    p.add("q", "pattern", P["pattern"], "questionnaire wave")
    um = raw["unmatched"]
    p.add(C.PID if C.PID in um.columns else C.UID, "unmatched", P["unmatched"], "subjects not selected")
    if C.SPLIT in um.columns:
        p.add(C.SPLIT, "unmatched", P["unmatched"], "split of the unmatched subjects")
    for c, how in cov_source["unmatched"].items():
        p.add(c, "unmatched" if how.startswith("file") else "all_info",
              P["unmatched"] if how.startswith("file") else P.get("all_info"), "covariate, unmatched subjects",
              "9 / NaN = missing" + ("" if how == "file" else f"; {how}"))
    p.add(_qrange(age_cols), "age", P["age"], "age at each questionnaire")
    for c in age_cov:
        p.add(c, "age", P["age"], "covariate, pre-matching pool (checked against the training file)",
              "fills training values only where missing")
    if raw.get("censoring") is not None:
        cs = raw["censoring"]
        if C.INDEX_DATE in cs.columns:
            p.add(C.INDEX_DATE, "censoring", P["censoring"], "the case's diagnosis date, per set member",
                  f"{C.AGE_AT_INDEX} = date - birth_date")
        cc = [c for c in C.CENSORING_DT_COLS if c in cs.columns]
        if cc:
            p.add(_qrange(cc), "censoring", P["censoring"], "time axis (time_axis='censoring_dt')",
                  "sign flipped: < 0 = before the case's diagnosis date")
    ai = raw.get("all_info")
    if ai is not None:
        if "profq2" in ai.columns:
            p.add("profq2", "all_info", P["all_info"], "preprocessing",
                  "'ENE...' -> 1, NaN -> 9, other -> 0")
        for c, u in [(C.EXCLUDE_COL, "cohort selection: first exclusion"),
                     (C.PREVALENT_COL, "cohort selection: prevalent cases"),
                     ("rempli_seulq11", "cohort selection: filling rule"),
                     ("rempli_seulq12", "cohort selection: filling rule")] + \
                [(c, "cohort selection: PD status") for c in C.ALL_INFO_PD_COLS]:
            if c in ai.columns:
                p.add(c, "all_info", P["all_info"], u, "NaN -> 9" if c.startswith("rempli") else "")
    for c, how in [("birth_year", "from birth_date"), (C.AGE_AT_INDEX, f"({C.INDEX_DATE} - birth_date) / 365.25"),
                   (C.FU_AFTER_INDEX, f"{C.AGE_CENSOR} - {C.AGE_AT_INDEX}"),
                   ("weight", "1 for cases, 1/k for the k controls of a set"),
                   ("set_dt_q*", "median over the set of the time axis, per wave"),
                   ("pre_dx", "wave before the case's diagnosis (own time, else set timeline)")]:
        p.add(c, "derived", "", "", how)
    return p


def load(paths=None, notes=None, time_axis=C.DEFAULT_TIME_AXIS):
    if time_axis not in C.TIME_AXES:
        raise ValueError(f"time_axis must be one of {C.TIME_AXES}, got {time_axis!r}")
    raw, notes = load_inputs(paths, notes, time_axis)
    notes.add(f"time axis: {time_axis}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)
        tables = build_tables(raw, notes, time_axis)
    tables["notes"] = notes
    tables["time_axis"] = time_axis
    return tables
