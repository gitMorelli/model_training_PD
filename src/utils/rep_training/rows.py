"""Turn the long dataframe into a design matrix at one of three row levels.

Input: the long dataframe produced by ``reshape_features`` / the representation
file, one row per (subject_id, q, modality) with a 1-D ``rep`` vector of length D,
plus ``split`` and the class column.

Row levels
----------
subject        one row per subject_id (the original behaviour).
               combine = "concat" | "mod" | "mean"
                 concat : every (q, modality) block side by side -> Q*M*D columns
                 mod    : mean over q within each modality      -> M*D columns
                 mean   : mean over every (q, modality) block    -> D columns
questionnaire  one row per (subject_id, q).
               combine = "concat" | "mean"
                 concat : the M modality blocks side by side     -> M*D columns
                 mean   : mean over modalities                   -> D columns
               ("mod" is the same thing as "concat" at this level and is mapped to it.)
modality       one row per (subject_id, q, modality)             -> D columns
               (combine does not apply and is stored as "none".)

For the questionnaire and modality levels a row whose features are all NaN
(missing block, or masked by ``mask_features``) carries no information and is
dropped. A subject left with no row gets a fallback prediction at aggregation
time (see aggregation.py), so every subject is still scored.

``add_context`` appends one-hot columns telling the model which questionnaire
(and, for the modality level, which modality) a row comes from. Without it a
single model has to treat a digit block from q3 and a text block from q11 as
exchangeable samples.

``RowLayout.covariates`` appends the covariates (see covariates.py) as the last
columns, at every row level.

Augmented copies: an optional ``copy`` column (0 = original missing pattern,
1..k = the same subject with other steps missing) gives one subject-level row per
(subject, copy). Copies keep the subject_id, so they share their subject's fold.
At the questionnaire / modality level only the original is used, since a copy
repeats its blocks. ``check_copies`` validates this and reports whether copies
make missingness depend on the label.

The column layout (modalities, questionnaires, D) is fixed once with
``RowLayout.from_df`` on the training rows, and every later call uses it, so
train and val matrices always line up.
"""
from dataclasses import dataclass, field
from typing import Optional, Sequence
import warnings

import numpy as np
import pandas as pd

from .covariates import Covariates

ROW_LEVELS = ("subject", "questionnaire", "modality")
VALID_COMBINE = {
    "subject": ("concat", "mod", "mean"),
    "questionnaire": ("concat", "mean"),
    "modality": ("none",),
}
CONTEXT_PREFIX = "ctx|"
COPY_COL = "copy"


def canonical_combine(row_level: str, combine: Optional[str]) -> str:
    """Map a (row_level, combine) pair to its canonical combine value.

    Raises on combinations that make no sense, so a typo in the search space
    fails loudly instead of being silently skipped.
    """
    if row_level not in ROW_LEVELS:
        raise ValueError(f"row_level must be one of {ROW_LEVELS}, got {row_level!r}")
    if row_level == "modality":
        return "none"
    if row_level == "questionnaire" and combine == "mod":
        return "concat"
    if combine not in VALID_COMBINE[row_level]:
        raise ValueError(f"combine={combine!r} is not valid for row_level={row_level!r}; "
                         f"use one of {VALID_COMBINE[row_level]}")
    return combine


@dataclass
class RowLayout:
    """Column layout shared by every matrix built in one experiment."""
    modalities: list
    qs: list
    D: int
    prop_names: np.ndarray
    covariates: Optional[Covariates] = None    # selected_properties, see covariates.py

    @classmethod
    def from_df(cls, df: pd.DataFrame, prop_names: Optional[Sequence] = None) -> "RowLayout":
        D = _rep_dim(df)
        if prop_names is None:
            prop_names = [f"d{j}" for j in range(D)]
        prop_names = np.asarray(prop_names, dtype=object)
        if len(prop_names) != D:
            raise ValueError(f"prop_names has length {len(prop_names)}, expected D={D}")
        return cls(modalities=sorted(df["modality"].astype(str).unique()),
                   qs=sorted(int(q) for q in df["q"].unique()),
                   D=D, prop_names=prop_names)


@dataclass
class RowSet:
    """Design matrix plus everything needed to map rows back to subjects."""
    X: np.ndarray                    # (n_rows, n_features)
    names: np.ndarray                # (n_features,)
    uid: np.ndarray                  # (n_rows,) subject_id of every row
    y: np.ndarray                    # (n_rows,) label of the row's subject
    split: np.ndarray                # (n_rows,)
    q: Optional[np.ndarray]          # (n_rows,) or None at subject level
    modality: Optional[np.ndarray]   # (n_rows,) or None unless modality level
    subjects: pd.DataFrame           # one row per subject: uid, y, split, n_rows
    row_level: str
    combine: str
    add_context: bool
    copy: Optional[np.ndarray] = None  # (n_rows,) copy number, 0 = original pattern
    meta: dict = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return len(self.uid)

    @property
    def is_original(self) -> np.ndarray:
        if self.copy is None:
            return np.ones(self.n_rows, dtype=bool)
        return self.copy == 0

    @property
    def has_copies(self) -> bool:
        return self.copy is not None and bool((self.copy != 0).any())

    @property
    def copy_rows(self) -> np.ndarray:
        """Rows used by training.train_on="copies": every augmented copy, plus the
        original of subjects that have no copy (so no subject is left out)."""
        if self.copy is None:
            return np.ones(self.n_rows, dtype=bool)
        is_copy = self.copy != 0
        with_copies = np.isin(self.uid, np.unique(self.uid[is_copy]))
        return is_copy | ~with_copies

    def subset(self, mask: np.ndarray) -> "RowSet":
        """Rows where mask is True. ``subjects`` is restricted to the same uids."""
        mask = np.asarray(mask, dtype=bool)
        keep_uids = set(self.uid[mask])
        subj = self.subjects[self.subjects["uid"].isin(keep_uids)].copy()
        return RowSet(
            X=self.X[mask], names=self.names, uid=self.uid[mask], y=self.y[mask],
            split=self.split[mask],
            q=None if self.q is None else self.q[mask],
            modality=None if self.modality is None else self.modality[mask],
            subjects=subj, row_level=self.row_level, combine=self.combine,
            add_context=self.add_context,
            copy=None if self.copy is None else self.copy[mask], meta=dict(self.meta),
        )

    def subjects_in(self, split: str) -> pd.DataFrame:
        return self.subjects[self.subjects["split"] == split].reset_index(drop=True)


def _rep_dim(df: pd.DataFrame) -> int:
    for r in df["rep"]:
        if isinstance(r, (np.ndarray, list)):
            return int(np.asarray(r).shape[0])
    raise ValueError("no array-valued `rep` found in df")


def rep_dtype(df: pd.DataFrame):
    """Float dtype of the stored `rep` vectors (float64 if they are lists / not float)."""
    for r in df["rep"]:
        if isinstance(r, np.ndarray) and r.dtype.kind == "f":
            return r.dtype
        if isinstance(r, (np.ndarray, list)):
            break
    return np.dtype(np.float64)


def subject_table(df: pd.DataFrame, class_col: str, id_col: str = "subject_id") -> pd.DataFrame:
    """One row per subject with its label and split. Checks they are unique."""
    per = df.groupby(id_col).agg(n_y=(class_col, "nunique"), n_split=("split", "nunique"))
    bad_y = per.index[per["n_y"] > 1].tolist()
    bad_s = per.index[per["n_split"] > 1].tolist()
    if bad_y:
        raise ValueError(f"{len(bad_y)} subjects have more than one label, e.g. {bad_y[:5]}")
    if bad_s:
        raise ValueError(f"{len(bad_s)} subjects appear in more than one split, e.g. {bad_s[:5]}")
    subj = (df.drop_duplicates(id_col)[[id_col, class_col, "split"]]
              .rename(columns={id_col: "uid", class_col: "y"})
              .sort_values("uid").reset_index(drop=True))
    if subj["y"].isna().any():
        raise ValueError(f"{int(subj['y'].isna().sum())} subjects have a missing label")
    subj["y"] = subj["y"].astype(int)
    return subj


def copy_numbers(df: pd.DataFrame, copy_col: Optional[str] = COPY_COL) -> np.ndarray:
    """Copy number of every row of the long df (all 0 if the column is absent)."""
    if copy_col is None or copy_col not in df.columns:
        return np.zeros(len(df), dtype=int)
    c = df[copy_col]
    if c.isna().any():
        raise ValueError(f"column {copy_col!r} has missing values")
    return c.astype(int).to_numpy()


def originals(df: pd.DataFrame, copy_col: Optional[str] = COPY_COL) -> pd.DataFrame:
    """Rows of the original missing pattern (copy == 0)."""
    if copy_col is None or copy_col not in df.columns:
        return df
    return df[copy_numbers(df, copy_col) == 0]


def check_copies(df: pd.DataFrame, class_col: str, copy_col: str = COPY_COL,
                 id_col: str = "subject_id", atol: float = 1e-6, verbose: bool = True) -> dict:
    """Validate the augmented copies and report how they change missingness.

    Raises if a subject has copies but no original (copy 0).
    Reports
      - copies outside the train split (they are never used for evaluation),
      - blocks that are non-NaN in a copy but NaN / different in the original
        (dropping copies is then not lossless at the questionnaire / modality level,
        and the copy shows data that the original censoring hid),
      - the fraction of missing blocks by label, with and without copies: if the
        copies make cases more incomplete than controls, missingness becomes a
        label shortcut that the held-out (original-only) scores will not reveal.
    """
    c = copy_numbers(df, copy_col)
    if not (c != 0).any():
        if verbose:
            print(f"[copies] no augmented copies (column {copy_col!r} absent or all 0)")
        return {"n_copies": 0}

    has_orig = pd.Series(c == 0).groupby(df[id_col].to_numpy()).any()
    no_orig = has_orig.index[~has_orig].tolist()
    if no_orig:
        raise ValueError(f"{len(no_orig)} subjects have copies but no original (copy 0), "
                         f"e.g. {no_orig[:5]}")

    out = {}
    aug = df[c != 0]
    out["n_copies"] = int(aug.groupby([id_col, copy_col]).ngroups)
    out["n_subjects_with_copies"] = int(aug[id_col].nunique())
    out["copies_outside_train"] = int((aug["split"] != "train").sum())

    lab = df.drop_duplicates(id_col).set_index(id_col)[class_col]
    with_copies = aug.drop_duplicates(id_col)[id_col]
    out["subjects_with_copies_by_label"] = lab.loc[with_copies].value_counts().sort_index().to_dict()

    # Copy blocks that the original does not contain.
    def _nonnan(r):
        return isinstance(r, (np.ndarray, list)) and not np.isnan(np.asarray(r, float)).all()

    key = [id_col, "q", "modality"]
    orig = df[c == 0][key + ["rep"]].drop_duplicates(key).set_index(key)["rep"]
    aug_nn = aug[[_nonnan(r) for r in aug["rep"]]]
    n_new = n_diff = 0
    for k, r in zip(map(tuple, aug_nn[key].to_numpy()), aug_nn["rep"]):
        o = orig.get(k)
        if o is None or not _nonnan(o):
            n_new += 1
        elif not np.allclose(np.asarray(o, float), np.asarray(r, float), atol=atol, equal_nan=True):
            n_diff += 1
    out["copy_blocks_missing_in_original"] = n_new
    out["copy_blocks_different_from_original"] = n_diff

    miss = pd.DataFrame({"y": df[class_col].to_numpy(), "copy": c,
                         "uid": df[id_col].to_numpy(),
                         "missing": [not _nonnan(r) for r in df["rep"]]})
    has_copy = miss["uid"].isin(set(miss.loc[miss["copy"] != 0, "uid"]))
    copies_only = (miss["copy"] != 0) | ~has_copy       # rows of train_on="copies"
    tab = pd.DataFrame({
        "originals": miss[miss["copy"] == 0].groupby("y")["missing"].mean(),
        "with_copies": miss.groupby("y")["missing"].mean(),
        "copies_only": miss[copies_only].groupby("y")["missing"].mean(),
    })
    out["missing_fraction_by_label"] = tab.round(4).to_dict()

    if verbose:
        print(f"[copies] {out['n_copies']} copies of {out['n_subjects_with_copies']} subjects "
              f"(by label: {out['subjects_with_copies_by_label']})")
        if out["copies_outside_train"]:
            print(f"[copies] {out['copies_outside_train']} copy rows are not in train: they are "
                  "ignored when evaluating")
        if n_new or n_diff:
            print(f"[copies][WARNING] {n_new} copy blocks are missing in the original and "
                  f"{n_diff} differ from it: copies do not only add missingness")
        print("[copies] fraction of missing (q, modality) blocks by label:")
        print(tab.round(4).to_string())
        if len(tab) == 2:
            gap_o = tab["originals"].diff().iloc[-1]
            for col, mode in (("with_copies", 'train_on="all"'),
                              ("copies_only", 'train_on="copies"')):
                gap = tab[col].diff().iloc[-1]
                if np.isfinite(gap_o) and np.isfinite(gap) and abs(gap) > abs(gap_o) + 0.02:
                    print(f"[copies][WARNING] with {mode} the training rows widen the "
                          f"case-control gap in missingness ({gap_o:+.3f} -> {gap:+.3f}); "
                          "the model can learn missingness as a label shortcut.")
    return out


def copy_summary(df: pd.DataFrame, class_col: str, copy_col: str = COPY_COL,
                 id_col: str = "subject_id", verbose: bool = True) -> dict:
    """Counts of the augmented copies, by split and label.

    Returns a dict of DataFrames:
      per_group    : per (split, label): subjects, subjects with copies, total
                     copies and copies per subject (min / median / mean / max)
      distribution : per (split, label): number of subjects with 0, 1, 2, ... copies
      copy_values  : per copy number: rows (blocks) and subjects having it
    """
    c = copy_numbers(df, copy_col)
    inst = (pd.DataFrame({"uid": df[id_col].to_numpy(), "copy": c,
                          "split": df["split"].to_numpy(), "y": df[class_col].to_numpy()})
              .drop_duplicates(["uid", "copy"]))
    per = inst.groupby("uid").agg(split=("split", "first"), y=("y", "first"),
                                  n_copies=("copy", lambda s: int((s != 0).sum())))
    g = per.groupby(["split", "y"])["n_copies"]
    per_group = pd.DataFrame({
        "subjects": g.size(),
        "with_copies": g.apply(lambda s: int((s > 0).sum())),
        "copies_total": g.sum(),
        "min": g.min(), "median": g.median(), "mean": g.mean().round(2), "max": g.max(),
    })
    distribution = per.groupby(["split", "y"])["n_copies"].value_counts().unstack(fill_value=0)
    distribution.columns.name = "n_copies"
    copy_values = pd.DataFrame({
        "rows": pd.Series(c).value_counts().sort_index(),
        "subjects": inst.groupby("copy")["uid"].nunique(),
    })
    copy_values.index.name = copy_col
    out = {"per_group": per_group, "distribution": distribution, "copy_values": copy_values}
    if verbose:
        print(f"[copies] column {copy_col!r}: copies per subject by split and label")
        print(per_group.to_string())
        print("[copies] subjects by number of copies")
        print(distribution.to_string())
        if len(copy_values) <= 30:
            print(f"[copies] rows and subjects per {copy_col} value")
            print(copy_values.T.to_string())
    return out


def build_tensor(df: pd.DataFrame, layout: RowLayout, class_col: str,
                 id_col: str = "subject_id", dtype=None, verbose: bool = False,
                 copy_col: Optional[str] = COPY_COL):
    """Scatter the long df into T[instance, q, modality, :]. Missing blocks are NaN.

    An instance is a (subject, copy) pair; without copies there is one instance
    per subject. Returns (T, instances, subjects) where instances has columns
    uid, copy and subjects is the subject table.
    """
    if dtype is None:            # keep the dtype of the stored reps (float32 from data.py)
        dtype = rep_dtype(df)
    subj = subject_table(df, class_col, id_col)
    copies = copy_numbers(df, copy_col)
    inst = (pd.DataFrame({"uid": df[id_col].to_numpy(), "copy": copies})
              .drop_duplicates().sort_values(["uid", "copy"]).reset_index(drop=True))
    S, Q, M, D = len(inst), len(layout.qs), len(layout.modalities), layout.D

    s_idx = pd.MultiIndex.from_frame(inst).get_indexer(
        pd.MultiIndex.from_arrays([df[id_col].to_numpy(), copies]))
    q_idx = pd.Index(layout.qs).get_indexer(df["q"].astype(int))
    m_idx = pd.Index(layout.modalities).get_indexer(df["modality"].astype(str))
    ok = (q_idx >= 0) & (m_idx >= 0)
    if verbose and (~ok).any():
        print(f"[rows] {(~ok).sum()} rows have a q / modality not in the layout and are ignored")

    dup = pd.DataFrame({"s": s_idx, "q": q_idx, "m": m_idx})[ok].duplicated().to_numpy()
    if dup.any():
        warnings.warn(f"{dup.sum()} duplicated (subject, copy, q, modality) rows; keeping the first")
    sel = np.flatnonzero(ok)[~dup]

    T = np.full((S, Q, M, D), np.nan, dtype=dtype)
    reps = df["rep"].to_numpy()
    for i in sel:
        r = reps[i]
        if isinstance(r, (np.ndarray, list)):
            T[s_idx[i], q_idx[i], m_idx[i]] = np.asarray(r, dtype=dtype)
    return T, inst, subj


def _one_hot(values, categories, prefix):
    idx = pd.Index(categories).get_indexer(values)
    out = np.zeros((len(values), len(categories)))
    out[np.arange(len(values)), idx] = 1.0
    return out, np.array([f"{CONTEXT_PREFIX}{prefix}{c}" for c in categories], dtype=object)


def build_rows(df: pd.DataFrame, layout: RowLayout, row_level: str = "subject",
               combine: str = "concat", add_context: bool = False, *,
               class_col: str, id_col: str = "subject_id",
               dtype=None, verbose: bool = False,
               copy_col: Optional[str] = COPY_COL) -> RowSet:
    """Build the design matrix for one (row_level, combine, add_context) setting.

    Augmented copies (``copy_col`` > 0) give extra rows at the subject level,
    one per (subject, copy). At the questionnaire and modality levels a copy
    only repeats blocks of the original with more of them missing, so only the
    original (copy 0) is used.
    """
    combine = canonical_combine(row_level, combine)
    if row_level != "subject":
        df = originals(df, copy_col)
    T, inst, subj = build_tensor(df, layout, class_col, id_col, dtype=dtype,
                                 verbose=verbose, copy_col=copy_col)
    S, Q, M, D = T.shape
    props, mods, qs = layout.prop_names, layout.modalities, layout.qs
    # per-instance attributes
    s_of_inst = pd.Index(subj["uid"]).get_indexer(inst["uid"])
    uids = inst["uid"].to_numpy()
    copies = inst["copy"].to_numpy()
    y_s = subj["y"].to_numpy()[s_of_inst]
    split_s = subj["split"].to_numpy()[s_of_inst]

    q_col = mod_col = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # nanmean of all-NaN slices
        if row_level == "subject":
            if combine == "concat":
                X = T.reshape(S, Q * M * D)
                names = [f"{m}_q{q}|{p}" for q in qs for m in mods for p in props]
            elif combine == "mod":
                X = np.nanmean(T, axis=1).reshape(S, M * D)
                names = [f"{m}|{p}" for m in mods for p in props]
            else:
                X = np.nanmean(T, axis=(1, 2))
                names = [f"mean|{p}" for p in props]
            row_s = np.arange(S)

        elif row_level == "questionnaire":
            if combine == "concat":
                X = T.reshape(S * Q, M * D)
                names = [f"{m}|{p}" for m in mods for p in props]
            else:
                X = np.nanmean(T, axis=2).reshape(S * Q, D)
                names = [f"mean|{p}" for p in props]
            row_s = np.repeat(np.arange(S), Q)
            q_col = np.tile(np.asarray(qs), S)

        else:  # modality
            X = T.reshape(S * Q * M, D)
            names = [f"rep|{p}" for p in props]
            row_s = np.repeat(np.arange(S), Q * M)
            q_col = np.tile(np.repeat(np.asarray(qs), M), S)
            mod_col = np.tile(np.asarray(mods, dtype=object), S * Q)

    names = np.asarray(names, dtype=object)

    if row_level != "subject":
        keep = ~np.isnan(X).all(axis=1)
        X, row_s = X[keep], row_s[keep]
        q_col = q_col[keep]
        mod_col = None if mod_col is None else mod_col[keep]

    if add_context and row_level != "subject":
        blocks, ctx_names = [X], [names]
        oh, nm = _one_hot(q_col, qs, "q")
        blocks.append(oh.astype(X.dtype)); ctx_names.append(nm)
        if row_level == "modality":
            oh, nm = _one_hot(mod_col, mods, "")
            blocks.append(oh.astype(X.dtype)); ctx_names.append(nm)
        X = np.concatenate(blocks, axis=1)
        names = np.concatenate(ctx_names)
    elif add_context and verbose:
        print("[rows] add_context has no effect at the subject level")

    if layout.covariates is not None:
        present = ~np.isnan(T).all(axis=(2, 3)) if layout.covariates.steps else None
        q_pos = None if row_level == "subject" else pd.Index(qs).get_indexer(q_col)
        C, nm = layout.covariates.matrix(uids, qs, present, combine, row_s, q_pos)
        X = np.concatenate([X, C.astype(X.dtype)], axis=1)
        names = np.concatenate([names, nm])

    subj = subj.copy()
    subj["n_rows"] = np.bincount(s_of_inst[row_s], minlength=len(subj))

    rs = RowSet(
        X=np.ascontiguousarray(X), names=names, uid=uids[row_s], y=y_s[row_s],
        split=split_s[row_s], q=q_col, modality=mod_col, subjects=subj,
        row_level=row_level, combine=combine,
        add_context=bool(add_context and row_level != "subject"),
        copy=copies[row_s],
    )
    if verbose:
        n0 = int((subj["n_rows"] == 0).sum())
        n_aug = int((rs.copy != 0).sum())
        print(f"[rows] level={row_level} combine={combine} context={rs.add_context} -> "
              f"{rs.n_rows} rows x {X.shape[1]} features | {len(subj)} subjects "
              f"({n0} without any usable row) | rows/subject median "
              f"{np.median(subj['n_rows']):.0f}"
              + (f" | {n_aug} rows from augmented copies" if n_aug else ""))
    return rs
