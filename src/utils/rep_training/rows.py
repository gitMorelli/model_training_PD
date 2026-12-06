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

The column layout (modalities, questionnaires, D) is fixed once with
``RowLayout.from_df`` on the training rows, and every later call uses it, so
train and val matrices always line up.
"""
from dataclasses import dataclass, field
from typing import Optional, Sequence
import warnings

import numpy as np
import pandas as pd

ROW_LEVELS = ("subject", "questionnaire", "modality")
VALID_COMBINE = {
    "subject": ("concat", "mod", "mean"),
    "questionnaire": ("concat", "mean"),
    "modality": ("none",),
}
CONTEXT_PREFIX = "ctx|"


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
    meta: dict = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return len(self.uid)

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
            add_context=self.add_context, meta=dict(self.meta),
        )

    def subjects_in(self, split: str) -> pd.DataFrame:
        return self.subjects[self.subjects["split"] == split].reset_index(drop=True)


def _rep_dim(df: pd.DataFrame) -> int:
    for r in df["rep"]:
        if isinstance(r, (np.ndarray, list)):
            return int(np.asarray(r).shape[0])
    raise ValueError("no array-valued `rep` found in df")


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


def build_tensor(df: pd.DataFrame, layout: RowLayout, class_col: str,
                 id_col: str = "subject_id", dtype=np.float64, verbose: bool = False):
    """Scatter the long df into T[subject, q, modality, :]. Missing blocks are NaN."""
    subj = subject_table(df, class_col, id_col)
    uids = subj["uid"].to_numpy()
    S, Q, M, D = len(uids), len(layout.qs), len(layout.modalities), layout.D

    s_idx = pd.Index(uids).get_indexer(df[id_col])
    q_idx = pd.Index(layout.qs).get_indexer(df["q"].astype(int))
    m_idx = pd.Index(layout.modalities).get_indexer(df["modality"].astype(str))
    ok = (q_idx >= 0) & (m_idx >= 0)
    if verbose and (~ok).any():
        print(f"[rows] {(~ok).sum()} rows have a q / modality not in the layout and are ignored")

    dup = pd.DataFrame({"s": s_idx, "q": q_idx, "m": m_idx})[ok].duplicated().to_numpy()
    if dup.any():
        warnings.warn(f"{dup.sum()} duplicated (subject, q, modality) rows; keeping the first")
    sel = np.flatnonzero(ok)[~dup]

    T = np.full((S, Q, M, D), np.nan, dtype=dtype)
    reps = df["rep"].to_numpy()
    for i in sel:
        r = reps[i]
        if isinstance(r, (np.ndarray, list)):
            T[s_idx[i], q_idx[i], m_idx[i]] = np.asarray(r, dtype=dtype)
    return T, subj


def _one_hot(values, categories, prefix):
    idx = pd.Index(categories).get_indexer(values)
    out = np.zeros((len(values), len(categories)))
    out[np.arange(len(values)), idx] = 1.0
    return out, np.array([f"{CONTEXT_PREFIX}{prefix}{c}" for c in categories], dtype=object)


def build_rows(df: pd.DataFrame, layout: RowLayout, row_level: str = "subject",
               combine: str = "concat", add_context: bool = False, *,
               class_col: str, id_col: str = "subject_id",
               dtype=np.float64, verbose: bool = False) -> RowSet:
    """Build the design matrix for one (row_level, combine, add_context) setting."""
    combine = canonical_combine(row_level, combine)
    T, subj = build_tensor(df, layout, class_col, id_col, dtype=dtype, verbose=verbose)
    S, Q, M, D = T.shape
    props, mods, qs = layout.prop_names, layout.modalities, layout.qs
    uids = subj["uid"].to_numpy()
    y_s = subj["y"].to_numpy()
    split_s = subj["split"].to_numpy()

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

    subj = subj.copy()
    subj["n_rows"] = np.bincount(row_s, minlength=S)

    rs = RowSet(
        X=np.ascontiguousarray(X), names=names, uid=uids[row_s], y=y_s[row_s],
        split=split_s[row_s], q=q_col, modality=mod_col, subjects=subj,
        row_level=row_level, combine=combine,
        add_context=bool(add_context and row_level != "subject"),
    )
    if verbose:
        n0 = int((subj["n_rows"] == 0).sum())
        print(f"[rows] level={row_level} combine={combine} context={rs.add_context} -> "
              f"{rs.n_rows} rows x {X.shape[1]} features | {S} subjects "
              f"({n0} without any usable row) | rows/subject median "
              f"{np.median(subj['n_rows']):.0f}")
    return rs
