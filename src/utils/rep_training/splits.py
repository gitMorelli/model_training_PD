"""K-fold assignment on the training subjects, grouped by person.

Folds are built once, at the subject (unique_id) level, and every configuration
uses the same folds. That keeps the comparison between configurations paired
(differences are not due to different splits) and means every row of a subject
lands in its subject's fold, whatever the row level.

Grouping is on the person part ``XXX`` of ``XXX_YY``: a person who is in several
case/control groups is never split across folds.
"""
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .ids import person_ids


def make_subject_folds(subjects: pd.DataFrame, n_splits: int = 5, n_repeats: int = 1,
                       seed: int = 42, person_id_fn=None, verbose: bool = True) -> pd.DataFrame:
    """Assign every subject to a fold, n_repeats times.

    subjects : DataFrame with columns uid, y (the training subjects only)

    Returns a DataFrame indexed like ``subjects`` with columns uid, person and
    fold_r{r} for r in range(n_repeats). Folds are stratified on y as far as the
    grouping allows (StratifiedGroupKFold).
    """
    uids = subjects["uid"].to_numpy()
    y = subjects["y"].to_numpy()
    persons = person_ids(uids, person_id_fn)

    n_persons = len(np.unique(persons))
    if n_persons < n_splits:
        raise ValueError(f"only {n_persons} distinct persons for {n_splits} folds")

    out = pd.DataFrame({"uid": uids, "person": persons, "y": y})
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        fold = np.full(len(uids), -1, dtype=int)
        for k, (_, te) in enumerate(cv.split(uids, y, groups=persons)):
            fold[te] = k
        assert (fold >= 0).all()
        out[f"fold_r{r}"] = fold

        # A person must sit in exactly one fold.
        per_person = out.groupby("person")[f"fold_r{r}"].nunique()
        if (per_person > 1).any():
            raise AssertionError("a person was split across folds")

    if verbose:
        n_multi = int((out.groupby("person").size() > 1).sum())
        print(f"[folds] {len(uids)} subjects, {n_persons} persons "
              f"({n_multi} in more than one group), {n_splits} folds x {n_repeats} repeats")
        tab = out.groupby("fold_r0")["y"].agg(n="size", pos="sum")
        tab["pos_rate"] = (tab["pos"] / tab["n"]).round(3)
        print(tab.to_string())
    return out


def check_person_overlap(train_uids, val_uids, person_id_fn=None) -> int:
    """Number of persons present in both train and val (should be 0)."""
    a = set(person_ids(train_uids, person_id_fn))
    b = set(person_ids(val_uids, person_id_fn))
    n = len(a & b)
    if n:
        print(f"[WARNING] {n} persons appear in both train and val, e.g. {sorted(a & b)[:5]}")
    return n


def iter_folds(folds: pd.DataFrame, n_splits: int, n_repeats: int):
    """Yield (repeat, fold, train_uid_set, test_uid_set)."""
    for r in range(n_repeats):
        col = folds[f"fold_r{r}"].to_numpy()
        uids = folds["uid"].to_numpy()
        for k in range(n_splits):
            yield r, k, set(uids[col != k]), set(uids[col == k])


def subsample_persons(df: pd.DataFrame, frac: float, seed: int = 42, person_id_fn=None,
                      class_col: Optional[str] = None, id_col: str = "subject_id",
                      verbose: bool = True) -> pd.DataFrame:
    """Keep a random fraction of the persons of every split (for quick test runs).

    All rows of a kept person stay (every group, every copy), so the person
    grouping and the train / val separation are unchanged. With class_col,
    persons with at least one case id and the others are sampled separately, so
    the case share stays about the same. At least one person per stratum is kept.
    """
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    if frac == 1:
        return df
    rng = np.random.default_rng(seed)
    subj = df.drop_duplicates(id_col)
    subj = subj.assign(_person=person_ids(subj[id_col].to_numpy(), person_id_fn))
    keep = set()
    for _, s in subj.groupby("split"):
        if class_col is not None:
            case_persons = set(s.loc[s[class_col] == 1, "_person"])
            strata = [sorted(case_persons), sorted(set(s["_person"]) - case_persons)]
        else:
            strata = [sorted(set(s["_person"]))]
        for persons in strata:
            if persons:
                n = max(1, int(round(frac * len(persons))))
                keep.update(rng.choice(persons, n, replace=False))
    kept_ids = set(subj.loc[subj["_person"].isin(keep), id_col])
    out = df[df[id_col].isin(kept_ids)]
    if verbose:
        before = df.drop_duplicates(id_col).groupby("split")[id_col].size()
        after = out.drop_duplicates(id_col).groupby("split")[id_col].size()
        msg = ", ".join(f"{k}: {before[k]} -> {after.get(k, 0)}" for k in before.index)
        print(f"[debug] kept {frac:.0%} of the persons; subjects {msg}")
        if class_col is not None:
            print(out.drop_duplicates(id_col).groupby(["split", class_col]).size()
                     .rename("subjects").to_string())
    return out
