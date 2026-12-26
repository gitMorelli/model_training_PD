"""Covariates of the DL models (selected_properties) as extra columns of the design matrix.

Same names, files and one-hot categories as train_PD_model.py (preprocess_PD_csv). The numeric ones stay in
their units: the pipeline scales them on the training rows of each fold, with the features.

    one value per subject        etudegp, profq2, lateralite (one-hot), relative_age
    one value per questionnaire  age_q*, case_dt_dateq*

Columns, always the last ones of the matrix:
    "cov|etudegp=2.0"   one per category
    "cov|relative_age"
    "cov|age_q*"        questionnaire and modality level: the value at the questionnaire of the row
                        subject level, combine mod / mean: mean over the questionnaires of the row
    "cov|age_q*=q3"     subject level, combine concat: one per questionnaire
A per-questionnaire value is NaN where the row has no data at that questionnaire, so a pattern copy or a time
window hides it like the features. Feature selection never drops covariates, and PCA leaves them out.
"""
import hashlib
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

COVARIATE_PREFIX = "cov|"
# the outcome (diag_park_final1_quest) and the times to diagnosis or censoring are not inputs
COVARIATES = ("etudegp", "profq2", "lateralite", "relative_age", "age_q*", "case_dt_dateq*")
N_QUESTIONNAIRES = 13


@dataclass
class Covariates:
    subject: pd.DataFrame                       # index = subject_id, one column per value
    steps: dict = field(default_factory=dict)   # name -> DataFrame, index = subject_id, columns = questionnaire

    def matrix(self, uids, qs, present, combine, row_s, q_pos=None):
        """(values, column names) for the rows row_s of the instances uids.

        present: (instances, questionnaires) whether the instance has data; q_pos: position in qs of the
        questionnaire of every row, None at the subject level."""
        missing = [u for u in pd.unique(uids) if u not in self.subject.index]
        if missing:
            raise KeyError(f"{len(missing)} subjects have no covariates, e.g. {missing[:5]}")
        blocks = [self.subject.loc[uids].to_numpy(dtype=float)[row_s]]
        names = [f"{COVARIATE_PREFIX}{c}" for c in self.subject.columns]
        for name, table in self.steps.items():
            v = np.where(present, table.loc[uids, list(qs)].to_numpy(dtype=float), np.nan)
            if q_pos is not None:
                blocks.append(v[row_s, q_pos][:, None])
                names.append(f"{COVARIATE_PREFIX}{name}")
            elif combine == "concat":
                blocks.append(v[row_s])
                names += [f"{COVARIATE_PREFIX}{name}=q{q}" for q in qs]
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)      # nobody present
                    blocks.append(np.nanmean(v, axis=1)[row_s][:, None])
                names.append(f"{COVARIATE_PREFIX}{name}")
        return np.concatenate(blocks, axis=1), np.asarray(names, dtype=object)

    def fingerprint(self) -> str:
        """Names and values, for the check of a resumed search."""
        h = hashlib.sha1()
        for name, table in [("", self.subject), *self.steps.items()]:
            table = table.sort_index()
            h.update(repr((name, [str(c) for c in table.columns], [str(i) for i in table.index])).encode())
            h.update(table.to_numpy(dtype=np.float64).tobytes())
        return h.hexdigest()


def covariate_of(column: str) -> str:
    """"cov|etudegp=2.0" -> "cov|etudegp": all the columns of one covariate."""
    return str(column).split("=", 1)[0]


def n_covariate_columns(names) -> int:
    return sum(str(n).startswith(COVARIATE_PREFIX) for n in (names if names is not None else ()))


def load_covariates(params, verbose=True):
    """Covariates of params["selected_properties"], or None when it is empty."""
    selected = list(dict.fromkeys(params.get("selected_properties") or []))
    if not selected:
        return None
    from src.utils.tabular_data_utils import preprocess_PD_csv
    path = params["list_of_ids_paths"]
    reference = pd.read_parquet(path).drop_duplicates("unique_id")
    df, _, _, categories = preprocess_PD_csv(reference, selected, split_col="split", train_df_path=path)
    df = df.set_index("unique_id")

    subject, steps = {}, {}
    for name in selected:
        one_hot = [c for c in categories if c.rsplit("_", 1)[0] == f"_{name}"]
        if one_hot:
            subject.update({f"{name}={categories[c]}": df[c] for c in one_hot})
        elif "*" in name:
            qs = range(1, N_QUESTIONNAIRES + 1)
            steps[name] = df[[name.replace("*", str(q)) for q in qs]].set_axis(list(qs), axis=1).astype(float)
        else:
            subject[name] = df[name].astype(float)
    out = Covariates(pd.DataFrame(subject, index=df.index), steps)
    if verbose:
        print(f"[covariates] per subject: {list(out.subject.columns) or 'none'} | per questionnaire: "
              f"{list(steps) or 'none'}")
        empty = out.subject.columns[out.subject.isna().any()].tolist() + [n for n, t in steps.items() if t.isna().any(axis=None)]
        if empty:
            print(f"[covariates] with missing values, imputed like the features: {empty}")
    return out
