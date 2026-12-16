"""Predictions of the final model, saved like src/scripts/PD_model_evaluation.py.

    <run folder>/exp_params.pkl                                   (post_hoc_analysis)
    <run folder>/evaluation_on_<split>/predictions_metadata.pkl
    <run folder>/evaluation_on_<split>/<group>/predictions.csv           one row per subject
    <run folder>/evaluation_on_<split>/<group>/per_step_predictions.csv  one row per
                                                                  (subject, slot)

predictions.csv: unique_id, true_label, predicted_label, probability_0, probability_1
(all of the subject's data).

per_step_predictions.csv: unique_id, slot, true_label, predicted_label,
probability_0, probability_1, has_modality_data, with slot = questionnaire - 1 and
one row for every questionnaire where the subject has data:
    mode "cumulative": the prediction uses the questionnaires up to and including
                       that one, as a model deployed at that time would
    mode "step":       only that questionnaire
The final model is applied unchanged; rows are aggregated to subjects as in training.
"""
import os
import pickle
from typing import Optional

import numpy as np
import pandas as pd

from .aggregation import aggregate_to_subject
from .pipeline import predict_positive_proba
from .rows import build_rows, originals

GROUP = "all"
PRED_COLS = ["unique_id", "true_label", "predicted_label", "probability_0", "probability_1"]


def _split_df(final, df, split):
    out = df[df["split"] == split]
    if out.empty:
        raise ValueError(f"no rows in split {split!r}")
    return originals(out, final.copy_col)


def _predict(final, df_part):
    d, agg = final.config["data"], final.config["aggregation"]
    rows = build_rows(df_part, final.layout, d["row_level"], d["combine"], d["add_context"],
                      class_col=final.class_col, id_col=final.id_col, copy_col=final.copy_col)
    p = predict_positive_proba(final.pipeline, rows.X)
    fallback = float(final.rows_train.subjects["y"].mean())
    fr = aggregate_to_subject(rows.uid, p, rows.subjects, agg["method"],
                              agg["threshold"] if agg["threshold"] is not None else 0.5,
                              fallback=fallback)
    return fr, rows, p


def predict_split(final, df: pd.DataFrame, split: str) -> pd.DataFrame:
    """Subject-level predictions of the final model on any split."""
    if split == final.eval_split:
        return final.results_df.copy()
    fr, _, _ = _predict(final, _split_df(final, df, split))
    return fr


def _present(df_part, id_col):
    """(subject, q) pairs with at least one non-missing block."""
    has = np.fromiter((isinstance(r, np.ndarray) and not np.isnan(r).all()
                       for r in df_part["rep"]), dtype=bool, count=len(df_part))
    return df_part.loc[has, [id_col, "q"]].drop_duplicates()


def per_step_predictions(final, df: pd.DataFrame, split: str,
                         mode: str = "cumulative", verbose: bool = True) -> pd.DataFrame:
    """One prediction per (subject, questionnaire with data); see the module docstring."""
    if mode not in ("cumulative", "step"):
        raise ValueError("mode must be 'cumulative' or 'step'")
    part = _split_df(final, df, split)
    id_col = final.id_col
    present = _present(part, id_col)
    frames = []
    for q in final.layout.qs:
        uids = present.loc[present["q"] == q, id_col].unique()
        if len(uids) == 0:
            continue
        sel = part[part[id_col].isin(uids)]
        sel = sel[sel["q"] <= q] if mode == "cumulative" else sel[sel["q"] == q]
        fr, _, _ = _predict(final, sel)
        fr = fr[fr["unique_id"].isin(set(uids))]
        frames.append(fr.assign(slot=int(q) - 1))
    if not frames:
        raise ValueError(f"no questionnaire with data in split {split!r}")
    out = pd.concat(frames, ignore_index=True)
    out["has_modality_data"] = True
    out = (out[["unique_id", "slot", "true_label", "predicted_label", "probability_0",
                "probability_1", "has_modality_data"]]
           .sort_values(["unique_id", "slot"]).reset_index(drop=True))
    if verbose:
        print(f"[predictions] {split}: {len(out)} per-step rows ({mode}) for "
              f"{out['unique_id'].nunique()} subjects, slots {sorted(int(v) for v in out['slot'].unique())}")
    return out


def save_evaluation(run_dir: str, split: str, predictions: pd.DataFrame,
                    per_step: Optional[pd.DataFrame], metadata: dict, group: str = GROUP) -> str:
    """Write the files of one split in the PD_model_evaluation layout -> group folder."""
    eval_dir = os.path.join(run_dir, f"evaluation_on_{split}")
    gdir = os.path.join(eval_dir, group)
    os.makedirs(gdir, exist_ok=True)
    predictions[PRED_COLS].to_csv(os.path.join(gdir, "predictions.csv"), index=False)
    if per_step is not None:
        per_step.to_csv(os.path.join(gdir, "per_step_predictions.csv"), index=False)
    with open(os.path.join(eval_dir, "predictions_metadata.pkl"), "wb") as f:
        pickle.dump(metadata, f)
    return gdir


def save_exp_params(run_dir: str, params: dict, group: str = GROUP):
    """exp_params.pkl in the run folder; data_modality lets post_hoc_analysis find the
    group subfolder ("all_combinations")."""
    exp = dict(params)
    exp.setdefault("data_modality", [group])
    with open(os.path.join(run_dir, "exp_params.pkl"), "wb") as f:
        pickle.dump(exp, f)
