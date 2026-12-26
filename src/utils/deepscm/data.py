"""From the project's dataloaders to the batches of the SCM.

The images come from the same code as train_PD_model, PD_model_evaluation and seqxai:
build_pattern_sampler chooses the questionnaires and the number of chunks, prepare_loaders_PD (or
build_pd_dataset, for chosen ids) builds the views. This module adds two things:

    SubjectTable    age, tau, D and covariates of every (subject, questionnaire), from train_df
    BatchAdapter    SubjectBatch -> the dict described in model.py
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.utils.data_loading import build_pattern_sampler, load_grid_dict, prepare_exclusion_sets_PD, prepare_loaders_PD
from src.utils.data_loading import return_age_path, return_file_paths
from src.utils.data_loading.map_style_dataset.pd_indexed import build_pd_dataset, make_pd_collate
from src.utils.image_processing import get_mu_std, get_transforms
from src.utils.tabular_data_utils import preprocess_PD_csv
from src.utils.training_utils import get_input_modality, set_automatic_hyperparameters

N_Q = 13
PD_COL = "diag_park_final1_quest"
SHARDS = "worker*_shard-*.tar"


# ---- Parameters ----------------------------------------------------------------------------
def prepare_params(exp_params: dict) -> dict:
    """Fills the keys the project's loaders expect and checks those the SCM depends on."""
    p = dict(exp_params)
    p.update(problem="PD", grouped=False, pre_training=False, debug=False, use_grid=True, merge_shards=False,
             cross_sectional_train=False, selected_properties=[], balanced_data=False, balance_validation=False,
             manage_cases_selected_as_controls=None)      # later-PD controls are always left out, see late_cases
    p["data_modality"] = get_input_modality(p["data_modality_name"])
    if p["data_modality"] is None:
        raise ValueError(f"unknown data_modality_name: {p['data_modality_name']!r}")
    p["list_of_ids_paths"], p["data_folder"], p["grid_dict_path"] = return_file_paths("PD", False, False)
    p = set_automatic_hyperparameters(p)
    p["norm_mu"], p["norm_std"] = get_mu_std(p)
    for key in ("time_axis", "censor_time", "filter_modality"):
        if p.get(key) is None:
            raise ValueError(f"the SCM needs the pattern sampler: set {key} in the config")
    if p["time_axis"] != "case":
        raise ValueError("time_axis must be 'case': tau is read from case_dt_dateq*, the same clock")
    if p.get("custom_transform") is None:
        raise ValueError("set custom_transform: there is no pretrained backbone here to provide one")
    return p


# ---- Subjects ------------------------------------------------------------------------------
def late_cases(df: pd.DataFrame) -> set:
    """Controls who later got PD. Neither status is right for them: they are patients, but their
    tau counts from the diagnosis of the matched case, not from their own."""
    return set(df.loc[(df["case_control"] == 0) & (df[PD_COL] == 1), "unique_id"])


class SubjectTable:
    """Age, tau, D and covariates per subject, as arrays, looked up by unique_id and questionnaire slot.

    categories: {column: [values]} in the order of their codes 1, 2, ...; code 0 is "unknown" (missing, the
    file's code 9, or a value not seen in training). Fitted on the training split unless given.
    """
    MISSING = 9

    def __init__(self, df: pd.DataFrame, covariates: Sequence[str] = (), categories: Optional[Dict[str, list]] = None):
        df = df.drop_duplicates("unique_id").reset_index(drop=True)
        self.row = {u: i for i, u in enumerate(df["unique_id"])}

        def per_q(prefix):
            cols = [f"{prefix}{q}" for q in range(1, N_Q + 1)]
            if not set(cols) <= set(df.columns):
                return np.full((len(df), N_Q), np.nan, dtype=np.float32)
            return df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
        self.age, self.tau = per_q("age_q"), per_q("case_dt_dateq")
        self.D = (df["case_control"].to_numpy(np.float32) if "case_control" in df.columns
                  else np.zeros(len(df), dtype=np.float32))
        # q12 filled in by someone else: q12 and q13 are not the subject's own handwriting (same rule as
        # questionnaires_to_keep; the pattern sampler does not apply it)
        self.last_own_slot = np.full(len(df), N_Q - 1)
        if "rempli_seulq12" in df.columns:
            self.last_own_slot[pd.to_numeric(df["rempli_seulq12"], errors="coerce").eq(0).to_numpy()] = 10

        if categories is None:
            train = df[df["split"] == "train"]
            categories = {c: sorted(set(self._values(train, c).dropna())) for c in covariates}
        self.categories = categories
        codes = []
        for c, values in categories.items():
            code = {v: i + 1 for i, v in enumerate(values)}
            codes.append(self._values(df, c).map(code).fillna(0).to_numpy(np.int64) if c in df.columns
                         else np.zeros(len(df), dtype=np.int64))
        self.cat = np.stack(codes, axis=1) if codes else np.zeros((len(df), 0), dtype=np.int64)

    @classmethod
    def _values(cls, df, col):
        v = pd.to_numeric(df[col], errors="coerce")
        return v.where(v != cls.MISSING)

    @property
    def cardinalities(self) -> List[int]:
        return [len(v) + 1 for v in self.categories.values()]


class BatchAdapter:
    """SubjectBatch -> SCM batch: ink in [0, 1], one row per questionnaire, disease stage and covariates.
    Rows not written by the subject herself, or without any real view, are dropped."""

    def __init__(self, table: SubjectTable, params: dict):
        self.table = table
        self.mu = torch.as_tensor(params["norm_mu"], dtype=torch.float32).view(1, 1, -1, 1, 1)
        self.std = torch.as_tensor(params["norm_std"], dtype=torch.float32).view(1, 1, -1, 1, 1)
        self.ink_is_bright = bool(params["invert_color"])

    def _rows(self, b):
        """Table row and questionnaire slot of every form of the batch, and which forms to keep."""
        slot = b.slot_ids.numpy()
        rows = np.array([self.table.row[u] for u in b.subject_ids])[b.seq_ids.numpy()]
        return rows, slot, (slot <= self.table.last_own_slot[rows]) & b.view_mask.bool().any(dim=1).numpy()

    def __call__(self, b) -> Dict[str, torch.Tensor]:
        t = self.table
        rows, slot, keep = self._rows(b)
        x = (b.frames.float() * self.std + self.mu).mean(dim=2).clamp(0.0, 1.0)       # undo Normalize; one channel
        x = x if self.ink_is_bright else 1.0 - x
        mask = b.view_mask.bool()
        out = {"x": x * mask[:, :, None, None], "mod_mask": mask, "subject": b.seq_ids.long(), "wave": b.slot_ids.long(),
               "age": torch.from_numpy(t.age[rows, slot]), "tau": torch.from_numpy(t.tau[rows, slot]),
               "D": torch.from_numpy(t.D[rows]), "cat": torch.from_numpy(t.cat[rows])}
        return out if keep.all() else {k: v[torch.from_numpy(keep)] for k, v in out.items()}

    def ids(self, b) -> pd.DataFrame:
        """unique_id and questionnaire number (1..13) of the rows __call__ returns for this batch."""
        _, slot, keep = self._rows(b)
        ids = np.array(b.subject_ids, dtype=object)[b.seq_ids.numpy()]
        return pd.DataFrame({"unique_id": ids[keep], "q": slot[keep] + 1})


# ---- Loaders -------------------------------------------------------------------------------
class PDData:
    """The matched set, as the SCM needs it.

    loader("train", "controls")   controls without PD, on their own pattern            -> base model
    loader("train", "paired")     one case and one of its controls per pair and epoch,
                                  both on the control's pattern                         -> predictors, disease pathway
    loader("val" or "test")       every subject, all own questionnaires, deterministic  -> validation, counterfactuals
    """

    def __init__(self, params: dict, train_df: pd.DataFrame, covariates: Sequence[str] = (),
                 categories: Optional[Dict[str, list]] = None, num_workers: int = 8):
        self.params, self.df, self.num_workers = params, train_df, num_workers
        self.table = SubjectTable(train_df, covariates, categories)
        self.adapt = BatchAdapter(self.table, params)
        self.grid_dict = load_grid_dict(params)
        self.transform = get_transforms(params, None)
        self._late = late_cases(train_df)
        self._samplers = {}

    def _sampler(self, mode: str):
        """(sampler, chunk_lookup) for a case_pattern_matching mode; built once."""
        if mode not in self._samplers:
            pattern_sampler = build_pattern_sampler({**self.params, "case_pattern_matching": mode}, legacy=False)
            self._samplers[mode] = pattern_sampler
        return self._samplers[mode]

    def excluded(self, split: str, subjects: str = "all") -> set:
        train_set, val_set, _ = prepare_exclusion_sets_PD(self.params, verbose=False, class_col=self.params["class_col"],
                                                          test_set=split == "test")
        out = set(val_set if split == "val" else train_set) | self._late
        if subjects == "controls":
            out |= set(self.df.loc[self.df["case_control"] == 1, "unique_id"])
        return out

    def loader(self, split: str, subjects: str = "all", batch_size: Optional[int] = None):
        """Returns (loader, on_epoch); call on_epoch(epoch) before each pass (None: nothing to do)."""
        training = split == "train"
        if training and subjects not in ("controls", "paired"):
            raise ValueError("training loaders are 'controls' or 'paired'")
        pattern_sampler = self._sampler("paired_control" if subjects == "paired" else "random_controls")
        excluded, on_epoch = self.excluded(split, subjects), None
        if subjects == "paired":
            pattern_sampler[0].exclude_from_pairing(excluded)
            train_ids = set(self.df.loc[self.df["split"] == "train", "unique_id"]) - excluded
            print(f"[deepscm] {pattern_sampler[0].count_pairs(train_ids)} case-control pairs per epoch", flush=True)
            on_epoch = pattern_sampler[0].set_epoch
        elif training:
            pattern_sampler[0].set_epoch(0)              # controls always use their own pattern
        loader = _loader(self.params, os.path.join(self.params["data_folder"], split, SHARDS), excluded, self.df,
                         self.grid_dict, self.transform, pattern_sampler, self.num_workers, batch_size, training)
        return loader, on_epoch

    def subjects_loader(self, ids: Sequence[str], split: str, index_csv: str, batch_size: int = 1) -> DataLoader:
        """Chosen subjects by id, as seqxai reads them (random access through the shard offset index)."""
        ds = build_pd_dataset(index_csv, self.params["data_folder"], self.params, self.transform, self.grid_dict,
                              train_df=self.df, shard_prefix=f"{split}/", ids=list(ids),
                              pattern_sampler=self._sampler("random_controls"))
        return DataLoader(ds, batch_size=batch_size, collate_fn=make_pd_collate(self.params), num_workers=0)


def _loader(params, shards, excluded, df, grid_dict, transform, pattern_sampler, num_workers, batch_size, training):
    """One loader from prepare_loaders_PD: random views in training, deterministic ones otherwise."""
    params = {**params, "batch_size": batch_size or params["batch_size"]}
    loader, *_ = prepare_loaders_PD(num_workers, params["prefetch_factor"] if num_workers else None, params, excluded, set(),
                                    grid_dict, transform, SHARD_PATTERN_train=shards, SHARD_PATTERN_val=shards, train_df=df,
                                    one_only=True, persistent_workers=num_workers > 0, partial_batch=not training,
                                    force_val=not training, pattern_sampler=pattern_sampler)
    return loader


# ---- Unmatched women (optional warm-up of the base model) ----------------------------------
def unmatched_loader(params: dict, matched: PDData, batch_size: Optional[int] = None, all_info_path: Optional[str] = None):
    """(loader, None, adapter) over the unmatched women of the pre-training shards.

    There is no case to match, so no pattern sampler: every available questionnaire is used, as in
    pretraining.py. Their ages come from the same age file as the matched women (it covers both);
    their covariates are 'unknown'. Left out: women also in the matched set, women with PD in
    all_info_path, and women whose q11 or q12 was filled in by someone else.
    """
    p = dict(params)
    p["list_of_ids_paths"], p["data_folder"], p["grid_dict_path"] = return_file_paths("unsupervised_pretraining", False, False)
    p.update(censor_time="all", filter_missing="all", class_col="no_label")
    df = pd.read_parquet(p["list_of_ids_paths"])
    df["unique_id"] = df["unique_id"].astype(str)
    df["fake_label"] = 0                                  # these shards hold no label: the loader would skip them

    matched_ids = {u.split("_")[0] for u in matched.df["unique_id"]}
    drop = df["unique_id"].isin(matched_ids)
    print(f"[deepscm] unmatched women: {len(df)}; {int(drop.sum())} also in the matched set", flush=True)
    for col in ("rempli_seulq11", "rempli_seulq12"):
        if col in df.columns:
            drop |= pd.to_numeric(df[col], errors="coerce").eq(0)
    if all_info_path:
        info = pd.read_csv(all_info_path, encoding="latin-1", usecols=["ident_projet", PD_COL], dtype={"ident_projet": str})
        drop |= df["unique_id"].isin(info.loc[pd.to_numeric(info[PD_COL], errors="coerce").eq(1), "ident_projet"])
    print(f"[deepscm] {int(drop.sum())} left out in total, {int((~drop).sum())} used", flush=True)

    age = pd.read_parquet(return_age_path(matched.params["list_of_ids_paths"]))
    age_cols = [f"age_q{q}" for q in range(1, N_Q + 1)]
    age = age[["ident_projet"] + age_cols].drop_duplicates("ident_projet").rename(columns={"ident_projet": "unique_id"})
    age["unique_id"] = age["unique_id"].astype(str)
    df = df.drop(columns=age_cols, errors="ignore").merge(age, on="unique_id", how="left")
    share = df[age_cols].notna().any(axis=1).mean()
    if share < 0.5:
        raise ValueError(f"the age file covers only {share:.0%} of the unmatched women: the base model would not learn "
                         "ageing from them. Use a complete age file, or set warmup_steps: 0")

    train_set, *_ = prepare_exclusion_sets_PD(p, verbose=False, class_col=p["class_col"])
    excluded = set(train_set) | set(df.loc[drop.to_numpy(), "unique_id"])
    loader = _loader(p, os.path.join(p["data_folder"], "train", SHARDS), excluded, df, load_grid_dict(p), matched.transform,
                     None, matched.num_workers, batch_size, True)
    return loader, None, BatchAdapter(SubjectTable(df, categories=matched.table.categories), p)


def load_matched_df(params: dict) -> pd.DataFrame:
    """The matched table with the project's corrected case_dt, age and risk columns."""
    path = params["list_of_ids_paths"]
    df, *_ = preprocess_PD_csv(pd.read_parquet(path), [], split_col="split", train_df_path=path)
    return df
