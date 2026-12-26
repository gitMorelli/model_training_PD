"""Grouped k-fold search over row level, feature combination, preprocessing,
model hyperparameters and subject-level aggregation.

The model family is fixed; everything else can take several values. All
configurations are scored with subject-level PR-AUC on the same person-grouped
folds of the training split. The best one is then refitted on the whole training
split and tested once on the validation split (``fit_and_evaluate``).

Search space
------------
A dict with one entry per section. Inside a section every key maps to a list of
values (a scalar is treated as a one-element list); a section can also be a list
of such dicts, like sklearn's ParameterGrid, to express conditional grids.

    search_space = {
        "model_params": {"max_depth": [3, 5], "learning_rate": [0.05, 0.1]},
        "data": {"row_level": ["subject", "questionnaire", "modality"],
                 "combine": ["concat", "mod", "mean"],
                 "add_context": [False, True]},
        "preprocessing": [
            {"impute": [None], "use_pca": [False]},
            {"impute": ["mean", "median"], "use_pca": [False, True], "n_components": [20, 50]},
        ],
        "training": {"row_weighting": ["none", "subject"]},
        "aggregation": {"method": ["mean", "majority"], "threshold": [0.5]},
    }

Combinations that do not apply are collapsed rather than run twice (for
example aggregation and row weighting at the subject level, n_components
without PCA, "mod" at the questionnaire level). Invalid ones (PCA without an
imputer) are skipped and listed.

Different aggregation methods reuse the same fitted fold models, so adding
aggregation options costs almost nothing.

Training options
----------------
row_weighting  "none"    every row counts once, so subjects with more
                         questionnaires (or more augmented copies) weigh more
               "subject" each row gets weight 1 / (rows of its subject), so
                         every subject counts the same

Augmented copies
----------------
The long df may carry a copy column (default "copy"; 0 = original missing
pattern, 1..k = the same subject with other steps missing). Copies keep the
subject_id of their subject, so they follow it into the same fold.
  * subject level: every copy is a training row; held-out folds and the eval
    split are scored on the originals only, one row per subject.
    row_weighting "subject" gives each copy 1 / (copies of its subject), so
    copies act as augmentation without oversampling the subjects that have them;
    "none" also oversamples them (adjust scale_pos_weight / class_weight).
    training.train_on = "copies" trains the model on the copies only (copy 0 is
    then used only to score held-out folds and val; a subject without copies is
    trained on its copy 0). "all" trains on copy 0 and the copies.
    preprocessing.fit_preprocessing_on = "original" fits the NaN-column filter,
    imputer, scaler and PCA on the originals only, so the extra missingness of the
    copies does not drop columns or shift the imputed values.
  * questionnaire / modality level: copies only repeat blocks of the original,
    so only the original is used and the copy options collapse.
check_copies() runs at the start of the search and warns when copies widen the
case-control gap in missingness (a label shortcut the original-only held-out
scores cannot reveal).
"""
import copy
import itertools
from contextlib import ExitStack
import json
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

try:                                     # joblib >= 1.3
    from joblib import parallel_config as _parallel_config
except ImportError:                      # older joblib
    from joblib import parallel_backend as _parallel_config

from .aggregation import AGG_METHODS, aggregate_to_subject
from .pipeline import (DEFAULT_FILL_VALUE, MODEL_STEP, build_pipeline,
                       predict_positive_proba,
                       preprocessing_is_valid)
from .rows import (COPY_COL, RowLayout, RowSet, build_rows, canonical_combine, check_copies,
                   copy_numbers, originals, subject_table)
from .checkpoint import SearchCheckpoint, config_hash, data_fingerprint
from .selection import check_data_driven, data_driven_active
from .splits import check_person_overlap, make_subject_folds

SECTIONS = ("data", "preprocessing", "model_params", "training", "aggregation")
DEFAULTS = {
    "data": {"row_level": "subject", "combine": "concat", "add_context": False},
    "preprocessing": {"fit_preprocessing_on": "all", "max_nan_frac": None, "impute": None,
                      "scale": True,
                      "use_pca": False, "n_components": 50, "knn_neighbors": 5,
                      "fill_value": None, "add_indicator": False},
    "model_params": {},
    "training": {"row_weighting": "none", "train_on": "all"},
    "aggregation": {"method": "mean", "threshold": 0.5},
}


# ----------------------------------------------------------------------------
# Search-space expansion
def _as_lists(d: dict) -> dict:
    return {k: (list(v) if isinstance(v, (list, tuple)) else [v]) for k, v in d.items()}


def _section_grid(spec, defaults: dict) -> list:
    if spec is None:
        spec = {}
    specs = spec if isinstance(spec, list) else [spec]
    out = []
    for s in specs:
        merged = {**_as_lists(defaults), **_as_lists(s)}
        out.extend(ParameterGrid(merged) if merged else [{}])
    return out


def canonicalize(config: dict, has_copies: bool = False) -> dict:
    """Collapse settings that have no effect, so equivalent configs compare equal.

    has_copies: whether the training data contains augmented copies; without
    them (or below the subject level) the copy-related options do nothing.
    """
    c = copy.deepcopy(config)
    d, p, t, a = c["data"], c["preprocessing"], c["training"], c["aggregation"]

    d["combine"] = canonical_combine(d["row_level"], d.get("combine"))
    d["add_context"] = bool(d.get("add_context")) and d["row_level"] != "subject"

    if not p.get("use_pca"):
        p["use_pca"] = False
        p["n_components"] = None
    if p.get("impute") != "knn":
        p["knn_neighbors"] = None
    if p.get("impute") == "constant":
        if p.get("fill_value") is None:
            p["fill_value"] = DEFAULT_FILL_VALUE
    else:
        p["fill_value"] = None
    if p.get("impute") is None:
        p["add_indicator"] = False      # no imputer, no indicator: collapse instead of failing
    p["add_indicator"] = bool(p.get("add_indicator", False))

    copies_used = has_copies and d["row_level"] == "subject"
    if p.get("fit_preprocessing_on", "all") not in ("all", "original"):
        raise ValueError("fit_preprocessing_on must be 'all' or 'original'")
    if t.get("train_on", "all") not in ("all", "copies"):
        raise ValueError(f"train_on must be 'all' or 'copies', got {t.get('train_on')!r}")
    if not copies_used:
        p["fit_preprocessing_on"] = "all"
        t["train_on"] = "all"

    if d["row_level"] == "subject":
        if not copies_used:
            t["row_weighting"] = "none"
        a["method"], a["threshold"] = "none", None
    else:
        if a["method"] == "none":
            a["method"] = "mean"
        if a["method"] not in AGG_METHODS:
            raise ValueError(f"unknown aggregation {a['method']!r}")
        if a["method"] != "majority":
            a["threshold"] = None
    if t.get("row_weighting") not in ("none", "subject"):
        raise ValueError(f"row_weighting must be 'none' or 'subject', got {t.get('row_weighting')!r}")
    return c


def config_key(config: dict, sections=SECTIONS) -> str:
    return json.dumps({s: config[s] for s in sections}, sort_keys=True, default=str)


def expand_search_space(space: dict, verbose: bool = True, has_copies: bool = False):
    """Return (configs, skipped) where skipped is a list of (config, reason)."""
    unknown = set(space) - set(SECTIONS) - {"model"}
    if unknown:
        raise KeyError(f"unknown search-space sections {sorted(unknown)}; use {SECTIONS}")

    grids = [_section_grid(space.get(s), DEFAULTS[s]) for s in SECTIONS]
    configs, skipped, seen = [], [], set()
    n_raw = 0
    for combo in itertools.product(*grids):
        n_raw += 1
        cfg = canonicalize({s: dict(v) for s, v in zip(SECTIONS, combo)}, has_copies)
        reason = preprocessing_is_valid(cfg["preprocessing"])
        if reason:
            skipped.append((cfg, reason))
            continue
        key = config_key(cfg)
        if key in seen:
            continue
        seen.add(key)
        configs.append(cfg)

    if verbose:
        n_fits = len({config_key(c, SECTIONS[:-1]) for c in configs})
        print(f"[search] {n_raw} raw combinations -> {len(configs)} distinct configs "
              f"({n_fits} distinct model fits per fold, {len(skipped)} skipped as invalid)")
        for reason in sorted({r for _, r in skipped}):
            print(f"         skipped: {reason}")
    return configs, skipped


def pick_configs(configs: list, n: int, seed: int = 0) -> list:
    """A random subset of n configs that first covers as many data settings
    (row level / combine / context) as possible, then fills up at random.
    For quick test runs; keeps the original order."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(configs))
    chosen, seen = [], set()
    for i in order:                      # one config per data setting first
        k = config_key(configs[i], ("data",))
        if k not in seen and len(chosen) < n:
            seen.add(k)
            chosen.append(i)
    for i in order:                      # then fill
        if len(chosen) >= n:
            break
        if i not in chosen:
            chosen.append(i)
    return [configs[i] for i in sorted(chosen)]


def flatten_config(config: dict) -> dict:
    return {f"{s}.{k}": v for s in SECTIONS for k, v in config[s].items()}


def describe(config: dict) -> str:
    d, p, a = config["data"], config["preprocessing"], config["aggregation"]
    parts = [f"{d['row_level']}/{d['combine']}" + ("+ctx" if d["add_context"] else ""),
             f"nan<={p['max_nan_frac']}",
             f"imp={p['impute']}" + (f"({p['fill_value']:g})" if p.get("fill_value") is not None
                                     else "") + ("+ind" if p.get("add_indicator") else ""),
             f"pca={p['n_components']}" if p["use_pca"] else "no-pca",
             f"w={config['training']['row_weighting']}",
             f"train_on={config['training']['train_on']}",
             f"prep-fit={p['fit_preprocessing_on']}",
             f"agg={a['method']}" + (f"@{a['threshold']}" if a["threshold"] is not None else ""),
             json.dumps(config["model_params"], sort_keys=True)]
    return " | ".join(parts)


# ----------------------------------------------------------------------------
# Fitting helpers
def _subject_weights(uid: np.ndarray) -> np.ndarray:
    _, inv, counts = np.unique(uid, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv]
    return w * (len(w) / w.sum())


def fit_pipeline(rows_X, rows_y, rows_uid, model: str, config: dict, seed: int,
                 model_factory: Optional[Callable] = None, model_n_jobs: Optional[int] = None,
                 is_original: Optional[np.ndarray] = None,
                 copy_rows: Optional[np.ndarray] = None,
                 feature_names=None, feature_selection: Optional[dict] = None):
    """Fit the pipeline on the rows of the training subjects.

    training.train_on = "all"    : the model sees every row (originals and copies)
                        "copies" : the model sees `copy_rows` only (the copies, plus
                                   the original of subjects without copies)
    preprocessing.fit_preprocessing_on = "original": NaN filter / imputer / scaler /
    PCA are fitted on the original rows of the same subjects, otherwise on the
    model's rows. The data-driven feature selection (feature_selection) is the
    first of those steps.
    """
    pipe = build_pipeline(model, config["model_params"], config["preprocessing"], seed=seed,
                          model_factory=model_factory, model_n_jobs=model_n_jobs,
                          feature_names=feature_names, feature_selection=feature_selection)
    n = len(rows_y)
    model_mask = np.ones(n, dtype=bool)
    if config["training"].get("train_on", "all") == "copies" and copy_rows is not None:
        model_mask = np.asarray(copy_rows, dtype=bool)
    prep_mask = model_mask
    if (config["preprocessing"].get("fit_preprocessing_on", "all") == "original"
            and is_original is not None):
        prep_mask = np.asarray(is_original, dtype=bool)
    if not model_mask.any():
        raise ValueError("no training rows left for the model")
    if not prep_mask.any():
        raise ValueError("fit_preprocessing_on='original' but no original rows to fit on")

    Xm, ym = rows_X[model_mask], rows_y[model_mask]
    model_kw = {}
    if config["training"]["row_weighting"] == "subject":
        model_kw["sample_weight"] = _subject_weights(rows_uid[model_mask])

    if np.array_equal(prep_mask, model_mask) or len(pipe.steps) == 1:
        pipe.fit(Xm, ym, **{f"{MODEL_STEP}__{k}": v for k, v in model_kw.items()})
        return pipe

    # Preprocessing and model fitted on different rows. The sub-pipeline shares the
    # step objects with `pipe`, so `pipe` ends up fully fitted.
    pre = Pipeline(pipe.steps[:-1])
    pre.fit(rows_X[prep_mask], rows_y[prep_mask])
    pipe.steps[-1][1].fit(pre.transform(Xm), ym, **model_kw)
    return pipe


def _fit_predict_fold(X, y, uid, is_orig, copy_rows, tr_idx, eval_X, te_idx, model, config, seed,
                      model_factory, model_n_jobs, names=None, feature_selection=None):
    """-> (held-out probabilities, seconds, error, number of selected properties)."""
    t0 = time.time()
    try:
        if len(np.unique(y[tr_idx])) < 2:
            raise ValueError("training fold has a single class")
        pipe = fit_pipeline(X[tr_idx], y[tr_idx], uid[tr_idx], model, config, seed,
                            model_factory, model_n_jobs, is_original=is_orig[tr_idx],
                            copy_rows=copy_rows[tr_idx], feature_names=names,
                            feature_selection=feature_selection)
        p = predict_positive_proba(pipe, eval_X[te_idx]) if len(te_idx) else np.empty(0)
        sel = pipe.named_steps.get("select")
        ns = None if sel is None else (sel.n_selected_, sel.n_selected_properties_)
        return p, time.time() - t0, None, ns
    except Exception as e:  # recorded, the search goes on
        return None, time.time() - t0, f"{type(e).__name__}: {e}", None


def _safe_metric(fn, y, s):
    return fn(y, s) if len(np.unique(y)) == 2 else np.nan


def _score_config(cfg, i, fk, splits, fold_out, eval_rows, fold_subjects):
    """Subject-level scores of one config from its fold predictions -> (record, oof)."""
    agg = cfg["aggregation"]
    pr, roc, frames, errors, secs, n_sel = [], [], [], [], 0.0, []
    for s, (r, k, tr, te) in enumerate(splits):
        p, dt, err, ns = fold_out[(fk, s)]
        if ns is not None:
            n_sel.append(ns)
        secs += dt
        if err is not None:
            errors.append(err)
            continue
        te_subj, fallback = fold_subjects[(r, k)]
        fr = aggregate_to_subject(eval_rows.uid[te], p, te_subj, agg["method"],
                                  agg["threshold"] if agg["threshold"] is not None else 0.5,
                                  fallback=fallback)
        fr["repeat"], fr["fold"] = r, k
        frames.append(fr)
        pr.append(_safe_metric(average_precision_score, fr.true_label, fr.probability_1))
        roc.append(_safe_metric(roc_auc_score, fr.true_label, fr.probability_1))

    rec = {"config_id": i, **flatten_config(cfg),
           "n_failed_folds": len(errors),
           "error": errors[0] if errors else None,
           "fit_seconds": round(secs, 2),
           "selected_units_mean": float(np.mean([u for u, _ in n_sel])) if n_sel else None,
           "selected_properties_mean": float(np.mean([q for _, q in n_sel])) if n_sel else None}
    oof = None
    if errors:
        rec.update(mean_pr_auc=np.nan, std_pr_auc=np.nan, pooled_pr_auc=np.nan,
                   mean_roc_auc=np.nan, std_roc_auc=np.nan)
    else:
        oof = pd.concat(frames, ignore_index=True)
        pooled = [_safe_metric(average_precision_score, o.true_label, o.probability_1)
                  for _, o in oof.groupby("repeat")]
        rec.update(mean_pr_auc=float(np.nanmean(pr)), std_pr_auc=float(np.nanstd(pr)),
                   pooled_pr_auc=float(np.nanmean(pooled)),
                   mean_roc_auc=float(np.nanmean(roc)), std_roc_auc=float(np.nanstd(roc)),
                   pr_auc_per_fold=json.dumps([round(float(x), 4) for x in pr]),
                   subjects_without_rows=int((oof["n_rows"] == 0).sum()))
    rec["config_json"] = json.dumps(cfg, sort_keys=True, default=str)
    return rec, oof


# ----------------------------------------------------------------------------
# Results containers
@dataclass
class CVSearchResult:
    results: pd.DataFrame           # one row per config, sorted by rank
    configs: list                   # canonical configs, indexed by results.config_id
    best_config: dict
    best_oof: pd.DataFrame          # subject-level OOF predictions of the best config
    folds: pd.DataFrame
    layout: RowLayout
    skipped: list = field(default_factory=list)
    select_by: str = "mean_pr_auc"


@dataclass
class FinalResult:
    results_df: pd.DataFrame        # subject-level predictions on the eval split
    row_results_df: pd.DataFrame    # row-level predictions on the eval split
    pipeline: object
    rows_train: RowSet
    rows_eval: RowSet
    config: dict
    metrics: dict
    layout: Optional[RowLayout] = None
    selection_report: Optional[pd.DataFrame] = None   # data-driven feature selection
    eval_split: str = "val"
    copy_col: Optional[str] = COPY_COL
    id_col: str = "subject_id"
    class_col: Optional[str] = None


# ----------------------------------------------------------------------------
# Cross-validated search
def cross_validate_search(
    df: pd.DataFrame,
    *,
    model: str,
    search_space: dict,
    class_col: str,
    prop_names=None,
    layout: Optional[RowLayout] = None,
    fold_eval_df: Optional[pd.DataFrame] = None,
    n_splits: int = 5,
    n_repeats: int = 1,
    seed: int = 42,
    person_id_fn=None,
    select_by: str = "mean_pr_auc",
    n_jobs: int = 1,
    model_n_jobs: Optional[int] = None,
    model_factory: Optional[Callable] = None,
    id_col: str = "subject_id",
    train_split: str = "train",
    eval_split: Optional[str] = "val",
    copy_col: Optional[str] = COPY_COL,
    max_configs: Optional[int] = None,
    feature_selection: Optional[dict] = None,
    checkpoint_dir: Optional[str] = None,
    fits_per_batch: Optional[int] = None,
    dtype=None,
    verbose: bool = True,
) -> CVSearchResult:
    """K-fold search on the training split, grouped by person and scored by
    subject-level PR-AUC.

    max_configs : run only this many configs (pick_configs: every data setting
                  first, then random), for quick test runs
    checkpoint_dir : folder for the checkpoint files (see checkpoint.py). Finished
                  configurations are saved as they complete; if the folder already
                  holds a checkpoint of the same settings and data, they are not run
                  again (resume).
    fits_per_batch : with a checkpoint, fits run in batches of about this many
                  (default 4 x workers) and each batch is saved when it finishes, so
                  an interruption loses at most one batch. Without a checkpoint all
                  fits of a data setting run in one batch.

    df          : long dataframe (subject_id, q, modality, rep, split, class_col)
    fold_eval_df: optional separate original observations from train for held-out
                  folds. Person groups are shared across both observation windows.
    select_by   : "mean_pr_auc" (mean of per-fold PR-AUC) or "pooled_pr_auc"
                  (PR-AUC of the pooled out-of-fold predictions, averaged over repeats)
    n_jobs      : parallel (config, fold) fits. With n_jobs != 1 and model_n_jobs
                  None, models that have an n_jobs parameter are set to 1 thread
                  to avoid oversubscription.
    """
    if select_by not in ("mean_pr_auc", "pooled_pr_auc"):
        raise ValueError("select_by must be 'mean_pr_auc' or 'pooled_pr_auc'")
    check_data_driven(feature_selection)
    if verbose and data_driven_active(feature_selection):
        print(f"[search] data-driven feature selection in every fold: {feature_selection}")
    if model_n_jobs is None and n_jobs != 1:
        model_n_jobs = 1

    train_df = df[df["split"] == train_split]
    fold_eval = (None if fold_eval_df is None else
                 originals(fold_eval_df[fold_eval_df["split"] == train_split], copy_col))
    if fold_eval is not None and fold_eval[class_col].nunique() < 2:
        raise ValueError("the CV validation window must contain both classes")
    has_copies = bool((copy_numbers(train_df, copy_col) != 0).any())
    if has_copies:
        check_copies(train_df, class_col, copy_col, id_col, verbose=verbose)
    if layout is None:
        layout = RowLayout.from_df(train_df, prop_names)
    subj_train = subject_table(train_df, class_col, id_col)
    subj_eval = (subj_train if fold_eval is None else
                 subject_table(fold_eval, class_col, id_col))
    fold_population = (subj_train if fold_eval is None else
                       pd.concat([subj_train, subj_eval]).drop_duplicates("uid"))
    if eval_split is not None and (df["split"] == eval_split).any():
        check_person_overlap(fold_population["uid"],
                             df.loc[df["split"] == eval_split, id_col].unique(), person_id_fn)
    folds = make_subject_folds(fold_population, n_splits, n_repeats, seed, person_id_fn, verbose)

    ckpt, done = None, {}
    if checkpoint_dir is not None:
        ckpt = SearchCheckpoint(checkpoint_dir, verbose)
        meta = {"model": model, "n_splits": n_splits, "n_repeats": n_repeats, "seed": seed,
                "class_col": class_col, "id_col": id_col, "train_split": train_split,
                "copy_col": copy_col,
                "person_id_fn": person_id_fn if isinstance(person_id_fn, (str, type(None)))
                else getattr(person_id_fn, "__name__", "callable"),
                "prop_names": None if prop_names is None else [str(p) for p in prop_names],
                "feature_selection": feature_selection or None,
                "data_fingerprint": data_fingerprint(train_df, id_col, copy_col, class_col)}
        if fold_eval is not None:
            meta["fold_eval_fingerprint"] = data_fingerprint(fold_eval, id_col, copy_col, class_col)
            meta["layout"] = {"qs": list(layout.qs), "modalities": list(layout.modalities)}
        if layout.covariates is not None:
            meta["covariates"] = layout.covariates.fingerprint()
        resumed = ckpt.check_or_write_meta(meta)
        ckpt.check_or_write_folds(folds)
        if resumed:
            done = ckpt.load_records()
    fold_of = {r: dict(zip(folds["uid"], folds[f"fold_r{r}"])) for r in range(n_repeats)}
    prevalence = float(subj_train["y"].mean())
    # Per (repeat, fold): the test subjects and the training prevalence (fallback score).
    fold_subjects = {}
    for r in range(n_repeats):
        train_fold = subj_train["uid"].map(fold_of[r])
        eval_fold = subj_eval["uid"].map(fold_of[r])
        for k in range(n_splits):
            fold_subjects[(r, k)] = (subj_eval[eval_fold == k].reset_index(drop=True),
                                     float(subj_train.loc[train_fold != k, "y"].mean()))
    if verbose:
        print(f"[search] subject prevalence on train = {prevalence:.3f} "
              f"(PR-AUC of a random scorer)")

    configs, skipped = expand_search_space(search_space, verbose, has_copies)
    if not configs:
        raise ValueError("the search space expands to no valid configuration")
    if max_configs is not None and len(configs) > max_configs:
        n_all = len(configs)
        configs = pick_configs(configs, max_configs, seed)
        if verbose:
            n_groups = len({config_key(c, ("data",)) for c in configs})
            print(f"[search] max_configs={max_configs}: running {len(configs)} of {n_all} "
                  f"configs ({n_groups} data settings)")

    records, oof_store = [], {}
    keys = [config_key(c) for c in configs]
    for i, k in enumerate(keys):            # finished in an earlier, interrupted run
        if k in done:
            rec = {c: v for c, v in done[k].items() if c not in ("config_key", "config_hash")}
            rec["config_id"] = i
            records.append(rec)
    pending = [i for i, k in enumerate(keys) if k not in done]
    if done and verbose:
        n_old = len(set(done) - set(keys))
        print(f"[checkpoint] resuming: {len(configs) - len(pending)} of {len(configs)} configs "
              f"already done, {len(pending)} to run"
              + (f" ({n_old} saved configs are not in the current search space)" if n_old else ""))

    by_data = {}
    for i in pending:
        by_data.setdefault(config_key(configs[i], ("data",)), []).append(i)
    n_workers = effective_n_jobs(n_jobs)
    batch_fits = fits_per_batch or 4 * n_workers
    # One worker pool for every batch. Each worker gets one BLAS / OpenMP thread
    # whatever the environment says (models with n_jobs are also set to 1 above), so
    # n_jobs workers never oversubscribe the cores.
    stack = ExitStack()
    if n_workers != 1:
        stack.enter_context(_parallel_config(backend="loky", inner_max_num_threads=1))
    pool = stack.enter_context(Parallel(n_jobs=n_jobs))

    t_start = time.time()
    try:
        for g, (dkey, idxs) in enumerate(by_data.items(), 1):
            data_cfg = configs[idxs[0]]["data"]
            t0 = time.time()
            rows = build_rows(train_df, layout, data_cfg["row_level"], data_cfg["combine"],
                              data_cfg["add_context"], class_col=class_col, id_col=id_col,
                              dtype=dtype, verbose=verbose, copy_col=copy_col)
            eval_rows = rows if fold_eval is None else build_rows(
                fold_eval, layout, data_cfg["row_level"], data_cfg["combine"],
                data_cfg["add_context"], class_col=class_col, id_col=id_col,
                dtype=dtype, verbose=verbose, copy_col=copy_col)
            is_orig = rows.is_original
            copy_rows = rows.copy_rows
            eval_is_orig = eval_rows.is_original

            # Row indices of every (repeat, fold); rows follow their subject's fold.
            # Training rows include augmented copies, held-out rows are originals only.
            splits = []
            for r in range(n_repeats):
                f_row = np.array([fold_of[r][u] for u in rows.uid])
                f_eval = f_row if eval_rows is rows else np.array([fold_of[r][u] for u in eval_rows.uid])
                for k in range(n_splits):
                    splits.append((r, k, np.flatnonzero(f_row != k),
                                   np.flatnonzero((f_eval == k) & eval_is_orig)))

            # One fit per distinct non-aggregation config and fold; configs that only
            # differ in aggregation share the fits.
            fit_groups = {}
            for i in idxs:
                fit_groups.setdefault(config_key(configs[i], SECTIONS[:-1]), []).append(i)
            fks = list(fit_groups)
            per_batch = len(fks) if ckpt is None else max(1, batch_fits // len(splits))
            n_batches = -(-len(fks) // per_batch)
            if verbose:
                print(f"\n[search] data group {g}/{len(by_data)}: {data_cfg} -> "
                      f"{len(idxs)} configs, {len(fks)} fits x {len(splits)} folds"
                      + (f" in {n_batches} batches" if n_batches > 1 else ""), flush=True)

            n_err = 0
            for b in range(n_batches):
                chunk = fks[b * per_batch:(b + 1) * per_batch]
                jobs = [(fk, s) for fk in chunk for s in range(len(splits))]
                outs = pool(
                    delayed(_fit_predict_fold)(rows.X, rows.y, rows.uid, is_orig, copy_rows,
                                               splits[s][2], eval_rows.X, splits[s][3],
                                               model, configs[fit_groups[fk][0]], seed,
                                               model_factory, model_n_jobs, rows.names,
                                               feature_selection)
                    for fk, s in jobs)
                n_err += sum(1 for o in outs if o[2] is not None)
                fold_out = {(fk, s): o for (fk, s), o in zip(jobs, outs)}
                for fk in chunk:
                    for i in fit_groups[fk]:
                        rec, oof = _score_config(configs[i], i, fk, splits, fold_out, eval_rows,
                                                 fold_subjects)
                        records.append(rec)
                        if oof is not None:
                            oof_store[i] = oof
                        if ckpt is not None:
                            ckpt.append(keys[i], rec, oof)
                if verbose and n_batches > 1:
                    print(f"[search]   batch {b + 1}/{n_batches} done "
                          f"({time.time() - t0:.0f}s in this group)", flush=True)

            if verbose:
                in_group = [r for r in records if r["config_id"] in idxs]
                best_here = max((r for r in in_group if not np.isnan(r["mean_pr_auc"])),
                                key=lambda r: r[select_by], default=None)
                msg = f"[search] group done in {time.time() - t0:.1f}s"
                if n_err:
                    msg += f", {n_err} failed fits (see the error column)"
                if best_here:
                    msg += (f" | best here {select_by}={best_here[select_by]:.4f}: "
                            f"{describe(configs[best_here['config_id']])}")
                print(msg, flush=True)
            del rows, eval_rows
    finally:
        stack.close()

    results = pd.DataFrame(records)
    results["rank"] = results[select_by].rank(ascending=False, method="first")
    results = results.sort_values(["rank"], na_position="last").reset_index(drop=True)
    front = ["rank", "config_id", "mean_pr_auc", "std_pr_auc", "pooled_pr_auc",
             "mean_roc_auc", "std_roc_auc"]
    results = results[front + [c for c in results.columns if c not in front]]

    if results[select_by].notna().sum() == 0:
        errors = results["error"].dropna()
        detail = errors.iloc[0] if not errors.empty else "no valid held-out PR-AUC"
        raise RuntimeError(f"every configuration failed: {detail}")
    best_id = int(results.iloc[0]["config_id"])

    if verbose:
        print(f"\n[search] finished in {time.time() - t_start:.1f}s. "
              f"Top configurations by {select_by} (prevalence {prevalence:.3f}):")
        top = results.head(10)
        for _, r in top.iterrows():
            desc = describe(configs[int(r["config_id"])])
            if pd.isna(r["rank"]):              # failed config (no score, no rank)
                print(f"  failed  {desc}\n          {r['error']}")
                continue
            print(f"  #{int(r['rank']):<3d} PR-AUC {r['mean_pr_auc']:.4f} ± {r['std_pr_auc']:.4f} "
                  f"(pooled {r['pooled_pr_auc']:.4f}, ROC {r['mean_roc_auc']:.4f})  {desc}")
        print(f"\n[search] best config:\n{json.dumps(configs[best_id], indent=2, default=str)}")

    best_oof = oof_store.get(best_id)
    if best_oof is None and ckpt is not None:   # best config finished in an earlier run
        best_oof = ckpt.load_oof(keys[best_id])

    return CVSearchResult(results=results, configs=configs, best_config=configs[best_id],
                          best_oof=best_oof, folds=folds, layout=layout,
                          skipped=skipped, select_by=select_by)


# ----------------------------------------------------------------------------
# Final fit on train, test on val
def fit_and_evaluate(
    df: pd.DataFrame,
    config: dict,
    *,
    model: str,
    class_col: str,
    layout: Optional[RowLayout] = None,
    prop_names=None,
    seed: int = 42,
    model_factory: Optional[Callable] = None,
    model_n_jobs: Optional[int] = None,
    id_col: str = "subject_id",
    train_split: str = "train",
    eval_split: str = "val",
    copy_col: Optional[str] = COPY_COL,
    feature_selection: Optional[dict] = None,
    dtype=None,
    verbose: bool = True,
) -> FinalResult:
    """Fit one configuration on the whole training split and score the eval split
    at the subject level. Also usable on its own for a single holdout run."""
    train_df = df[df["split"] == train_split]
    eval_df = df[df["split"] == eval_split]
    has_copies = bool((copy_numbers(train_df, copy_col) != 0).any())
    n_eval_copies = int((copy_numbers(eval_df, copy_col) != 0).sum())
    if n_eval_copies and verbose:
        print(f"[final] {n_eval_copies} augmented copy rows in {eval_split} are ignored")
    eval_df = originals(eval_df, copy_col)

    config = canonicalize({s: {**DEFAULTS[s], **config.get(s, {})} for s in SECTIONS}, has_copies)
    reason = preprocessing_is_valid(config["preprocessing"])
    if reason:
        raise ValueError(reason)
    if layout is None:
        layout = RowLayout.from_df(train_df, prop_names)
    d = config["data"]
    kw = dict(class_col=class_col, id_col=id_col, dtype=dtype, verbose=verbose, copy_col=copy_col)
    rows_tr = build_rows(train_df, layout, d["row_level"], d["combine"], d["add_context"], **kw)
    rows_ev = build_rows(eval_df, layout, d["row_level"], d["combine"], d["add_context"], **kw)

    t0 = time.time()
    # The single final fit uses model_n_jobs threads through the model's own n_jobs
    # (the launcher no longer caps OpenMP threads with OMP_NUM_THREADS=1).
    pipe = fit_pipeline(rows_tr.X, rows_tr.y, rows_tr.uid, model, config, seed,
                        model_factory, model_n_jobs, is_original=rows_tr.is_original,
                        copy_rows=rows_tr.copy_rows, feature_names=rows_tr.names,
                        feature_selection=feature_selection)
    sel = pipe.named_steps.get("select")
    if sel is not None and verbose:
        unit_txt = ("" if sel.unit_used_ == "property" else
                    f"{sel.n_selected_} of {sel.n_units_} (modality, property) pairs, ")
        print(f"[final] feature selection kept {unit_txt}{sel.n_selected_properties_} of "
              f"{sel.n_properties_} properties ({len(sel.keep_cols_)} of {sel.n_features_in_} "
              f"columns)")
    p = predict_positive_proba(pipe, rows_ev.X)
    if verbose:
        print(f"[final] fitted on {rows_tr.n_rows} rows in {time.time() - t0:.1f}s, "
              f"predicting {rows_ev.n_rows} rows")

    agg = config["aggregation"]
    prevalence = float(rows_tr.subjects["y"].mean())
    results_df = aggregate_to_subject(rows_ev.uid, p, rows_ev.subjects, agg["method"],
                                      agg["threshold"] if agg["threshold"] is not None else 0.5,
                                      fallback=prevalence)
    row_results = pd.DataFrame({"unique_id": rows_ev.uid, "true_label": rows_ev.y,
                                "probability_1": p})
    if rows_ev.q is not None:
        row_results["q"] = rows_ev.q
    if rows_ev.modality is not None:
        row_results["modality"] = rows_ev.modality

    y, s = results_df["true_label"], results_df["probability_1"]
    metrics = {"pr_auc": _safe_metric(average_precision_score, y, s),
               "roc_auc": _safe_metric(roc_auc_score, y, s),
               "prevalence": float(y.mean()),
               "n_subjects": int(len(results_df)),
               "subjects_without_rows": int((results_df["n_rows"] == 0).sum())}
    if verbose:
        print(f"[final] {eval_split}: subject-level PR-AUC {metrics['pr_auc']:.4f} "
              f"(prevalence {metrics['prevalence']:.3f}), ROC-AUC {metrics['roc_auc']:.4f}, "
              f"{metrics['subjects_without_rows']} subjects scored with the fallback")
    return FinalResult(results_df=results_df, row_results_df=row_results, pipeline=pipe,
                       rows_train=rows_tr, rows_eval=rows_ev, config=config, metrics=metrics,
                       layout=layout, selection_report=None if sel is None else sel.report_,
                       eval_split=eval_split, copy_col=copy_col, id_col=id_col,
                       class_col=class_col)
