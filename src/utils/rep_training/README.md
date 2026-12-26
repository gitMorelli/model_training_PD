# rep_training

Training on stored representations / handwriting features with three row levels,
person-grouped k-fold search and subject-level evaluation. Used by
`src/scripts/t_on_representations_cv.py`.

```
rep_training/
  ids.py          XXX_YY -> XXX (person id used for grouping)
  rows.py         RowLayout, build_rows: subject | questionnaire | modality rows
  pipeline.py     NaN-column filter -> imputer -> scaler -> PCA -> model (all fold-safe)
  aggregation.py  row probabilities -> subject score (mean, median, max, logit_mean, majority)
  splits.py       StratifiedGroupKFold on training subjects, grouped by person
  checkpoint.py   saves finished configurations so an interrupted search can resume
  selection.py    feature selection: by name (handwriting_features registry), data driven
  configs.py      runs, search spaces / model grids from configs/cross_val/*.yaml
  predictions.py  final-model predictions saved like PD_model_evaluation (per_step_predictions.csv)
  explore.py      counts what each feature-selection option keeps (--explore_selection)
  search.py       expand_search_space, cross_validate_search, fit_and_evaluate
  importance.py   permutation importance on subject-level PR-AUC
  data.py         load / balance / reshape / mask / label (from archive/t_on_representations.py)
  tests/run_config_test.py       run files: defaults, checks, reference files
  tests/smoke_test.py            synthetic end-to-end check: python -m src.utils.rep_training.tests.smoke_test
  tests/pattern_copies_test.py   pattern-sampler copies + train_on="copies"
  tests/resume_test.py           interrupt a checkpointed search and resume it
  tests/selection_predictions_test.py   feature selection + saved predictions
  tests/explore_test.py                 feature-selection exploration report
```

## Row levels

| row_level       | one row per                     | combine options                     | aggregation needed |
|-----------------|---------------------------------|-------------------------------------|--------------------|
| `subject`       | subject_id (XXX_YY)             | `concat`, `mod`, `mean`             | no                 |
| `questionnaire` | subject_id x q                  | `concat` (= `mod`), `mean` over modalities | yes          |
| `modality`      | subject_id x q x modality       | none                                | yes                |

Below the subject level, rows whose features are all NaN are dropped; a subject
with no row left gets the training prevalence as its score. `add_context=True`
appends one-hot columns for q (and modality), so one model can tell blocks apart.
`row_weighting="subject"` weights rows by 1/(rows of the subject), so subjects
with many questionnaires do not dominate the fit.

## Augmented copies

The long df can carry a `copy` column (name set by `copy_col`): 0 = the original
missing pattern, 1..k = the same subject with other steps missing. Copies keep the
subject's `subject_id`, so they stay in its fold. Leave it out of the id (`XXX_YY_c2`
would be read as a different person).

* Subject level: one training row per (subject, copy). Held-out folds and val are
  scored on the originals only, so every subject counts once in the PR-AUC.
* `row_weighting="subject"` gives each copy weight 1/(copies of the subject): copies
  are augmentation, not oversampling. `"none"` oversamples (adjust `scale_pos_weight`).
* `training.train_on="copies"` trains the model on copies 1..k only; copy 0 is then used
  only to score held-out folds and val (subjects without copies train on copy 0).
  `"all"` trains on copy 0 and the copies.
* With the pattern sampler (`mask_features`), copy 0 is the subject's own pattern
  (`all_patterns(uid, "val")`, masks only) and train subjects get one copy per pattern of
  `all_patterns(uid, "train")`: a case gets the patterns of its group's controls, a
  control its own pattern again. Subjects the sampler does not know are dropped.
* The sampler only considers the modalities that are in the data.
* `match_modality_pattern: True` matches the modalities too, in the training rows only: a block is
  hidden where the subject whose pattern is used does not share that modality with its case.
  Held-out folds, val and per-step predictions always use the subject's own modalities.
* `min_available_steps: N` removes, once for all the windows, the subjects with fewer than N steps in
  the training window, and the controls of a removed case.
* `pattern_sampler_log.txt` in the run folder lists what every filter removes.
* `preprocessing.fit_preprocessing_on="original"` fits the NaN-column filter, imputer,
  scaler and PCA on the originals, so the copies' extra NaNs don't drop columns.
* Questionnaire / modality level: only the originals are used; copy options collapse.
* `check_copies` runs at the start of the search: it fails if a subject has copies
  but no original, reports copy blocks that are not in the original, and warns if
  the copies widen the case-control gap in missing blocks. That gap is a label
  shortcut the original-only scores will not show; give controls copies with the
  same missing patterns to avoid it.

## Cross-validation

* Folds are assigned once to the training subjects with `StratifiedGroupKFold`,
  grouped on the person `XXX`, and shared by every configuration (paired comparison).
  Rows follow their subject's fold.
* Imputation: `impute` = None | mean | median | most_frequent | zero | constant | knn.
  `"constant"` uses `fill_value` (default -999.0): an out-of-range placeholder trees can
  split off, but an outlier for logreg / PCA. `add_indicator=True` appends a 0/1
  "was missing" column per feature with missing values (useful with median imputation
  for logreg).
* Every learned step (NaN filter, imputer, scaler, PCA) is inside the pipeline, so
  it is fitted on the training folds only.
* The score of a configuration is subject-level PR-AUC: mean over folds
  (`select_by="mean_pr_auc"`) or on the pooled out-of-fold predictions
  (`"pooled_pr_auc"`). Configurations that differ only in aggregation reuse the
  same fitted fold models.
* A failing fit (e.g. NaN input to a model that does not accept it) is recorded in
  the `error` column and the search continues.
* The best configuration is refitted on the whole train split and tested once on val.

```python
from src.utils.rep_training import cross_validate_search, fit_and_evaluate

search = cross_validate_search(df, model="xgb", search_space=space, class_col=label,
                               prop_names=props, n_splits=5, n_jobs=4)
final = fit_and_evaluate(df, search.best_config, model="xgb", class_col=label,
                         layout=search.layout)
final.results_df   # unique_id, true_label, predicted_label, probability_0/1, n_rows
```

See the docstring of `search.py` for the search-space format.

## Resuming an interrupted search

With `checkpoint_dir` (the script always passes its run folder), every finished
configuration is saved as it completes: its scores in `cv_results_partial.jsonl`, its
out-of-fold predictions in `cv_oof_partial.csv`, plus `cv_folds.csv` and
`cv_checkpoint_meta.json`. Fits run in batches of `fits_per_batch` (default 4 x workers),
so an interruption loses at most one batch.

To continue: `python -u -m src.scripts.t_on_representations_cv --config <run folder>/run.yaml
--resume <run folder>`
(or `resume_dir` in the run file). Finished configurations are skipped; the rest run, then the
final fit and analysis. The settings (model, folds, seed, label column, ...), a fingerprint
of the training data and the folds must match the interrupted run, otherwise the resume
stops. Code changes (preprocessing, models) cannot be detected: don't change them in
between. Adding values to the search space is fine: only the new configurations run.

## Feature selection (fixed settings, not searched)

`feature_selection` in the run file:

* `by_name`: `groups` (`generic`, `pd`), `families`, `include` / `exclude` (feature
  names) from `src/utils/handwriting_features`. Every column (`hf_cell_<key>_<red>`,
  `hf_hist_<feature>_<i>`, ...) is resolved to its registered feature, whatever
  reductions / histogram sizes were extracted. Applied once in `prepare_long_df`.
  `per_modality: {number: {groups: [pd]}}` adds rules for single modalities: the
  properties they exclude are blanked (NaN) in that modality's vectors only, so e.g.
  `number` uses only PD features while `X` keeps everything.
* `data_driven`: `drop_constant`, `max_corr`, `top_k` (int or fraction), `unit`. A
  `PropertySelector` is the first pipeline step, so it is fitted on the training rows of
  every fold and of the final fit; context columns always stay.
  * `unit: property` (default): whole properties (all their questionnaire / modality
    columns) are kept or dropped; the score is averaged over the modalities.
  * `unit: modality_property`: (modality, property) pairs are scored, pruned and counted
    separately, so a property can be kept for `X` and dropped for `number`; `top_k`
    counts pairs, `max_corr` also compares the same property across modalities. Needs
    columns per modality (subject `concat` / `mod`, questionnaire `concat`); with
    modality-level rows or `mean` it falls back to `property` with a warning.

  The final model's choice is saved in `selected_features.csv`; `cv_results.csv` has
  `selected_units_mean` and `selected_properties_mean`.
  The settings are part of the checkpoint: a resume with other settings is refused.

### Comparing selection options without training

`python -u -m src.scripts.t_on_representations_cv --explore_selection [folder]` (or
`explore_selection.enabled` in the run file) prepares the data with the settings of the
run, applies every option of `configs/feature_selection/` (one YAML file each)
to the training split (copy 0), and writes `summary.txt`, `summary.csv` and
`details/<option>.csv` to `<features folder>/feature_selection/v_N/`. No training.

## Covariates

`selected_properties` in the run file adds the covariates of the DL models (`covariates.py`):
`etudegp`, `profq2`, `lateralite` (one-hot), `relative_age`, and per questionnaire `age_q*`,
`case_dt_dateq*`. They are the last columns of the design matrix (`cov|...`), at every row level:

* subject level: one column per value; the per-questionnaire ones have a column per
  questionnaire with `concat`, their mean over the questionnaires of the row with `mod` / `mean`;
* questionnaire / modality level: the per-questionnaire ones have the value at the row's questionnaire;
* a per-questionnaire value is missing where the row has no data (pattern copies, time windows).

Feature selection keeps them all and PCA is fitted without them. The NaN-column filter, the
imputer and the scaler treat them like the features. In the permutation importance (`prop`, `key`)
each covariate is one group. A resume with other covariates is refused.

## Run and search-space configs

`configs/cross_val/runs/<name>.yaml` has the settings of the script (`--config <name>`);
`load_run_config(name)` fills the missing ones from `RUN_DEFAULTS` and checks them.
`configs/cross_val/search_spaces/<name>.yaml` names its grid in
`configs/cross_val/model_params/<name>.yaml` (see `configs/cross_val/README.md`);
`load_search_space(name, model)`.

## Saved predictions

Like `PD_model_evaluation.py`, for every split in `params["eval_splits"]`:
`<run>/evaluation_on_<split>/all/predictions.csv` (one row per subject) and
`per_step_predictions.csv` (`unique_id, slot, true_label, predicted_label,
probability_0, probability_1, has_modality_data`, `slot` = questionnaire - 1, one row per
questionnaire with data). `per_step_mode="cumulative"`: the prediction at a
questionnaire uses the data up to it; `"step"`: only that questionnaire.
`<run>/exp_params.pkl` (with `data_modality=["all"]`) lets `post_hoc_analysis.py`
read the run folder directly.
