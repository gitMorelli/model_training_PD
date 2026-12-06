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
  search.py       expand_search_space, cross_validate_search, fit_and_evaluate
  importance.py   permutation importance on subject-level PR-AUC
  data.py         load / balance / reshape / mask / label (from archive/t_on_representations.py)
  tests/smoke_test.py   synthetic end-to-end check: python -m src.utils.rep_training.tests.smoke_test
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

## Cross-validation

* Folds are assigned once to the training subjects with `StratifiedGroupKFold`,
  grouped on the person `XXX`, and shared by every configuration (paired comparison).
  Rows follow their subject's fold.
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
