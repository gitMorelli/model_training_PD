"""Training on stored representations / handwriting features with a choice of
row level (subject, subject x questionnaire, subject x questionnaire x modality),
person-grouped k-fold search and subject-level evaluation.

See README.md in this folder.
"""
from .aggregation import AGG_METHODS, aggregate_to_subject
from .ids import make_person_id_fn, person_ids
from .importance import column_groups, subject_permutation_importance
from .pipeline import build_pipeline, make_model, predict_positive_proba
from .rows import (COPY_COL, ROW_LEVELS, VALID_COMBINE, RowLayout, RowSet, build_rows,
                   check_copies, copy_summary, originals, subject_table)
from .search import (CVSearchResult, FinalResult, cross_validate_search, describe,
                     expand_search_space, fit_and_evaluate, pick_configs)
from .splits import check_person_overlap, make_subject_folds, subsample_persons
from .selection import (PropertySelector, apply_name_selection, resolve_feature_columns,
                        select_by_name)
