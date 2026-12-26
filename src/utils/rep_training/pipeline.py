"""sklearn pipeline construction.

Everything that learns from data (NaN-column filter, imputer, scaler, PCA, model)
lives inside the pipeline, so under cross-validation each of them is fitted on
the training folds only.

Preprocessing options (the ``preprocessing`` section of a config):
    max_nan_frac : float in [0, 1] or None. Columns with a NaN fraction above
                   this on the fitting rows are dropped. Replaces the old
                   build-time filter (``nan_ref`` is now always "the rows being fitted").
    impute       : None | "mean" | "median" | "most_frequent" | "zero" | "constant" | "knn"
    fill_value   : value used by impute="constant" (default -999.0). A value outside
                   the feature range lets trees split missing values off; for linear
                   models and PCA it becomes an outlier (the imputer runs before the
                   scaler, so it is in the original units).
    add_indicator: bool, append one 0/1 "was missing" column per feature that has
                   missing values on the fitting rows (needs an imputer)
    scale        : bool, StandardScaler (NaN-aware, so it works without imputation)
    use_pca      : bool, needs an imputer because PCA does not accept NaN
    fit_preprocessing_on : "all" | "original"; with augmented copies, fit the
                   steps above on the original rows only (see search.py)
    n_components : int (capped at n_train - 1 and n_features) or float in (0, 1)
                   for "explained variance" mode
With covariates (names starting with "cov|"), PCA is fitted on the other columns only.
"""
from typing import Callable, Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .covariates import n_covariate_columns
from .selection import PropertySelector, data_driven_active

IMPUTERS = (None, "mean", "median", "most_frequent", "zero", "constant", "knn")
DEFAULT_FILL_VALUE = -999.0
MODEL_STEP = "model"


class NanColumnFilter(BaseEstimator, TransformerMixin):
    """Drop columns whose NaN fraction on the fitting rows exceeds max_nan_frac."""

    def __init__(self, max_nan_frac: Optional[float] = None):
        self.max_nan_frac = max_nan_frac

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.n_features_in_ = X.shape[1]
        if self.max_nan_frac is None:
            self.keep_ = np.ones(X.shape[1], dtype=bool)
        else:
            self.nan_frac_ = np.isnan(X).mean(axis=0)
            self.keep_ = self.nan_frac_ <= self.max_nan_frac
            if not self.keep_.any():
                raise ValueError(f"all {X.shape[1]} columns exceed max_nan_frac={self.max_nan_frac}")
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_]


class CappedPCA(BaseEstimator, TransformerMixin):
    """PCA whose integer n_components is capped at fit time.

    The cap depends on the size of the data actually reaching this step (after
    the NaN filter and on the current fold), which is only known at fit time.
    """

    def __init__(self, n_components=50, random_state=None):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        n = self.n_components
        if isinstance(n, (int, np.integer)):
            n = int(max(1, min(n, X.shape[0] - 1, X.shape[1])))
        self.pca_ = PCA(n_components=n, random_state=self.random_state).fit(X)
        self.n_components_ = self.pca_.n_components_
        return self

    def transform(self, X):
        return self.pca_.transform(X)


def _default_model_factory(name, **kwargs):
    # Imported lazily: src.utils.models pulls in torch.
    from src.utils.models import get_sklearn_model
    return get_sklearn_model(name, **kwargs)


def make_model(name: str, model_params: Optional[dict] = None,
               model_factory: Optional[Callable] = None, n_jobs: Optional[int] = None):
    """Build the estimator with get_sklearn_model, then force every grid value.

    get_sklearn_model only forwards the kwargs it knows about and silently drops
    the rest, so a grid over an unknown parameter would do nothing. Here every
    parameter is applied with set_params, and a name the estimator does not have
    raises instead.
    """
    model_params = dict(model_params or {})
    factory = model_factory or _default_model_factory
    model = factory(name, **model_params)
    valid = model.get_params(deep=False)
    unknown = [k for k in model_params if k not in valid]
    if unknown:
        raise ValueError(f"{type(model).__name__} has no parameter(s) {unknown}")
    if model_params:
        model.set_params(**model_params)
    # Threads matter for tree ensembles (xgb, lgbm, rf); sklearn's linear models
    # deprecate n_jobs, so they are left alone.
    if (n_jobs is not None and "n_jobs" in valid and "n_jobs" not in model_params
            and not type(model).__module__.startswith("sklearn.linear_model")):
        model.set_params(n_jobs=n_jobs)
    return model


def preprocessing_is_valid(prep: dict) -> Optional[str]:
    """None if the preprocessing config is usable, else the reason it is not."""
    if prep.get("impute") not in IMPUTERS:
        return f"impute must be one of {IMPUTERS}"
    if prep.get("impute") == "constant":
        fv = prep.get("fill_value", DEFAULT_FILL_VALUE)
        if fv is not None and not isinstance(fv, (int, float, np.integer, np.floating)):
            return f"fill_value must be a number, got {fv!r}"
    if prep.get("add_indicator") and prep.get("impute") is None:
        return "add_indicator requires an imputer"
    if prep.get("fit_preprocessing_on", "all") not in ("all", "original"):
        return "fit_preprocessing_on must be 'all' or 'original'"
    if prep.get("use_pca") and prep.get("impute") is None:
        return "use_pca requires an imputer (PCA does not accept NaN)"
    return None


def _preprocessing_steps(prep: dict, seed: int) -> list:
    """NaN-column filter, imputer, scaler, PCA."""
    steps = []
    steps.append(("nan_filter", NanColumnFilter(prep.get("max_nan_frac"))))

    imp = prep.get("impute")
    ind = bool(prep.get("add_indicator", False))
    if imp == "knn":
        steps.append(("impute", KNNImputer(n_neighbors=prep.get("knn_neighbors", 5),
                                           add_indicator=ind)))
    elif imp in ("zero", "constant"):
        fv = 0.0 if imp == "zero" else prep.get("fill_value")
        fv = DEFAULT_FILL_VALUE if fv is None else float(fv)
        steps.append(("impute", SimpleImputer(strategy="constant", fill_value=fv,
                                              add_indicator=ind)))
    elif imp is not None:
        steps.append(("impute", SimpleImputer(strategy=imp, add_indicator=ind)))

    if prep.get("scale", True):
        steps.append(("scale", StandardScaler()))

    if prep.get("use_pca"):
        steps.append(("pca", CappedPCA(prep.get("n_components", 50), random_state=seed)))
    return steps


def build_pipeline(model_name: str, model_params: Optional[dict], prep: dict, seed: int = 42,
                   model_factory: Optional[Callable] = None,
                   model_n_jobs: Optional[int] = None,
                   feature_names=None, feature_selection: Optional[dict] = None) -> Pipeline:
    """feature_selection: the data-driven settings (selection.py); with any of them
    active, a PropertySelector on `feature_names` is the first step. The names also tell
    which columns are covariates (see covariates.py)."""
    reason = preprocessing_is_valid(prep)
    if reason:
        raise ValueError(reason)

    steps = []
    if data_driven_active(feature_selection):
        if feature_names is None:
            raise ValueError("data-driven feature selection needs the column names")
        steps.append(("select", PropertySelector(names=feature_names, random_state=seed,
                                                 **feature_selection)))
    n_cov = n_covariate_columns(feature_names)
    if n_cov and prep.get("use_pca"):
        # the covariates are the last columns, also after the selection. They skip the PCA: a few columns among
        # thousands would disappear from its components
        steps.append(("prep", ColumnTransformer([
            ("features", Pipeline(_preprocessing_steps(prep, seed)), slice(0, -n_cov)),
            ("covariates", Pipeline(_preprocessing_steps({**prep, "use_pca": False}, seed)), slice(-n_cov, None))])))
    else:
        steps += _preprocessing_steps(prep, seed)

    steps.append((MODEL_STEP, make_model(model_name, model_params, model_factory, model_n_jobs)))
    return Pipeline(steps)


def predict_positive_proba(pipeline, X) -> np.ndarray:
    """P(y=1) for every row; needs predict_proba."""
    if not hasattr(pipeline, "predict_proba"):
        raise TypeError("the model has no predict_proba; subject-level PR-AUC needs scores")
    proba = pipeline.predict_proba(X)
    classes = list(pipeline.classes_)
    if 1 in classes:
        return proba[:, classes.index(1)]
    if len(classes) == 2:
        return proba[:, 1]
    raise ValueError(f"cannot find the positive class in {classes}")
