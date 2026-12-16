"""Feature selection with fixed settings (not part of the search).

Two kinds, configured in params["feature_selection"]:

by_name      Which handwriting features to use, by the registry of
             src/utils/handwriting_features: groups ("generic", "pd"), families
             ("contour", "region", ...), exact feature names (include / exclude).
             Every data column (e.g. hf_cell_pd_pdad_x_mean, hf_hist_lbp_pdf_3) is
             resolved to the feature that produces it. No labels are involved, so it
             is applied once when the data are loaded (data.prepare_long_df).

data_driven  Steps that look at the data, with fixed parameters:
               drop_constant  drop properties with no variation
               max_corr       of two properties correlated above this, keep one
                              (the one that separates the classes better)
               top_k          keep the k properties (int) or the fraction (0..1)
                              that separate the classes best (|Cohen's d|)
             They are the first step of the pipeline (PropertySelector), so they are
             fitted on the training rows of every CV fold and of the final fit; the
             held-out rows never influence which features are kept.

A property is a feature column of the stored vectors (one entry of `rep`). In the
design matrix it can appear in several columns, one per questionnaire / modality
block ("X_q3|hf_cell_..."); all of them are kept or dropped together. Context
columns ("ctx|...") are always kept.
"""
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .rows import CONTEXT_PREFIX

FEATURE_PREFIX = "hf_"
BY_NAME_KEYS = ("groups", "families", "include", "exclude", "keep_unmatched", "prefix")
DATA_DRIVEN_KEYS = ("drop_constant", "max_corr", "top_k", "corr_values")


# ----------------------------------------------------------------------------
# By name (handwriting_features registry)
def _registry():
    from src.utils.handwriting_features.core import FeatureConfig, select_features
    feats = select_features()                       # every registered feature
    cfg = FeatureConfig()
    keys = {}
    for f in feats:
        if f.kind in ("cell", "image"):
            for k in f.output_keys(cfg):
                keys.setdefault(k, f)
    pooled = sorted((f for f in feats if f.kind == "pooled"), key=lambda f: -len(f.name))
    return feats, keys, pooled


def resolve_feature_columns(names: Sequence[str], prefix: str = FEATURE_PREFIX) -> pd.DataFrame:
    """The registered feature behind every column name.

    Column formats (after the prefix): cell_<key>_<reduction>, hist_<feature>_<i>,
    vec_<feature>_<i>, or a plain image-level key. Works whatever reductions or
    histogram sizes were used at extraction. Returns one row per name with
    feature / group / family / kind (None when the column is not produced by a
    registered feature, e.g. hf_status).
    """
    _, key_to_feat, pooled = _registry()
    rows = []
    for name in names:
        c = name[len(prefix):] if prefix and str(name).startswith(prefix) else str(name)
        f = None
        if c.startswith(("hist_", "vec_")):
            rest = c.split("_", 1)[1]
            for p in pooled:
                tail = rest[len(p.name) + 1:]
                if rest.startswith(p.name + "_") and tail.isdigit():
                    f = p
                    break
        elif c.startswith("cell_"):
            base = c[len("cell_"):].rpartition("_")[0]
            f = key_to_feat.get(base)
        if f is None:
            f = key_to_feat.get(c)                    # image-level feature keys
        rows.append({"column": name, "feature": f.name if f else None,
                     "group": f.group if f else None, "family": f.family if f else None,
                     "kind": f.kind if f else None})
    return pd.DataFrame(rows)


def by_name_active(spec: Optional[dict]) -> bool:
    spec = spec or {}
    return any(spec.get(k) for k in ("groups", "families", "include", "exclude"))


def select_by_name(names: Sequence[str], groups=None, families=None, include=None,
                   exclude=None, keep_unmatched: bool = False, prefix: str = FEATURE_PREFIX,
                   verbose: bool = True):
    """Which columns to keep -> (keep mask, per-column table).

    include (exact feature names) overrides groups / families; exclude always
    applies; the same rules as handwriting_features.select_features.
    """
    from src.utils.handwriting_features.core import FAMILIES, FEATURES, GROUPS
    _registry()                                   # populates FEATURES
    for what, values, allowed in (("groups", groups, GROUPS), ("families", families, FAMILIES),
                                  ("include", include, FEATURES), ("exclude", exclude, FEATURES)):
        bad = [v for v in (values or []) if v not in allowed]
        if bad:
            raise ValueError(f"feature_selection.by_name.{what}: unknown {bad}; "
                             f"available: {sorted(allowed)}")

    table = resolve_feature_columns(names, prefix)
    matched = table["feature"].notna()
    if include:
        sel = table["feature"].isin(set(include))
    else:
        sel = matched.copy()
        if groups:
            sel &= table["group"].isin(set(groups))
        if families:
            sel &= table["family"].isin(set(families))
    if exclude:
        sel &= ~table["feature"].isin(set(exclude))
    if keep_unmatched:
        sel |= ~matched
    table["kept"] = sel.to_numpy()
    if verbose:
        n_un = int((~matched).sum())
        print(f"[feature selection] by name (groups={groups}, families={families}, "
              f"include={include}, exclude={exclude}): keeping {int(sel.sum())} of "
              f"{len(table)} feature columns ({table.loc[sel, 'feature'].nunique()} features)")
        if n_un:
            ex = table.loc[~matched, "column"].head(5).tolist()
            print(f"[feature selection] {n_un} columns are not produced by a registered "
                  f"feature ({'kept' if keep_unmatched else 'dropped'}), e.g. {ex}")
        if sel.any():
            summary = (table[sel].groupby(["group", "family"], dropna=False)
                       .agg(features=("feature", "nunique"), columns=("column", "size")))
            print(summary.to_string())
    if not sel.any():
        raise ValueError("feature_selection.by_name keeps no column")
    return sel.to_numpy(), table


def apply_name_selection(df: pd.DataFrame, prop_names: Sequence[str], spec: Optional[dict],
                         verbose: bool = True):
    """Keep only the selected entries of every `rep` vector -> (df, prop_names)."""
    if not by_name_active(spec) or prop_names is None:
        return df, prop_names
    spec = {k: v for k, v in (spec or {}).items() if k in BY_NAME_KEYS}
    keep, _ = select_by_name(list(prop_names), verbose=verbose, **spec)
    idx = np.flatnonzero(keep)
    df = df.copy()
    df["rep"] = [r[idx] if isinstance(r, np.ndarray) else
                 (np.asarray(r)[idx] if isinstance(r, list) else r) for r in df["rep"]]
    return df, [p for p, k in zip(prop_names, keep) if k]


# ----------------------------------------------------------------------------
# Data driven, fitted in every fold
def data_driven_active(spec: Optional[dict]) -> bool:
    spec = spec or {}
    return bool(spec.get("drop_constant") or spec.get("max_corr") or spec.get("top_k"))


def check_data_driven(spec: Optional[dict]):
    spec = spec or {}
    unknown = set(spec) - set(DATA_DRIVEN_KEYS)
    if unknown:
        raise KeyError(f"feature_selection.data_driven: unknown keys {sorted(unknown)}; "
                       f"use {DATA_DRIVEN_KEYS}")
    mc, k = spec.get("max_corr"), spec.get("top_k")
    if mc is not None and not 0 < mc < 1:
        raise ValueError("max_corr must be in (0, 1)")
    if k is not None and not ((isinstance(k, (int, np.integer)) and k >= 1)
                              or (isinstance(k, float) and 0 < k < 1)):
        raise ValueError("top_k must be an int >= 1 or a fraction in (0, 1)")


def property_of(name: str) -> Optional[str]:
    """Property of a design-matrix column; None for context columns."""
    name = str(name)
    if name.startswith(CONTEXT_PREFIX):
        return None
    return name.split("|", 1)[1] if "|" in name else name


def _block_of(name: str) -> str:
    name = str(name)
    return name.split("|", 1)[0] if "|" in name else ""


def _column_stats(X, y=None, chunk: int = 2048):
    """Per column: n non-missing, variance, and |Cohen's d| between classes (NaN-aware)."""
    n_cols = X.shape[1]
    n = np.zeros(n_cols)
    var = np.zeros(n_cols)
    d = np.full(n_cols, np.nan)
    pos = None if y is None else (np.asarray(y) == 1)
    for a in range(0, n_cols, chunk):
        B = np.asarray(X[:, a:a + chunk], dtype=np.float64)
        M = ~np.isnan(B)
        cnt = M.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(M, B, 0).sum(axis=0) / cnt
            dev = np.where(M, B - mean, 0.0)
            var[a:a + chunk] = (dev ** 2).sum(axis=0) / cnt
            n[a:a + chunk] = cnt
            if pos is not None:
                st = []
                for g in (pos, ~pos):
                    Mg = M[g]
                    ng = Mg.sum(axis=0)
                    mg = np.where(Mg, B[g], 0).sum(axis=0) / ng
                    vg = (np.where(Mg, B[g] - mg, 0.0) ** 2).sum(axis=0) / np.maximum(ng - 1, 1)
                    st.append((ng, mg, vg))
                (n1, m1, v1), (n0, m0, v0) = st
                pooled = ((n1 - 1) * v1 + (n0 - 1) * v0) / (n1 + n0 - 2)
                dd = np.abs(m1 - m0) / np.sqrt(pooled)
                dd[(n1 < 2) | (n0 < 2) | ~np.isfinite(dd)] = np.nan
                d[a:a + chunk] = dd
    var[n < 2] = 0.0
    return n, var, d


class PropertySelector(BaseEstimator, TransformerMixin):
    """Keep whole properties (all their block columns) by fixed rules.

    names        design-matrix column names (RowSet.names), aligned with X
    drop_constant, max_corr, top_k: see the module docstring
    corr_values  values per property sampled to estimate correlations
    """

    def __init__(self, names=None, drop_constant=True, max_corr=None, top_k=None,
                 corr_values=100_000, random_state=0):
        self.names = names
        self.drop_constant = drop_constant
        self.max_corr = max_corr
        self.top_k = top_k
        self.corr_values = corr_values
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X)
        n_cols = X.shape[1]
        names = (np.asarray(self.names, dtype=object) if self.names is not None
                 else np.array([f"c{j}" for j in range(n_cols)], dtype=object))
        if len(names) != n_cols:
            raise ValueError(f"{len(names)} names for {n_cols} columns")
        if self.top_k and y is None:
            raise ValueError("top_k needs the labels")
        check_data_driven({"drop_constant": self.drop_constant, "max_corr": self.max_corr,
                           "top_k": self.top_k})

        props = np.array([property_of(nm) for nm in names], dtype=object)
        ctx = np.array([p is None for p in props])
        prop_list = list(dict.fromkeys(p for p in props if p is not None))
        cols_of = {p: [] for p in prop_list}
        for j, p in enumerate(props):
            if p is not None:
                cols_of[p].append(j)

        n, var, d = _column_stats(X, y)
        rep = pd.DataFrame({"property": prop_list,
                            "n_columns": [len(cols_of[p]) for p in prop_list]})
        rep["n_values"] = [int(n[cols_of[p]].sum()) for p in prop_list]
        rep["score"] = [np.nanmean(d[cols_of[p]]) if np.isfinite(d[cols_of[p]]).any()
                        else np.nan for p in prop_list]
        rep["kept"] = True
        rep["reason"] = ""

        if self.drop_constant:
            const = np.array([(var[cols_of[p]] <= 1e-12).all()
                              for p in prop_list])
            rep.loc[const, ["kept", "reason"]] = [False, "constant"]

        # priority: better class separation first, then more data
        order = (rep.assign(_s=rep["score"].fillna(-1.0))
                    .sort_values(["_s", "n_values"], ascending=False).index.to_numpy())

        if self.max_corr:
            cand = [i for i in order if rep.at[i, "kept"]]
            C = self._property_corr(X, names, props, [prop_list[i] for i in cand])
            kept_pos = []
            for pos_i, i in enumerate(cand):
                if kept_pos:
                    c = np.abs(C[pos_i, kept_pos])
                    j = int(np.argmax(c))
                    if c[j] > self.max_corr:
                        rep.at[i, "kept"] = False
                        rep.at[i, "reason"] = (f"corr {c[j]:.2f} with "
                                               f"{prop_list[cand[kept_pos[j]]]}")
                        continue
                kept_pos.append(pos_i)

        if self.top_k:
            cand = [i for i in order if rep.at[i, "kept"]]
            k = (int(self.top_k) if isinstance(self.top_k, (int, np.integer))
                 else int(np.ceil(self.top_k * len(cand))))
            for i in cand[k:]:
                rep.at[i, "kept"] = False
                rep.at[i, "reason"] = "top_k"

        if not rep["kept"].any():
            raise ValueError("feature selection kept no property")
        kept_props = set(rep.loc[rep["kept"], "property"])
        self.keep_cols_ = np.flatnonzero(ctx | np.isin(props, list(kept_props)))
        self.report_ = rep.sort_values(["kept", "score"], ascending=False).reset_index(drop=True)
        self.n_properties_ = len(prop_list)
        self.n_selected_ = len(kept_props)
        self.n_features_in_ = n_cols
        return self

    def _property_corr(self, X, names, props, plist):
        """Correlation between properties, on sampled rows of every block they share."""
        blocks = list(dict.fromkeys(_block_of(nm) for nm, p in zip(names, props) if p is not None))
        bi = {b: i for i, b in enumerate(blocks)}
        n_s = int(min(X.shape[0], max(50, self.corr_values // max(1, len(blocks)))))
        rows = np.random.default_rng(self.random_state).choice(X.shape[0], n_s, replace=False)
        pi = {p: i for i, p in enumerate(plist)}
        V = np.full((n_s * len(blocks), len(plist)), np.nan, dtype=np.float32)
        Xs = np.asarray(X[rows], dtype=np.float32)
        for j, (nm, p) in enumerate(zip(names, props)):
            if p in pi:
                b = bi[_block_of(nm)]
                V[b * n_s:(b + 1) * n_s, pi[p]] = Xs[:, j]
        M = ~np.isnan(V)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.nanmean(V, axis=0)
            sd = np.nanstd(V, axis=0)
            Z = np.where(M, (V - mu) / np.where(sd > 0, sd, 1.0), 0.0).astype(np.float32)
            Mf = M.astype(np.float32)
            cnt = Mf.T @ Mf
            C = (Z.T @ Z) / np.maximum(cnt, 1.0)
        C[cnt < 30] = 0.0
        return C

    def transform(self, X):
        return np.asarray(X)[:, self.keep_cols_]
