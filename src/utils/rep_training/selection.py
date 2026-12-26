"""Feature selection with fixed settings (not part of the search).

Two kinds, configured in params["feature_selection"]:

by_name      Which handwriting features to use, by the registry of
             src/utils/handwriting_features: groups ("generic", "pd"), families
             ("contour", "region", ...), exact feature names (include / exclude).
             Every data column (e.g. hf_cell_pd_pdad_x_mean, hf_hist_lbp_pdf_3) is
             resolved to the feature that produces it. No labels are involved, so it
             is applied once when the data are loaded (data.prepare_long_df).
             per_modality adds rules for single modalities, e.g.
             {"number": {"groups": ["pd"]}}: the properties they exclude are set to
             NaN in that modality's vectors only (the vector length is unchanged).

data_driven  Steps that look at the data, with fixed parameters:
               drop_constant  drop properties with no variation
               max_corr       of two properties correlated above this, keep one
                              (the one that separates the classes better)
               top_k          keep the k properties (int) or the fraction (0..1)
                              that separate the classes best (|Cohen's d|)
               unit           "property": a property is kept or dropped in every
                              modality; "modality_property": per (modality, property)
                              pair, so a property can stay for X and go for number
             They are the first step of the pipeline (PropertySelector), so they are
             fitted on the training rows of every CV fold and of the final fit; the
             held-out rows never influence which features are kept.

A property is a feature column of the stored vectors (one entry of `rep`). In the
design matrix it can appear in several columns, one per questionnaire / modality
block ("X_q3|hf_cell_..."); all columns of a unit (the property, or the property in
one modality) are kept or dropped together and the unit's score is the mean over its
columns. Context columns ("ctx|...") and covariates ("cov|...") are always kept.
"""
import re
import warnings
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .covariates import COVARIATE_PREFIX
from .rows import CONTEXT_PREFIX

FEATURE_PREFIX = "hf_"
BY_NAME_KEYS = ("groups", "families", "include", "exclude", "keep_unmatched", "prefix",
                "per_modality")
_RULE_KEYS = ("groups", "families", "include", "exclude")
DATA_DRIVEN_KEYS = ("drop_constant", "max_corr", "top_k", "unit", "corr_values")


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


def _rules_active(spec: Optional[dict]) -> bool:
    spec = spec or {}
    return any(spec.get(k) for k in _RULE_KEYS)


def by_name_active(spec: Optional[dict]) -> bool:
    spec = spec or {}
    return _rules_active(spec) or any(_rules_active(v) for v in
                                      (spec.get("per_modality") or {}).values())


def check_by_name(spec: Optional[dict]):
    spec = spec or {}
    bad = set(spec) - set(BY_NAME_KEYS)
    if bad:
        raise KeyError(f"feature_selection.by_name: unknown keys {sorted(bad)}; "
                       f"use {BY_NAME_KEYS}")
    pm = spec.get("per_modality") or {}
    if not isinstance(pm, dict):
        raise TypeError("by_name.per_modality must map a modality to its rules")
    for m, rules in pm.items():
        bad = set(rules or {}) - (set(_RULE_KEYS) | {"keep_unmatched"})
        if bad:
            raise KeyError(f"by_name.per_modality.{m}: unknown keys {sorted(bad)}; "
                           f"use {list(_RULE_KEYS) + ['keep_unmatched']}")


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
                         verbose: bool = True, modality_col: str = "modality"):
    """Apply the by-name rules to the `rep` vectors -> (df, prop_names).

    The top-level rules (groups / families / include / exclude) drop properties for
    every modality: the vectors get shorter. per_modality adds rules for single
    modalities, e.g. {"number": {"groups": ["pd"]}}: the properties they exclude are
    set to NaN in that modality's vectors only (the vectors keep one length, so the
    other modalities still have them). In training those columns are empty; with
    unit="modality_property" the data-driven step drops them as constant, and
    max_nan_frac (< 1) drops them in any case.
    """
    check_by_name(spec)                  # typos fail even when nothing is active
    if not by_name_active(spec) or prop_names is None:
        return df, prop_names
    spec = spec or {}
    names = list(prop_names)
    df = df.copy()
    if _rules_active(spec):
        top = {k: v for k, v in spec.items() if k in BY_NAME_KEYS and k != "per_modality"}
        keep, _ = select_by_name(names, verbose=verbose, **top)
        idx = np.flatnonzero(keep)
        df["rep"] = [r[idx] if isinstance(r, np.ndarray) else
                     (np.asarray(r)[idx] if isinstance(r, list) else r) for r in df["rep"]]
        names = [p for p, k in zip(names, keep) if k]

    per_mod = {m: r for m, r in (spec.get("per_modality") or {}).items() if _rules_active(r)}
    if per_mod:
        present = set(df[modality_col].astype(str).unique())
        unknown = sorted(set(per_mod) - present)
        if unknown:
            raise ValueError(f"by_name.per_modality: modalities {unknown} are not in the data "
                             f"{sorted(present)}")
        prefix = spec.get("prefix", FEATURE_PREFIX)
        reps = df["rep"].to_list()
        mod_of = df[modality_col].astype(str).to_numpy()
        for m, rules in per_mod.items():
            keep_m, _ = select_by_name(names, verbose=False, prefix=prefix, **rules)
            drop = np.flatnonzero(~keep_m)
            if verbose:
                print(f"[feature selection] by name for modality {m!r} ({rules}): keeping "
                      f"{int(keep_m.sum())} of {len(names)} properties, the others are "
                      f"blanked in {m!r} only")
            if len(drop) == 0:
                continue
            for i in np.flatnonzero(mod_of == m):
                r = reps[i]
                if isinstance(r, (np.ndarray, list)):
                    r = np.array(r, dtype=np.asarray(r).dtype if isinstance(r, np.ndarray)
                                 else float, copy=True)
                    r[drop] = np.nan
                    reps[i] = r
        df["rep"] = reps
    return df, names


def name_selection_units(prop_names: Sequence[str], modalities: Sequence[str],
                         spec: Optional[dict]) -> pd.DataFrame:
    """Which (modality, property) pairs the by-name rules keep, without the data."""
    spec = spec or {}
    names = list(prop_names)
    keep = np.ones(len(names), dtype=bool)
    if _rules_active(spec):
        top = {k: v for k, v in spec.items() if k in BY_NAME_KEYS and k != "per_modality"}
        keep, _ = select_by_name(names, verbose=False, **top)
    rows = []
    for m in modalities:
        rules = (spec.get("per_modality") or {}).get(m)
        keep_m = keep.copy()
        if _rules_active(rules):
            k2, _ = select_by_name(names, verbose=False,
                                   prefix=spec.get("prefix", FEATURE_PREFIX), **rules)
            keep_m &= k2
        rows += [(m, p, bool(k)) for p, k in zip(names, keep_m)]
    return pd.DataFrame(rows, columns=["modality", "property", "kept_by_name"])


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
    if spec.get("unit", "property") not in ("property", "modality_property"):
        raise ValueError("unit must be 'property' or 'modality_property'")
    mc, k = spec.get("max_corr"), spec.get("top_k")
    if mc is not None and not 0 < mc < 1:
        raise ValueError("max_corr must be in (0, 1)")
    if k is not None and not ((isinstance(k, (int, np.integer)) and k >= 1)
                              or (isinstance(k, float) and 0 < k < 1)):
        raise ValueError("top_k must be an int >= 1 or a fraction in (0, 1)")


def property_of(name: str) -> Optional[str]:
    """Property of a design-matrix column; None for context columns and covariates."""
    name = str(name)
    if name.startswith((CONTEXT_PREFIX, COVARIATE_PREFIX)):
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


UNITS = ("property", "modality_property")
_RESERVED_BLOCKS = ("mean", "rep", "")       # blocks without a modality (rows.py)


def parse_block(block: str):
    """Block part of a column name -> (modality or None, block within the modality).

    "X_q3" (subject concat) -> ("X", "q3"); "X" (subject mod, questionnaire concat)
    -> ("X", ""); "mean" / "rep" (modalities averaged or pooled) -> (None, block).
    """
    block = str(block)
    if block in _RESERVED_BLOCKS:
        return None, block
    m = re.fullmatch(r"(.+)_q(\d+)", block)
    if m:
        return m.group(1), f"q{m.group(2)}"
    return block, ""


def column_units(names, unit: str = "property", warn: bool = True):
    """Selection unit of every design-matrix column.

    -> (unit key, modality, property, alignment block, unit used) per column; the
    unit key is the property, or "<modality>|<property>". Context columns get None.
    unit="modality_property" falls back to "property" (with a warning) when the
    columns are shared by the modalities (modality level, mean combine).
    """
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {UNITS}, got {unit!r}")
    props = [property_of(nm) for nm in names]
    blocks = [_block_of(nm) for nm in names]
    parsed = [parse_block(b) if p is not None else (None, b) for p, b in zip(props, blocks)]
    if unit == "modality_property" and any(
            p is not None and m is None for p, (m, _) in zip(props, parsed)):
        if warn:
            warnings.warn("unit='modality_property' needs columns per modality (subject "
                          "concat / mod, questionnaire concat); this matrix pools or "
                          "averages the modalities, so selection uses unit='property'")
        unit = "property"
    keys, mods, align = [], [], []
    for p, b, (m, within) in zip(props, blocks, parsed):
        if p is None:
            keys.append(None); mods.append(None); align.append(None)
        elif unit == "property":
            keys.append(p); mods.append(None); align.append(b)
        else:
            keys.append(f"{m}|{p}"); mods.append(m); align.append(within)
    return (np.array(keys, dtype=object), np.array(mods, dtype=object),
            np.array(props, dtype=object), np.array(align, dtype=object), unit)


class PropertySelector(BaseEstimator, TransformerMixin):
    """Keep whole selection units (all their columns) by fixed rules.

    names        design-matrix column names (RowSet.names), aligned with X
    unit         "property": a property with all its questionnaire x modality columns;
                 "modality_property": a (modality, property) pair with its
                 questionnaire columns, so a property can be kept for one modality
                 and dropped for another. Needs columns per modality (subject concat
                 / mod, questionnaire concat); otherwise (modality level, mean
                 combine) it falls back to "property" with a warning.
    drop_constant, max_corr, top_k: see the module docstring; they count units
    corr_values  values per unit sampled to estimate correlations
    """

    def __init__(self, names=None, drop_constant=True, max_corr=None, top_k=None,
                 unit="property", corr_values=100_000, random_state=0):
        self.names = names
        self.drop_constant = drop_constant
        self.max_corr = max_corr
        self.top_k = top_k
        self.unit = unit
        self.corr_values = corr_values
        self.random_state = random_state

    def _units(self, names):
        keys, mods, props, align, unit = column_units(names, self.unit, warn=True)
        return keys, mods, props, align, unit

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
                           "top_k": self.top_k, "unit": self.unit})

        keys, mods, props, align, self.unit_used_ = self._units(names)
        ctx = np.array([k is None for k in keys])
        unit_list = list(dict.fromkeys(k for k in keys if k is not None))
        cols_of = {u: [] for u in unit_list}
        for j, u in enumerate(keys):
            if u is not None:
                cols_of[u].append(j)
        first = {u: cols[0] for u, cols in cols_of.items()}

        n, var, d = _column_stats(X, y)
        rep = pd.DataFrame({"unit": unit_list,
                            "modality": [mods[first[u]] for u in unit_list],
                            "property": [props[first[u]] for u in unit_list],
                            "n_columns": [len(cols_of[u]) for u in unit_list]})
        rep["n_values"] = [int(n[cols_of[u]].sum()) for u in unit_list]
        rep["score"] = [np.nanmean(d[cols_of[u]]) if np.isfinite(d[cols_of[u]]).any()
                        else np.nan for u in unit_list]
        rep["kept"] = True
        rep["reason"] = ""

        if self.drop_constant:
            const = np.array([(var[cols_of[u]] <= 1e-12).all() for u in unit_list])
            rep.loc[const, ["kept", "reason"]] = [False, "constant"]

        # priority: better class separation first, then more data
        order = (rep.assign(_s=rep["score"].fillna(-1.0))
                    .sort_values(["_s", "n_values"], ascending=False).index.to_numpy())

        if self.max_corr:
            cand = [i for i in order if rep.at[i, "kept"]]
            C = self._unit_corr(X, keys, align, [unit_list[i] for i in cand])
            kept_pos = []
            for pos_i, i in enumerate(cand):
                if kept_pos:
                    c = np.abs(C[pos_i, kept_pos])
                    j = int(np.argmax(c))
                    if c[j] > self.max_corr:
                        rep.at[i, "kept"] = False
                        rep.at[i, "reason"] = (f"corr {c[j]:.2f} with "
                                               f"{unit_list[cand[kept_pos[j]]]}")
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
            raise ValueError("feature selection kept nothing")
        kept_units = set(rep.loc[rep["kept"], "unit"])
        self.keep_cols_ = np.flatnonzero(ctx | np.isin(keys, list(kept_units)))
        self.report_ = rep.sort_values(["kept", "score"], ascending=False).reset_index(drop=True)
        self.n_units_ = len(unit_list)
        self.n_selected_ = len(kept_units)
        self.n_properties_ = int(pd.Series(props[~ctx]).nunique())
        self.n_selected_properties_ = int(rep.loc[rep["kept"], "property"].nunique())
        self.n_features_in_ = n_cols
        return self

    def _unit_corr(self, X, keys, align, ulist):
        """Correlation between units, on sampled rows of every block they share."""
        blocks = list(dict.fromkeys(a for k, a in zip(keys, align) if k is not None))
        bi = {b: i for i, b in enumerate(blocks)}
        n_s = int(min(X.shape[0], max(50, self.corr_values // max(1, len(blocks)))))
        rows = np.random.default_rng(self.random_state).choice(X.shape[0], n_s, replace=False)
        ui = {u: i for i, u in enumerate(ulist)}
        V = np.full((n_s * len(blocks), len(ulist)), np.nan, dtype=np.float32)
        Xs = np.asarray(X[rows], dtype=np.float32)
        for j, (u, a) in enumerate(zip(keys, align)):
            if u in ui:
                b = bi[a]
                V[b * n_s:(b + 1) * n_s, ui[u]] = Xs[:, j]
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
