"""
Grid iteration, feature evaluation and aggregation.

``run_extraction`` returns everything (per-cell values, contexts, final dict)
and is what the inspection script uses; ``extract_image_properties`` returns
only the flat dict and keeps the original signature.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field, fields, replace

import numpy as np

from .core import (NAN, CellContext, Feature, FeatureConfig, binarize, f_,
                   select_features)


@dataclass
class ExtractionResult:
    props: dict                                  # final flat dict
    contexts: list = field(default_factory=list)  # CellContext per non-empty cell
    per_cell: list = field(default_factory=list)  # dict of scalars per cell
    per_cell_pooled: list = field(default_factory=list)  # {name: array} per cell
    indices: list = field(default_factory=list)   # row-major cell index
    mask: np.ndarray = None
    errors: list = field(default_factory=list)    # (feature, cell, message)


def make_config(config: FeatureConfig = None, **overrides) -> FeatureConfig:
    cfg = config or FeatureConfig()
    valid = {f.name for f in fields(FeatureConfig)}
    bad = set(overrides) - valid
    if bad:
        raise TypeError(f"unknown FeatureConfig field(s): {sorted(bad)}")
    return replace(cfg, **overrides) if overrides else cfg


def iterate_cells(arr, mask, x_array, y_array, min_ink_pixels):
    """Yield (row-major index, y0, x0, gray_cell, mask_cell) for non-empty cells."""
    h, w = arr.shape
    xs = np.clip(np.asarray(x_array, dtype=np.int64), 0, w)
    ys = np.clip(np.asarray(y_array, dtype=np.int64), 0, h)
    k = 0
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            y0, y1 = int(ys[j]), int(ys[j + 1])
            x0, x1 = int(xs[i]), int(xs[i + 1])
            k += 1
            if y1 - y0 < 2 or x1 - x0 < 2:
                continue
            cm = mask[y0:y1, x0:x1]
            if cm.sum() < min_ink_pixels:
                continue
            yield k - 1, y0, x0, arr[y0:y1, x0:x1], cm


def _reduce_values(v, reductions):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    out = {}
    for r in reductions:
        if v.size == 0:
            out[r] = NAN
        elif r == "mean":
            out[r] = f_(v.mean())
        elif r == "std":
            out[r] = f_(v.std())
        elif r == "median":
            out[r] = f_(np.median(v))
        elif r == "iqr":
            out[r] = f_(np.percentile(v, 75) - np.percentile(v, 25))
        elif r == "cv":
            m = v.mean()
            out[r] = f_(v.std() / m) if m else NAN
        else:
            raise ValueError(f"unknown reduction {r!r}")
    return out


def _call(feat: Feature, cfg, errors, where, *args):
    try:
        return feat.fn(*args)
    except Exception as exc:  # one broken feature must not kill a shard
        if cfg.strict:
            raise
        errors.append((feat.name, where, f"{type(exc).__name__}: {exc}"))
        return None


def compute_cell(ctx: CellContext, feats, cfg, errors):
    """Evaluate the cell and pooled features of one cell."""
    scalars, pooled = {}, {}
    for feat in feats:
        if feat.kind == "cell":
            keys = feat.output_keys(cfg)
            res = _call(feat, cfg, errors, ctx.index, ctx) or {}
            for k in keys:
                scalars[k] = f_(res.get(k, NAN))
            if cfg.strict:
                extra = set(res) - set(keys)
                if extra:
                    warnings.warn(f"{feat.name} returned undeclared keys {sorted(extra)}")
        elif feat.kind == "pooled":
            n = len(feat.output_keys(cfg))
            res = _call(feat, cfg, errors, ctx.index, ctx)
            vec = np.full(n, np.nan) if res is None else np.asarray(res, dtype=np.float64).ravel()
            if vec.size != n:
                msg = f"{feat.name}: returned {vec.size} values, expected {n}"
                if cfg.strict:
                    raise ValueError(msg)
                errors.append((feat.name, ctx.index, msg))
                vec = np.full(n, np.nan)
            pooled[feat.name] = vec
    return scalars, pooled


def run_extraction(img_source, x_array, y_array, *, config: FeatureConfig = None,
                   groups=("generic", "pd"), families=None, include=None,
                   exclude=None, **config_overrides) -> ExtractionResult:
    cfg = make_config(config, **config_overrides)
    feats = select_features(groups, families, include, exclude)

    arr = np.asarray(img_source.convert("L")) if hasattr(img_source, "convert") \
        else np.asarray(img_source, dtype=np.uint8)
    mask = binarize(arr, threshold=cfg.threshold, ink_is_bright=cfg.ink_is_bright,
                    use_otsu=cfg.use_otsu)

    n_rows, n_cols = max(len(y_array) - 1, 0), max(len(x_array) - 1, 0)
    props = {"is_uniform": bool(arr.max() == arr.min()),
             "grid_rows": int(n_rows), "grid_cols": int(n_cols)}

    res = ExtractionResult(props=props, mask=mask)
    for idx, y0, x0, gcell, mcell in iterate_cells(arr, mask, x_array, y_array,
                                                   cfg.min_ink_pixels):
        ctx = CellContext(gcell, mcell, cfg, index=idx, origin=(y0, x0))
        s, p = compute_cell(ctx, feats, cfg, res.errors)
        res.contexts.append(ctx)
        res.per_cell.append(s)
        res.per_cell_pooled.append(p)
        res.indices.append(idx)

    n_total = n_rows * n_cols
    props["n_cells_total"] = int(n_total)
    props["n_cells_nonempty"] = int(len(res.per_cell))
    props["nonempty_cell_fraction"] = f_(len(res.per_cell) / n_total) if n_total else NAN

    # ---- cell scalars: reductions across cells -------------------------- #
    for feat in feats:
        if feat.kind != "cell":
            continue
        for k in feat.output_keys(cfg):
            red = _reduce_values([d[k] for d in res.per_cell], cfg.reductions)
            for r in cfg.reductions:
                props[f"cell_{k}_{r}"] = red[r]

    # ---- pooled vectors --------------------------------------------------- #
    for feat in feats:
        if feat.kind != "pooled":
            continue
        cols = feat.column_names(cfg)
        vecs = [p[feat.name] for p in res.per_cell_pooled
                if np.all(np.isfinite(p[feat.name]))]
        if not vecs:
            pooled = np.full(len(cols), np.nan)
        elif feat.pool == "pdf":
            tot = np.sum(vecs, axis=0)
            s = tot.sum()
            pooled = tot / s if s > 0 else np.full(len(cols), np.nan)
        else:
            pooled = np.mean(vecs, axis=0)
        for c, v in zip(cols, pooled):
            props[c] = f_(v)

    # ---- image-level features -------------------------------------------- #
    for feat in feats:
        if feat.kind != "image":
            continue
        keys = feat.output_keys(cfg)
        out = None
        if res.per_cell:
            out = _call(feat, cfg, res.errors, "image",
                        res.contexts, res.per_cell, res.indices, cfg)
        out = out or {}
        for k in keys:
            props[k] = f_(out.get(k, NAN))

    props["n_feature_errors"] = int(len(res.errors))
    return res


def extract_image_properties(img_source,
                             x_array,
                             y_array,
                             threshold=128,
                             ink_is_bright=True,
                             use_otsu=False,
                             min_ink_pixels=12,
                             min_component_area=8,
                             compute_slant=True,
                             trend_keys=("bbox_height", "ink_area",
                                         "stroke_width_mean", "fill_ratio"),
                             reductions=("mean", "std", "median", "iqr"),
                             *,
                             groups=("generic", "pd"),
                             families=None,
                             include=None,
                             exclude=None,
                             config: FeatureConfig = None,
                             verbose_errors=False,
                             **config_overrides):
    """
    Extract global + per-cell-aggregated handwriting features from one image.

    Backwards compatible with the original function: the positional/keyword
    arguments are unchanged and every key the original returned is still
    returned with the same value.  New features are added on top.

    Parameters (new)
    ----------------
    groups : tuple of {"generic", "pd"}
        Which feature groups to compute.
    families : tuple of str, optional
        Restrict to some taxonomy families (see ``core.FAMILIES``).
    include / exclude : list of feature names, optional
        Pick or drop individual features (``list_features()`` shows names).
    config : FeatureConfig, optional
        Full parameter set; ``**config_overrides`` patch individual fields.

    Returns
    -------
    dict of plain python scalars, safe for torch's default_collate.  Keys are
    identical for every image given the same selection/config.
    """
    cfg = make_config(config, threshold=threshold, ink_is_bright=ink_is_bright,
                      use_otsu=use_otsu, min_ink_pixels=min_ink_pixels,
                      min_component_area=min_component_area,
                      compute_slant=compute_slant, trend_keys=tuple(trend_keys),
                      reductions=tuple(reductions), **config_overrides)
    res = run_extraction(img_source, x_array, y_array, config=cfg, groups=groups,
                         families=families, include=include, exclude=exclude)
    if verbose_errors and res.errors:
        for name, where, msg in res.errors:
            print(f"[handwriting_features] {name} @ cell {where}: {msg}")
    return res.props


def extract_generic_features(img_source, x_array, y_array, **kw):
    """Only the generic (taxonomy) features."""
    return extract_image_properties(img_source, x_array, y_array, groups=("generic",), **kw)


def extract_pd_features(img_source, x_array, y_array, **kw):
    """Only the PD-specific features."""
    return extract_image_properties(img_source, x_array, y_array, groups=("pd",), **kw)


def output_columns(groups=("generic", "pd"), families=None, include=None,
                   exclude=None, config: FeatureConfig = None, **overrides):
    """Column names produced for a selection -> {feature_name: (columns...)}.
    Handy to split a parquet table into generic / PD blocks."""
    cfg = make_config(config, **overrides)
    return {f.name: f.column_names(cfg)
            for f in select_features(groups, families, include, exclude)}


def list_features(groups=None, families=None):
    """Rows (name, group, family, kind, n_outputs, ref) for documentation."""
    cfg = FeatureConfig()
    return [(f.name, f.group, f.family, f.kind, len(f.output_keys(cfg)), f.ref)
            for f in select_features(groups, families)]
