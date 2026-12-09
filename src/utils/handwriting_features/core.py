"""
Core machinery shared by every feature module.

* ``FeatureConfig``  - every tunable parameter in one place (resolution
  dependent ones are in pixels; defaults are tuned for ~50-70 px cells).
* ``CellContext``    - one non-empty grid cell.  Expensive intermediate
  representations (skeleton, contours, components, skeleton segments, ...)
  are computed lazily and cached, so features that share them pay once.
* registry           - ``cell_feature`` / ``pooled_feature`` / ``image_feature``
  decorators.  Every feature declares its *group* ("generic" or "pd"), its
  *family* (the 8 families of the taxonomy table) and its output keys, so the
  output schema is known without running anything (needed for
  ``default_collate`` and for parquet columns to be stable).

Feature kinds
-------------
cell    fn(ctx) -> dict of scalars.  Computed per cell, then reduced across
        cells with ``cfg.reductions`` -> ``cell_<key>_<reduction>``.
pooled  fn(ctx) -> 1-D array of fixed length.  Pooled across cells:
        pool="pdf"  : counts are summed then normalised -> ``hist_<name>_<i>``
        pool="mean" : vectors are averaged              -> ``vec_<name>_<i>``
image   fn(cells, per_cell, indices, cfg) -> dict of scalars.  Needs several
        cells at once (trends across the writing order, comparisons with the
        first cell, totals).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

NAN = float("nan")

GROUPS = ("generic", "pd")
# Order of the taxonomy table (families 1-8).
FAMILIES = ("layout", "slant", "contour", "texture", "gradient",
            "region", "topology", "allograph")


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass
class FeatureConfig:
    # ---- binarisation / cell filtering (legacy arguments) ---------------- #
    threshold: int = 128
    ink_is_bright: bool = True
    use_otsu: bool = False
    min_ink_pixels: int = 12
    min_component_area: int = 8
    compute_slant: bool = True

    # ---- aggregation ----------------------------------------------------- #
    reductions: tuple = ("mean", "std", "median", "iqr")
    trend_keys: tuple = ("bbox_height", "ink_area", "stroke_width_mean", "fill_ratio")
    trend_min_points: int = 4

    # ---- contour / direction families ------------------------------------ #
    contour_step: int = 3            # fragment length (px) for direction PDFs
    n_directions: int = 12           # bins of the direction PDFs (0-180 deg)
    n_hinge_directions: int = 8      # bins per leg of the hinge PDF (0-360 deg)
    n_cooc_directions: int = 8       # bins per end of the co-occurrence PDF
    edge_window: int = 5             # window of the edge-direction PDF
    micro_window: int = 3            # window of the grid micro-structure
    polygon_tolerance: float = 1.0   # px, polygon approximation of contours
    cold_length_edges: tuple = (4.0, 8.0, 16.0)  # px, COLD length bins
    run_length_bins: int = 15        # run-length histograms: 1..N-1, >=N
    autocorr_lags: int = 10

    # ---- skeleton segmentation (Helsper et al.) ------------------------- #
    junction_margin: int = 1         # skeleton px dropped around forks
    min_segment_length: int = 4      # px  (paper: 0.5 mm)
    ruled_line_length: int = 30      # px, long near-horizontal = ruled line
    ruled_line_max_angle: float = 10.0

    # ---- tremor (template-free adaptation) ------------------------------ #
    tremor_sigma: float = 2.0        # px of arc length for the reference trace
    tremor_lag: int = 3              # "d" of the mean relative tremor
    tremor_min_length: int = 10      # px; shorter paths are skipped

    # ---- critical points (Zhi et al. 2016) ------------------------------- #
    cp_arm: int = 4                  # px arms used to measure a bend
    cp_min_turn: float = 35.0        # deg; smaller turns = smooth curve

    # ---- PD misc ---------------------------------------------------------- #
    density_strips: int = 4
    peak_prominence: float = 1.0

    # ---- texture / gradient ---------------------------------------------- #
    texture_pad: int = 2
    glcm_levels: int = 8
    gabor_frequencies: tuple = (0.1, 0.2)
    hog_size: int = 32
    obif_scales: tuple = (1.0, 2.0)
    obif_epsilon: float = 0.05

    # ---- behaviour ------------------------------------------------------- #
    strict: bool = False             # re-raise feature errors (debugging)
    # Reproduce two quirks of the original extractor so old parquet columns
    # stay comparable.  False fixes them:
    #  * stroke_width_* used a distance transform of the tight crop without
    #    padding -> widths inflated where strokes touch the bounding box;
    #  * slant_deg had the opposite sign of its documentation (> 0 = left).
    legacy_compat: bool = True


# --------------------------------------------------------------------------- #
# small numeric helpers
# --------------------------------------------------------------------------- #
def f_(x) -> float:
    """Plain python float; non-finite -> nan."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return NAN
    return x if np.isfinite(x) else NAN


def mean_std(values):
    if values is None or len(values) == 0:
        return NAN, NAN
    v = np.asarray(values, dtype=np.float64)
    return f_(v.mean()), f_(v.std())


def safe_div(a, b):
    return f_(a / b) if b else NAN


def runs(bool_1d):
    """Lengths of the True runs in a 1-D boolean array."""
    if bool_1d.size == 0 or not bool_1d.any():
        return np.empty(0, dtype=np.int64)
    padded = np.concatenate(([False], bool_1d, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return edges[1::2] - edges[0::2]


def interior_gap_runs(mask_2d, axis=0):
    """Background runs strictly between the first and last ink pixel of each
    row (axis=0) or column (axis=1)."""
    m = mask_2d if axis == 0 else mask_2d.T
    out = []
    for line in m:
        idx = np.flatnonzero(line)
        if idx.size < 2:
            continue
        out.append(runs(~line[idx[0]:idx[-1] + 1]))
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def ink_runs(mask_2d, axis=0):
    m = mask_2d if axis == 0 else mask_2d.T
    out = [runs(line) for line in m if line.any()]
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def binarize(gray_u8, threshold=128, ink_is_bright=True, use_otsu=False):
    """Boolean ink mask from a uint8 grayscale array."""
    if use_otsu:
        # skimage's convention: foreground = image > threshold.  On an already
        # two-tone image threshold_otsu returns the darker value, so ">=" would
        # turn every pixel into ink when the ink is bright.
        from skimage.filters import threshold_otsu
        lo, hi = int(gray_u8.min()), int(gray_u8.max())
        if hi == lo:
            return np.zeros(gray_u8.shape, dtype=bool)
        t = threshold_otsu(gray_u8)
        return gray_u8 > t if ink_is_bright else gray_u8 <= t
    return gray_u8 >= threshold if ink_is_bright else gray_u8 <= threshold


def hist_counts(values, n_bins, lo, hi):
    """Counts of `values` in n_bins equal bins over [lo, hi) (values wrapped
    for angular ranges by the caller)."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return np.zeros(n_bins)
    idx = np.floor((v - lo) / (hi - lo) * n_bins).astype(np.int64)
    idx = np.clip(idx, 0, n_bins - 1)
    return np.bincount(idx, minlength=n_bins).astype(np.float64)


def theil_slope(x, y, min_points=2):
    from scipy.stats import theilslopes
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < min_points or np.ptp(x) == 0:
        return NAN
    return f_(theilslopes(y, x)[0])


# --------------------------------------------------------------------------- #
# per-cell context
# --------------------------------------------------------------------------- #
class CellContext:
    """
    One non-empty cell.

    Coordinates: everything named ``crop`` lives in the tight bounding box of
    the ink (rows down, cols right), which is what the legacy features used.
    ``*_pad`` arrays add ``cfg.texture_pad`` pixels of the cell around the box
    (texture filters need some background around the strokes).
    """

    def __init__(self, gray_cell: np.ndarray, mask_cell: np.ndarray,
                 cfg: FeatureConfig, index: int = -1, origin=(0, 0)):
        self.cfg = cfg
        self.index = index                 # row-major cell index in the grid
        self.origin = origin               # (y0, x0) of the cell in the image
        self.gray_cell = gray_cell         # uint8, raw polarity
        self.mask_cell = mask_cell         # bool, True = ink
        rows, cols = np.nonzero(mask_cell)
        self.r0, self.r1 = int(rows.min()), int(rows.max())
        self.c0, self.c1 = int(cols.min()), int(cols.max())
        self.crop = mask_cell[self.r0:self.r1 + 1, self.c0:self.c1 + 1]
        self.rows_cell, self.cols_cell = rows, cols   # ink coordinates, cell frame
        self.rows = rows - self.r0         # ink coordinates in crop frame
        self.cols = cols - self.c0
        self.ink_area = int(rows.size)
        self.bbox_h = float(self.r1 - self.r0 + 1)
        self.bbox_w = float(self.c1 - self.c0 + 1)

    def cache(self, key, fn):
        """Memoise ``fn(self)`` under ``key`` (lets several registered
        features share one expensive measurement pass)."""
        store = self.__dict__.setdefault("_memo", {})
        if key not in store:
            store[key] = fn(self)
        return store[key]

    # ---- padded views ---------------------------------------------------- #
    @cached_property
    def _pad_slices(self):
        p = self.cfg.texture_pad
        h, w = self.mask_cell.shape
        return (slice(max(self.r0 - p, 0), min(self.r1 + p + 1, h)),
                slice(max(self.c0 - p, 0), min(self.c1 + p + 1, w)))

    @cached_property
    def mask_pad(self):
        return self.mask_cell[self._pad_slices]

    @cached_property
    def gray_pad(self):
        """Float image in [0, 1] with ink BRIGHT, whatever the input polarity."""
        g = self.gray_cell[self._pad_slices].astype(np.float64) / 255.0
        return g if self.cfg.ink_is_bright else 1.0 - g

    @cached_property
    def gray_pad_u8(self):
        return np.round(self.gray_pad * 255).astype(np.uint8)

    @cached_property
    def texture_region(self):
        """Pixels used by texture statistics: ink dilated by one pixel (keeps
        the flat background from dominating LBP / oBIF histograms)."""
        return ndi.binary_dilation(self.mask_pad, iterations=1)

    # ---- connected components ------------------------------------------- #
    @cached_property
    def components(self):
        from skimage.measure import label
        lab, n_raw = label(self.crop, connectivity=2, return_num=True)
        if n_raw:
            sizes = np.bincount(lab.ravel())[1:]
            keep_ids = np.flatnonzero(sizes >= self.cfg.min_component_area) + 1
        else:
            sizes, keep_ids = np.empty(0), np.empty(0, dtype=int)
        return lab, int(n_raw), sizes, keep_ids

    @property
    def n_comp(self):
        return int(self.components[3].size)

    # ---- distance / skeleton -------------------------------------------- #
    @cached_property
    def dist(self):
        """Distance to the nearest background pixel (crop padded by 1 px, so
        strokes touching the bounding box are measured correctly)."""
        return ndi.distance_transform_edt(np.pad(self.crop, 1))[1:-1, 1:-1]

    @cached_property
    def dist_unpadded(self):
        """Original (biased) distance transform, used only when
        ``cfg.legacy_compat`` is True."""
        return ndi.distance_transform_edt(self.crop)

    @cached_property
    def skeleton(self):
        from skimage.morphology import skeletonize
        return skeletonize(self.crop)

    @cached_property
    def skeleton_length(self):
        return float(self.skeleton.sum())

    @cached_property
    def skel_neighbours(self):
        from .skeleton import neighbour_count
        return neighbour_count(self.skeleton)

    @cached_property
    def skel_codes(self):
        from .skeleton import neighbour_codes
        return neighbour_codes(self.skeleton)

    @cached_property
    def segments(self):
        """Ordered skeleton paths between end/fork points (all of them, before
        any Helsper-style filtering)."""
        from .skeleton import segment_skeleton
        return segment_skeleton(self.skeleton, junction_margin=self.cfg.junction_margin)

    # ---- contours / boundary -------------------------------------------- #
    @cached_property
    def contours(self):
        """Sub-pixel closed contours (marching squares), crop frame."""
        from skimage.measure import find_contours
        padded = np.pad(self.crop.astype(np.float64), 1)
        try:
            cs = find_contours(padded, 0.5)
        except Exception:
            return []
        return [c - 1.0 for c in cs]

    @cached_property
    def contours_unit(self):
        """Contours resampled at unit arc length (closed)."""
        from .skeleton import resample_path
        out = []
        for c in self.contours:
            if c.shape[0] < 4:
                continue
            r = resample_path(c, step=1.0, closed=True)
            if r.shape[0] >= 4:
                out.append(r)
        return out

    @cached_property
    def boundary(self):
        """Ink pixels with at least one 8-neighbour in the background."""
        er = ndi.binary_erosion(self.crop, structure=np.ones((3, 3)), border_value=0)
        return self.crop & ~er

    @cached_property
    def edge_direction(self):
        """Local edge orientation (deg, 0-180, x right / y up) at every pixel,
        from the gradient of the lightly smoothed mask."""
        m = np.pad(self.crop.astype(np.float64), 1)
        s = ndi.gaussian_filter(m, 1.0)
        gy = ndi.sobel(s, axis=0)
        gx = ndi.sobel(s, axis=1)
        # gradient is (gx, -gy) in y-up coords; edge is perpendicular to it
        ang = (np.degrees(np.arctan2(-gy, gx)) + 90.0) % 180.0
        return ang[1:-1, 1:-1]

    # ---- holes ------------------------------------------------------------ #
    @cached_property
    def holes(self):
        from skimage.measure import label
        filled = ndi.binary_fill_holes(self.crop)
        hole_mask = filled & ~self.crop
        lab, n = label(hole_mask, connectivity=1, return_num=True)
        return lab, int(n)

    # ---- shared legacy contour statistics -------------------------------- #
    @cached_property
    def legacy_contour_stats(self):
        return legacy_contour_features(self.crop)


def legacy_contour_features(mask, smooth_sigma=2.0, min_contour_points=12):
    """Verbatim port of the original ``_contour_features`` (kept identical so
    previously extracted parquet columns stay comparable)."""
    from skimage.measure import find_contours
    nan4 = {"curvature_mean_abs": NAN, "contour_reversals_per_px": NAN,
            "contour_jitter_rms": NAN, "contour_length": NAN}
    padded = np.pad(mask.astype(np.float64), 1)
    try:
        contours = find_contours(padded, 0.5)
    except Exception:
        return nan4
    tot_len = tot_abs_dtheta = jitter_sq_sum = 0.0
    tot_reversals = jitter_n = 0
    for c in contours:
        if c.shape[0] < min_contour_points:
            continue
        d = np.diff(c, axis=0)
        seg = np.hypot(d[:, 0], d[:, 1])
        keep = seg > 1e-9
        if keep.sum() < min_contour_points - 1:
            continue
        d, seg = d[keep], seg[keep]
        theta = np.arctan2(d[:, 0], d[:, 1])
        dtheta = np.diff(theta)
        dtheta = (dtheta + np.pi) % (2 * np.pi) - np.pi
        tot_len += float(seg.sum())
        tot_abs_dtheta += float(np.abs(dtheta).sum())
        sign = np.sign(dtheta)
        sign = sign[sign != 0]
        if sign.size > 1:
            tot_reversals += int((np.diff(sign) != 0).sum())
        sm = np.stack([ndi.gaussian_filter1d(c[:, k], smooth_sigma, mode="wrap")
                       for k in range(2)], axis=1)
        resid = np.hypot(*(c - sm).T)
        jitter_sq_sum += float((resid ** 2).sum())
        jitter_n += resid.size
    if tot_len <= 0:
        return nan4
    return {
        "curvature_mean_abs": f_(tot_abs_dtheta / tot_len),
        "contour_reversals_per_px": f_(tot_reversals / tot_len),
        "contour_jitter_rms": f_(np.sqrt(jitter_sq_sum / jitter_n)) if jitter_n else NAN,
        "contour_length": f_(tot_len),
    }


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Feature:
    name: str
    group: str                      # "generic" | "pd"
    family: str                     # one of FAMILIES
    kind: str                       # "cell" | "pooled" | "image"
    fn: Callable
    keys: object = None             # tuple or callable(cfg) -> tuple
    size: object = None             # pooled: int or callable(cfg) -> int
    pool: str = "pdf"               # pooled: "pdf" | "mean"
    ref: str = ""                   # citation key(s) from the thesis
    note: str = ""                  # adaptation notes

    def output_keys(self, cfg: FeatureConfig) -> tuple:
        if self.kind == "pooled":
            n = self.size(cfg) if callable(self.size) else self.size
            return tuple(f"{self.name}_{i}" for i in range(int(n)))
        k = self.keys(cfg) if callable(self.keys) else self.keys
        return tuple(k)

    def column_names(self, cfg: FeatureConfig) -> tuple:
        """Names of the columns this feature contributes to the final dict."""
        keys = self.output_keys(cfg)
        if self.kind == "cell":
            return tuple(f"cell_{k}_{r}" for k in keys for r in cfg.reductions)
        if self.kind == "pooled":
            prefix = "hist_" if self.pool == "pdf" else "vec_"
            return tuple(prefix + k for k in keys)
        return keys


FEATURES: dict[str, Feature] = {}
DEBUG_VIEWS: dict[str, Callable] = {}
DEBUG_LEGENDS: dict[str, str] = {}


def _register(feat: Feature):
    if feat.group not in GROUPS:
        raise ValueError(f"{feat.name}: unknown group {feat.group}")
    if feat.family not in FAMILIES:
        raise ValueError(f"{feat.name}: unknown family {feat.family}")
    if feat.name in FEATURES:
        raise ValueError(f"feature {feat.name!r} registered twice")
    FEATURES[feat.name] = feat


def cell_feature(name, *, group, family, keys, ref="", note=""):
    def deco(fn):
        _register(Feature(name, group, family, "cell", fn,
                          keys=keys if callable(keys) else tuple(keys),
                          ref=ref, note=note or (fn.__doc__ or "").strip()))
        return fn
    return deco


def pooled_feature(name, *, group, family, size, pool="pdf", ref="", note=""):
    def deco(fn):
        _register(Feature(name, group, family, "pooled", fn, size=size, pool=pool,
                          ref=ref, note=note or (fn.__doc__ or "").strip()))
        return fn
    return deco


def image_feature(name, *, group, family, keys, ref="", note=""):
    def deco(fn):
        _register(Feature(name, group, family, "image", fn,
                          keys=keys if callable(keys) else tuple(keys),
                          ref=ref, note=note or (fn.__doc__ or "").strip()))
        return fn
    return deco


def debug_view(name, legend=""):
    """Attach a plotting helper ``fn(ctx, ax, values)`` to a feature, used by
    ``src/scripts/inspect_features.py``; ``legend`` is shown once per figure."""
    def deco(fn):
        DEBUG_VIEWS[name] = fn
        DEBUG_LEGENDS[name] = legend
        return fn
    return deco


def select_features(groups: Optional[Sequence[str]] = None,
                    families: Optional[Sequence[str]] = None,
                    include: Optional[Sequence[str]] = None,
                    exclude: Optional[Sequence[str]] = None) -> list:
    """Features in registration order.  ``include`` (exact names) overrides
    ``groups``/``families``; ``exclude`` always applies."""
    from . import generic, pd  # noqa: F401  (populate the registry)
    if include:
        unknown = [n for n in include if n not in FEATURES]
        if unknown:
            raise KeyError(f"unknown feature(s): {unknown}")
        sel = [f for f in FEATURES.values() if f.name in set(include)]
    else:
        sel = [f for f in FEATURES.values()
               if (groups is None or f.group in groups)
               and (families is None or f.family in families)]
    if exclude:
        sel = [f for f in sel if f.name not in set(exclude)]
    return sel


def cell_value(ctx: CellContext, key: str, per_cell_values: dict = None):
    """Value of a per-cell scalar ``key`` for one cell: taken from the
    already computed values if present, otherwise computed on demand with
    the registered feature that produces it (lets image features such as
    ``trends`` work when their inputs were not selected)."""
    if per_cell_values is not None and key in per_cell_values:
        return per_cell_values[key]
    from . import generic, pd  # noqa: F401
    for f in FEATURES.values():
        if f.kind == "cell" and key in f.output_keys(ctx.cfg):
            res = ctx.cache(("feature", f.name), lambda c: f.fn(c) or {})
            return f_(res.get(key, NAN))
    return NAN
