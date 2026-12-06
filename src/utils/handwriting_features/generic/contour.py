"""
Family 3 - contour and stroke direction.

Most of these are probability distributions (PDFs): they are registered as
``pooled`` features, i.e. the per-cell counts are summed over all cells of
the image and normalised once (a cell with more ink contributes more), which
is how Bulacu & Schomaker compute them on a whole page.
"""
import numpy as np
from scipy import ndimage as ndi

from ..core import (cell_feature, debug_view, f_, hist_counts, mean_std,
                    pooled_feature)
from .slant import contour_fragment_angles


# --------------------------------------------------------------------------- #
# legacy contour statistics
# --------------------------------------------------------------------------- #
@cell_feature("contour_curvature", group="generic", family="contour",
              keys=("curvature_mean_abs", "contour_reversals_per_px", "contour_length"),
              ref="legacy")
def contour_curvature(ctx):
    """(legacy) Mean absolute turning angle per px of contour, direction
    reversals per px, total contour length."""
    s = ctx.legacy_contour_stats
    return {k: s[k] for k in ("curvature_mean_abs", "contour_reversals_per_px",
                              "contour_length")}


# --------------------------------------------------------------------------- #
# Bulacu & Schomaker 2007 (f1, f2, f3h/f3v)
# --------------------------------------------------------------------------- #
@pooled_feature("contour_direction_pdf", group="generic", family="contour",
                size=lambda c: c.n_directions,
                ref="bulacuTextIndependentWriterIdentification2007")
def contour_direction_pdf(ctx):
    """f1: histogram of the direction (0-180 deg) of contour fragments of
    ``contour_step`` px."""
    n = ctx.cfg.n_directions
    return hist_counts(contour_fragment_angles(ctx), n, 0.0, 180.0)


@pooled_feature("contour_hinge_pdf", group="generic", family="contour",
                size=lambda c: c.n_hinge_directions ** 2,
                ref="bulacuTextIndependentWriterIdentification2007,gattalHandwritingBasedGender2020,djeddiWriterRecognitionArabic2012")
def contour_hinge_pdf(ctx):
    """f2: joint PDF of the directions (0-360 deg) of the two contour legs
    of ``contour_step`` px meeting at each contour point (direction and
    curvature together)."""
    n, s = ctx.cfg.n_hinge_directions, ctx.cfg.contour_step
    out = np.zeros(n * n)
    for c in ctx.contours_unit:
        if c.shape[0] <= 2 * s:
            continue
        a = np.roll(c, -s, axis=0) - c
        b = np.roll(c, s, axis=0) - c
        p1 = np.degrees(np.arctan2(-a[:, 0], a[:, 1])) % 360.0
        p2 = np.degrees(np.arctan2(-b[:, 0], b[:, 1])) % 360.0
        i1 = np.minimum((p1 / 360.0 * n).astype(int), n - 1)
        i2 = np.minimum((p2 / 360.0 * n).astype(int), n - 1)
        out += np.bincount(i1 * n + i2, minlength=n * n)
    return out


def _gap_ends(mask):
    """(row, left_ink_col, right_ink_col) of every interior background run of
    every row (row-wise gaps bounded by ink on both sides)."""
    out = []
    for r, line in enumerate(mask):
        idx = np.flatnonzero(line)
        if idx.size < 2:
            continue
        d = np.diff(idx)
        g = np.flatnonzero(d > 1)
        for k in g:
            out.append((r, idx[k], idx[k + 1]))
    return out


def _cooc(ctx, axis):
    n = ctx.cfg.n_cooc_directions
    ang = ctx.edge_direction
    m = ctx.crop
    if axis == 1:
        m, ang = m.T, ang.T
    out = np.zeros(n * n)
    for r, a, b in _gap_ends(m):
        i = min(int(ang[r, a] / 180.0 * n), n - 1)
        j = min(int(ang[r, b] / 180.0 * n), n - 1)
        out[i * n + j] += 1
    return out


@pooled_feature("direction_cooc_h_pdf", group="generic", family="contour",
                size=lambda c: c.n_cooc_directions ** 2,
                ref="bulacuTextIndependentWriterIdentification2007")
def direction_cooc_h_pdf(ctx):
    """f3h: joint PDF of the edge directions at the two ends of each
    horizontal background run between two strokes."""
    return _cooc(ctx, 0)


@pooled_feature("direction_cooc_v_pdf", group="generic", family="contour",
                size=lambda c: c.n_cooc_directions ** 2,
                ref="bulacuTextIndependentWriterIdentification2007")
def direction_cooc_v_pdf(ctx):
    """f3v: as f3h for vertical background runs."""
    return _cooc(ctx, 1)


# --------------------------------------------------------------------------- #
# Hassaine / Al-Maadeed window based contour features
# --------------------------------------------------------------------------- #
def ring_offsets(w):
    """Offsets of the boundary of a w x w window, clockwise from top-left."""
    r = w // 2
    top = [(-r, c) for c in range(-r, r + 1)]
    right = [(rr, r) for rr in range(-r + 1, r + 1)]
    bottom = [(r, c) for c in range(r - 1, -r - 1, -1)]
    left = [(rr, -r) for rr in range(r - 1, -r, -1)]
    return top + right + bottom + left


def shifted(mask, dr, dc, pad):
    """mask shifted so that out[r, c] = mask[r + dr, c + dc] (zero outside)."""
    P = np.pad(mask, pad)
    h, w = mask.shape
    return P[pad + dr:pad + dr + h, pad + dc:pad + dc + w]


@pooled_feature("edge_window_pdf", group="generic", family="contour",
                size=lambda c: 4 * (c.edge_window - 1),
                ref="al-maadeedAutomaticHandednessDetection2013,hassaineSetGeometricalFeatures2012")
def edge_window_pdf(ctx):
    """Edge-direction PDF: centre an n x n window on each contour pixel and
    count which positions of the window boundary hold contour pixels."""
    B = ctx.boundary
    w = ctx.cfg.edge_window
    return np.array([(B & shifted(B, dr, dc, w)).sum() for dr, dc in ring_offsets(w)],
                    dtype=np.float64)


@pooled_feature("chain_code_pdf", group="generic", family="contour", size=8,
                ref="al-maadeedAutomaticHandednessDetection2013,tanMultifeatureSelectionHandwriting2016,hassaineSetGeometricalFeatures2012")
def chain_code_pdf(ctx):
    """Freeman chain-code histogram (8 directions) along the contours."""
    out = np.zeros(8)
    for codes in _chain_codes(ctx):
        out += np.bincount(codes, minlength=8)
    return out


@pooled_feature("chain_code_pair_pdf", group="generic", family="contour", size=64,
                ref="al-maadeedAutomaticHandednessDetection2013,tanMultifeatureSelectionHandwriting2016")
def chain_code_pair_pdf(ctx):
    """Histogram of pairs of consecutive chain codes (2nd order)."""
    out = np.zeros(64)
    for codes in _chain_codes(ctx):
        if codes.size > 1:
            pair = codes * 8 + np.roll(codes, -1)
            out += np.bincount(pair, minlength=64)
    return out


def _chain_codes(ctx):
    for c in ctx.contours_unit:
        p = np.round(c).astype(np.int64)
        keep = np.any(p != np.roll(p, 1, axis=0), axis=1)
        p = p[keep]
        if p.shape[0] < 3:
            continue
        d = np.roll(p, -1, axis=0) - p
        ok = np.abs(d).max(axis=1) == 1
        d = d[ok]
        yield (np.round(np.degrees(np.arctan2(-d[:, 0], d[:, 1])) / 45.0).astype(int)) % 8


@pooled_feature("edge_curvature_pdf", group="generic", family="contour", size=10,
                ref="hassaineSetGeometricalFeatures2012,al-maadeedAutomaticHandednessDetection2013,al-maadeedNovelApproachHandedness2016")
def edge_curvature_pdf(ctx):
    """Curvature as ink density in a 5x5 window around each contour pixel
    (convex ~ low density, concave ~ high), 10 bins over [0, 1]."""
    dens = ndi.uniform_filter(ctx.crop.astype(np.float64), size=5, mode="constant")
    return hist_counts(dens[ctx.boundary], 10, 0.0, 1.0 + 1e-9)


# --------------------------------------------------------------------------- #
# polygon approximation: COLD and polygon statistics
# --------------------------------------------------------------------------- #
def _polygons(ctx):
    from skimage.measure import approximate_polygon

    def fn(ctx):
        out = []
        for c in ctx.contours:
            if c.shape[0] < 4:
                continue
            v = approximate_polygon(c, tolerance=ctx.cfg.polygon_tolerance)
            if v.shape[0] >= 3:
                if np.allclose(v[0], v[-1]):
                    v = v[:-1]
                out.append(v)
        return out
    return ctx.cache("polygons", fn)


def _cold_size(cfg):
    return 8 * (len(cfg.cold_length_edges) + 1)


@pooled_feature("cold_pdf", group="generic", family="contour", size=_cold_size,
                ref="heWriterIdentificationUsing2017,gattalHandwritingBasedGender2020")
def cold_pdf(ctx):
    """Cloud of Line Distribution: contours approximated by straight lines;
    joint (8 orientations x length bins) histogram of the lines joining
    dominant points k = 1..3 apart."""
    edges = np.asarray(ctx.cfg.cold_length_edges, dtype=np.float64)
    nl = edges.size + 1
    out = np.zeros(8 * nl)
    for v in _polygons(ctx):
        n = v.shape[0]
        for k in (1, 2, 3):
            if k >= n:
                break
            d = np.roll(v, -k, axis=0) - v
            L = np.hypot(d[:, 0], d[:, 1])
            a = np.degrees(np.arctan2(-d[:, 0], d[:, 1])) % 180.0
            ia = np.minimum((a / 22.5).astype(int), 7)
            il = np.searchsorted(edges, L, side="right")
            out += np.bincount(ia * nl + il, minlength=8 * nl)
    return out


@cell_feature("polygon_stats", group="generic", family="contour",
              keys=("poly_vertices_per_100px", "poly_seg_len_mean", "poly_seg_len_std",
                    "poly_turn_angle_mean"),
              ref="tanMultifeatureSelectionHandwriting2016")
def polygon_stats(ctx):
    """Polygon approximation of the strokes: vertex density, edge lengths and
    mean absolute turning angle at the vertices."""
    polys = _polygons(ctx)
    if not polys:
        return {}
    lens, turns, nv = [], [], 0
    for v in polys:
        d = np.roll(v, -1, axis=0) - v
        lens.append(np.hypot(d[:, 0], d[:, 1]))
        a = np.arctan2(-d[:, 0], d[:, 1])
        t = np.diff(np.concatenate([a, a[:1]]))
        turns.append(np.abs((t + np.pi) % (2 * np.pi) - np.pi))
        nv += v.shape[0]
    lens = np.concatenate(lens)
    m, s = mean_std(lens)
    return {"poly_vertices_per_100px": f_(100.0 * nv / lens.sum()),
            "poly_seg_len_mean": m, "poly_seg_len_std": s,
            "poly_turn_angle_mean": f_(np.degrees(np.concatenate(turns).mean()))}


# --------------------------------------------------------------------------- #
# skeleton tangent, tortuosity
# --------------------------------------------------------------------------- #
def skeleton_tangent_angles(skel, win=5):
    """Tangent orientation (deg, 0-180) at each skeleton pixel from the local
    second moments of the skeleton inside a win x win window."""
    s = skel.astype(np.float64)
    rr, cc = np.mgrid[0:s.shape[0], 0:s.shape[1]].astype(np.float64)
    x, y = cc, -rr

    def box(a):
        return ndi.uniform_filter(a, size=win, mode="constant")

    n = box(s)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = box(s * x) / n, box(s * y) / n
        cxx = box(s * x * x) / n - mx ** 2
        cyy = box(s * y * y) / n - my ** 2
        cxy = box(s * x * y) / n - mx * my
        ang = np.degrees(0.5 * np.arctan2(2 * cxy, cxx - cyy)) % 180.0
    return ang[skel]


@pooled_feature("skeleton_tangent_pdf", group="generic", family="contour",
                size=lambda c: c.n_directions,
                ref="hassaineSetGeometricalFeatures2012,al-maadeedAutomaticHandednessDetection2013")
def skeleton_tangent_pdf(ctx):
    """Histogram of the tangent direction at every skeleton pixel."""
    if not ctx.skeleton.any():
        return np.zeros(ctx.cfg.n_directions)
    a = skeleton_tangent_angles(ctx.skeleton)
    return hist_counts(a[np.isfinite(a)], ctx.cfg.n_directions, 0.0, 180.0)


_DIR_STRUCTS = {
    "h": np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]]),
    "v": np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]]),
    "d1": np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]]),   # /
    "d2": np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),   # \
}


def straight_run_lengths(mask):
    """Per-pixel length (px) of the longest straight ink run through it along
    the 4 principal directions -> (H, W, 4) array (order h, v, d1, d2)."""
    out = []
    for name, st in _DIR_STRUCTS.items():
        lab, n = ndi.label(mask, structure=st)
        size = np.bincount(lab.ravel()).astype(np.float64)
        size[0] = 0
        L = size[lab] * (np.sqrt(2.0) if name.startswith("d") else 1.0)
        out.append(L)
    return np.stack(out, axis=-1)


@cell_feature("tortuosity", group="generic", family="contour",
              keys=("tort_len_mean", "tort_len_std", "tort_len_p90",
                    "tort_dir_h", "tort_dir_v", "tort_dir_d1", "tort_dir_d2"),
              ref="hassaineSetGeometricalFeatures2012,al-maadeedAutomaticHandednessDetection2013",
              note="4 directions instead of a continuous search (cells are small).")
def tortuosity(ctx):
    """For each ink pixel, the longest straight segment through it that stays
    in the ink (4 directions): statistics of that length and the fraction of
    pixels whose longest segment is h / v / diagonal.  Smooth fast writing
    -> long segments; twisted slow writing -> short ones."""
    L = straight_run_lengths(ctx.crop)[ctx.crop]
    best = L.max(axis=1)
    arg = L.argmax(axis=1)
    frac = np.bincount(arg, minlength=4) / max(arg.size, 1)
    m, s = mean_std(best)
    return {"tort_len_mean": m, "tort_len_std": s,
            "tort_len_p90": f_(np.percentile(best, 90)),
            "tort_dir_h": f_(frac[0]), "tort_dir_v": f_(frac[1]),
            "tort_dir_d1": f_(frac[2]), "tort_dir_d2": f_(frac[3])}


@debug_view("tortuosity")
def _dbg_tort(ctx, ax, values):
    L = straight_run_lengths(ctx.crop).max(axis=-1)
    ax.imshow(np.where(ctx.crop, L, np.nan), cmap="viridis")


@debug_view("skeleton_tangent_pdf")
def _dbg_tangent(ctx, ax, values):
    ang = np.full(ctx.crop.shape, np.nan)
    ang[ctx.skeleton] = skeleton_tangent_angles(ctx.skeleton)
    ax.imshow(ctx.crop, cmap="gray", alpha=0.4)
    ax.imshow(ang, cmap="hsv", vmin=0, vmax=180, interpolation="nearest")


@debug_view("cold_pdf")
def _dbg_cold(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray")
    for v in _polygons(ctx):
        vv = np.vstack([v, v[:1]])
        ax.plot(vv[:, 1], vv[:, 0], "-o", ms=2, lw=1, color="tab:orange")


@debug_view("polygon_stats")
def _dbg_poly(ctx, ax, values):
    _dbg_cold(ctx, ax, values)


@debug_view("edge_curvature_pdf")
def _dbg_edge_curv(ctx, ax, values):
    dens = ndi.uniform_filter(ctx.crop.astype(np.float64), size=5, mode="constant")
    ax.imshow(ctx.crop, cmap="gray", alpha=0.4)
    ax.imshow(np.where(ctx.boundary, dens, np.nan), cmap="coolwarm", vmin=0, vmax=1)
