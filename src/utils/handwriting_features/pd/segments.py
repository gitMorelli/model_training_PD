"""
Helsper et al. (1996) per-segment features ("preclinical" PD handwriting).

Segmentation (``skeleton.segment_skeleton``): thin the ink, cut at end and
fork pixels and drop ``junction_margin`` px around forks.  Then, as in the
paper, segments shorter than ``min_segment_length`` (0.5 mm in the paper) and
long near-horizontal segments (ruled lines) are discarded.  Differences from
the paper: skimage thinning replaces the Safe Point Thinning Algorithm, and
the global threshold / 3x3 majority filter step is the shared binarisation.

Helsper et al. report that preclinical writing has more discontinuous
segments, less variation between small and large segments and fewer
garlands -> ``pd_seg_per_100_skel_px``, ``pd_seg_length_cv``,
``pd_seg_garland_frac``.
"""
import numpy as np

from ..core import NAN, cell_feature, debug_view, f_
from ..skeleton import principal_angles, shoelace

_REF = "helsper1996preclinical"


def kept_segments(ctx):
    cfg = ctx.cfg

    def fn(ctx):
        out = []
        for s in ctx.segments:
            if s.length < cfg.min_segment_length or s.n < 3:
                continue
            _, horiz, resid = principal_angles(s.path)
            if (abs(horiz) <= cfg.ruled_line_max_angle and s.length >= cfg.ruled_line_length
                    and resid <= 1.5):
                continue                                   # long straight horizontal = ruled line
            out.append(s)
        return out
    return ctx.cache("helsper_segments", fn)


def _is_loop(s):
    if s.closed:
        return True
    gap = np.hypot(*(s.path[0] - s.path[-1]))
    return s.length >= 8 and gap <= max(2.0, 0.15 * s.length)


def measure_segments(ctx):
    """One row of measurements per kept segment (cached)."""
    def fn(ctx):
        rows = []
        for s in kept_segments(ctx):
            p = s.path
            slant, horiz, resid = principal_angles(p)
            L = s.length
            xy = np.stack([p[:, 1], -p[:, 0]], axis=1)
            loop = _is_loop(s)
            r = dict(length=L, slant=slant, horiz=horiz, loop=loop,
                     straight_err=resid / L,
                     width=float(2.0 * ctx.dist[p[:, 0].astype(int), p[:, 1].astype(int)].mean()),
                     arched=NAN, loop_area=NAN, xy=xy)
            if loop:
                r["loop_area"] = np.sqrt(abs(shoelace(xy))) / L
            elif abs(horiz) <= 45:
                q = xy if xy[-1, 0] >= xy[0, 0] else xy[::-1]
                A = shoelace(q)                 # path + closing chord
                r["arched"] = (1.0 if A < 0 else -1.0) * np.sqrt(abs(A)) / L
            rows.append(r)
        # normalised horizontal / vertical size after removing the mean slant
        sl = [r["slant"] for r in rows if abs(r["slant"]) <= 45 and not r["loop"]]
        a = np.radians(np.mean(sl)) if sl else 0.0
        for r in rows:
            x, y = r["xy"][:, 0], r["xy"][:, 1]
            xd = x - (y - y.mean()) * np.tan(a)
            r["hsize"] = np.ptp(xd) / r["length"]
            r["vsize"] = np.ptp(y) / r["length"]
        return rows
    return ctx.cache("helsper_rows", fn)


def _m(rows, key, cond=None):
    v = np.array([r[key] for r in rows if (cond is None or cond(r))], dtype=np.float64)
    v = v[np.isfinite(v)]
    return v


@cell_feature("pd_segment_slant", group="pd", family="slant",
              keys=("pd_seg_slant_mean", "pd_seg_slant_std"), ref=_REF)
def pd_segment_slant(ctx):
    """Orientation of each segment's regression line, for (non-loop)
    segments within +-45 deg of vertical (> 0 = leaning right)."""
    v = _m(measure_segments(ctx), "slant", lambda r: abs(r["slant"]) <= 45 and not r["loop"])
    if v.size == 0:
        return {}
    return {"pd_seg_slant_mean": f_(v.mean()), "pd_seg_slant_std": f_(v.std())}


@cell_feature("pd_segment_shape", group="pd", family="contour",
              keys=("pd_seg_straightness_err_mean", "pd_seg_archedness_mean",
                    "pd_seg_arcade_mean", "pd_seg_garland_mean", "pd_seg_garland_frac"),
              ref=_REF)
def pd_segment_shape(ctx):
    """Normalised straightness error (RMS distance to the regression line /
    length) and normalised archedness (sqrt of the area between segment and
    chord / length; > 0 arcade, < 0 garland; half circle = +-0.40) of the
    non-loop segments within +-45 deg of horizontal; arcade and garland parts
    separately and the share of garlands."""
    rows = measure_segments(ctx)
    out = {}
    se = _m(rows, "straight_err")
    if se.size:
        out["pd_seg_straightness_err_mean"] = f_(se.mean())
    a = _m(rows, "arched")
    if a.size:
        out.update(pd_seg_archedness_mean=f_(a.mean()),
                   pd_seg_arcade_mean=f_(np.maximum(a, 0).mean()),
                   pd_seg_garland_mean=f_(np.maximum(-a, 0).mean()),
                   pd_seg_garland_frac=f_((a < 0).mean()))
    return out


@cell_feature("pd_segment_size", group="pd", family="region",
              keys=("pd_seg_count", "pd_seg_per_100_skel_px", "pd_seg_length_mean",
                    "pd_seg_length_cv", "pd_seg_width_mean", "pd_seg_hsize_mean",
                    "pd_seg_vsize_mean", "pd_seg_loop_area_mean"),
              ref=_REF)
def pd_segment_size(ctx):
    """Segment count / density, length (skeleton px) and its coefficient of
    variation, width (stroke width before thinning), normalised horizontal
    (after de-slanting) and vertical size, normalised loop area (circle =
    0.28)."""
    rows = measure_segments(ctx)
    L = _m(rows, "length")
    out = {"pd_seg_count": float(L.size),
           "pd_seg_per_100_skel_px": f_(100.0 * L.size / ctx.skeleton_length)
           if ctx.skeleton_length else NAN}
    if L.size:
        out.update(pd_seg_length_mean=f_(L.mean()), pd_seg_length_cv=f_(L.std() / L.mean()),
                   pd_seg_width_mean=f_(_m(rows, "width").mean()),
                   pd_seg_hsize_mean=f_(_m(rows, "hsize").mean()),
                   pd_seg_vsize_mean=f_(_m(rows, "vsize").mean()))
    la = _m(rows, "loop_area")
    if la.size:
        out["pd_seg_loop_area_mean"] = f_(la.mean())
    return out


def _dbg_segments(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray", alpha=0.35)
    kept = {id(s) for s in kept_segments(ctx)}
    for s in ctx.segments:
        if id(s) not in kept:
            ax.plot(s.path[:, 1], s.path[:, 0], ":", color="0.5", lw=1)
    for r, s in zip(measure_segments(ctx), kept_segments(ctx)):
        if r["loop"]:
            c = "tab:purple"
        elif np.isfinite(r["arched"]):
            c = "tab:red" if r["arched"] > 0 else "tab:blue"
        else:
            c = "tab:green"
        ax.plot(s.path[:, 1], s.path[:, 0], color=c, lw=2)


for _n in ("pd_segment_slant", "pd_segment_shape", "pd_segment_size"):
    debug_view(_n, legend="red arcade, blue garland, green near-vertical, purple loop, "
                          "dotted grey = dropped (short / ruled line)")(_dbg_segments)
