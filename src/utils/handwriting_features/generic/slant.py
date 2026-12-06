"""
Family 2 - slant.  Sign convention everywhere: degrees from the vertical,
positive = the top of the letter leans to the RIGHT.
"""
import numpy as np

from ..core import NAN, cell_feature, debug_view, f_
from ..skeleton import principal_angles

_ANGLES = np.arange(-45, 46, 3.0)


def _shear_profiles(mask, angles=_ANGLES):
    """Yield (angle, vertical projection profile after shearing by angle)."""
    h, w = mask.shape
    rows, cols = np.nonzero(mask)
    yc = rows - (h - 1) / 2.0
    pad = int(np.ceil(np.tan(np.deg2rad(np.abs(angles).max())) * h / 2.0)) + 1
    for a in angles:
        shifted = cols + pad - np.round(np.tan(np.deg2rad(a)) * yc).astype(np.int64)
        np.clip(shifted, 0, w + 2 * pad - 1, out=shifted)
        yield float(a), np.bincount(shifted, minlength=w + 2 * pad).astype(np.float64)


@cell_feature("slant_shear", group="generic", family="slant", keys=("slant_deg",),
              ref="legacy")
def slant_shear(ctx):
    """(legacy) Shear-search slant: shear angle whose vertical projection
    profile is most peaked (max sum of squares).  NOTE: kept bit-identical to
    the original, whose sign is inverted with respect to its docstring:
    slant_deg > 0 means leaning LEFT unless ``legacy_compat=False``."""
    if not ctx.cfg.compute_slant:
        return {"slant_deg": NAN}
    mask = ctx.crop
    h, w = mask.shape
    if h < 3 or w < 2 or not mask.any():
        return {"slant_deg": NAN}
    best_angle, best_score = NAN, -np.inf
    for a, prof in _shear_profiles(mask):
        s = prof.sum()
        if s <= 0:
            continue
        score = float(((prof / s) ** 2).sum())
        if score > best_score:
            best_score, best_angle = score, a
    if not ctx.cfg.legacy_compat:
        best_angle = -best_angle
    return {"slant_deg": best_angle}


@cell_feature("slant_projection_entropy", group="generic", family="slant",
              keys=("slant_entropy_deg", "slant_entropy_min", "slant_entropy_gain"),
              ref="basapatiHandwritingQualityAssessment2022")
def slant_projection_entropy(ctx):
    """Slant = shear angle with minimum Shannon entropy of the vertical
    projection profile; also the entropy reached and how much shearing
    reduced it with respect to 0 deg (how well-defined the slant is)."""
    mask = ctx.crop
    if mask.shape[0] < 3 or mask.shape[1] < 2:
        return {}
    best, best_e, e0 = NAN, np.inf, NAN
    for a, prof in _shear_profiles(mask):
        q = prof[prof > 0] / prof.sum()
        e = float(-(q * np.log(q)).sum())
        if a == 0:
            e0 = e
        if e < best_e:
            best_e, best = e, a
    # the shear that straightens the strokes is minus their slant
    return {"slant_entropy_deg": f_(-best), "slant_entropy_min": f_(best_e),
            "slant_entropy_gain": f_(e0 - best_e)}


def contour_fragment_angles(ctx, step=None, modulo=180.0):
    """Angles (deg, x right / y up) of contour fragments p[i] -> p[i+step]."""
    step = step or ctx.cfg.contour_step
    out = []
    for c in ctx.contours_unit:
        if c.shape[0] <= 2 * step:
            continue
        v = np.roll(c, -step, axis=0) - c
        out.append(np.degrees(np.arctan2(-v[:, 0], v[:, 1])) % modulo)
    return np.concatenate(out) if out else np.empty(0)


@cell_feature("slant_contour_direction", group="generic", family="slant",
              keys=("slant_contour_deg", "near_vertical_frac"),
              ref="bulacuTextIndependentWriterIdentification2007")
def slant_contour_direction(ctx):
    """Slant from the contour-direction distribution: mean deviation from
    90 deg of the near-vertical (45-135 deg) contour fragments."""
    ang = contour_fragment_angles(ctx)
    if ang.size == 0:
        return {}
    nv = ang[(ang >= 45) & (ang <= 135)]
    return {"slant_contour_deg": f_(90.0 - nv.mean()) if nv.size else NAN,
            "near_vertical_frac": f_(nv.size / ang.size)}


@cell_feature("slant_component_orientation", group="generic", family="slant",
              keys=("slant_cc_deg", "slant_cc_std"),
              ref="makenMethodAutomaticClassification2021")
def slant_component_orientation(ctx):
    """Orientation of the elongated connected components (principal axis,
    elongation > 1.5, within +-60 deg of vertical), area weighted."""
    lab, _, sizes, keep = ctx.components
    sl, wt = [], []
    for cid in keep:
        rr, cc = np.nonzero(lab == cid)
        p = np.stack([rr, cc], axis=1).astype(np.float64)
        x, y = p[:, 1] - p[:, 1].mean(), -(p[:, 0] - p[:, 0].mean())
        ev = np.linalg.eigvalsh(np.cov(np.stack([x, y])) + 1e-9 * np.eye(2))
        if ev[1] / max(ev[0], 1e-9) < 2.25:          # sqrt ratio < 1.5
            continue
        s, _, _ = principal_angles(p)
        if abs(s) <= 60:
            sl.append(s)
            wt.append(sizes[cid - 1])
    if not sl:
        return {}
    sl, wt = np.array(sl), np.array(wt, dtype=np.float64)
    m = np.average(sl, weights=wt)
    return {"slant_cc_deg": f_(m),
            "slant_cc_std": f_(np.sqrt(np.average((sl - m) ** 2, weights=wt)))}


def _draw_slant(ax, crop, deg, color, label):
    if not np.isfinite(deg):
        return
    h, w = crop.shape
    cx, cy = (w - 1) / 2, (h - 1) / 2
    dx = np.tan(np.radians(deg)) * h / 2
    ax.plot([cx - dx, cx + dx], [cy + h / 2, cy - h / 2], color=color, lw=1.5, label=label)


@debug_view("slant_shear")
def _dbg_slant(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray")
    _draw_slant(ax, ctx.crop, values.get("slant_deg", np.nan), "tab:red", "shear")


@debug_view("slant_projection_entropy")
def _dbg_slant_e(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray")
    _draw_slant(ax, ctx.crop, values.get("slant_entropy_deg", np.nan), "tab:orange", "entropy")


@debug_view("slant_contour_direction")
def _dbg_slant_c(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray")
    for c in ctx.contours:
        ax.plot(c[:, 1], c[:, 0], lw=0.7, color="tab:cyan")
    _draw_slant(ax, ctx.crop, values.get("slant_contour_deg", np.nan), "tab:red", "contour")


@debug_view("slant_component_orientation")
def _dbg_slant_cc(ctx, ax, values):
    lab = ctx.components[0]
    ax.imshow(lab, cmap="nipy_spectral", interpolation="nearest")
    _draw_slant(ax, ctx.crop, values.get("slant_cc_deg", np.nan), "white", "cc")
