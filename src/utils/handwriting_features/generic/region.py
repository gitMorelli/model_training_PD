"""
Family 6 - region and shape descriptors (absolute pixels, see the design
contract in ``__init__``).
"""
from math import factorial

import numpy as np

from ..core import NAN, cell_feature, debug_view, f_, mean_std


# --------------------------------------------------------------------------- #
# legacy blocks (key names and values unchanged)
# --------------------------------------------------------------------------- #
@cell_feature("basic_size", group="generic", family="region",
              keys=("bbox_height", "bbox_width", "bbox_width_per_comp", "bbox_aspect",
                    "ink_area", "ink_area_per_comp", "fill_ratio"),
              ref="legacy,gornaleBehavioralBiometricData2021,basapatiHandwritingQualityAssessment2022")
def basic_size(ctx):
    """(legacy) Bounding-box size, ink area (pixel count) and fill ratio."""
    nc = max(ctx.n_comp, 1)
    return {"bbox_height": ctx.bbox_h, "bbox_width": ctx.bbox_w,
            "bbox_width_per_comp": f_(ctx.bbox_w / nc),
            "bbox_aspect": f_(ctx.bbox_h / ctx.bbox_w),
            "ink_area": float(ctx.ink_area),
            "ink_area_per_comp": f_(ctx.ink_area / nc),
            "fill_ratio": f_(ctx.ink_area / (ctx.bbox_h * ctx.bbox_w))}


@cell_feature("second_moments", group="generic", family="region",
              keys=("sigma_x", "sigma_y", "sigma_xy", "moment_orientation_deg", "sigma_x_per_comp"),
              ref="legacy")
def second_moments(ctx):
    """(legacy) Second central moments of the ink pixels (px)."""
    rf, cf = ctx.rows_cell.astype(np.float64), ctx.cols_cell.astype(np.float64)
    sx, sy = float(cf.std()), float(rf.std())
    sxy = float(((cf - cf.mean()) * (rf - rf.mean())).mean())
    out = {"sigma_x": f_(sx), "sigma_y": f_(sy), "sigma_xy": f_(sxy),
           "moment_orientation_deg": f_(np.rad2deg(0.5 * np.arctan2(2 * sxy, (sx ** 2 - sy ** 2))))}
    lab, _, _, keep = ctx.components
    if keep.size:
        out["sigma_x_per_comp"] = f_(np.mean([np.nonzero(lab == cid)[1].astype(np.float64).std()
                                              for cid in keep]))
    else:
        out["sigma_x_per_comp"] = NAN
    return out


@cell_feature("stroke_width", group="generic", family="region",
              keys=("skeleton_length", "skeleton_len_per_ink_area", "stroke_width_mean",
                    "stroke_width_std", "stroke_width_cv", "stroke_width_p10",
                    "stroke_width_p90", "ink_area_per_skel_px"),
              ref="legacy")
def stroke_width(ctx):
    """(legacy) Skeleton length and stroke width (2 x distance transform on
    the skeleton).  With ``legacy_compat=True`` the original unpadded
    distance transform is used (overestimates strokes touching the box)."""
    L = ctx.skeleton_length
    out = {"skeleton_length": L, "skeleton_len_per_ink_area": f_(L / max(ctx.ink_area, 1))}
    if L > 0:
        dist = ctx.dist_unpadded if ctx.cfg.legacy_compat else ctx.dist
        widths = 2.0 * dist[ctx.skeleton]
        m, s = mean_std(widths)
        out.update(stroke_width_mean=m, stroke_width_std=s,
                   stroke_width_cv=f_(s / m) if m else NAN,
                   stroke_width_p10=f_(np.percentile(widths, 10)),
                   stroke_width_p90=f_(np.percentile(widths, 90)))
    out["ink_area_per_skel_px"] = f_(ctx.ink_area / L) if L else NAN
    return out


@cell_feature("outline", group="generic", family="region", keys=("perimeter", "compactness"),
              ref="legacy,gornaleBehavioralBiometricData2021,pradeepAutomatedDetectionParkinsons2025,makenMethodAutomaticClassification2021")
def outline(ctx):
    """(legacy) Perimeter of the ink (8-neighbourhood) and perimeter^2/area."""
    from skimage.measure import perimeter as sk_perimeter
    try:
        per = float(sk_perimeter(ctx.crop, neighborhood=8))
    except TypeError:
        per = float(sk_perimeter(ctx.crop, neighbourhood=8))
    return {"perimeter": f_(per), "compactness": f_(per ** 2 / max(ctx.ink_area, 1))}


# --------------------------------------------------------------------------- #
# new
# --------------------------------------------------------------------------- #
_RP = (("cc_major_axis", ("axis_major_length", "major_axis_length")),
       ("cc_minor_axis", ("axis_minor_length", "minor_axis_length")),
       ("cc_eccentricity", ("eccentricity",)),
       ("cc_equiv_diameter", ("equivalent_diameter_area", "equivalent_diameter")),
       ("cc_extent", ("extent",)),
       ("cc_solidity", ("solidity",)))


@cell_feature("ellipse_props", group="generic", family="region",
              keys=tuple(k for k, _ in _RP) + ("hull_solidity",),
              ref="makenMethodAutomaticClassification2021,gornaleBehavioralBiometricData2021,pradeepAutomatedDetectionParkinsons2025")
def ellipse_props(ctx):
    """Ellipse fitted to each connected component (major/minor axis,
    eccentricity, equivalent diameter, extent, solidity; area-weighted mean)
    and ink area / convex-hull area of the whole cell."""
    from skimage.measure import regionprops
    from skimage.morphology import convex_hull_image
    lab, _, sizes, keep = ctx.components
    out = {}
    if keep.size:
        props = [p for p in regionprops(lab) if p.label in set(keep.tolist())]
        w = np.array([p.area for p in props], dtype=np.float64)
        for key, names in _RP:
            vals = []
            for p in props:
                v = NAN
                for n in names:
                    try:
                        v = float(getattr(p, n))
                        break
                    except (AttributeError, ValueError):
                        continue
                vals.append(v)
            vals = np.array(vals)
            ok = np.isfinite(vals)
            out[key] = f_(np.average(vals[ok], weights=w[ok])) if ok.any() else NAN
    try:
        hull = convex_hull_image(ctx.crop)
        out["hull_solidity"] = f_(ctx.ink_area / max(hull.sum(), 1))
    except Exception:
        out["hull_solidity"] = NAN
    return out


@cell_feature("hu_moments", group="generic", family="region",
              keys=tuple(f"hu_{i}" for i in range(1, 8)),
              ref="basavarajaAgeEstimationUsing2019")
def hu_moments(ctx):
    """Hu's 7 invariant moments of the ink, as sign(h) * log10|h|."""
    from skimage.measure import moments_central, moments_hu, moments_normalized
    nu = moments_normalized(moments_central(ctx.crop.astype(np.float64), order=3), order=3)
    h = moments_hu(nu)
    with np.errstate(divide="ignore"):
        v = np.sign(h) * np.log10(np.abs(h) + 1e-30)
    return {f"hu_{i + 1}": f_(v[i]) for i in range(7)}


_ZERNIKE_NM = tuple((n, m) for n in range(1, 7) for m in range(n % 2, n + 1, 2))


def _radial(n, m, rho):
    R = np.zeros_like(rho)
    for s in range((n - m) // 2 + 1):
        c = ((-1) ** s * factorial(n - s)
             / (factorial(s) * factorial((n + m) // 2 - s) * factorial((n - m) // 2 - s)))
        R += c * rho ** (n - 2 * s)
    return R


@cell_feature("zernike_moments", group="generic", family="region",
              keys=tuple(f"zernike_{n}_{m}" for n, m in _ZERNIKE_NM))
def zernike_moments(ctx):
    """Magnitudes of the Zernike moments up to order 6 of the ink, on the
    smallest centroid-centred disc containing it (rotation and scale
    invariant)."""
    rr, cc = ctx.rows.astype(np.float64), ctx.cols.astype(np.float64)
    x, y = cc - cc.mean(), -(rr - rr.mean())
    Rmax = np.hypot(x, y).max() + 0.5
    rho, th = np.hypot(x, y) / Rmax, np.arctan2(y, x)
    out = {}
    for n, m in _ZERNIKE_NM:
        z = (n + 1) / np.pi * (_radial(n, m, rho) * np.exp(-1j * m * th)).sum() / Rmax ** 2
        out[f"zernike_{n}_{m}"] = f_(abs(z))
    return out


_GFD = tuple((r, a) for r in range(4) for a in range(5) if (r, a) != (0, 0))


@cell_feature("fourier_descriptors", group="generic", family="region",
              keys=tuple(f"gfd_{r}_{a}" for r, a in _GFD))
def fourier_descriptors(ctx):
    """Generic Fourier descriptor: 2-D FFT magnitude of the ink sampled on a
    polar grid (8 radii x 32 angles) around the centroid, normalised by the
    DC term; radial freq 0-3 x angular freq 0-4."""
    from scipy.ndimage import map_coordinates
    rr, cc = ctx.rows.astype(np.float64), ctx.cols.astype(np.float64)
    cy, cx = rr.mean(), cc.mean()
    Rmax = np.hypot(rr - cy, cc - cx).max() + 0.5
    r = (np.arange(8) + 0.5) / 8 * Rmax
    t = np.arange(32) / 32 * 2 * np.pi
    R, T = np.meshgrid(r, t, indexing="ij")
    P = map_coordinates(ctx.crop.astype(np.float64), [cy - R * np.sin(T), cx + R * np.cos(T)],
                        order=0, mode="constant")
    F = np.abs(np.fft.fft2(P))
    if F[0, 0] <= 0:
        return {}
    return {f"gfd_{a}_{b}": f_(F[a, b] / F[0, 0]) for a, b in _GFD}


@debug_view("stroke_width")
def _dbg_sw(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray", alpha=0.4)
    w = np.where(ctx.skeleton, 2 * ctx.dist, np.nan)
    ax.imshow(w, cmap="magma", interpolation="nearest")


@debug_view("ellipse_props")
def _dbg_ellipse(ctx, ax, values):
    from skimage.measure import regionprops
    from skimage.morphology import convex_hull_image
    ax.imshow(ctx.crop.astype(float) + 0.3 * convex_hull_image(ctx.crop), cmap="gray")
    lab, _, _, keep = ctx.components
    for p in regionprops(lab):
        if p.label not in keep:
            continue
        y0, x0 = p.centroid
        o = p.orientation
        a = p.axis_major_length / 2
        ax.plot([x0 - np.sin(o) * a, x0 + np.sin(o) * a],
                [y0 - np.cos(o) * a, y0 + np.cos(o) * a], color="tab:red")
