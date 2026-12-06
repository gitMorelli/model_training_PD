"""
PD features based on projection profiles (Zhi et al. 2016, 2017).
"""
import numpy as np

from ..core import NAN, cell_feature, debug_view, f_, image_feature, theil_slope


def _peaks(p, prominence):
    from scipy.signal import find_peaks
    q = np.concatenate(([0], p.astype(np.float64), [0]))
    return find_peaks(q, prominence=prominence)[0] - 1


@cell_feature("pd_pp_peaks", group="pd", family="layout",
              keys=("pd_hpp_peaks", "pd_vpp_peaks", "pd_pp_peaks_pct"),
              ref="zhiObjectiveQuantitativeAssessment2016")
def pd_pp_peaks(ctx):
    """Number of peaks of the horizontal and vertical projection profiles and
    their sum as a percentage of (height + width): more peaks = more stroke
    reversals and gaps (tremor)."""
    pr = ctx.cfg.peak_prominence
    nh = _peaks(ctx.crop.sum(axis=1), pr).size
    nv = _peaks(ctx.crop.sum(axis=0), pr).size
    return {"pd_hpp_peaks": float(nh), "pd_vpp_peaks": float(nv),
            "pd_pp_peaks_pct": f_(100.0 * (nh + nv) / (ctx.bbox_h + ctx.bbox_w))}


@debug_view("pd_pp_peaks")
def _dbg_pp(ctx, ax, values):
    m = ctx.crop
    h, w = m.shape
    hpp, vpp = m.sum(axis=1), m.sum(axis=0)
    ax.imshow(m, cmap="gray", alpha=0.5)
    sx = 0.4 * w / max(hpp.max(), 1)
    sy = 0.4 * h / max(vpp.max(), 1)
    ax.plot(hpp * sx, np.arange(h), color="tab:orange")
    ax.plot(np.arange(w), h - 1 - vpp * sy, color="tab:cyan")
    pr = ctx.cfg.peak_prominence
    for i in _peaks(hpp, pr):
        ax.plot(hpp[i] * sx, i, "o", ms=3, color="tab:red")
    for i in _peaks(vpp, pr):
        ax.plot(i, h - 1 - vpp[i] * sy, "o", ms=3, color="tab:red")


def _rescaled_area_diff(ref, m, axis):
    """Signed relative difference of the area under the projection profile
    after resizing `m` (aspect ratio fixed) so that its profile spans the
    same length as the reference profile.  axis=0 -> HPP (match heights),
    axis=1 -> VPP (match widths)."""
    from skimage.transform import resize
    if axis == 0:
        s = ref.shape[0] / m.shape[0]
    else:
        s = ref.shape[1] / m.shape[1]
    shape = (max(int(round(m.shape[0] * s)), 1), max(int(round(m.shape[1] * s)), 1))
    if axis == 0:
        shape = (ref.shape[0], shape[1])
    else:
        shape = (shape[0], ref.shape[1])
    ms = resize(m.astype(np.float64), shape, order=1, anti_aliasing=False) >= 0.5
    a_ref = ref.sum()
    return (ms.sum() - a_ref) / a_ref if a_ref else NAN


@image_feature("pd_profile_area_diff", group="pd", family="layout",
               keys=("pd_hpp_area_diff_mean", "pd_hpp_area_diff_slope",
                     "pd_vpp_area_diff_mean", "pd_vpp_area_diff_slope"),
               ref="zhiMonitoringParkinsonsAnalysis2017",
               note="Longitudinal in the paper (two signatures of the same writer). "
                    "Adapted within one image: every cell is compared with the FIRST "
                    "non-empty cell, in writing order. Meaningful when all cells hold "
                    "the same symbol (e.g. the 'X' variant).")
def pd_profile_area_diff(cells, per_cell, indices, cfg):
    """Resized HPP/VPP area difference: each later cell is rescaled (aspect
    fixed) to the height (HPP) or width (VPP) of the first cell, and the
    relative change of the area under the profile is measured.  Plain
    resizing gives ~0; micrographic shrinking with unchanged stroke width
    gives > 0.  Mean over cells and slope against the cell index."""
    if len(cells) < 2:
        return {}
    ref = cells[0].crop
    dh, dv, idx = [], [], []
    for ctx, i in zip(cells[1:], indices[1:]):
        dh.append(_rescaled_area_diff(ref, ctx.crop, 0))
        dv.append(_rescaled_area_diff(ref, ctx.crop, 1))
        idx.append(i)
    dh, dv = np.array(dh, dtype=np.float64), np.array(dv, dtype=np.float64)
    return {"pd_hpp_area_diff_mean": f_(np.nanmean(dh)),
            "pd_hpp_area_diff_slope": theil_slope(idx, dh, min_points=3),
            "pd_vpp_area_diff_mean": f_(np.nanmean(dv)),
            "pd_vpp_area_diff_slope": theil_slope(idx, dv, min_points=3)}
