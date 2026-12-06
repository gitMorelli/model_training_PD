"""
Ink amount / distribution features targeting micrographia
(Zhi et al. 2016, 2017).
"""
import numpy as np

from ..core import NAN, cell_feature, debug_view, f_, image_feature


@image_feature("pd_ink_deposit", group="pd", family="region",
               keys=("pd_ink_deposit_total", "pd_ink_deposit_per_cell"),
               ref="zhiMonitoringParkinsonsAnalysis2017")
def pd_ink_deposit(cells, per_cell, indices, cfg):
    """Total number of ink pixels of the sample (and per non-empty cell)."""
    tot = float(sum(c.ink_area for c in cells))
    return {"pd_ink_deposit_total": tot, "pd_ink_deposit_per_cell": f_(tot / len(cells))}


def strip_densities(crop, k):
    """Ink density of k equal-width vertical strips, each as tall as its
    own ink (ink px / strip area)."""
    w = crop.shape[1]
    if w < k:
        return np.empty(0)
    out = []
    for cols in np.array_split(np.arange(w), k):
        sub = crop[:, cols]
        r = np.flatnonzero(sub.any(axis=1))
        out.append(sub.sum() / (len(cols) * (r[-1] - r[0] + 1)) if r.size else np.nan)
    return np.array(out, dtype=np.float64)


@cell_feature("pd_pixel_density_variation", group="pd", family="region",
              keys=("pd_density_slope", "pd_density_slope_norm"),
              ref="zhiMonitoringParkinsonsAnalysis2017",
              note="Within a cell: meaningful for multi-letter chunks (hand_sentences_full). "
                   "The across-cell version is trend_fill_ratio_*.")
def pd_pixel_density_variation(ctx):
    """The chunk is split into K equal-width strips, each as tall as its ink;
    slope of ink density across strips (left to right) and slope / mean:
    micrographic shrinking along the line raises the density."""
    d = strip_densities(ctx.crop, ctx.cfg.density_strips)
    ok = np.isfinite(d)
    if ok.sum() < 3:
        return {}
    x = np.arange(d.size)[ok]
    slope = float(np.polyfit(x, d[ok], 1)[0])
    m = float(d[ok].mean())
    return {"pd_density_slope": f_(slope), "pd_density_slope_norm": f_(slope / m) if m else NAN}


def pdad_values(ctx):
    h = ctx.crop.shape[0]
    x = ctx.cols + 0.5
    y = (h - 1 - ctx.rows) + 0.5
    return np.degrees(np.arctan2(y, x)), np.hypot(x, y)


@cell_feature("pd_pdad", group="pd", family="region",
              keys=("pd_pdad_angle_mean", "pd_pdad_angle_std", "pd_pdad_dist_mean",
                    "pd_pdad_dist_std", "pd_pdad_dist_norm_mean"),
              ref="zhiObjectiveQuantitativeAssessment2016")
def pd_pdad(ctx):
    """Polar distribution of angles and distances: angle (0-90 deg) and
    distance (px) of every ink pixel from the bottom-left corner of the
    letter's bounding box; mean and std of both (+ distance / box diagonal)."""
    a, d = pdad_values(ctx)
    diag = np.hypot(ctx.bbox_h, ctx.bbox_w)
    return {"pd_pdad_angle_mean": f_(a.mean()), "pd_pdad_angle_std": f_(a.std()),
            "pd_pdad_dist_mean": f_(d.mean()), "pd_pdad_dist_std": f_(d.std()),
            "pd_pdad_dist_norm_mean": f_(d.mean() / diag)}


@debug_view("pd_pdad")
def _dbg_pdad(ctx, ax, values):
    a, d = pdad_values(ctx)
    img = np.full(ctx.crop.shape, np.nan)
    img[ctx.rows, ctx.cols] = d
    ax.imshow(img, cmap="viridis")
    ax.plot([-0.5], [ctx.crop.shape[0] - 0.5], "r*", ms=8)


@debug_view("pd_pixel_density_variation")
def _dbg_density(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray")
    w = ctx.crop.shape[1]
    for cols in np.array_split(np.arange(w), ctx.cfg.density_strips)[1:]:
        ax.axvline(cols[0] - 0.5, color="tab:orange")
    d = strip_densities(ctx.crop, ctx.cfg.density_strips)
    ax.set_xlabel("densities: " + " ".join(f"{v:.2f}" for v in d), fontsize=6)
