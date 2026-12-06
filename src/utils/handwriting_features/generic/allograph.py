"""
Family 8 - character and allograph features (Ghosh et al. 2020 graphology
features).  Each cell holds ~1 character, so the cell plays the role of the
segmented character.

Not implemented: grapheme emission (Bulacu & Schomaker) - it needs a
codebook of graphemes clustered on the training set first (two-stage, not a
per-image feature).
"""
import numpy as np
from scipy import ndimage as ndi

from ..core import NAN, cell_feature, debug_view, f_
from ..skeleton import CROSSING_LUT, junction_clusters, principal_angles


@cell_feature("skeleton_keypoints", group="generic", family="allograph",
              keys=("endpoints_per_100_skel_px", "branchpoints_per_100_skel_px"),
              ref="legacy,ghoshGraphologyBasedHandwritten2020")
def skeleton_keypoints(ctx):
    """(legacy) End points (1 neighbour) and branch points (>= 3 neighbours)
    per 100 skeleton px."""
    L = ctx.skeleton_length
    if L <= 0:
        return {}
    nb = ctx.skel_neighbours[ctx.skeleton]
    return {"endpoints_per_100_skel_px": f_(100.0 * (nb == 1).sum() / L),
            "branchpoints_per_100_skel_px": f_(100.0 * (nb >= 3).sum() / L)}


@cell_feature("junctions", group="generic", family="allograph",
              keys=("n_endpoints", "n_junctions", "n_crossings"),
              ref="ghoshGraphologyBasedHandwritten2020")
def junctions(ctx):
    """Counts of stroke ends, junctions (forks) and crossings.  Fork pixels
    closer than 3 px are merged into one junction (thinning turns an X into
    two close Y-forks); a junction with >= 4 branches leaving it is a
    crossing."""
    if not ctx.skeleton.any():
        return {}
    skel = ctx.skeleton
    cn = CROSSING_LUT[ctx.skel_codes]
    clusters, n = junction_clusters(skel)
    n_cross = 0
    for i in range(1, n + 1):
        c = clusters == i
        ring = ndi.binary_dilation(c, structure=np.ones((3, 3))) & skel & ~c
        if ndi.label(ring, structure=np.ones((3, 3)))[1] >= 4:
            n_cross += 1
    return {"n_endpoints": float(((cn == 1) & skel).sum()),
            "n_junctions": float(n), "n_crossings": float(n_cross)}



def middle_zone(crop, frac=0.5):
    """(top, bottom) rows of the middle zone: the contiguous band around the
    densest row where the horizontal projection is >= frac * max."""
    hpp = crop.sum(axis=1).astype(np.float64)
    peak = int(np.argmax(hpp))
    ok = hpp >= frac * hpp[peak]
    top = peak
    while top > 0 and ok[top - 1]:
        top -= 1
    bot = peak
    while bot < len(hpp) - 1 and ok[bot + 1]:
        bot += 1
    return top, bot


@cell_feature("zones", group="generic", family="allograph",
              keys=("zone_upper_frac", "zone_middle_frac", "zone_lower_frac",
                    "zone_middle_height_ratio"),
              ref="ghoshGraphologyBasedHandwritten2020")
def zones(ctx):
    """Upper / middle / lower zone split from the horizontal projection;
    share of ink in each zone and relative middle-zone height."""
    top, bot = middle_zone(ctx.crop)
    hpp = ctx.crop.sum(axis=1).astype(np.float64)
    tot = hpp.sum()
    return {"zone_upper_frac": f_(hpp[:top].sum() / tot),
            "zone_middle_frac": f_(hpp[top:bot + 1].sum() / tot),
            "zone_lower_frac": f_(hpp[bot + 1:].sum() / tot),
            "zone_middle_height_ratio": f_((bot - top + 1) / ctx.bbox_h)}


@debug_view("zones")
def _dbg_zones(ctx, ax, values):
    top, bot = middle_zone(ctx.crop)
    ax.imshow(ctx.crop, cmap="gray")
    for r in (top - 0.5, bot + 0.5):
        ax.axhline(r, color="tab:orange", lw=1)


@cell_feature("loops", group="generic", family="allograph",
              keys=("n_loops", "n_round_loops", "n_oval_loops", "loop_area_per_ink",
                    "loop_eccentricity_mean"),
              ref="ghoshGraphologyBasedHandwritten2020,makenMethodAutomaticClassification2021")
def loops(ctx):
    """Enclosed background regions (loops of a, o, e, 0, 6, 8, 9 ...):
    count, round (circle counting) vs oval loops, loop area relative to the
    ink, mean eccentricity."""
    from skimage.measure import regionprops
    lab, n = ctx.holes
    if n == 0:
        return {"n_loops": 0.0, "n_round_loops": 0.0, "n_oval_loops": 0.0,
                "loop_area_per_ink": 0.0, "loop_eccentricity_mean": NAN}
    props = [p for p in regionprops(lab) if p.area >= 2]
    ecc = np.array([p.eccentricity for p in props]) if props else np.empty(0)
    area = sum(p.area for p in props)
    return {"n_loops": float(len(props)),
            "n_round_loops": float((ecc < 0.75).sum()),
            "n_oval_loops": float((ecc >= 0.75).sum()),
            "loop_area_per_ink": f_(area / max(ctx.ink_area, 1)),
            "loop_eccentricity_mean": f_(ecc.mean()) if ecc.size else NAN}


def bar_segments(ctx, max_angle=15.0, max_resid=1.5, min_frac=0.4):
    """Straight skeleton segments (RMS distance to their line <= max_resid
    px) that span a good part of the cell horizontally (h) or vertically (v)."""
    hb, vb = [], []
    for s in ctx.segments:
        if s.n < 5:
            continue
        slant, horiz, resid = principal_angles(s.path)
        if resid > max_resid:
            continue
        if abs(horiz) <= max_angle and s.length >= min_frac * ctx.bbox_w:
            hb.append(s)
        elif abs(slant) <= max_angle and s.length >= min_frac * ctx.bbox_h:
            vb.append(s)
    return hb, vb


@cell_feature("bars", group="generic", family="allograph",
              keys=("n_hbars", "n_vbars", "hbar_len_frac", "vbar_len_frac"),
              ref="ghoshGraphologyBasedHandwritten2020",
              note="Also picks up ruled lines / underlines in the scans.")
def bars(ctx):
    """Bar-based features (t-bars, stems): number of long straight
    horizontal / vertical skeleton segments and the longest one relative to
    the box width / height."""
    hb, vb = bar_segments(ctx)
    return {"n_hbars": float(len(hb)), "n_vbars": float(len(vb)),
            "hbar_len_frac": f_(max((s.length for s in hb), default=0) / ctx.bbox_w),
            "vbar_len_frac": f_(max((s.length for s in vb), default=0) / ctx.bbox_h)}


@debug_view("bars")
def _dbg_bars(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray", alpha=0.5)
    hb, vb = bar_segments(ctx)
    for s, c in [(s, "tab:red") for s in hb] + [(s, "tab:blue") for s in vb]:
        ax.plot(s.path[:, 1], s.path[:, 0], color=c, lw=2)


@debug_view("junctions")
def _dbg_junc(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray", alpha=0.4)
    ax.imshow(np.where(ctx.skeleton, 1.0, np.nan), cmap="Greys", vmin=0, vmax=1.5)
    cn = CROSSING_LUT[ctx.skel_codes]
    for v, c in ((1, "tab:green"), (3, "tab:orange"), (4, "tab:red")):
        rr, cc = np.nonzero(ctx.skeleton & (cn == v if v < 4 else cn >= 4))
        ax.plot(cc, rr, "o", ms=3, color=c)
