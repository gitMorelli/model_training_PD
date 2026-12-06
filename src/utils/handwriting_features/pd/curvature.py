"""
Skeleton-based shape features from Zhi et al. (2016): segmental curvature
and critical points.
"""
import numpy as np
from scipy import ndimage as ndi

from ..core import cell_feature, debug_view, f_
from ..skeleton import CP_TYPES, CROSSING_LUT, junction_branches, junction_clusters

_REF = "zhiObjectiveQuantitativeAssessment2016"


def spline_curvatures(ctx, min_points=8):
    """|curvature| (1/px) along a smoothing cubic spline fitted to each
    skeleton segment -> list of (length, kappa array)."""
    from scipy.interpolate import splev, splprep

    def fn(ctx):
        out = []
        for s in ctx.segments:
            if s.n < min_points:
                continue
            x, y = s.path[:, 1], -s.path[:, 0]
            try:
                tck, _ = splprep([x, y], s=0.5 * s.n, k=3, per=1 if s.closed else 0, quiet=1)
                u = np.linspace(0, 1, max(s.n, 8), endpoint=not s.closed)
                dx, dy = splev(u, tck, der=1)
                ddx, ddy = splev(u, tck, der=2)
            except Exception:
                continue
            den = (dx ** 2 + dy ** 2) ** 1.5
            with np.errstate(divide="ignore", invalid="ignore"):
                k = np.abs(dx * ddy - dy * ddx) / den
            k = k[np.isfinite(k)]
            if k.size:
                out.append((s.length, k))
        return out
    return ctx.cache("spline_curv", fn)


@cell_feature("pd_spline_curvature", group="pd", family="contour",
              keys=("pd_spline_curv_mean", "pd_spline_curv_std"), ref=_REF,
              note="Parametric spline curvature |x'y''-y'x''|/(x'^2+y'^2)^1.5 instead of the "
                   "paper's y''/(1+y'^2)^1.5, which is undefined for vertical strokes.")
def pd_spline_curvature(ctx):
    """Letters split into segments at end and intersection points, each
    fitted with a smoothing cubic spline; mean and std of |curvature|."""
    cs = spline_curvatures(ctx)
    if not cs:
        return {}
    k = np.concatenate([c for _, c in cs])
    return {"pd_spline_curv_mean": f_(k.mean()), "pd_spline_curv_std": f_(k.std())}


def critical_points(ctx, arm=None, min_turn=None):
    """List of (type index, row, col) of the skeleton critical points.

    * dot / end: isolated pixels and pixels with one neighbour group;
    * bump (45 deg) / perpendicular (90) / cusp (135): bends along a
      skeleton segment, the turn being measured between arms of `arm` px
      (``cfg.cp_arm``) and counted from ``cfg.cp_min_turn`` deg
      (a literal 8-neighbour test fires on every step of the pixel staircase
      of a diagonal or curved stroke); one point per bend, at its maximum;
    * T / Y / cross / star: per junction cluster, from the number and the
      directions of the branches leaving it (3 -> T if two are opposite
      within 22.5 deg, else Y; 4 -> cross; >= 5 -> star).
    """
    arm = arm or ctx.cfg.cp_arm
    min_turn = min_turn or ctx.cfg.cp_min_turn

    def fn(ctx):
        skel = ctx.skeleton
        pts = []
        codes = ctx.skel_codes
        cn = CROSSING_LUT[codes]
        for r, c in np.argwhere(skel & (codes == 0)):
            pts.append((0, r, c))
        for r, c in np.argwhere(skel & (cn == 1)):
            pts.append((1, r, c))
        for s in ctx.segments:
            p, n = s.path, s.n
            if n < 2 * arm + 1:
                continue
            if s.closed:
                a, b = np.roll(p, arm, axis=0) - p, np.roll(p, -arm, axis=0) - p
                idx = np.arange(n)
            else:
                a, b = p[:-2 * arm] - p[arm:-arm], p[2 * arm:] - p[arm:-arm]
                idx = np.arange(arm, n - arm)
            cosang = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
            turn = 180.0 - np.degrees(np.arccos(np.clip(cosang, -1, 1)))
            on = turn >= min_turn
            # one point per run of bending pixels, at its maximum turn
            lab, nr = ndi.label(on)
            for k in range(1, nr + 1):
                j = np.flatnonzero(lab == k)
                m = j[np.argmax(turn[j])]
                t = turn[m]
                typ = 2 if t < 67.5 else (3 if t < 112.5 else 4)
                r, c = p[idx[m]]
                pts.append((typ, int(r), int(c)))
        clusters, nc = junction_clusters(skel)
        for i in range(1, nc + 1):
            cl = clusters == i
            br = junction_branches(skel, cl)
            r, c = np.argwhere(cl).mean(axis=0).round().astype(int)
            if len(br) == 3:
                opp = any(np.degrees(np.arccos(np.clip(br[x] @ br[y], -1, 1))) >= 157.5
                          for x in range(3) for y in range(x + 1, 3))
                pts.append((5 if opp else 6, r, c))
            elif len(br) == 4:
                pts.append((7, r, c))
            elif len(br) >= 5:
                pts.append((8, r, c))
        return pts
    return ctx.cache(("critical_points", arm, min_turn), fn)


@cell_feature("pd_critical_points", group="pd", family="contour",
              keys=tuple(f"pd_cp_{t}_per100" for t in CP_TYPES), ref=_REF,
              note="Bends measured with cp_arm px arms along skeleton segments and forks per "
                   "junction cluster, instead of the raw 8-neighbour configuration (which "
                   "counts the pixel staircase of every diagonal as a 45 deg bump).")
def pd_critical_points(ctx):
    """Counts of skeleton critical points per 100 skeleton px, by type:
    dot, end, bump (45 deg turn), perpendicular (90), cusp (135), T, Y,
    cross, star."""
    L = ctx.skeleton_length
    if L <= 0:
        return {}
    t = np.array([p[0] for p in critical_points(ctx)], dtype=int)
    cnt = np.bincount(t, minlength=len(CP_TYPES)) if t.size else np.zeros(len(CP_TYPES))
    return {f"pd_cp_{name}_per100": f_(100.0 * cnt[i] / L) for i, name in enumerate(CP_TYPES)}


@debug_view("pd_critical_points")
def _dbg_cp(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray", alpha=0.3)
    ax.imshow(np.where(ctx.skeleton, 1.0, np.nan), cmap="Greys", vmin=0, vmax=1.5)
    cols = ["k", "tab:green", "tab:olive", "tab:orange", "tab:red", "tab:blue",
            "tab:cyan", "tab:purple", "tab:pink"]
    pts = np.array(critical_points(ctx)).reshape(-1, 3)
    for i, name in enumerate(CP_TYPES):
        sel = pts[pts[:, 0] == i]
        if len(sel):
            ax.plot(sel[:, 2], sel[:, 1], "o", ms=4, color=cols[i], label=name)
    ax.legend(fontsize=5, loc="upper right", framealpha=0.5)


@debug_view("pd_spline_curvature")
def _dbg_spline(ctx, ax, values):
    from scipy.interpolate import splev, splprep
    ax.imshow(ctx.crop, cmap="gray", alpha=0.4)
    for s in ctx.segments:
        if s.n < 8:
            continue
        try:
            tck, _ = splprep([s.path[:, 1], -s.path[:, 0]], s=0.5 * s.n, k=3,
                             per=1 if s.closed else 0, quiet=1)
            x, y = splev(np.linspace(0, 1, 100), tck)
            ax.plot(x, -np.asarray(y), lw=1.5)
        except Exception:
            pass
