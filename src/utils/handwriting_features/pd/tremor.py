"""
Tremor features.

The drawing-task features (Pereira 2016, Senatore 2019, Ali 2022) measure
the radius of the hand-drawn trace (HT) against the exam template (ET) of a
spiral/meander.  Free writing has no template, so the template is replaced
by a smoothed copy of the trace itself (Gaussian of ``tremor_sigma`` px of
arc length): the "radius difference" becomes the signed normal distance of
the raw trace from its smoothed version.  Two traces are measured:

* ``skel``    the skeleton segments (stroke centre line, closest to the pen
              trajectory), open paths, ends trimmed by 2 sigma;
* ``cnt``     the ink contours (closed).

Caveat: at ~60 px per character the pixel staircase itself is a
deviation of ~0.3-0.5 px; compare groups, not absolute values.
"""
import numpy as np

from ..core import cell_feature, debug_view, f_
from ..skeleton import path_curvature, resample_path, signed_deviation, smooth_path

_DRAW_REF = "aliIntegratedSystemUnbiased2022,senatoreAutomaticDiagnosisNeurodegenerative2019,pereiraNewComputerVisionbased2016"


def _paths(ctx, source):
    if source == "cnt":
        return [(c, True) for c in ctx.contours_unit]
    out = []
    for s in ctx.segments:
        if s.length >= ctx.cfg.tremor_min_length:
            p = resample_path(s.path, 1.0, closed=s.closed)
            if p.shape[0] >= 4:
                out.append((p, s.closed))
    return out


def tremor_measures(ctx, source):
    cfg = ctx.cfg

    def fn(ctx):
        sig, lag = cfg.tremor_sigma, cfg.tremor_lag
        trim = int(np.ceil(2 * sig))
        dev, rel, curv_res = [], [], []
        length = 0.0
        crossings = 0
        for p, closed in _paths(ctx, source):
            if p.shape[0] < cfg.tremor_min_length:
                continue
            ref = smooth_path(p, sig, closed)
            r = signed_deviation(p, ref, closed)
            k_raw = path_curvature(smooth_path(p, 1.0, closed), closed)
            k_ref = path_curvature(ref, closed)
            if not closed:
                if r.size <= 2 * trim + lag + 1:
                    continue
                r = r[trim:-trim]
                n = min(k_raw.size, k_ref.size)
                k_raw, k_ref = k_raw[trim:n - trim], k_ref[trim:n - trim]
                rl = np.abs(r[lag:] - r[:-lag])
            else:
                rl = np.abs(r - np.roll(r, lag))
                n = min(k_raw.size, k_ref.size)
                k_raw, k_ref = k_raw[:n], k_ref[:n]
            dev.append(r)
            rel.append(rl)
            if k_raw.size:
                curv_res.append(k_raw - k_ref)
            sg = np.sign(r[np.abs(r) > 1e-6])
            crossings += int((sg[1:] != sg[:-1]).sum()) if sg.size > 1 else 0
            length += float(r.size)
        cat = (lambda xs: np.concatenate(xs) if xs else np.empty(0))
        return dict(dev=cat(dev), rel=cat(rel), curv=cat(curv_res),
                    crossings=crossings, length=length)
    return ctx.cache(f"tremor_{source}", fn)


def _rel_keys(src):
    return (f"pd_{src}_rel_tremor_mean", f"pd_{src}_rel_tremor_max", f"pd_{src}_rel_tremor_std")


def _dev_keys(src):
    return (f"pd_{src}_dev_rms", f"pd_{src}_dev_maxabs", f"pd_{src}_dev_std",
            f"pd_{src}_crossings_per_100px")


@cell_feature("pd_tremor_relative", group="pd", family="contour",
              keys=_rel_keys("skel") + _rel_keys("cnt"), ref=_DRAW_REF)
def pd_tremor_relative(ctx):
    """Mean relative tremor: mean |r_i - r_(i-d)| of the deviation from the
    smoothed trace between points d = ``tremor_lag`` px apart (local
    oscillation), plus its max and std."""
    out = {}
    for src in ("skel", "cnt"):
        m = tremor_measures(ctx, src)
        if m["rel"].size:
            v = m["rel"]
            out.update(zip(_rel_keys(src), (f_(v.mean()), f_(v.max()), f_(v.std()))))
    return out


@cell_feature("pd_tremor_deviation", group="pd", family="region",
              keys=_dev_keys("skel") + _dev_keys("cnt"), ref=_DRAW_REF)
def pd_tremor_deviation(ctx):
    """Radius deviation from the (smoothed) reference: RMS, max |.|, std of
    the signed deviation, and reference crossings (sign changes) per 100 px
    of trace."""
    out = {}
    for src in ("skel", "cnt"):
        m = tremor_measures(ctx, src)
        v = m["dev"]
        if v.size:
            out.update(zip(_dev_keys(src), (f_(np.sqrt((v ** 2).mean())), f_(np.abs(v).max()),
                                            f_(v.std()), f_(100.0 * m["crossings"] / m["length"]))))
    return out


@cell_feature("pd_curvature_rms", group="pd", family="contour",
              keys=("pd_skel_curv_resid_rms", "pd_cnt_curv_resid_rms"), ref=_DRAW_REF,
              note="Template-free adaptation: curvature of the lightly smoothed trace "
                   "(sigma 1 px) minus curvature of the reference (tremor_sigma).")
def pd_curvature_rms(ctx):
    """RMS difference between the curvature of the trace and of its smoothed
    reference: high-frequency bending that tremor adds to the stroke."""
    out = {}
    for src in ("skel", "cnt"):
        c = tremor_measures(ctx, src)["curv"]
        if c.size:
            out[f"pd_{src}_curv_resid_rms"] = f_(np.sqrt((c ** 2).mean()))
    return out


@cell_feature("contour_jitter", group="pd", family="contour", keys=("contour_jitter_rms",),
              ref="legacy")
def contour_jitter(ctx):
    """(legacy) RMS distance between the raw contour and a Gaussian-smoothed
    copy of it (sigma = 2 contour points)."""
    return {"contour_jitter_rms": ctx.legacy_contour_stats["contour_jitter_rms"]}


def _dbg_tremor(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray", alpha=0.35)
    sig = ctx.cfg.tremor_sigma
    for src, col in (("skel", "tab:red"), ("cnt", "tab:blue")):
        for p, closed in _paths(ctx, src):
            ref = smooth_path(p, sig, closed)
            ax.plot(p[:, 1], p[:, 0], lw=0.6, color="k")
            ax.plot(ref[:, 1], ref[:, 0], lw=1.2, color=col)


for _n in ("pd_tremor_relative", "pd_tremor_deviation", "pd_curvature_rms", "contour_jitter"):
    debug_view(_n, legend="black = raw trace, red = smoothed skeleton reference, "
                          "blue = smoothed contour reference")(_dbg_tremor)
