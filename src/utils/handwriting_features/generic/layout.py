"""
Family 1 - layout and spacing.

Page-level features (margins, line spacing, skew of whole text lines) are NOT
computed: in our inputs the grid is an assembly artefact and each cell holds
one chunk of text, so there is no page or line layout to measure.  What can
be measured is the spacing and baseline *inside* a chunk, which is meaningful
for multi-character chunks (e.g. the ``hand_sentences_full`` variant) and
mostly noise for single characters.
"""
import numpy as np

from ..core import NAN, cell_feature, debug_view, f_, runs, theil_slope


@cell_feature("word_gaps", group="generic", family="layout",
              keys=("vpp_gap_count", "vpp_gap_max", "vpp_gap_mean", "vpp_gap_std"),
              ref="al-qawasmehNovelFeaturesDetect2023")
def word_gaps(ctx):
    """Inter-letter / inter-word spacing: empty-column runs of the vertical
    projection profile between the first and last ink column (px)."""
    gaps = runs(ctx.crop.sum(axis=0) == 0)
    if gaps.size == 0:
        return {"vpp_gap_count": 0.0, "vpp_gap_max": 0.0,
                "vpp_gap_mean": NAN, "vpp_gap_std": NAN}
    return {"vpp_gap_count": float(gaps.size), "vpp_gap_max": float(gaps.max()),
            "vpp_gap_mean": f_(gaps.mean()), "vpp_gap_std": f_(gaps.std())}


def _profile_stats(p):
    p = p.astype(np.float64)
    m = p.mean()
    cv = f_(p.std() / m) if m else NAN
    q = p / p.sum() if p.sum() else p
    q = q[q > 0]
    ent = f_(-(q * np.log(q)).sum() / np.log(p.size)) if p.size > 1 else NAN
    return cv, ent


@cell_feature("projection_profile_stats", group="generic", family="layout",
              keys=("hpp_cv", "hpp_entropy", "vpp_cv", "vpp_entropy"),
              ref="al-qawasmehNovelFeaturesDetect2023")
def projection_profile_stats(ctx):
    """Irregularity of the horizontal (ink per row) and vertical (ink per
    column) projection profiles: coefficient of variation and normalised
    Shannon entropy."""
    hcv, hent = _profile_stats(ctx.crop.sum(axis=1))
    vcv, vent = _profile_stats(ctx.crop.sum(axis=0))
    return {"hpp_cv": hcv, "hpp_entropy": hent, "vpp_cv": vcv, "vpp_entropy": vent}


def _lower_profile(crop):
    h = crop.shape[0]
    cols = np.flatnonzero(crop.any(axis=0))
    low = np.array([h - 1 - np.flatnonzero(crop[:, c])[-1] for c in cols], dtype=np.float64)
    return cols.astype(np.float64), low          # y measured upwards


@cell_feature("baseline", group="generic", family="layout",
              keys=("baseline_skew_deg", "baseline_resid_std"),
              ref="makenMethodAutomaticClassification2021")
def baseline(ctx):
    """Skew of the line the writing sits on (robust Theil-Sen fit of the
    lowest ink pixel of every column; > 0 = rising to the right) and the
    spread of the lower profile around it (baseline drift)."""
    x, y = _lower_profile(ctx.crop)
    if x.size < 4:
        return {}
    slope = theil_slope(x, y, min_points=4)
    if not np.isfinite(slope):
        return {}
    intercept = np.median(y - slope * x)
    resid = y - (slope * x + intercept)
    return {"baseline_skew_deg": f_(np.degrees(np.arctan(slope))),
            "baseline_resid_std": f_(resid.std())}


@debug_view("baseline")
def _dbg_baseline(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray")
    x, y = _lower_profile(ctx.crop)
    h = ctx.crop.shape[0]
    ax.plot(x, h - 1 - y, ".", ms=3, color="tab:orange")
    s = np.tan(np.radians(values.get("baseline_skew_deg", np.nan)))
    if np.isfinite(s):
        b = np.median(y - s * x)
        xx = np.array([0, ctx.crop.shape[1] - 1])
        ax.plot(xx, h - 1 - (s * xx + b), "-", color="tab:red")
