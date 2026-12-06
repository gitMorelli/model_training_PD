"""
Across-cell trends (micrographia: size decreasing along the writing order).
"""
import numpy as np

from ..core import NAN, cell_value, f_, image_feature


def _trend_keys(cfg):
    return tuple(k for key in cfg.trend_keys
                 for k in (f"trend_{key}_slope_per_cell", f"trend_{key}_slope_norm"))


def _trend(indices, values, min_points=4):
    """(legacy) Theil-Sen slope per cell and slope / mean."""
    from scipy.stats import theilslopes
    idx = np.asarray(indices, dtype=np.float64)
    val = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(idx) & np.isfinite(val)
    idx, val = idx[ok], val[ok]
    if idx.size < min_points or np.ptp(idx) == 0:
        return NAN, NAN
    slope = float(theilslopes(val, idx)[0])
    mean = float(val.mean())
    return f_(slope), (f_(slope / mean) if mean else NAN)


@image_feature("trends", group="pd", family="region", keys=_trend_keys, ref="legacy")
def trends(cells, per_cell, indices, cfg):
    """(legacy) Robust slope, against the row-major cell index, of each
    per-cell scalar listed in ``cfg.trend_keys`` (any cell feature key can be
    used, e.g. "pd_pdad_dist_mean"); computed on demand if not selected."""
    out = {}
    for key in cfg.trend_keys:
        vals = [cell_value(c, key, d) for c, d in zip(cells, per_cell)]
        s, sn = _trend(indices, vals, cfg.trend_min_points)
        out[f"trend_{key}_slope_per_cell"] = s
        out[f"trend_{key}_slope_norm"] = sn
    return out
