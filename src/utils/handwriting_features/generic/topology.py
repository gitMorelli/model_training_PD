"""
Family 7 - topology: how the ink is connected, not how it is shaped.
"""
from ..core import NAN, cell_feature, f_


@cell_feature("components", group="generic", family="topology",
              keys=("n_components", "n_components_raw", "frag_ratio", "components_per_1k_ink_px"),
              ref="legacy,basavarajaAgeEstimationUsing2019")
def components(ctx):
    """(legacy) Connected components (8-connectivity) with / without the
    ones smaller than ``min_component_area``, share of tiny fragments."""
    _, n_raw, _, keep = ctx.components
    n = int(keep.size)
    return {"n_components": float(n), "n_components_raw": float(n_raw),
            "frag_ratio": f_((n_raw - n) / max(n_raw, 1)),
            "components_per_1k_ink_px": f_(1000.0 * n / max(ctx.ink_area, 1))}


def euler(ctx):
    from skimage.measure import euler_number
    try:
        return int(euler_number(ctx.crop, connectivity=2))
    except Exception:
        return 0


@cell_feature("holes", group="generic", family="topology", keys=("n_holes", "holes_per_comp"),
              ref="legacy,basavarajaAgeEstimationUsing2019")
def holes(ctx):
    """(legacy) Number of holes = components - Euler number."""
    n_raw = ctx.components[1]
    h = max(n_raw - euler(ctx), 0)
    return {"n_holes": float(h), "holes_per_comp": f_(h / max(ctx.n_comp, 1))}


@cell_feature("euler_disconnectedness", group="generic", family="topology",
              keys=("euler_number", "disconnectedness_per_100_skel_px"),
              ref="gornaleBehavioralBiometricData2021,ghoshGraphologyBasedHandwritten2020,basavarajaAgeEstimationUsing2019")
def euler_disconnectedness(ctx):
    """Euler number and how often the trace breaks: (components - 1) per
    100 px of skeleton (pen lifts per unit of written length)."""
    L = ctx.skeleton_length
    return {"euler_number": float(euler(ctx)),
            "disconnectedness_per_100_skel_px": f_(100.0 * (ctx.n_comp - 1) / L) if L else NAN}
