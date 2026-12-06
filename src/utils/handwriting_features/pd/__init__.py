"""
PD-specific handwriting features (tremor, micrographia, Helsper segment
features), tagged with the same families as the generic ones.

Not implemented: skeletal points distance (Zhi et al. 2016) - it needs the
turning points of each letter marked against a standard cursive alphabet,
i.e. a manual / per-letter annotation that our inputs do not have.
"""
from . import profiles, segments, curvature, density, tremor, trends  # noqa: F401
