"""Generic handwriting features, one module per family of the taxonomy table.
Importing this package registers them (order = column order)."""
from . import layout, slant, contour, texture, gradient, region, topology, allograph  # noqa: F401
