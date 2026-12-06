"""
Per-cell handwriting feature extraction for writer identification, PD
diagnosis and gender detection from handwriting grids.

Layout
------
core.py        FeatureConfig, CellContext (lazy cached skeleton / contours /
               components / segments), feature registry and decorators
skeleton.py    skeleton segmentation and path utilities (shared)
extract.py     grid iteration, reductions, public entry points
generic/       taxonomy features, one module per family:
               layout, slant, contour, texture, gradient, region, topology,
               allograph
pd/            PD-specific features from the PD literature (same families)

Design contract (unchanged)
---------------------------
* The image is a grid of cells defined by `x_array` (vertical grid lines,
  including 0 and width) and `y_array` (horizontal grid lines, including 0
  and height).  Each cell holds ~1 character (up to ~3 in some modalities).
* Scalars are computed **per cell**, then reduced across the non-empty cells
  (mean / std / median / iqr).  Distributions (PDFs) are pooled over cells.
  The number of characters therefore does not change the descriptor length.
* Sizes are in **absolute pixels** (constant acquisition resolution).  The
  grid is an assembly artefact, so nothing is normalised by cell size and no
  page-layout feature (margins, line spacing) is computed.
* Cells are traversed in row-major order (= writing order); this is what
  makes the trend (micrographia) features meaningful.
* Ink polarity: bright ink by default; ``ink_is_bright=False`` for dark ink.

Quick use
---------
>>> from src.utils.handwriting_features import extract_image_properties
>>> props = extract_image_properties(img, xs, ys)                    # everything
>>> props = extract_image_properties(img, xs, ys, groups=("pd",))    # PD only
>>> props = extract_image_properties(img, xs, ys, include=["pd_pdad"])
>>> list_features(groups=("generic",))                              # what exists

To add a feature: write a function ``fn(ctx) -> dict`` in the right module
and decorate it with ``@cell_feature(name, group=..., family=..., keys=...)``
(or ``pooled_feature`` / ``image_feature``).  It is then picked up by the
extractor, the parquet pipeline and ``src/scripts/inspect_features.py``.
"""
from .core import (FAMILIES, FEATURES, GROUPS, CellContext, FeatureConfig,  # noqa: F401
                   cell_feature, debug_view, image_feature, pooled_feature,
                   select_features)
from .extract import (ExtractionResult, extract_generic_features,
                      extract_image_properties, extract_pd_features,
                      list_features, output_columns, run_extraction)

__all__ = ["extract_image_properties", "extract_generic_features", "extract_pd_features",
           "run_extraction", "list_features", "output_columns", "FeatureConfig",
           "CellContext", "ExtractionResult", "FEATURES", "GROUPS", "FAMILIES"]
