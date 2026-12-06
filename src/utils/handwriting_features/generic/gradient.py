"""
Family 5 - gradient and keypoint descriptors.

Not implemented: SIFT and its variants.  They yield a variable number of
keypoints and need a codebook (bag of visual words) learnt on the training
set before a fixed-length per-image vector exists, which does not fit a
stateless per-image extractor.  Same for grapheme codebooks (family 8).
"""
from itertools import combinations

import numpy as np

from ..core import pooled_feature
from .contour import ring_offsets, shifted


def _square_resize(img, size):
    from skimage.transform import resize
    h, w = img.shape
    n = max(h, w)
    sq = np.zeros((n, n), dtype=np.float64)
    sq[(n - h) // 2:(n - h) // 2 + h, (n - w) // 2:(n - w) // 2 + w] = img
    return resize(sq, (size, size), order=1, anti_aliasing=True)


@pooled_feature("phog", group="generic", family="gradient", size=45, pool="mean",
                ref="bouadjenekAgeGenderHandedness2015a,gornaleBehavioralBiometricData2021,pradeepAutomatedDetectionParkinsons2025")
def phog(ctx):
    """Pyramid HOG of the cell resized to ``hog_size`` (aspect kept by
    padding): level 0 = 9-bin orientation histogram of the whole cell,
    level 1 = 2x2 cells x 9 bins.  Averaged over cells."""
    from skimage.feature import hog
    S = ctx.cfg.hog_size
    img = _square_resize(ctx.gray_pad, S)
    l1 = hog(img, orientations=9, pixels_per_cell=(S // 2, S // 2), cells_per_block=(1, 1),
             feature_vector=True)
    l0 = hog(img, orientations=9, pixels_per_cell=(S, S), cells_per_block=(1, 1),
             feature_vector=True)
    return np.concatenate([l0, l1])


def _micro_size(cfg):
    n = 4 * (cfg.micro_window - 1)
    return n * (n - 1) // 2


@pooled_feature("grid_microstructure_pdf", group="generic", family="gradient",
                size=_micro_size, ref="tanMultifeatureSelectionHandwriting2016")
def grid_microstructure_pdf(ctx):
    """Grid micro-structure: for each contour pixel, which PAIRS of positions
    on the boundary of a small window around it are also contour pixels
    (joint distribution of contour pixel pairs)."""
    B = ctx.boundary
    w = ctx.cfg.micro_window
    rings = [B & shifted(B, dr, dc, w) for dr, dc in ring_offsets(w)]
    return np.array([(a & b).sum() for a, b in combinations(rings, 2)], dtype=np.float64)
