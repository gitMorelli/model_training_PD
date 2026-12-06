"""
Skeleton and path utilities shared by the generic and the PD features.

* neighbour counts / 8-bit neighbourhood codes / crossing numbers
* ``segment_skeleton``: cut the skeleton at end and fork pixels into ordered
  pixel paths (Helsper et al. 1996 segmentation, with skimage's thinning in
  place of the Safe Point Thinning Algorithm)
* path helpers: unit-arc-length resampling, smoothing, signed deviation from
  a smoothed reference, curvature
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

# ring of the 8 neighbours, clockwise from the top-left (row, col offsets)
RING = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
_NB_KERNEL = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
# bit weights placed so that convolution gives bit k for neighbour RING[k]
_CODE_KERNEL = np.zeros((3, 3), dtype=np.int64)
for _k, (_dr, _dc) in enumerate(RING):
    # ndi.convolve flips the kernel, so put the weight at the mirrored spot
    _CODE_KERNEL[1 - _dr, 1 - _dc] = 1 << _k


def neighbour_count(skel: np.ndarray) -> np.ndarray:
    nb = ndi.convolve(skel.astype(np.uint8), _NB_KERNEL, mode="constant", cval=0)
    return np.where(skel, nb, 0)


def neighbour_codes(skel: np.ndarray) -> np.ndarray:
    code = ndi.convolve(skel.astype(np.int64), _CODE_KERNEL, mode="constant", cval=0)
    return np.where(skel, code, 0)


def _ring_bits(code: int):
    return [(code >> k) & 1 for k in range(8)]


def _groups(code: int):
    """Contiguous groups of set bits around the ring -> list of lists of k."""
    bits = _ring_bits(code)
    if not any(bits):
        return []
    if all(bits):
        return [list(range(8))]
    start = next(k for k in range(8) if bits[k] and not bits[k - 1])
    groups, cur = [], []
    for i in range(8):
        k = (start + i) % 8
        if bits[k]:
            cur.append(k)
        elif cur:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


CROSSING_LUT = np.array([len(_groups(c)) for c in range(256)], dtype=np.int64)


def _group_direction(group):
    """Unit vector (x right, y up) of the mean direction of a ring group."""
    v = np.zeros(2)
    for k in group:
        dr, dc = RING[k]
        n = np.hypot(dr, dc)
        v += np.array([dc, -dr]) / n
    return v / (np.linalg.norm(v) + 1e-12)


# Critical-point types (Zhi et al. 2016), from the 8-neighbourhood
CP_TYPES = ("dot", "end", "bump", "perp", "cusp", "T", "Y", "cross", "star")


def _critical_type(code: int) -> int:
    """Index in CP_TYPES, or -1 for an ordinary (straight) line pixel."""
    g = _groups(code)
    n = len(g)
    if code == 0:
        return 0
    if n == 1:
        return 1
    if n == 2:
        a, b = _group_direction(g[0]), _group_direction(g[1])
        angle = np.degrees(np.arccos(np.clip(a @ b, -1, 1)))
        turn = 180.0 - angle
        if turn < 22.5:
            return -1
        if turn < 67.5:
            return 2
        if turn < 112.5:
            return 3
        return 4
    if n == 3:
        dirs = [_group_direction(x) for x in g]
        for i in range(3):
            for j in range(i + 1, 3):
                if np.degrees(np.arccos(np.clip(dirs[i] @ dirs[j], -1, 1))) >= 157.5:
                    return 5
        return 6
    if n == 4:
        return 7
    return 8


CRITICAL_LUT = np.array([_critical_type(c) for c in range(256)], dtype=np.int64)


# --------------------------------------------------------------------------- #
# segmentation
# --------------------------------------------------------------------------- #
@dataclass
class Segment:
    path: np.ndarray          # (N, 2) float, ordered (row, col) pixel centres
    closed: bool              # True for a cycle without end points
    length: float             # arc length in px

    @property
    def n(self):
        return self.path.shape[0]


def junction_mask(skel: np.ndarray) -> np.ndarray:
    codes = neighbour_codes(skel)
    cn = CROSSING_LUT[codes]
    nb = neighbour_count(skel)
    return skel & ((cn >= 3) | (nb >= 4))


def junction_clusters(skel: np.ndarray):
    """Label map of merged junction regions (fork pixels dilated by 1 px,
    restricted to the skeleton) and their number."""
    J = junction_mask(skel)
    if not J.any():
        return np.zeros(skel.shape, dtype=int), 0
    grown = ndi.binary_dilation(J, structure=np.ones((3, 3))) & skel
    return ndi.label(grown, structure=np.ones((3, 3)))


def junction_branches(skel: np.ndarray, cluster: np.ndarray):
    """Unit direction vectors (x right, y up) of the branches leaving a
    junction cluster, measured from its centroid to each branch's pixels at
    1-3 px from the cluster."""
    near = ndi.binary_dilation(cluster, structure=np.ones((3, 3)), iterations=3) & skel & ~cluster
    lab, n = ndi.label(near, structure=np.ones((3, 3)))
    cy, cx = np.argwhere(cluster).mean(axis=0)
    out = []
    for i in range(1, n + 1):
        r, c = np.argwhere(lab == i).mean(axis=0)
        v = np.array([c - cx, -(r - cy)])
        nv = np.linalg.norm(v)
        if nv > 0:
            out.append(v / nv)
    return out


def _order_component(pix: np.ndarray):
    """Order the pixels of a thin 8-connected component into a walk.
    Returns (ordered (N,2) int array, closed flag)."""
    index = {(int(r), int(c)): i for i, (r, c) in enumerate(pix)}
    nbrs = []
    for r, c in pix:
        lst = []
        for dr, dc in RING:
            j = index.get((int(r) + dr, int(c) + dc))
            if j is not None:
                lst.append((abs(dr) + abs(dc), j))   # 1 = 4-adjacent, 2 = diagonal
        nbrs.append(sorted(lst))
    degree = np.array([len(x) for x in nbrs])
    ends = np.flatnonzero(degree <= 1)
    closed = ends.size == 0 and pix.shape[0] >= 4
    start = int(ends[0]) if ends.size else 0
    order, seen, cur = [start], {start}, start
    while True:
        nxt = next((j for _, j in nbrs[cur] if j not in seen), None)
        if nxt is None:
            break
        order.append(nxt)
        seen.add(nxt)
        cur = nxt
    return pix[order], closed


def segment_skeleton(skel: np.ndarray, junction_margin: int = 1):
    """Cut a skeleton at fork pixels (and `junction_margin` px around them)
    and return the remaining pieces as ordered ``Segment`` paths."""
    if not skel.any():
        return []
    junc = junction_mask(skel)
    if junction_margin > 0 and junc.any():
        junc = ndi.binary_dilation(junc, structure=np.ones((3, 3)),
                                   iterations=junction_margin) & skel
    rest = skel & ~junc
    lab, n = ndi.label(rest, structure=np.ones((3, 3)))
    if n == 0:
        return []
    out = []
    objs = ndi.find_objects(lab)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        rr, cc = np.nonzero(lab[sl] == i)
        pix = np.stack([rr + sl[0].start, cc + sl[1].start], axis=1)
        ordered, closed = _order_component(pix)
        p = ordered.astype(np.float64)
        steps = np.hypot(*np.diff(p, axis=0).T) if p.shape[0] > 1 else np.zeros(0)
        length = float(steps.sum()) + (float(np.hypot(*(p[0] - p[-1]))) if closed else 0.0)
        out.append(Segment(path=p, closed=closed, length=max(length, 1.0)))
    return out


# --------------------------------------------------------------------------- #
# path helpers
# --------------------------------------------------------------------------- #
def resample_path(p: np.ndarray, step: float = 1.0, closed: bool = False) -> np.ndarray:
    """Resample a polyline at constant arc length."""
    p = np.asarray(p, dtype=np.float64)
    if closed and not np.allclose(p[0], p[-1]):
        p = np.vstack([p, p[:1]])
    d = np.hypot(*np.diff(p, axis=0).T)
    keep = np.concatenate(([True], d > 1e-9))
    p = p[keep]
    if p.shape[0] < 2:
        return p
    s = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))))
    total = s[-1]
    if total < step:
        return p
    n = int(np.floor(total / step)) + (0 if closed else 1)
    t = np.arange(n) * step
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], axis=1)


def smooth_path(p: np.ndarray, sigma: float, closed: bool) -> np.ndarray:
    mode = "wrap" if closed else "nearest"
    return np.stack([ndi.gaussian_filter1d(p[:, k], sigma, mode=mode) for k in range(2)], axis=1)


def signed_deviation(p: np.ndarray, ref: np.ndarray, closed: bool) -> np.ndarray:
    """Signed distance of each point of `p` from the reference curve `ref`
    (same sampling), measured along the reference normal."""
    if closed:
        t = (np.roll(ref, -1, axis=0) - np.roll(ref, 1, axis=0)) / 2.0
    else:
        t = np.gradient(ref, axis=0)
    t /= (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)
    normal = np.stack([-t[:, 1], t[:, 0]], axis=1)
    return ((p - ref) * normal).sum(axis=1)


def path_curvature(p: np.ndarray, closed: bool) -> np.ndarray:
    """Signed curvature (1/px) of a unit-step path (row, col)."""
    x, y = p[:, 1], -p[:, 0]
    if closed:
        def d(a):
            return (np.roll(a, -1) - np.roll(a, 1)) / 2.0
    else:
        def d(a):
            return np.gradient(a)
    dx, dy = d(x), d(y)
    ddx, ddy = d(dx), d(dy)
    den = (dx ** 2 + dy ** 2) ** 1.5
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (dx * ddy - dy * ddx) / den
    return k[np.isfinite(k)]


def principal_angles(p: np.ndarray):
    """(slant_from_vertical_deg, angle_from_horizontal_deg) of the regression
    line of a point set (row, col).  Slant > 0 = top leaning to the right."""
    x, y = p[:, 1], -p[:, 0]
    x = x - x.mean()
    y = y - y.mean()
    cov = np.array([[x @ x, x @ y], [x @ y, y @ y]])
    w, v = np.linalg.eigh(cov)
    vx, vy = v[:, 1]
    if vy < 0 or (vy == 0 and vx < 0):
        vx, vy = -vx, -vy
    slant = np.degrees(np.arctan2(vx, vy))            # from vertical
    if vx < 0:
        hx, hy = -vx, -vy
    else:
        hx, hy = vx, vy
    horiz = np.degrees(np.arctan2(hy, hx))            # from horizontal, (-90, 90]
    resid = np.sqrt(max(w[0], 0.0) / max(p.shape[0], 1))   # RMS distance to the line
    return float(slant), float(horiz), float(resid)


def shoelace(xy: np.ndarray) -> float:
    """Signed polygon area (counter-clockwise positive) of an (N,2) x,y array."""
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
