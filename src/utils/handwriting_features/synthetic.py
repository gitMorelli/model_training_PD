"""
Test inputs for the features: synthetic grids with KNOWN properties (slant,
tremor, micrographia, arcade / garland / loop shapes) and an automatic grid
detector for real images without stored grid coordinates.

Used by ``src/scripts/inspect_features.py`` and
``src/tests/test_handwriting_features.py``.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


# --------------------------------------------------------------------------- #
# glyphs: lists of polylines in a unit box, (row, col) with rows DOWN,
# centred on (0, 0), height ~1
# --------------------------------------------------------------------------- #
def _arc(cx, cy, r, a0, a1, n=60):
    t = np.radians(np.linspace(a0, a1, n))
    return np.stack([cy - r * np.sin(t), cx + r * np.cos(t)], axis=1)


GLYPHS = {
    "l": lambda: [np.array([[-0.5, 0.0], [0.5, 0.0]])],
    "X": lambda: [np.array([[-0.5, -0.4], [0.5, 0.4]]), np.array([[-0.5, 0.4], [0.5, -0.4]])],
    "o": lambda: [_arc(0, 0, 0.4, 0, 360, 120)],
    "n": lambda: [np.array([[0.4, -0.35], [-0.1, -0.35]]), _arc(0, 0.0, 0.35, 180, 0),
                  np.array([[0.0, 0.35], [0.4, 0.35]])],          # arcade
    "u": lambda: [_arc(0, -0.1, 0.4, 180, 360)],                  # garland
    "arch": lambda: [_arc(0, 0.2, 0.45, 180, 0)],                 # half circle, arcade
    "cup": lambda: [_arc(0, -0.2, 0.45, 180, 360)],               # half circle, garland
    "wave": lambda: [np.stack([0.15 * np.sin(np.linspace(0, 4 * np.pi, 80)),
                               np.linspace(-0.5, 0.5, 80)], axis=1)],
}


def _densify(p, step=0.25):
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(int(np.ceil(np.hypot(*(b - a)) / step)), 1)
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.append(a + t * (b - a))
    return np.vstack(out)


def transform_glyph(paths, size=40.0, shear_deg=0.0, scale=1.0, tremor_amp=0.0,
                    tremor_period=6.0, rng=None):
    """Scale to `size` px, shear (> 0 = top leaning right) and add a
    sinusoidal tremor of `tremor_amp` px perpendicular to the stroke."""
    rng = rng or np.random.default_rng(0)
    out = []
    for p in paths:
        q = _densify(p * size * scale, step=0.25)
        q[:, 1] = q[:, 1] - np.tan(np.radians(shear_deg)) * q[:, 0]
        if tremor_amp > 0:
            d = np.gradient(q, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
            nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)
            s = np.concatenate(([0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))))
            phase = rng.uniform(0, 2 * np.pi)
            q = q + (tremor_amp * np.sin(2 * np.pi * s / tremor_period + phase))[:, None] * nrm
        out.append(q)
    return out


def render(paths, shape, centre, width=3.0):
    """Rasterise polylines as strokes of `width` px into a bool mask."""
    m = np.zeros(shape, dtype=bool)
    for p in paths:
        q = np.round(p + np.asarray(centre)).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < shape[0]) & (q[:, 1] >= 0) & (q[:, 1] < shape[1])
        m[q[ok, 0], q[ok, 1]] = True
    r = max(int(round((width - 1) / 2)), 0)
    if r:
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        m = ndi.binary_dilation(m, structure=(yy ** 2 + xx ** 2) <= r * r + 0.5)
    return m


def make_grid(cells, n_cols=5, cell=64, width=3.0, ink_bright=True):
    """cells: list of dicts with keys glyph, and optional size / shear_deg /
    scale / tremor_amp / tremor_period / seed.  Returns (PIL image, xs, ys)."""
    from PIL import Image
    n_rows = int(np.ceil(len(cells) / n_cols))
    H, W = n_rows * cell, n_cols * cell
    mask = np.zeros((H, W), dtype=bool)
    for k, spec in enumerate(cells):
        spec = dict(spec)
        g = GLYPHS[spec.pop("glyph")]()
        rng = np.random.default_rng(spec.pop("seed", k))
        paths = transform_glyph(g, rng=rng, **{"size": cell * 0.6, **spec})
        r, c = divmod(k, n_cols)
        sub = render(paths, (cell, cell), (cell / 2, cell / 2), width)
        mask[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] |= sub
    arr = np.where(mask, 255, 0).astype(np.uint8)
    if not ink_bright:
        arr = 255 - arr
    xs = list(range(0, W + 1, cell))
    ys = list(range(0, H + 1, cell))
    return Image.fromarray(arr), xs, ys


SCENARIOS = {
    "slant": lambda: [dict(glyph=g, shear_deg=a) for a in (-20, -10, 0, 10, 20)
                      for g in ("l", "n", "X", "o", "u")],
    "tremor": lambda: [dict(glyph=g, tremor_amp=a) for a in (0, 0.5, 1.0, 1.5, 2.0)
                       for g in ("l", "o", "n", "wave", "X")],
    "micrographia": lambda: [dict(glyph="X", scale=s) for s in np.linspace(1.0, 0.45, 20)],
    "shapes": lambda: [dict(glyph=g) for g in ("arch", "cup", "o", "l", "X", "n", "u", "wave")],
}


def scenario(name, **kw):
    """Grid of a named scenario (see SCENARIOS): rows vary the parameter,
    columns the glyph."""
    return make_grid(SCENARIOS[name](), **kw)


# --------------------------------------------------------------------------- #
# automatic grid for real images without stored coordinates
# --------------------------------------------------------------------------- #
def auto_grid(img, min_gap=3, tol=10):
    """Grid lines at the middle of the empty bands between content.  Content
    = pixels that differ from the border colour by more than `tol`, so it
    works for both ink-on-canvas and patches-on-canvas images."""
    arr = np.asarray(img.convert("L") if hasattr(img, "convert") else img).astype(np.int16)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    bg = int(np.median(border))
    content = np.abs(arr - bg) > tol

    def lines(profile, size):
        empty = profile == 0
        out = [0]
        i = 0
        while i < size:
            if empty[i]:
                j = i
                while j < size and empty[j]:
                    j += 1
                if i > 0 and j < size and j - i >= min_gap:
                    out.append((i + j) // 2)
                i = j
            else:
                i += 1
        out.append(size)
        return out

    return lines(content.any(axis=0), arr.shape[1]), lines(content.any(axis=1), arr.shape[0])
