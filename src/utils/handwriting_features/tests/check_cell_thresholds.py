#!/usr/bin/env python3
"""
Were ``min_ink_pixels`` and ``min_component_area`` sensible?

Re-binarises a random sample of images with BOTH filters switched off and
records every cell's ink count and every connected component's size.  Writes
histograms, a sensitivity table and galleries of the borderline cells / blobs
to look at.

Examples
--------
# 400 images from the shards, same arguments as feature_extraction_from_shard.py
python src/scripts/check_cell_thresholds.py --pattern-csv P.csv --offsets-csv O.csv \
    --root /shards --grid-path /grids --n 400 --variants X --out debug/thresholds

# local test images (grid inferred from the empty bands)
python src/scripts/check_cell_thresholds.py --images "data/*.png" --auto-grid --dark-ink

What to look for
----------------
* cell ink histogram: real chunks form a big mode at hundreds of pixels;
  specks / strokes leaking over the grid line sit far below.  The threshold
  should be in the valley between them.  If ``num`` (chunks in the grid,
  from grid_lookup) is available, the table "cells vs num" says which
  threshold makes the number of non-empty cells match it most often.
* component histogram: same idea for blobs.  Look at the gallery: if what is
  just below the threshold is i-dots, accents, full stops or pieces of broken
  strokes, the threshold is too high for the fragment counts; if it is dust,
  it is fine.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scipy import ndimage as ndi  # noqa: E402

from src.utils.handwriting_features.core import binarize  # noqa: E402
from src.utils.handwriting_features.extract import iterate_cells  # noqa: E402

CELL_THR = (1, 4, 8, 12, 16, 24, 32, 48, 64, 96)
COMP_THR = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("sample from shards (as feature_extraction_from_shard.py)")
    g.add_argument("--pattern-csv")
    g.add_argument("--offsets-csv")
    g.add_argument("--root")
    g.add_argument("--grid-path")
    g.add_argument("--variants", nargs="*")
    g.add_argument("--questions", nargs="*", type=int)
    g.add_argument("--n", type=int, default=300, help="images to sample")
    g.add_argument("--seed", type=int, default=0)
    loc = p.add_argument_group("local images")
    loc.add_argument("--images", help="glob of image files")
    loc.add_argument("--auto-grid", action="store_true")
    b = p.add_argument_group("binarisation (use the values of your extraction)")
    b.add_argument("--threshold", type=int, default=128)
    b.add_argument("--dark-ink", action="store_true", help="ink darker than background")
    b.add_argument("--otsu", action="store_true")
    b.add_argument("--min-ink-pixels", type=int, default=12, help="value to evaluate")
    b.add_argument("--min-component-area", type=int, default=8, help="value to evaluate")
    p.add_argument("--out", type=Path, default=ROOT / "debug" / "thresholds")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #
def shard_samples(a):
    import src.scripts.feature_extraction_from_shard as fes
    df = fes.load_todo(a.pattern_csv, a.offsets_csv, a.variants, a.questions)
    df = df.sample(min(a.n, len(df)), random_state=a.seed)
    fes._init_worker(a.grid_path, a.root, None)
    handles = {}

    def read(rel, off, size):
        fh = handles.get(rel)
        if fh is None:
            fh = handles[rel] = open(Path(a.root) / rel, "rb")
        fh.seek(int(off))
        return fh.read(int(size))

    from PIL import Image
    try:
        for r in df.to_dict("records"):
            meta = {} if pd.isna(r["json_shard"]) else json.loads(
                read(r["json_shard"], r["json_offset"], r["json_size"]))
            try:
                grid = fes._get_grid(r["unique_id"], r["q"], r["modality"], meta)
                num = int(fes.grid_lookup(fes._GRID, r["unique_id"].split("_")[0],
                                          f"q{r['q']}", r["modality"])[0])
            except KeyError:
                continue
            if grid is None:
                continue
            img = Image.open(io.BytesIO(read(r["shard"], r["offset"], r["size"])))
            img.load()
            xs = [0] + sorted(grid[0, :].tolist()) + [img.width]
            ys = [0] + sorted(grid[1, :].tolist()) + [img.height]
            yield dict(uid=r["unique_id"], q=r["q"], modality=r["modality"], num=num), img, xs, ys
    finally:
        for fh in handles.values():
            fh.close()


def local_samples(a):
    from PIL import Image
    from src.utils.handwriting_features.synthetic import auto_grid
    for f in sorted(glob.glob(a.images)):
        img = Image.open(f)
        img.load()
        xs, ys = auto_grid(img) if a.auto_grid else ([0, img.width], [0, img.height])
        yield dict(uid=Path(f).stem, q=-1, modality="local", num=np.nan), img, xs, ys


class Reservoir:
    def __init__(self, k, rng):
        self.k, self.rng, self.items, self.seen = k, rng, [], 0

    def add(self, item):
        self.seen += 1
        if len(self.items) < self.k:
            self.items.append(item)
        else:
            j = self.rng.integers(self.seen)
            if j < self.k:
                self.items[j] = item


def collect(samples, a):
    rng = np.random.default_rng(a.seed)
    cells, comps = [], []
    border_cells, small_comps = Reservoir(48, rng), Reservoir(48, rng)
    n_img = 0
    for info, img, xs, ys in samples:
        arr = np.asarray(img.convert("L"))
        if arr.max() == arr.min():
            continue
        n_img += 1
        mask = binarize(arr, a.threshold, not a.dark_ink, a.otsu)
        for idx, y0, x0, _, m in iterate_cells(arr, mask, xs, ys, 0):
            n = int(m.sum())
            lab, nc = ndi.label(m, structure=np.ones((3, 3)))
            sizes = np.bincount(lab.ravel())[1:] if nc else np.empty(0, int)
            cells.append(dict(info, cell=idx, ink=n, n_comp=nc, cell_px=m.size,
                              largest_comp=int(sizes.max()) if nc else 0))
            for k, s in enumerate(sizes):
                comps.append(dict(uid=info["uid"], modality=info["modality"], cell=idx,
                                  size=int(s), cell_ink=n))
                if s < 3 * a.min_component_area and n >= a.min_ink_pixels:
                    small_comps.add((m, lab == k + 1, int(s), info["uid"], idx))
            if 0 < n < 4 * a.min_ink_pixels:
                border_cells.add((m, n, info["uid"], idx))
    return n_img, pd.DataFrame(cells), pd.DataFrame(comps), border_cells.items, small_comps.items


def summarise(cells, comps, a, out):
    lines = []
    pr = lambda s="": (print(s), lines.append(s))  # noqa: E731
    inked = cells[cells.ink > 0]
    pr(f"\n== cells: {len(cells)} ({(cells.ink == 0).mean():.1%} with no ink at all)")
    pr("ink px of cells with ink, percentiles: " + ", ".join(
        f"p{q}={np.percentile(inked.ink, q):.0f}" for q in (1, 5, 10, 25, 50)))
    rows = []
    for t in CELL_THR:
        kept = inked[inked.ink >= t]
        row = {"min_ink_pixels": t, "inked cells dropped": 1 - len(kept) / max(len(inked), 1),
               "kept cells with no blob >= min_component_area":
                   (kept.largest_comp < a.min_component_area).mean() if len(kept) else np.nan}
        if cells.num.notna().any():
            per_img = (cells[cells.ink >= t].groupby("uid").size()
                       .reindex(cells.uid.unique(), fill_value=0))
            num = cells.groupby("uid").num.first().reindex(per_img.index)
            d = per_img - num
            row.update({"imgs n_nonempty == num": (d == 0).mean(),
                        "imgs > num (extra cells)": (d > 0).mean(),
                        "imgs < num (lost chunks?)": (d < 0).mean()})
        rows.append(row)
    t1 = pd.DataFrame(rows)
    pr(t1.to_string(index=False, float_format="{:.3f}".format))
    if cells.num.notna().any():
        pr("('num' is grid_lookup's scalar; this comparison assumes it is the number of "
           "chunks placed in the grid)")

    pr(f"\n== components: {len(comps)}")
    pr("size percentiles: " + ", ".join(f"p{q}={np.percentile(comps['size'], q):.0f}"
                                         for q in (1, 5, 10, 25, 50)))
    tot = comps["size"].sum()
    rows = []
    for t in COMP_THR:
        small = comps["size"] < t
        per_cell = comps.assign(small=small).groupby(["uid", "cell"]).small.any()
        rows.append({"min_component_area": t, "blobs counted as fragments": small.mean(),
                     "ink in those blobs": comps["size"][small].sum() / tot,
                     "cells whose n_components changes": per_cell.mean()})
    pr(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))
    if comps.modality.nunique() > 1:
        pr("\nblobs < min_component_area by modality: "
           + str((comps["size"] < a.min_component_area).groupby(comps.modality).mean().round(3).to_dict()))
    (out / "summary.txt").write_text("\n".join(lines))
    t1.to_csv(out / "cells_sensitivity.csv", index=False)


def plots(cells, comps, border_cells, small_comps, a, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    inked = cells.ink[cells.ink > 0]
    bins = np.logspace(0, np.log10(max(inked.max(), 10)) + 0.05, 60)
    ax[0].hist(inked, bins=bins, color="tab:blue")
    ax[0].axvline(a.min_ink_pixels, color="tab:red", label=f"min_ink_pixels={a.min_ink_pixels}")
    ax[0].set(xscale="log", yscale="log", xlabel="ink pixels per cell", ylabel="cells",
              title="cells (want the threshold in the valley)")
    ax[0].legend()
    bins = np.logspace(0, np.log10(max(comps["size"].max(), 10)) + 0.05, 60)
    ax[1].hist(comps["size"], bins=bins, color="tab:green")
    ax[1].axvline(a.min_component_area, color="tab:red",
                  label=f"min_component_area={a.min_component_area}")
    ax[1].set(xscale="log", yscale="log", xlabel="pixels per connected component",
              ylabel="components", title="connected components")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "histograms.png", dpi=130)
    plt.close(fig)

    def gallery(items, render, title, path):
        if not items:
            return
        n = len(items)
        nc = min(8, n)
        nr = int(np.ceil(n / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(1.6 * nc, 1.8 * nr), squeeze=False)
        for axx, it in zip(axes.flat, items):
            render(axx, it)
            axx.set_xticks([])
            axx.set_yticks([])
        for axx in list(axes.flat)[n:]:
            axx.axis("off")
        fig.suptitle(title, fontsize=9)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)

    def r_cell(axx, it):
        m, n, uid, idx = it
        axx.imshow(m, cmap="gray_r", interpolation="nearest")
        dropped = n < a.min_ink_pixels
        axx.set_title(f"{n}px {'DROP' if dropped else 'keep'}\n{uid[:10]} c{idx}", fontsize=6,
                      color="tab:red" if dropped else "k")

    def r_comp(axx, it):
        m, c, s, uid, idx = it
        rgb = np.ones(m.shape + (3,))
        rgb[m] = 0.6
        rgb[c] = (0.85, 0.1, 0.1)
        axx.imshow(rgb, interpolation="nearest")
        frag = s < a.min_component_area
        axx.set_title(f"{s}px {'fragment' if frag else 'kept'}\n{uid[:10]} c{idx}", fontsize=6,
                      color="tab:red" if frag else "k")

    gallery(sorted(border_cells, key=lambda t: t[1]), r_cell,
            f"random cells with 1..{4 * a.min_ink_pixels - 1} ink px (cell shown whole)",
            out / "gallery_borderline_cells.png")
    gallery(sorted(small_comps, key=lambda t: t[2]), r_comp,
            f"random blobs < {3 * a.min_component_area} px (red) inside kept cells",
            out / "gallery_small_components.png")


def main():
    a = parse_args()
    if a.images:
        samples = local_samples(a)
    elif a.pattern_csv:
        samples = shard_samples(a)
    else:
        sys.exit("give --pattern-csv ... (shards) or --images (local files)")
    a.out.mkdir(parents=True, exist_ok=True)
    n_img, cells, comps, border_cells, small_comps = collect(samples, a)
    print(f"\nsampled {n_img} non-uniform images")
    if cells.empty:
        sys.exit("no cells found")
    cells.to_csv(a.out / "cells.csv", index=False)
    comps.to_csv(a.out / "components.csv", index=False)
    summarise(cells, comps, a, a.out)
    plots(cells, comps, border_cells, small_comps, a, a.out)
    print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()