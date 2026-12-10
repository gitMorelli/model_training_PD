#!/usr/bin/env python3
"""
Inspect handwriting features one at a time on a test image.

Examples
--------
# what is available (name, group, family, kind, n outputs, reference)
python src/scripts/inspect_features.py --list
python src/scripts/inspect_features.py --list --group pd

# one feature on a real grid image (grid inferred from the empty bands)
python src/scripts/inspect_features.py --image data/X_white_bg.png --auto-grid --dark-ink \
    --feature pd_segment_shape

# explicit grid lines, a whole family, only cell 3
python src/scripts/inspect_features.py --image img.png --x 0 64 128 192 --y 0 64 128 \
    --family slant --cell 3

# grid from a json file {"x": [...], "y": [...]}, all PD features
python src/scripts/inspect_features.py --image img.png --grid-json grid.json --group pd

# synthetic images with known ground truth (slant, tremor, micrographia, shapes)
python src/scripts/inspect_features.py --synthetic tremor --feature pd_tremor_relative

Outputs (in --out, default debug/inspect_features/<image>/):
  overview.png         image, grid, cell indices, binarised ink in red
  <feature>.png        one panel per cell with the feature's debug view and values
                       (+ the pooled distribution for histogram features)
  per_cell.csv         per-cell values of the selected cell features
  image_features.json  final aggregated values of the selected features
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.handwriting_features import (FAMILIES, GROUPS, FeatureConfig,  # noqa: E402
                                            list_features, run_extraction,
                                            select_features)
from src.utils.handwriting_features.core import DEBUG_LEGENDS, DEBUG_VIEWS  # noqa: E402
from src.utils.handwriting_features.synthetic import SCENARIOS, auto_grid, scenario  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("input")
    src.add_argument("--image", type=Path)
    src.add_argument("--synthetic", choices=sorted(SCENARIOS))
    src.add_argument("--x", type=int, nargs="+", help="vertical grid lines incl. 0 and width")
    src.add_argument("--y", type=int, nargs="+", help="horizontal grid lines incl. 0 and height")
    src.add_argument("--grid-json", type=Path, help='json with {"x": [...], "y": [...]}')
    src.add_argument("--auto-grid", action="store_true", help="infer the grid from empty bands")
    src.add_argument("--dark-ink", action="store_true", help="ink darker than background")
    src.add_argument("--threshold", type=int, default=128)
    src.add_argument("--otsu", action="store_true")

    sel = p.add_argument_group("selection")
    sel.add_argument("--list", action="store_true", help="list features and exit")
    sel.add_argument("--feature", action="append", help="feature name (repeatable)")
    sel.add_argument("--family", action="append", choices=FAMILIES)
    sel.add_argument("--group", action="append", choices=GROUPS)
    sel.add_argument("--cell", type=int, action="append", help="row-major cell index (repeatable)")
    sel.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                     help="override a FeatureConfig field, e.g. --set tremor_sigma=3")

    out = p.add_argument_group("output")
    out.add_argument("--out", type=Path)
    out.add_argument("--max-cells", type=int, default=30, help="max panels per figure")
    out.add_argument("--no-plots", action="store_true")
    out.add_argument("--no-strict", action="store_true",
                     help="collect feature errors instead of raising")
    return p.parse_args()


def _config_overrides(pairs):
    import ast
    from dataclasses import fields
    types = {f.name: f.type for f in fields(FeatureConfig)}
    out = {}
    for s in pairs:
        k, _, v = s.partition("=")
        if k not in types:
            sys.exit(f"unknown config field {k!r}; fields: {sorted(types)}")
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def load_input(a):
    from PIL import Image
    specs = None
    if a.synthetic:
        img, xs, ys = scenario(a.synthetic, ink_bright=not a.dark_ink)
        specs = SCENARIOS[a.synthetic]()
        name = f"synthetic_{a.synthetic}"
    elif a.image:
        img = Image.open(a.image)
        img.load()
        name = a.image.stem
        if a.grid_json:
            g = json.loads(a.grid_json.read_text())
            xs, ys = g["x"], g["y"]
        elif a.x and a.y:
            xs, ys = a.x, a.y
        elif a.auto_grid:
            xs, ys = auto_grid(img)
        else:
            xs, ys = [0, img.width], [0, img.height]
            print("no grid given: the whole image is one cell (use --auto-grid / --x --y)")
    else:
        sys.exit("give --image or --synthetic (or --list)")
    return img, list(map(int, xs)), list(map(int, ys)), name, specs


def print_table(feats, res, cfg, cells_filter, specs):
    import pandas as pd
    rows = []
    for ctx, vals, pooled in zip(res.contexts, res.per_cell, res.per_cell_pooled):
        if cells_filter and ctx.index not in cells_filter:
            continue
        row = {"cell": ctx.index, "ink_px": ctx.ink_area}
        if specs is not None and ctx.index < len(specs):
            row["spec"] = ",".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{v}"
                                   for k, v in specs[ctx.index].items())
        for f in feats:
            if f.kind == "cell":
                for k in f.output_keys(cfg):
                    row[k] = vals.get(k, np.nan)
            elif f.kind == "pooled":
                v = pooled.get(f.name)
                row[f"{f.name}[argmax]"] = int(np.nanargmax(v)) if v is not None and np.isfinite(v).any() else -1
        rows.append(row)
    df = pd.DataFrame(rows)
    with pd.option_context("display.max_columns", 30, "display.width", 200,
                           "display.float_format", "{:.4g}".format):
        print(df.to_string(index=False) if len(df) else "(no non-empty cells)")
    return df


def plot_overview(img, xs, ys, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arr = np.asarray(img.convert("L"))
    fig, ax = plt.subplots(figsize=(8, 8 * arr.shape[0] / max(arr.shape[1], 1)))
    ax.imshow(arr, cmap="gray")
    ov = np.zeros(arr.shape + (4,))
    ov[res.mask] = (1, 0, 0, 0.45)
    ax.imshow(ov)
    for x in xs:
        ax.axvline(x - 0.5, color="lime", lw=0.7)
    for y in ys:
        ax.axhline(y - 0.5, color="lime", lw=0.7)
    k = 0
    nonempty = set(res.indices)
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            ax.text(xs[i] + 2, ys[j] + 2, str(k), color="yellow" if k in nonempty else "0.5",
                    fontsize=7, va="top")
            k += 1
    ax.set_title("ink mask in red; cell index (grey = empty)", fontsize=9)
    ax.axis("off")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _default_view(ctx, ax, values):
    ax.imshow(ctx.crop, cmap="gray", alpha=0.6)
    ax.imshow(np.where(ctx.skeleton, 1.0, np.nan), cmap="autumn", vmin=0, vmax=1)


def plot_feature(feat, res, cfg, cells_filter, max_cells, path, props):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = [(c, v, p) for c, v, p in zip(res.contexts, res.per_cell, res.per_cell_pooled)
             if not cells_filter or c.index in cells_filter][:max_cells]
    if feat.kind == "image":
        items = []
    extra = 1 if feat.kind in ("pooled", "image") else 0
    n = len(items) + extra
    if n == 0:
        return
    nc = min(6, n)
    nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(2.3 * nc, 2.6 * nr), squeeze=False)
    view = DEBUG_VIEWS.get(feat.name, _default_view)
    keys = feat.output_keys(cfg) if feat.kind == "cell" else ()
    for ax, (ctx, vals, pooled) in zip(axes.flat, items):
        v = {k: vals.get(k, np.nan) for k in keys}
        try:
            view(ctx, ax, v)
        except Exception as exc:  # a broken plot must not hide the numbers
            ax.text(0.5, 0.5, f"plot error:\n{exc}", ha="center", fontsize=6, transform=ax.transAxes)
        txt = "\n".join(f"{k}={x:.3g}" for k, x in list(v.items())[:6])
        if feat.kind == "pooled":
            pv = pooled.get(feat.name)
            if pv is not None and pv.sum() > 0 and feat.pool == "pdf":
                txt = f"n={pv.sum():.0f}, argmax={int(np.argmax(pv))}"
        ax.set_title(f"cell {ctx.index}\n{txt}", fontsize=6, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    if extra:
        ax = axes.flat[len(items)]
        cols = feat.column_names(cfg)
        vals = np.array([props.get(c, np.nan) for c in cols])
        if feat.kind == "pooled":
            ax.bar(np.arange(len(vals)), vals, color="tab:blue")
            ax.set_title(f"pooled ({feat.pool}) over cells", fontsize=7)
        else:
            ax.axis("off")
            ax.text(0, 1, "\n".join(f"{c} = {v:.4g}" for c, v in zip(cols, vals)),
                    va="top", fontsize=7, family="monospace", transform=ax.transAxes)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    legend = DEBUG_LEGENDS.get(feat.name, "")
    fig.suptitle(f"{feat.name}  [{feat.group} / {feat.family} / {feat.kind}]"
                 + (f"\n{legend}" if legend else ""), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    a = parse_args()
    if a.list:
        print(f"{'name':32s} {'group':8s} {'family':10s} {'kind':7s} {'n':>4s}  ref")
        for name, g, fam, kind, n, ref in list_features(a.group, a.family):
            print(f"{name:32s} {g:8s} {fam:10s} {kind:7s} {n:4d}  {ref}")
        return

    img, xs, ys, name, specs = load_input(a)
    overrides = _config_overrides(a.set)
    cfg = FeatureConfig(threshold=a.threshold, ink_is_bright=not a.dark_ink,
                        use_otsu=a.otsu, strict=not a.no_strict, **overrides)
    feats = select_features(include=a.feature) if a.feature else []
    if a.group or a.family or not a.feature:
        names = {f.name for f in feats}
        feats += [f for f in select_features(a.group, a.family) if f.name not in names]
    res = run_extraction(img, xs, ys, config=cfg, include=[f.name for f in feats])

    print(f"image {name}: {img.width}x{img.height}, grid {len(ys) - 1}x{len(xs) - 1}, "
          f"{len(res.contexts)} non-empty cells, {len(feats)} feature(s)")
    fill = [c.ink_area / c.mask_cell.size for c in res.contexts]
    if fill and np.median(fill) > 0.5:
        print("WARNING: most cells are >50% ink - wrong polarity? try --dark-ink / without it")
    for f in feats:
        print(f"  - {f.name} [{f.group}/{f.family}/{f.kind}] {f.ref}")
        if f.note:
            print("      " + f.note.replace("\n", "\n      "))
    print()
    df = print_table(feats, res, cfg, a.cell, specs)

    print("\naggregated output:")
    for f in feats:
        for c in f.column_names(cfg):
            print(f"  {c:48s} {res.props.get(c, np.nan):.5g}")
    if res.errors:
        print(f"\n{len(res.errors)} feature error(s):")
        for e in res.errors[:20]:
            print("  ", e)

    out = a.out or ROOT / "debug" / "inspect_features" / name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_cell.csv", index=False)
    sel_cols = {c for f in feats for c in f.column_names(cfg)}
    (out / "image_features.json").write_text(json.dumps(
        {k: v for k, v in res.props.items() if k in sel_cols or not k.startswith(("cell_", "hist_", "vec_"))},
        indent=1, default=float))
    if not a.no_plots:
        plot_overview(img, xs, ys, res, out / "overview.png")
        for f in feats:
            plot_feature(f, res, cfg, a.cell, a.max_cells, out / f"{f.name}.png", res.props)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
