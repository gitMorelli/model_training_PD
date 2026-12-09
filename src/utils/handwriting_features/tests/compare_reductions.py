#!/usr/bin/env python3
"""
Mean, median or both?  Decide, for every per-cell feature, which reductions
across cells are worth keeping.

The per-cell values of a random sample of images are extracted once; then,
for each per-cell feature and each pair of reductions (default mean/median
and std/iqr), across the sampled images:

  rho            Spearman correlation between the two reductions.  >= 0.95:
                 they rank the images the same way, one of them is redundant.
  rel_<red>      split-half reliability: the cells of each image are split
                 at random in two halves, the reduction is computed on each
                 half and the two are correlated across images (Spearman-Brown
                 corrected, averaged over --splits splits).  High = the value
                 describes the WRITER, low = it is driven by which cells
                 happen to be there.  The main criterion.
  infl_<red>     how far ONE cell can move the value: median over images of
                 the largest leave-one-cell-out change, in units of the
                 spread of that value across images.  High = outlier cells
                 (cut strokes, ruled lines, stray marks) drive it.
  top_<red>      share of images at the most common value.  High = coarse
                 (e.g. a median of counts that is 0 in most images).

Recommendation per feature (``choice``):
  redundant (rho >= --rho)  keep one: the coarse one (top >= --coarse) loses,
                            then the more reliable (by more than --margin),
                            then the one a single cell moves less; tie -> the
                            robust one (median / iqr).
  not redundant             keep both, unless one is unreliable
                            (rel < --min-rel) or coarse AND less reliable
                            (or both coarse): then only the (more reliable) other.

No labels are used, so the choice is not fitted to the PD / gender targets.

Outputs (--out):  reductions_<a>_<b>.csv (one row per feature), summary.txt,
                  columns_to_keep.txt (extractor columns to keep for these
                  features), reductions_<a>_<b>.png.

Examples
--------
python -m src.utils.handwriting_features.tests.compare_reductions --pattern-csv P.csv --offsets-csv O.csv \
    --root /shards --grid-path /grids --variants X --n 400 --dark-ink --workers 16 \
    --out debug/reductions/X
python -m src.utils.handwriting_features.tests.compare_reductions --images "data/X*.png" --auto-grid --dark-ink
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]   # repository root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.handwriting_features.tests.shard_sampling import add_sampling_args, iter_samples  # noqa: E402
from src.utils.handwriting_features import (FeatureConfig, run_extraction,  # noqa: E402
                                            select_features)

ROBUST = {"median", "iqr"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sampling_args(p)
    b = p.add_argument_group("extraction (use the values of your extraction)")
    b.add_argument("--threshold", type=int, default=128)
    b.add_argument("--dark-ink", action="store_true")
    b.add_argument("--otsu", action="store_true")
    b.add_argument("--min-ink-pixels", type=int, default=12)
    b.add_argument("--min-component-area", type=int, default=8)
    b.add_argument("--legacy-compat", action="store_true",
                   help="evaluate the legacy (biased) stroke width / slant sign")
    b.add_argument("--group", action="append", choices=["generic", "pd"])
    b.add_argument("--family", action="append")
    b.add_argument("--feature", action="append", help="feature name (repeatable)")
    b.add_argument("--exclude", nargs="*", default=[], help="feature names to skip, e.g. slant_shear")
    c = p.add_argument_group("comparison")
    c.add_argument("--pairs", nargs="+", default=["mean:median", "std:iqr"])
    c.add_argument("--min-cells", type=int, default=6,
                   help="images with fewer non-empty cells are skipped (split-half needs cells)")
    c.add_argument("--splits", type=int, default=10)
    c.add_argument("--rho", type=float, default=0.95, help="redundancy threshold")
    c.add_argument("--margin", type=float, default=0.03, help="reliability difference that counts")
    c.add_argument("--min-rel", type=float, default=0.3, help="below this a reduction is noise")
    c.add_argument("--coarse", type=float, default=0.6,
                   help="a reduction is coarse when this share of images has the same value")
    p.add_argument("--workers", type=int, default=0, help="default: SLURM_CPUS_PER_TASK or 1")
    p.add_argument("--out", type=Path, default=ROOT / "debug" / "reductions")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# reductions on a (cells x keys) matrix, NaN-aware, along axis 0
# --------------------------------------------------------------------------- #
def _iqr(m, axis=0):
    q75, q25 = np.nanpercentile(m, [75, 25], axis=axis)
    return q75 - q25


REDUCE = {"mean": lambda m, axis=0: np.nanmean(m, axis=axis),
          "median": lambda m, axis=0: np.nanmedian(m, axis=axis),
          "std": lambda m, axis=0: np.nanstd(m, axis=axis),
          "iqr": _iqr}


def reduce(m, red, min_n=2):
    """Reduction of each column, NaN where fewer than min_n finite cells."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = REDUCE[red](m, axis=0)
    out[np.isfinite(m).sum(axis=0) < min_n] = np.nan
    return out


# --------------------------------------------------------------------------- #
# extraction (parallel over images)
# --------------------------------------------------------------------------- #
_W = {}


def _init(cfg, include, keys):
    _W.update(cfg=cfg, include=include, keys=keys)


def _extract(item):
    info, arr, xs, ys = item
    res = run_extraction(arr, xs, ys, config=_W["cfg"], include=_W["include"])
    M = np.array([[d.get(k, np.nan) for k in _W["keys"]] for d in res.per_cell], dtype=np.float64)
    return info, M.reshape(-1, len(_W["keys"])), res.errors[:3]


def gather(a, cfg, feats, keys):
    def items():
        for info, img, xs, ys in iter_samples(a):
            arr = np.asarray(img.convert("L"))
            if arr.max() > arr.min():
                yield info, arr, xs, ys

    include = [f.name for f in feats]
    workers = a.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    out, n_err = [], 0
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers, initializer=_init, initargs=(cfg, include, keys)) as pool:
            for i, (info, M, err) in enumerate(pool.imap_unordered(_extract, items(), chunksize=2), 1):
                out.append((info, M))
                n_err += len(err)
                if i % 50 == 0:
                    print(f"  {i} images", flush=True)
    else:
        _init(cfg, include, keys)
        for info, M, err in map(_extract, items()):
            out.append((info, M))
            n_err += len(err)
    if n_err:
        print(f"WARNING: {n_err} feature errors (NaN) in the sample", file=sys.stderr)
    return out


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def spearman_cols(A, B, min_n=20):
    """Spearman correlation of each column of A with the same column of B."""
    from scipy.stats import spearmanr
    out = np.full(A.shape[1], np.nan)
    for j in range(A.shape[1]):
        ok = np.isfinite(A[:, j]) & np.isfinite(B[:, j])
        if ok.sum() >= min_n and np.ptp(A[ok, j]) > 0 and np.ptp(B[ok, j]) > 0:
            out[j] = spearmanr(A[ok, j], B[ok, j])[0]
    return out


def metrics(mats, reds, splits, seed):
    rng = np.random.default_rng(seed)
    n_img, k = len(mats), mats[0].shape[1]
    full = {r: np.full((n_img, k), np.nan) for r in reds}
    loo = {r: np.full((n_img, k), np.nan) for r in reds}
    halves = {r: np.full((splits, 2, n_img, k), np.nan) for r in reds}
    for i, M in enumerate(mats):
        c = M.shape[0]
        for r in reds:
            full[r][i] = reduce(M, r)
            # largest change when one cell is left out
            drops = np.stack([reduce(np.delete(M, j, axis=0), r) for j in range(c)])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                loo[r][i] = np.nanmax(np.abs(drops - full[r][i]), axis=0)
        for s in range(splits):
            perm = rng.permutation(c)
            h = (perm[: c // 2], perm[c // 2:])
            for r in reds:
                for t in (0, 1):
                    halves[r][s, t, i] = reduce(M[h[t]], r)
    out = {}
    for r in reds:
        spread = np.nanstd(full[r], axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[f"infl_{r}"] = np.nanmedian(loo[r], axis=0) / np.where(spread > 0, spread, np.nan)
            rs = np.array([spearman_cols(halves[r][s, 0], halves[r][s, 1]) for s in range(splits)])
            rh = np.nanmean(rs, axis=0)
        out[f"rel_{r}"] = np.where(np.isfinite(rh), 2 * rh / (1 + np.abs(rh)), np.nan)
        top = np.full(k, np.nan)
        for j in range(k):
            v = full[r][:, j]
            v = v[np.isfinite(v)]
            if v.size:
                top[j] = pd.Series(np.round(v, 9)).value_counts().iloc[0] / v.size
        out[f"top_{r}"] = top
        out[f"n_{r}"] = np.isfinite(full[r]).sum(axis=0)
    return full, out


def choose(row, a, b, args):
    ra, rb = row[f"rel_{a}"], row[f"rel_{b}"]
    if row["n_images"] < 30 or (np.isnan(ra) and np.isnan(rb)):
        return "undecided", "too few images / constant"
    if np.isnan(ra):
        return b, f"{a} undefined"
    if np.isnan(rb):
        return a, f"{b} undefined"
    ta, tb = row[f"top_{a}"], row[f"top_{b}"]
    ca, cb = ta >= args.coarse > tb, tb >= args.coarse > ta      # only one of them coarse
    if not np.isnan(row["rho"]) and row["rho"] >= args.rho:
        if ca:
            return b, f"redundant; {a} coarse ({ta:.0%} of images share one value)"
        if cb:
            return a, f"redundant; {b} coarse ({tb:.0%} of images share one value)"
        if ra - rb > args.margin:
            return a, "redundant; more reliable"
        if rb - ra > args.margin:
            return b, "redundant; more reliable"
        ia, ib = row[f"infl_{a}"], row[f"infl_{b}"]
        if np.isfinite(ia) and np.isfinite(ib):
            if ia > 2 * ib:
                return b, "redundant; single cells move it less"
            if ib > 2 * ia:
                return a, "redundant; single cells move it less"
        rob = b if b in ROBUST else a
        return rob, "redundant; tie -> robust"
    if ra < args.min_rel and rb < args.min_rel:
        return "neither", "both unreliable"
    if ra < args.min_rel:
        return b, f"{a} unreliable"
    if rb < args.min_rel:
        return a, f"{b} unreliable"
    if ta >= args.coarse and tb >= args.coarse and abs(ra - rb) > args.margin:
        return (a, "both coarse; more reliable") if ra > rb else (b, "both coarse; more reliable")
    if ca and rb - ra > args.margin:
        return b, f"{a} coarse ({ta:.0%} share one value) and less reliable"
    if cb and ra - rb > args.margin:
        return a, f"{b} coarse ({tb:.0%} share one value) and less reliable"
    return "both", "not redundant, both reliable"


def plot_pair(df, a, b, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    sc = ax[0].scatter(df[f"rel_{a}"], df[f"rel_{b}"], c=df["rho"], cmap="viridis", s=10,
                       vmin=0.5, vmax=1)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel=f"split-half reliability of {a}", ylabel=f"... of {b}",
              title="each dot = one per-cell feature", xlim=(-0.1, 1.02), ylim=(-0.1, 1.02))
    fig.colorbar(sc, ax=ax[0], label=f"Spearman rho({a}, {b})")
    ax[1].hist(df["rho"].dropna(), bins=40, color="tab:blue")
    ax[1].set(xlabel=f"rho({a}, {b}) across images", ylabel="features",
              title="redundancy (right = redundant)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pairs = [tuple(p.split(":")) for p in a.pairs]
    reds = sorted({r for p in pairs for r in p})
    bad = [r for r in reds if r not in REDUCE]
    if bad:
        sys.exit(f"unknown reduction(s) {bad}; available {sorted(REDUCE)}")

    cfg = FeatureConfig(threshold=a.threshold, ink_is_bright=not a.dark_ink, use_otsu=a.otsu,
                        min_ink_pixels=a.min_ink_pixels, min_component_area=a.min_component_area,
                        legacy_compat=a.legacy_compat)
    feats = [f for f in select_features(a.group, a.family, a.feature, a.exclude)
             if f.kind == "cell"]
    if not feats:
        sys.exit("no per-cell features selected (only those have reductions)")
    keys = [k for f in feats for k in f.output_keys(cfg)]
    owner = {k: f for f in feats for k in f.output_keys(cfg)}
    print(f"{len(feats)} per-cell features, {len(keys)} values per cell", flush=True)

    data = gather(a, cfg, feats, keys)
    mats = [M for _, M in data if M.shape[0] >= a.min_cells]
    print(f"{len(data)} images extracted, {len(mats)} with >= {a.min_cells} non-empty cells",
          flush=True)
    if len(mats) < 30:
        sys.exit("fewer than 30 usable images: increase --n or lower --min-cells")
    full, m = metrics(mats, reds, a.splits, a.seed)

    lines, keep = [], set()
    for ra, rb in pairs:
        df = pd.DataFrame({"key": keys,
                           "feature": [owner[k].name for k in keys],
                           "group": [owner[k].group for k in keys],
                           "family": [owner[k].family for k in keys],
                           "n_images": np.minimum(m[f"n_{ra}"], m[f"n_{rb}"]),
                           "rho": spearman_cols(full[ra], full[rb])})
        for r in (ra, rb):
            for t in ("rel", "infl", "top"):
                df[f"{t}_{r}"] = m[f"{t}_{r}"]
        ch = [choose(row, ra, rb, a) for row in df.to_dict("records")]
        df["choice"] = [c for c, _ in ch]
        df["reason"] = [why for _, why in ch]
        df.to_csv(a.out / f"reductions_{ra}_{rb}.csv", index=False, float_format="%.4g")
        plot_pair(df, ra, rb, a.out / f"reductions_{ra}_{rb}.png")
        for k, c in zip(df.key, df.choice):
            for r in ((ra, rb) if c == "both" else (c,) if c in (ra, rb) else ()):
                keep.add(f"cell_{k}_{r}")

        lines.append(f"\n=== {ra} vs {rb}: {len(df)} per-cell features, {len(mats)} images")
        lines.append(f"redundant (rho >= {a.rho}): {(df.rho >= a.rho).mean():.0%};  "
                     f"median rho {df.rho.median():.3f}")
        lines.append(f"median reliability: {ra} {df[f'rel_{ra}'].median():.3f}, "
                     f"{rb} {df[f'rel_{rb}'].median():.3f}")
        lines.append("choices:\n" + df.choice.value_counts().to_string())
        lines.append("\nby family:\n" + pd.crosstab(df.family, df.choice).to_string())
        lines.append("\nby group:\n" + pd.crosstab(df.group, df.choice).to_string())
        nr = df[df.choice == "both"].sort_values("rho").head(10)
        if len(nr):
            lines.append("\nleast redundant (keep both):\n" + nr[
                ["key", "rho", f"rel_{ra}", f"rel_{rb}", f"infl_{ra}", f"infl_{rb}"]
            ].to_string(index=False, float_format="{:.3f}".format))

    txt = "\n".join(lines)
    print(txt)
    (a.out / "summary.txt").write_text(txt)
    (a.out / "columns_to_keep.txt").write_text("\n".join(sorted(keep)) + "\n")
    print(f"\n{len(keep)} reduced columns kept (of {len(keys) * len(reds)});  written to {a.out}")


if __name__ == "__main__":
    main()
