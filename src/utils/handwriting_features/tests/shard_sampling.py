"""
Random samples of (image, grid) for the diagnostic scripts, read exactly as
``feature_extraction_from_shard.py`` reads them (same CSVs, shards, grids and
rescale factors), or from local files for quick tests.

    p = argparse.ArgumentParser()
    add_sampling_args(p)
    a = p.parse_args()
    for info, img, xs, ys in iter_samples(a):
        ...
"""
from __future__ import annotations

import glob
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def add_sampling_args(p):
    g = p.add_argument_group("sample from shards (as feature_extraction_from_shard.py)")
    g.add_argument("--pattern-csv")
    g.add_argument("--offsets-csv")
    g.add_argument("--root")
    g.add_argument("--grid-path")
    g.add_argument("--variants", nargs="*", help="keep only these modalities, e.g. X number")
    g.add_argument("--questions", nargs="*", type=int)
    g.add_argument("--n", type=int, default=300, help="images to sample")
    g.add_argument("--seed", type=int, default=0)
    loc = p.add_argument_group("or local images")
    loc.add_argument("--images", help="glob of image files")
    loc.add_argument("--auto-grid", action="store_true", help="infer the grid from empty bands")
    return p


def shard_samples(a):
    """Yield (info, PIL image, xs, ys) for a random sample of gridded images.
    ``info["sample"]`` identifies the sampled row: group by it, not by uid
    (the same unique_id can appear in several rows, e.g. in two shards)."""
    import src.scripts.feature_extraction_from_shard as fes
    from PIL import Image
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

    try:
        for i, r in enumerate(df.to_dict("records")):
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
            yield (dict(sample=i, uid=r["unique_id"], ext=r["ext"], shard=r["shard"], q=r["q"],
                        modality=r["modality"], num=num), img, xs, ys)
    finally:
        for fh in handles.values():
            fh.close()


def local_samples(a):
    from PIL import Image
    from src.utils.handwriting_features.synthetic import auto_grid
    for i, f in enumerate(sorted(glob.glob(a.images))):
        img = Image.open(f)
        img.load()
        xs, ys = auto_grid(img) if a.auto_grid else ([0, img.width], [0, img.height])
        yield (dict(sample=i, uid=Path(f).stem, ext=Path(f).suffix.lstrip("."), shard="local",
                    q=-1, modality="local", num=np.nan), img, xs, ys)


def iter_samples(a):
    if a.images:
        return local_samples(a)
    if a.pattern_csv:
        return shard_samples(a)
    sys.exit("give --pattern-csv/--offsets-csv/--root/--grid-path (shards) or --images (local)")
