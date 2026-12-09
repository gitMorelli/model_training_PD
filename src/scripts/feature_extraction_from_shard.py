#!/usr/bin/env python3
"""
Multi-node / multi-CPU handwriting-feature extraction driven by the
pattern_info CSV written by src/one_off/get_pattern_shards.py.

How the work is split
---------------------
1. Every rank (= one node, started by `srun`, or one array task) reads the
   SAME pattern_info CSV, applies the SAME filter (avail & not decode_error)
   and builds the SAME list of work units. The split is deterministic, so the
   nodes never need to talk to each other.
2. A work unit = up to --chunk images that live in ONE shard, sorted by
   offset. A worker opens that shard once and seeks forward through it, which
   keeps the reads on beegfs almost sequential.
3. Units are dealt to ranks greedily by bytes (biggest unit to the least
   loaded rank), so nodes finish at roughly the same time even though shards
   are uneven. Each rank then runs its units on a local Pool(cpus_per_task).
4. Every unit writes its own small parquet file (written to .tmp, then
   renamed). A re-run skips finished units, so after a timeout you just
   resubmit the same job.
5. `--merge`, run once after all ranks are done, joins the features onto the
   pattern_info CSV and writes a NEW csv (the input is never overwritten).

Run from the project root:
    srun python -u -m src.scripts.feature_extraction_from_index extract ...
    python -u -m src.scripts.feature_extraction_from_index merge ...


the feature extraction expects inversion of the colors if ink_is_bright=True; and expects images as they are in the shards
if ink_is_bright=False

we can feed both grayscale or rbg images because feature_extractionconverts the images to grayscale as first step

"""
import os

# Single-threaded BLAS/OpenMP: the parallelism comes from the process pool.
# Must be set before numpy/scipy are imported.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import hashlib
import heapq
import io
import json
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

#old function
#from src.utils.handwriting_features.old import extract_image_properties
#new function
from src.utils.handwriting_features import (extract_image_properties,
    extract_generic_features, extract_pd_features, output_columns, list_features)
from src.utils.data_loading.grid_loading import load_grid_dict_from_path, grid_lookup

KEY = ["unique_id", "ext", "shard"]   # identifies one image row in the CSV
FEAT_PREFIX = "hf_"                    # avoids clashes with existing CSV columns

# whitebg dataset -> ink is DARK on a light background.
EXTRACT_KWARGS = dict(
    threshold=128, #ignored if otsu is used
    ink_is_bright=False,
    use_otsu=True,
    min_ink_pixels=56, #limit for excluding a cell
    min_component_area=8, #limit for excluding a blob (by connected components)
    trend_keys=("bbox_height", "ink_area", "stroke_width_mean", "fill_ratio"),
    reductions=("mean", "median", "std"), #"median", "iqr"
    legacy_compat=False, 
    exclude=["slant_shear"],
    trend_min_points = 4
)


# --------------------------------------------------------------------------- #
# who am I?
# --------------------------------------------------------------------------- #
def rank_and_world(num_tasks=None):
    """
    Rank of this process and total number of ranks.

    Job array: rank = SLURM_ARRAY_TASK_ID (array must be 0-based), world =
    --num-tasks. World is NOT taken from SLURM_ARRAY_TASK_COUNT, because a
    resubmission of only some tasks (e.g. --array=3,17) would change it and
    reshuffle the whole split.
    """
    env = os.environ
    if "SLURM_ARRAY_TASK_ID" in env:                       # job array
        if not num_tasks:
            sys.exit("job array: pass --num-tasks (the size of the FULL array)")
        rank = int(env["SLURM_ARRAY_TASK_ID"])
        if not 0 <= rank < num_tasks:
            sys.exit(f"array task id {rank} outside 0..{num_tasks - 1}")
        return rank, num_tasks
    if "SLURM_PROCID" in env and "SLURM_NTASKS" in env:    # srun, 1 task per node
        return int(env["SLURM_PROCID"]), int(env["SLURM_NTASKS"])
    return 0, (num_tasks or 1)


def cpus_for_this_rank():
    if "SLURM_CPUS_PER_TASK" in os.environ:
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    return len(os.sched_getaffinity(0))      # respects cgroups, unlike os.cpu_count()


# --------------------------------------------------------------------------- #
# building the work list (identical on every rank)
# --------------------------------------------------------------------------- #
def load_todo(pattern_csv, offsets_csv, variants=None, questions=None):
    """Rows to process: one per image, with where to find the image AND its json."""
    df = pd.read_csv(pattern_csv, dtype={"unique_id": str, "ext": str, "shard": str})
    keep = df["avail"].astype(bool) & ~df["decode_error"].astype(bool)
    if variants:
        keep &= df["modality"].isin(variants)
    if questions:
        keep &= df["q"].isin(questions)
    df = df.loc[keep, KEY + ["offset", "size", "q", "modality"]]

    # The pattern CSV skips the per-sample json, but the json holds the grid
    # rescale_factor, so take its location from the full offsets index.
    idx = pd.read_csv(offsets_csv, dtype={"unique_id": str, "ext": str, "shard": str})
    js = (idx.loc[idx["ext"] == "json", ["unique_id", "shard", "offset", "size"]]
             .drop_duplicates("unique_id")
             .rename(columns={"shard": "json_shard", "offset": "json_offset",
                              "size": "json_size"}))
    df = df.merge(js, on="unique_id", how="left", validate="many_to_one")
    n_missing = int(df["json_shard"].isna().sum())
    if n_missing:
        print(f"WARNING: {n_missing} images have no json; their grid will not be "
              "rescaled", file=sys.stderr)
    return df


def make_units(df, chunk):
    """Split rows into (shard, chunk) units, sorted by offset inside each unit."""
    units = []
    for shard, g in df.groupby("shard", sort=True):
        g = g.sort_values("offset")
        stem = os.path.splitext(shard.replace(os.sep, "__"))[0]
        for c, start in enumerate(range(0, len(g), chunk)):
            part = g.iloc[start:start + chunk]
            units.append({
                "name": f"{stem}__{c:05d}",
                "bytes": int(part["size"].sum()),
                "rows": part.to_dict("records"),
            })
    return units


def assign_units(units, world):
    """Greedy longest-processing-time: deterministic, balanced by bytes."""
    order = sorted(units, key=lambda u: (-u["bytes"], u["name"]))
    heap = [(0, r) for r in range(world)]
    per_rank = [[] for _ in range(world)]
    for u in order:
        load, r = heapq.heappop(heap)
        per_rank[r].append(u)
        heapq.heappush(heap, (load + u["bytes"], r))
    return per_rank          # each list is already biggest-first -> short tail


# --------------------------------------------------------------------------- #
# worker side
# --------------------------------------------------------------------------- #
_GRID = None
_ROOT = None
_PARTS = None


def _init_worker(grid_path, root, parts_dir):
    global _GRID, _ROOT, _PARTS
    _GRID = load_grid_dict_from_path(grid_path)   # memmapped: cheap, shared page cache
    _ROOT = root
    _PARTS = parts_dir


def _flatten(props):
    out = {}
    for k, v in props.items():
        if isinstance(v, (tuple, list)):
            for i, e in enumerate(v):
                out[f"{FEAT_PREFIX}{k}_{i}"] = (float(e) if isinstance(e, (int, float, np.number))
                                                else str(e))
        elif isinstance(v, np.generic):
            out[FEAT_PREFIX + k] = v.item()
        else:
            out[FEAT_PREFIX + k] = v
    return out


def _get_grid(unique_id, q, modality, meta):
    """Grid lines (x_array, y_array) in image pixels, or None if no grid."""
    original_id = unique_id.split("_")[0]              # A5I5L1N9_0021 -> A5I5L1N9
    num, grid = grid_lookup(_GRID, original_id, f"q{q}", modality)
    if num <= 0:
        return None
    grid = np.array(grid, dtype=np.float64)            # copy: the memmap is read-only
    try:
        rf = meta["questionnaire_info"][str(q)]["rescale_factor"]
        grid[0, :] *= rf[0]
        grid[1, :] *= rf[1]
    except (KeyError, TypeError):
        pass
    return grid


def process_unit(unit):
    name = unit["name"]
    out_path = os.path.join(_PARTS, name + ".parquet")
    if os.path.exists(out_path):
        return {"unit": name, "status": "skipped"}

    t0 = time.time()
    handles, metas, cache = {}, {}, {}
    stats = dict(ok=0, uniform=0, no_grid=0, errors=0, cached=0)

    def read(rel, off, size):
        fh = handles.get(rel)
        if fh is None:
            fh = handles[rel] = open(os.path.join(_ROOT, rel), "rb")
        fh.seek(int(off))
        return fh.read(int(size))

    out_rows = []
    try:
        for r in unit["rows"]:
            uid = r["unique_id"]
            if uid not in metas:
                metas[uid] = ({} if pd.isna(r["json_shard"]) else
                              json.loads(read(r["json_shard"], r["json_offset"], r["json_size"])))
            row = {k: r[k] for k in KEY}
            try:
                blob = read(r["shard"], r["offset"], r["size"])
                grid = _get_grid(uid, r["q"], r["modality"], metas[uid])

                # identical images (e.g. blank pages) recur a lot -> cache
                ck = hashlib.sha1(blob + (b"" if grid is None else grid.tobytes())).digest()
                props = cache.get(ck)
                if props is not None:
                    stats["cached"] += 1
                else:
                    with Image.open(io.BytesIO(blob)) as im:
                        im.load()
                        arr = np.asarray(im.convert("L"))
                        if arr.max() == arr.min():
                            props, status = {"is_uniform": True}, "uniform"
                        else:
                            if grid is None:
                                xs, ys = [0, im.width], [0, im.height]
                                status = "no_grid"
                            else:
                                xs = [0] + sorted(grid[0, :].tolist()) + [im.width]
                                ys = [0] + sorted(grid[1, :].tolist()) + [im.height]
                                status = "ok"
                            props = extract_image_properties(im, xs, ys, **EXTRACT_KWARGS)
                    props = _flatten(props)
                    props[FEAT_PREFIX + "status"] = status
                    cache[ck] = props
                    stats[status] += 1
                row.update(props)
            except Exception as e:
                stats["errors"] += 1
                traceback.print_exc(file=sys.stderr)
                row[FEAT_PREFIX + "status"] = f"error: {type(e).__name__}: {e}"
            out_rows.append(row)
    finally:
        for fh in handles.values():
            fh.close()

    tmp = out_path + f".tmp{os.getpid()}"
    pd.DataFrame(out_rows).to_parquet(tmp, index=False)
    os.replace(tmp, out_path)                           # atomic: never a half file
    return {"unit": name, "status": "done", "n": len(out_rows), **stats,
            "sec": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------- #
# entry points
# --------------------------------------------------------------------------- #
def extract(a):
    rank, world = rank_and_world(a.num_tasks)
    cpus = a.workers or cpus_for_this_rank()
    parts_dir = os.path.join(a.out_dir, "parts")
    os.makedirs(parts_dir, exist_ok=True)

    df = load_todo(a.pattern_csv, a.offsets_csv, a.variants, a.questions)
    units = make_units(df, a.chunk)
    mine = assign_units(units, world)[rank]
    if a.limit:
        mine = mine[:a.limit]
    todo = [u for u in mine
            if not os.path.exists(os.path.join(parts_dir, u["name"] + ".parquet"))]
    print(f"[rank {rank}/{world} on {os.uname().nodename}] {len(df)} images total, "
          f"{len(units)} units total, mine {len(mine)} ({len(mine) - len(todo)} already "
          f"done), {cpus} procs", flush=True)
    if not todo:
        return

    root = os.path.abspath(a.root)
    with Pool(min(cpus, len(todo)), initializer=_init_worker,
              initargs=(a.grid_path, root, parts_dir)) as pool:
        for i, res in enumerate(pool.imap_unordered(process_unit, todo, chunksize=1), 1):
            print(f"[rank {rank}] [{i}/{len(todo)}] {res}", flush=True)
    print(f"[rank {rank}] done", flush=True)


def merge(a):
    parts = sorted(glob.glob(os.path.join(a.out_dir, "parts", "*.parquet")))
    if not parts:
        sys.exit("no parts found")
    feats = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    dup = feats.duplicated(KEY)
    if dup.any():
        sys.exit(f"{int(dup.sum())} duplicated {KEY} in parts, e.g. "
                 f"{feats.loc[dup, KEY].head().values.tolist()} -- stale parts?")

    base = pd.read_csv(a.pattern_csv, dtype={"unique_id": str, "ext": str, "shard": str})
    out = base.merge(feats, on=KEY, how="left", validate="one_to_one")
    n_feat = int(out[FEAT_PREFIX + "status"].notna().sum())
    n_expected = len(load_todo(a.pattern_csv, a.offsets_csv, a.variants, a.questions))
    print(f"{len(parts)} parts, features for {n_feat}/{len(out)} rows "
          f"(expected {n_expected})", file=sys.stderr)
    if n_feat < n_expected and not a.allow_partial:
        sys.exit("some units are missing: rerun `extract`, or pass --allow-partial")

    stem = os.path.splitext(os.path.basename(a.pattern_csv))[0]
    out_csv = a.out_csv or os.path.join(a.out_dir, stem + "_features.csv")
    tmp = out_csv + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, out_csv)
    print(f"written {out_csv}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["extract", "merge"])
    p.add_argument("--pattern-csv", required=True, help="output of get_pattern_shards.py")
    p.add_argument("--offsets-csv", required=True,
                   help="output of index_shards.py (needed for the json offsets)")
    p.add_argument("--root", required=True, help="shard root the 'shard' column is relative to")
    p.add_argument("--grid-path", required=True)
    p.add_argument("--out-dir", required=True, help="parts/ is written here")
    p.add_argument("--out-csv", default=None)
    p.add_argument("--chunk", type=int, default=500, help="images per work unit")
    p.add_argument("--workers", type=int, default=0, help="default: SLURM_CPUS_PER_TASK")
    p.add_argument("--variants", nargs="*", default=None, help="e.g. hand number X")
    p.add_argument("--questions", nargs="*", type=int, default=None)
    p.add_argument("--num-tasks", type=int, default=0,
                   help="size of the full job array (required with --array)")
    p.add_argument("--limit", type=int, default=0, help="debug: only N units per rank")
    p.add_argument("--allow-partial", action="store_true")
    a = p.parse_args()
    extract(a) if a.mode == "extract" else merge(a)


if __name__ == "__main__":
    main()