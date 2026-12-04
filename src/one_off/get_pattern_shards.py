"""
browse the content of the shards and write which id_q_modality are available and with how many chunks per image
"""
import csv
import os
import sys
import tarfile
from collections import defaultdict
from multiprocessing import Pool
from PIL import Image
import io
from typing import NamedTuple
import pandas as pd
import numpy as np

from src.utils.data_loading import prepare_loaders_PD, load_grid_dict, grid_lookup, load_grid_dict_from_path

_GRID = None  # per-worker global, filled by _init_worker
_ROOT = None
_PATTERNS = None

class Row(NamedTuple):          # module level, so it can be pickled
    unique_id: str
    ext: str
    shard: str
    offset: int
    size: int
    q: int
    modality: str
    avail: bool
    rempli_avail: bool
    grid_avail: bool
    num_chunks: int
    decode_error: bool
    decode_msg: str        # "" if OK, else e.g. "OSError: image file is truncated"

def _init_worker(grid_path, root, patterns):
    global _GRID, _ROOT, _PATTERNS
    _GRID = load_grid_dict_from_path(grid_path)
    _ROOT = root
    _PATTERNS = patterns

def _blank_image():
    """Whatever you impute today: keep your current size/colour here."""
    return Image.new("RGB", (224, 224), (255, 255, 255))   # BLANK_SIZE = your current default


def _open_rgb(raw):
    """bytes -> RGB PIL image, handling truncation, 16-bit and transparency."""
    img = Image.open(io.BytesIO(raw))
    img.load()                                    # full decode now, so errors appear here
    if img.mode in ("I;16", "I;16B", "I;16L"):    # 16-bit gray: scale, don't clip
        img = Image.fromarray((np.asarray(img, dtype=np.uint16) >> 8).astype(np.uint8))
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        img = img.convert("RGBA")                 # composite on white instead of dropping alpha
        img = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img)
    return img.convert("RGB")

# Must be at module level: Pool pickles the function to send it to the
# workers, and functions defined inside another function can't be pickled.
def files_in_shard(tar_path):
    """Return (tar_path, [(id, ext, offset, size), ...]) reading only tar headers."""
    grid_dict = _GRID          # already loaded, no file I/O here
    rel = os.path.relpath(tar_path, _ROOT)
    rows = []
    # "r:" (not "r|") lets tarfile seek past file contents -> fast, headers only
    with tarfile.open(tar_path, "r:") as tf:
        for m in tf:
            if not m.isfile():
                continue
            base = os.path.basename(m.name)
            sample_id, _, ext = base.partition(".")
            if ext == "json":
                continue
            q = int(ext.split(".")[0][1:])  # e.g. q5.hand.png -> 5
            if q < 1 or q>13:
                raise ValueError(f"Unexpected q value {q} in file {m.name}")    
            mod = ext.split(".")[1]  # e.g. q5.hand.png -> hand
            original_id = sample_id.split("_")[0]  # e.g. A5I5L1N9_0021 -> A5I5L1N9

            num, grid = grid_lookup(grid_dict, original_id, 'q' + str(q), mod)
            avail = num > 0

            # --- decode check ---
            raw = tf.extractfile(m).read()
            if len(raw) == 0:
                decode_error, decode_msg = True, "empty file"
            else:
                try:
                    _open_rgb(raw)
                    decode_error, decode_msg = False, ""
                except Exception as e:
                    decode_error, decode_msg = True, f"{type(e).__name__}: {e}"

            pats = _PATTERNS.get(sample_id)
            if pats is None or not (0 < q <= len(pats[0])):
                rempli_avail = grid_avail = None      # written as empty -> easy to spot
            else:
                rempli_pattern, grid_pattern = pats
                rempli_avail = rempli_pattern[q - 1] == "1"
                grid_avail = grid_pattern[q - 1] == "1"

            #rows.append((sample_id, ext, m.offset_data, m.size))
            rows.append(Row(
                unique_id=sample_id,
                ext=ext,
                shard=rel,
                offset=m.offset_data,
                size=m.size,
                q=q,
                modality=mod,
                avail=avail,
                rempli_avail=rempli_avail,
                grid_avail=grid_avail,
                num_chunks=num,
                decode_error=decode_error, decode_msg=decode_msg,
            ))
    return tar_path, rows



def get_shard_index(root, out_path,grid_path, ref_path, jobs=8):
    root = os.path.abspath(root)
    tars = sorted(
        os.path.join(d, f)
        for d, _, files in os.walk(root)
        for f in files
        if f.endswith(".tar")
    )
    print(f"found {len(tars)} shards under {root}", file=sys.stderr)

    id_to_shards = defaultdict(set)   # id -> shards it appears in
    seen = set()                      # (id, ext) pairs, to catch duplicates
    dup_files = []
    bad = []  

    ref = pd.read_parquet(ref_path, columns=["unique_id", "rempli_pattern", "grid_pattern"])
    dups = ref["unique_id"][ref["unique_id"].duplicated()]
    if len(dups):
        raise ValueError(f"{len(dups)} duplicated unique_id in {ref_path}, e.g. {dups.iloc[:5].tolist()}")
    patterns = dict(zip(ref["unique_id"],
                        zip(ref["rempli_pattern"].astype(str), ref["grid_pattern"].astype(str))))

    with Pool(jobs, initializer=_init_worker, initargs=(grid_path, root, patterns)) as pool, open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(Row._fields)  # header
        for i, (tar_path, rows) in enumerate(pool.imap_unordered(files_in_shard, tars), 1):
            w.writerows(rows)                   # whole shard at once
            for r in rows:
                id_to_shards[r.unique_id].add(r.shard)
                key = (r.unique_id, r.ext)
                if key in seen:
                    dup_files.append((r.unique_id, r.ext, r.shard))
                seen.add(key)
                if r.decode_error:
                    bad.append((r.unique_id, r.ext, r.shard, r.decode_msg))
            n_ids = len({r[0] for r in rows})
            rel = rows[0].shard if rows else os.path.relpath(tar_path, root)
            print(f"[{i}/{len(tars)}] {rel}: {n_ids} ids, {len(rows)} files", file=sys.stderr)

    split = {k: sorted(v) for k, v in id_to_shards.items() if len(v) > 1}
    print(f"total ids: {len(id_to_shards)}  |  files: {len(seen) + len(dup_files)}", file=sys.stderr)
    print(f"ids spread over >1 shard: {len(split)}", file=sys.stderr)
    for k, v in list(split.items())[:10]:
        print(f"  split {k}: {v}", file=sys.stderr)
    print(f"duplicate (id, ext) files: {len(dup_files)}", file=sys.stderr)
    for d in dup_files[:10]:
        print(f"  dup {d}", file=sys.stderr)
    print(f"decode errors: {len(bad)}", file=sys.stderr)   # after the loop
    for b in bad[:10]:
        print(f"  bad {b}", file=sys.stderr)    
    print(f"written {out_path}", file=sys.stderr)


def load_index(csv_path, root):
    """
    Read the CSV back into  {id: {ext: (abs_shard_path, offset, size)}}
    -- the structure the map-style Dataset uses.
    """
    root = os.path.abspath(root)
    index = defaultdict(dict)
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            index[r["unique_id"]][r["ext"]] = (
                os.path.join(root, r["shard"]),
                int(r["offset"]),
                int(r["size"]),
            )
    return dict(index)


if __name__ == "__main__":
    from src.utils.data_loading import return_file_paths
    exp_params = {}
    root = "/mnt/beegfs02/scratch/a_morelli/model_training/shards/PD/final_png_whitebg_21_07_26"
    grid_path = "/home/a_morelli/datasets/id_lists/h5/PD_data_h5"
    ref_path = "/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet"

    shard_name = os.path.basename(root)
    out_path = os.path.join(
        "/home/a_morelli/datasets/id_lists/ids_to_shards",
        f"{shard_name}_pattern_info.csv",
    )
    get_shard_index(root, out_path, grid_path, ref_path, jobs=8)