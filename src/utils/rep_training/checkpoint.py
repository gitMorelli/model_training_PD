"""Checkpointing of the cross-validated search, so an interrupted run can resume.

Files written in the run folder:
    cv_checkpoint_meta.json   settings that must not change between runs (model,
                              folds setup, seed, label column, ...) and a
                              fingerprint of the training data
    cv_folds.csv              the fold assignment
    cv_results_partial.jsonl  one JSON line per finished configuration
    cv_oof_partial.csv        its out-of-fold subject predictions (config_hash column)

The out-of-fold rows of a configuration are written before its result line,
so a result line always has its predictions. A line cut by the interruption is
ignored, and so are prediction rows of a configuration whose result line is
missing (it is simply run again).

On resume, the settings, the data fingerprint and the folds are compared with
the saved ones; any difference stops the run, because old and new scores would
not be comparable. Changes to the package code (preprocessing, models) cannot be
detected: do not change them between an interrupted run and its resume.
"""
import hashlib
import json
import os
from typing import Optional

import numpy as np
import pandas as pd

META = "cv_checkpoint_meta.json"
FOLDS = "cv_folds.csv"
RESULTS = "cv_results_partial.jsonl"
OOF = "cv_oof_partial.csv"


def config_hash(key: str) -> str:
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def data_fingerprint(df: pd.DataFrame, id_col: str = "subject_id",
                     copy_col: Optional[str] = "copy", class_col: Optional[str] = None) -> str:
    """Hash of the training rows: ids, copy, q, modality, label and feature values."""
    cols = [id_col, "q", "modality"]
    if copy_col and copy_col in df.columns:
        cols.append(copy_col)
    if class_col and class_col in df.columns:
        cols.append(class_col)
    keys = df[cols[0]].astype(str)
    for c in cols[1:]:
        keys = keys + "|" + df[c].astype(str)
    keys = keys.to_numpy()
    h = hashlib.sha1()
    reps = df["rep"].to_numpy()
    for i in np.argsort(keys, kind="mergesort"):
        h.update(keys[i].encode("utf-8"))
        r = reps[i]
        if isinstance(r, (np.ndarray, list)):
            h.update(np.ascontiguousarray(np.asarray(r, dtype=np.float64)).tobytes())
    return h.hexdigest()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


class SearchCheckpoint:
    """Read / write the checkpoint files of one run folder."""

    def __init__(self, directory: str, verbose: bool = True):
        self.dir = directory
        self.verbose = verbose
        os.makedirs(directory, exist_ok=True)
        for name in (RESULTS, OOF):
            self._drop_incomplete_tail(self._path(name))

    def _drop_incomplete_tail(self, path):
        """Cut a last line left without its newline by an interruption; otherwise
        the next append would be glued to it and lost."""
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return
        with open(path, "rb+") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(size - 1)
            if f.read(1) == b"\n":
                return
            pos = size
            while pos > 0:                       # find the last newline
                step = min(65536, pos)
                f.seek(pos - step)
                chunk = f.read(step)
                j = chunk.rfind(b"\n")
                if j >= 0:
                    pos = pos - step + j + 1
                    break
                pos -= step
            f.truncate(max(pos, 0))
        if self.verbose:
            print(f"[checkpoint] removed an incomplete last line from {path}")

    def _path(self, name):
        return os.path.join(self.dir, name)

    # -- settings and data ----------------------------------------------------
    def check_or_write_meta(self, meta: dict):
        path = self._path(META)
        meta = json.loads(json.dumps(meta, default=_json_default))
        if not os.path.exists(path):
            with open(path, "w") as f:
                json.dump(meta, f, indent=2)
            return False
        with open(path) as f:
            saved = json.load(f)
        diff = {k: (saved.get(k), meta.get(k)) for k in set(saved) | set(meta)
                if saved.get(k) != meta.get(k)}
        if diff:
            lines = "\n".join(f"  {k}: saved {v[0]!r} / now {v[1]!r}" for k, v in sorted(diff.items()))
            raise RuntimeError(f"cannot resume from {self.dir}: settings or data differ from the "
                               f"interrupted run (scores would not be comparable)\n{lines}")
        return True

    def check_or_write_folds(self, folds: pd.DataFrame):
        path = self._path(FOLDS)
        if not os.path.exists(path):
            folds.to_csv(path, index=False)
            return
        saved = pd.read_csv(path, dtype={"uid": str, "person": str})
        a = saved.sort_values("uid").reset_index(drop=True)
        b = folds.astype({"uid": str, "person": str}).sort_values("uid").reset_index(drop=True)
        cols = [c for c in b.columns if c.startswith("fold_r")] + ["uid", "person"]
        same = (list(a.columns) == list(b.columns) and len(a) == len(b)
                and all((a[c].astype(str) == b[c].astype(str)).all() for c in cols))
        if not same:
            raise RuntimeError(f"cannot resume from {self.dir}: the folds differ from the saved "
                               f"{FOLDS} (training subjects or labels changed)")

    # -- finished configurations ------------------------------------------------
    def load_records(self) -> dict:
        """config key -> result record, for every complete line."""
        path = self._path(RESULTS)
        done = {}
        if not os.path.exists(path):
            return done
        n_bad = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    n_bad += 1       # line cut by the interruption
                    continue
                done[rec["config_key"]] = rec
        if self.verbose:
            print(f"[checkpoint] {len(done)} finished configurations in {path}"
                  + (f" ({n_bad} incomplete lines ignored)" if n_bad else ""))
        return done

    def append(self, key: str, record: dict, oof: Optional[pd.DataFrame]):
        h = config_hash(key)
        if oof is not None:
            path = self._path(OOF)
            new = not os.path.exists(path) or os.path.getsize(path) == 0
            with open(path, "a") as f:
                oof.assign(config_hash=h).to_csv(f, header=new, index=False)
                f.flush()
                os.fsync(f.fileno())
        rec = {**record, "config_key": key, "config_hash": h}
        with open(self._path(RESULTS), "a") as f:
            f.write(json.dumps(rec, default=_json_default) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def load_oof(self, key: str) -> Optional[pd.DataFrame]:
        """Out-of-fold predictions of one finished configuration."""
        path = self._path(OOF)
        if not os.path.exists(path):
            return None
        h = config_hash(key)
        parts = [c[c["config_hash"] == h] for c in
                 pd.read_csv(path, chunksize=200_000, dtype={"unique_id": str, "config_hash": str},
                             on_bad_lines="skip")]
        oof = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if oof.empty:
            return None
        oof = oof.dropna(subset=["probability_1"])
        oof = oof.drop_duplicates(["unique_id", "repeat"], keep="last")
        return oof.drop(columns="config_hash").reset_index(drop=True)
