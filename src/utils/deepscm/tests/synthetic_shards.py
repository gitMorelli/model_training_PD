"""A small fake copy of the project's data: tar shards, grid files, pattern table, id lists.

Every questionnaire has one sheet per modality, 3x3 or 4x4 cells with one stroke per cell. The
stroke length depends on the writer and, for PD, shrinks along a sigmoid around tau = -3 down to half.
make(root) writes the files; patch(monkeypatch, root) points the project's path functions to them.
"""
import io
import json
import os
import pickle

import numpy as np
import pandas as pd
import webdataset as wds
from PIL import Image, ImageDraw

MODS = {"X": 4, "number_random": 3, "hand": 3, "number": 3}     # 'mod' value -> cells per side
CELL = {"X": 60, "number_random": 60, "hand": 100, "number": 60}
YEARS = np.array([0, 2.5, 4, 5.5, 7.7, 11, 13.4, 16, 19, 22.5, 25, 27, 29])   # q1..q13 after q1
LATE_CASE, HELPED = "S003a", "S001c"      # a control who later got PD; a woman whose q12 someone else filled in


def shrink(tau):
    return 1 - 0.5 / (1 + np.exp(-(tau + 3) / 2))


def _sheet(mod, length, angle, rng):
    n, c = MODS[mod], CELL[mod]
    img = Image.new("RGB", (n * c, n * c), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for i in range(n):
        for j in range(n):
            a, r = angle + rng.normal(0, 0.15), 0.5 * length * c * rng.uniform(0.9, 1.1)
            x, y = (j + 0.5) * c, (i + 0.5) * c
            draw.line([x - r * np.cos(a), y - r * np.sin(a), x + r * np.cos(a), y + r * np.sin(a)],
                      fill=(0, 0, 0), width=max(3, int(0.22 * length * c)))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make(root, n_sets=(("train", 30), ("val", 10), ("test", 4)), n_controls=3, seed=0, n_shards=4):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(root, "grid"))
    subjects, pattern, dt, age, samples = [], [], [], [], {}
    s = 0
    for split, n in n_sets:
        os.makedirs(os.path.join(root, "shards", split))
        for _ in range(n):
            dx, members = rng.uniform(8, 24), []
            for k in range(n_controls + 1):
                pid = f"S{s:03d}{'xabcdefg'[k]}"
                uid, is_case = f"{pid}_{s:04d}", k == 0
                filled = rng.random(13) < 0.75
                filled[:2] = True
                length, angle, tau = rng.uniform(0.45, 0.8), rng.uniform(0, np.pi), YEARS - dx
                files, info, chunks = {}, {}, {}
                for q in np.flatnonzero(filled) + 1:
                    info[str(q)] = {"rescale_factor": [1.0, 1.0], "case_dt_dateq": float(tau[q - 1])}
                    for mod in MODS:
                        if mod == "hand" and rng.random() < 0.15:
                            continue                                     # a missing modality
                        L = length * (shrink(tau[q - 1]) if is_case else 1.0)
                        files[f"q{q}.{mod}.png"] = _sheet(mod, L, angle, rng)
                        chunks[q, mod] = MODS[mod] ** 2
                pat = "".join("1" if f else "0" for f in filled)
                members.append((uid, pid, is_case, chunks, tau))
                pd_later = is_case or pid == LATE_CASE
                subjects.append(dict(unique_id=uid, split=split, case_control=int(is_case), last_avail_q=13,
                                     grid_pattern=pat, case_grid_pattern=pat, rempli_pattern=pat, case_pattern=pat,
                                     diag_park_final1_quest=int(pd_later), at_least_warning=0,
                                     rempli_seulq12=0 if pid == HELPED else 1, etudegp=int(rng.integers(1, 4)),
                                     profq2=int(rng.choice([0, 1, 9])), lateralite=float(rng.choice([0, 1, np.nan], p=[.8, .1, .1]))))
                dt.append(dict(unique_id=uid, case_id=members[0][0], **{f"case_dt_dateq{q}": tau[q - 1] for q in range(1, 14)}))
                a0 = rng.uniform(45, 60)
                age.append(dict(ident_projet=pid, **{f"age_q{q}": a0 + YEARS[q - 1] for q in range(1, 14)}))
                meta = dict(subject=uid, questionnaire_info=info, label=int(pd_later), at_least_warning=0,
                            case_grid_pattern=pat, last_q=13, rempli_seulq12=1)
                samples.setdefault(split, []).append({"__key__": uid, "json": json.dumps(meta).encode(), **files})
            case_chunks = members[0][3]
            for uid, _, is_case, chunks, tau in members:
                for q in range(1, 14):
                    for mod in MODS:
                        n_own = chunks.get((q, mod), 0)
                        pattern.append(dict(unique_id=uid, case_id=members[0][0], case_control=is_case, q=q, mod=mod,
                                            num_chunks=n_own, num_to_use=n_own, case_dt=tau[q - 1], case_dt_case=tau[q - 1],
                                            num_intersection=min(n_own, case_chunks.get((q, mod), 0))))
            s += 1

    # unmatched women: no suffix in the id, no label in the shard; one of them is also in the matched set
    um, um_grid = [], []
    os.makedirs(os.path.join(root, "shards_unmatched", "train"))
    for i in range(12):
        pid = f"U{i:03d}" if i else "S000a"
        files, info = {}, {}
        for q in (1, 3, 5, 8):
            info[str(q)] = {"rescale_factor": [1.0, 1.0]}
            for mod in MODS:
                files[f"q{q}.{mod}.png"] = _sheet(mod, rng.uniform(0.45, 0.8), rng.uniform(0, np.pi), rng)
                um_grid.append((pid, q, mod))
        pat = "1010100100000"
        um.append(dict(unique_id=pid, split="train", grid_pattern=pat, avail_pattern=pat, case_grid_pattern=pat,
                       rempli_seulq11=0 if i == 1 else 1, rempli_seulq12=1.0))
        if i:
            age.append(dict(ident_projet=pid, **{f"age_q{q}": 50 + YEARS[q - 1] for q in range(1, 14)}))
        samples.setdefault("unmatched", []).append({"__key__": pid, "json": json.dumps(
            dict(subject=pid, questionnaire_info=info, grid_pattern=pat)).encode(), **files})
    um.append({**um[-1], "unique_id": "U900", "split": "val"})
    pd.DataFrame(um).to_parquet(os.path.join(root, "unmatched.parquet"))

    index = []
    for split, items in samples.items():
        folder = os.path.join(root, "shards_unmatched", "train") if split == "unmatched" else os.path.join(root, "shards", split)
        for w in range(n_shards):
            path = os.path.join(folder, f"worker{w}_shard-000000.tar")
            with wds.TarWriter(path) as sink:
                for item in items[w * len(items) // n_shards:(w + 1) * len(items) // n_shards]:   # sets stay together
                    sink.write(item)
            if split != "unmatched":
                index += _offsets(path, f"{split}/{os.path.basename(path)}")
    pd.DataFrame(index).to_csv(os.path.join(root, "index.csv"), index=False)

    pattern = pd.DataFrame(pattern)
    pattern.to_csv(os.path.join(root, "pattern.csv"), index=False)
    pd.DataFrame(subjects).to_parquet(os.path.join(root, "PD.parquet"))
    pd.DataFrame(dt).to_parquet(os.path.join(root, "dt.parquet"))
    pd.DataFrame(age).to_parquet(os.path.join(root, "age.parquet"))
    for name in ("censoring_dt", "risk_dt"):
        pd.DataFrame(dt).rename(columns=lambda c: c.replace("case_dt", name)).to_parquet(os.path.join(root, f"{name}.parquet"))
    used = {(u.split("_")[0], q, m) for u, q, m, n in
            pattern[["unique_id", "q", "mod", "num_chunks"]].itertuples(index=False) if n}
    _write_grid(os.path.join(root, "grid"), sorted(used | set(um_grid)),
                sorted({a["ident_projet"] for a in age}))
    return root


def _offsets(path, name):
    import tarfile
    with tarfile.open(path) as tar:
        return [dict(unique_id=m.name.split(".", 1)[0], ext=m.name.split(".", 1)[1], shard=name, offset=m.offset_data,
                     size=m.size) for m in tar.getmembers()]


def _write_grid(folder, used, ids):
    """The packed format of load_grid_dict / grid_lookup; absent samples have num = 0."""
    mods = list(MODS)
    vocabs = {"id": {p: i for i, p in enumerate(ids)}, "q": {f"q{q}": q - 1 for q in range(1, 14)},
              "c": {m: i for i, m in enumerate(mods)}, "NQ": 13, "NC": len(mods)}
    used, data, offsets, scalars = set(used), [], [0], []
    for p in ids:
        for q in range(1, 14):
            for m in mods:
                n = MODS[m] if (p, q, m) in used else 0
                lines = np.arange(1, n) * CELL[m]
                data.append(np.stack([lines, lines]).astype(np.float32).reshape(2, -1))
                offsets.append(offsets[-1] + data[-1].shape[1])
                scalars.append(n * n)
    np.save(os.path.join(folder, "grid_data.npy"), np.concatenate(data, axis=1))
    np.save(os.path.join(folder, "grid_offsets.npy"), np.array(offsets))
    np.save(os.path.join(folder, "grid_scalars.npy"), np.array(scalars))
    np.save(os.path.join(folder, "grid_entry_of_code.npy"), np.arange(len(scalars)))
    with open(os.path.join(folder, "grid_vocabs.pkl"), "wb") as f:
        pickle.dump(vocabs, f)


def patch(monkeypatch, root):
    import src.utils.data_loading.pattern_sampling as ps
    import src.utils.deepscm.data as data
    import src.utils.tabular_data_utils as tab

    def file_paths(problem, grouped, pre_training):
        name, shards = ("PD", "shards") if problem == "PD" else ("unmatched", "shards_unmatched")
        return tuple(os.path.join(root, n) for n in (f"{name}.parquet", shards, "grid"))
    monkeypatch.setattr(data, "return_file_paths", file_paths)
    monkeypatch.setattr(data, "return_age_path", lambda _: os.path.join(root, "age.parquet"))
    monkeypatch.setattr(ps, "return_pattern_df_path", lambda _: os.path.join(root, "pattern.csv"))
    for fn, name in (("return_dt_path", "dt"), ("return_age_path", "age"), ("return_censoring_dt_path", "censoring_dt"),
                     ("return_risk_dt_path", "risk_dt")):
        monkeypatch.setattr(tab, fn, lambda _, name=name: os.path.join(root, f"{name}.parquet"))
