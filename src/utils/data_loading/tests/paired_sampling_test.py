"""Paired sampling (case_pattern_matching="paired_control") in PatternSampler (no project data, no torch).

    python -m src.utils.data_loading.tests.paired_sampling_test
"""
import importlib.util
import multiprocessing as mp
import pathlib
import pickle
import sys
import types

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[4]


def _load_pattern_sampling():
    sys.modules.setdefault("torch", types.SimpleNamespace(initial_seed=lambda: 0))
    sys.modules.setdefault("src.utils.data_loading.absolute_path_helpers",
                           types.SimpleNamespace(return_pattern_df_path=None))
    spec = importlib.util.spec_from_file_location(
        "pattern_sampling", ROOT / "src/utils/data_loading/pattern_sampling.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pattern_sampling"] = mod
    spec.loader.exec_module(mod)
    return mod


def _toy_df(seed=0, n_groups=30):
    """1 case + 1..4 controls per group, ~20% of rows flagged (drop=1)."""
    rng = np.random.default_rng(seed)
    recs = []
    for g in range(n_groups):
        n_ctrl = 1 + g % 4
        for i in range(n_ctrl + 1):
            uid = f"S{g:02d}{i}_{g:02d}"
            for q in sorted(rng.choice(np.arange(1, 14), 7, replace=False)):
                recs.append(dict(unique_id=uid, q=int(q), group=f"{g:02d}", case_control=(i == 0),
                                 num_chunks=int(rng.integers(0, 3)), drop=int(rng.random() < 0.2)))
    df = pd.DataFrame(recs)
    df.loc[df.unique_id.isin(["S001_00"]), "drop"] = 1      # group 00: its only control is fully flagged
    return df


def _picks(sampler, uids, epoch=None):
    """uid -> (mask, source) for subjects used in this epoch (others are skipped)."""
    if epoch is not None:
        sampler.set_epoch(epoch)
    out = {}
    for u in uids:
        mask, src = sampler.sample(u, "train", return_source=True)
        if mask is not None:
            out[u] = (mask.copy(), src)
    return out


def _worker(sampler, uids, conn):
    # a long-lived worker (like a persistent dataloader worker): it never gets a new sampler,
    # it only sees the epoch counter change in shared memory
    while True:
        msg = conn.recv()
        if msg is None:
            return
        conn.send((sampler.epoch, {u: s for u, (_, s) in _picks(sampler, uids).items()}))


def main():
    ps = _load_pattern_sampling()
    df = _toy_df()
    groups = df.drop_duplicates("unique_id").set_index("unique_id")["group"]
    cases = [u for u in groups.index if u[3] == "0"]
    uids = list(groups.index)

    # random_controls is unchanged: no pairing, same draws as a sampler built the same way
    rc1 = ps.PatternSampler.from_df(df, n_q=13, seed=3, case_pattern_matching="random_controls")
    rc2 = ps.PatternSampler.from_df(df, n_q=13, seed=3, case_pattern_matching="random_controls")
    assert not rc1.pairing
    a = rc1.sample(uids, "train", return_source=True)
    b = rc2.sample(uids, "train", return_source=True)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()
    assert all(rc1.sample(u, "train") is not None for u in uids)
    print("random_controls: unchanged, every subject sampled")

    sp = ps.PatternSampler.from_df(df, n_q=13, case_pattern_matching="paired_control")
    sp.enable_pairing(seed=7)
    excluded = {"S033_03"}                       # e.g. a control in the training exclusion set
    sp.exclude_from_pairing(excluded)
    assert sp.count_pairs() == len(cases) - 1, sp.count_pairs()    # group 00 has no usable control

    seen = {c: [] for c in cases}
    for epoch in range(12):
        picks = _picks(sp, uids, epoch)
        for case in cases:
            g = groups[case]
            used = sorted(u for u in picks if groups[u] == g)
            if g == "00":                        # no control -> the whole group is skipped
                assert used == [], used
                continue
            assert len(used) == 2 and case in used, (epoch, g, used)
            ctrl = next(u for u in used if u != case)
            assert ctrl not in excluded
            assert picks[case][1] == ctrl and picks[ctrl][1] == ctrl          # both use the control's pattern
            assert (picks[case][0] == picks[ctrl][0]).all()
            assert (picks[ctrl][0] == sp.bank[sp.row[ctrl]]).all()          # drop==0 steps only
            assert sp.paired_control(case) == ctrl
            seen[case].append(ctrl)
        # val is unchanged: everyone, own pattern
        for u in uids:
            m, s = sp.sample(u, "val", return_source=True)
            assert s == u and (m == sp.val_bank[sp.row[u]]).all()
    print("paired_control: one case + one control per group each epoch, same pattern, val unchanged")

    # each control is used exactly once per cycle of n_controls epochs
    for case, ctrls in seen.items():
        if not ctrls:
            continue
        n = len(sp._pair_pool[sp.row[case]])
        for start in range(0, len(ctrls) - n + 1, n):
            assert len(set(ctrls[start:start + n])) == n, (case, ctrls)
    print("paired_control: every control used once per cycle")

    # long-lived forked workers follow the epoch set in the main process
    ctx = mp.get_context("fork")
    pipes, procs = [], []
    for _ in range(2):
        here, there = ctx.Pipe()
        p = ctx.Process(target=_worker, args=(sp, uids, there))
        p.start()
        pipes.append(here)
        procs.append(p)
    for epoch in (0, 1, 2, 5):
        sp.set_epoch(epoch)                      # what the Lightning callback does
        expected = {u: s for u, (_, s) in _picks(sp, uids).items()}
        for pipe in pipes:
            pipe.send("go")
            w_epoch, w_picks = pipe.recv()
            assert w_epoch == epoch and w_picks == expected, epoch
    for pipe, p in zip(pipes, procs):
        pipe.send(None)
        p.join()
    print("paired_control: forked workers see the new epoch and make the same picks")

    # pickling outside a process start (saving, deepcopy) keeps the current epoch as a number
    sp.set_epoch(4)
    sp2 = pickle.loads(pickle.dumps(sp))
    assert sp2.epoch == 4 and sp2.paired_control(cases[0]) == sp.paired_control(cases[0])
    sp2.set_epoch(5)
    assert sp.epoch == 4
    print("paired_control: pickling works")
    print("ALL PAIRED SAMPLING CHECKS PASSED")


if __name__ == "__main__":
    main()
