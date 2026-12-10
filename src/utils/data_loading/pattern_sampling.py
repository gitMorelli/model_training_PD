import os
import pandas as pd
import numpy as np
import torch

from src.utils.data_loading.absolute_path_helpers import return_pattern_df_path

def build_pattern_sampler(params):
    time_axis = params.get('time_axis', None) #can be case (time before diagnosis for the case), control (time before diagnosis for the control), or age
    years_before_diagnosis = params.get('censor_time', None) #pre_diagnosis, all_matched, 5y, ..
    case_pattern_matching = params.get('case_pattern_matching', None) 
    #random_controls selects at random from any available control pattern, own selects the case pattern 
    filter_modality = params.get('filter_modality', None) #if not None, it will filter the pattern_df to only keep the specified modality (hand_sentences_full, hand, X, number, number_random)
    modality_map = {
        'text': 'hand',
        'X': 'X',
        'digit': 'number_random',
        'digit_ordered': 'number',
        'hand_sentences_full': 'hand_sentences_full',
    }
    #if any of the above parameters is None the pattern sampler cannot be built, return None
    if any(x is None for x in [time_axis, years_before_diagnosis, case_pattern_matching, filter_modality]):
        print("[DEBUG] Not building pattern sampler, some parameters are None")
        return None

    pattern_df_path = return_pattern_df_path(params['list_of_ids_paths'])
    pattern_df = pd.read_csv(pattern_df_path)
    print(pattern_df.head())

    pattern_df['group'] = pattern_df['unique_id'].str.split('_').str[1]

    #force the time_axis
    time_columns = ['case_dt', 'case_dt_case']
    time_column_map = {
        'case': 'case_dt',
        'control': 'case_dt_case',
    }
    pattern_df['time_axis'] = pattern_df[time_column_map.get(time_axis, 'case_dt')]

    #exclude rows with time_axis values greater than the specified years_before_diagnosis
    if years_before_diagnosis == 'pre_diagnosis':
        time_before_diag = 0
    elif years_before_diagnosis == 'all_matched':
        time_before_diag = np.inf
    else: #will be in the format of 5y, 10y, 15y, etc
        time_before_diag = -int(years_before_diagnosis[:-1]) 
    #drop rows with time_axis nan
    pattern_df = pattern_df.dropna(subset=['time_axis'])
    pattern_df = pattern_df[pattern_df['time_axis'] <= time_before_diag]


    # Keep only (unique_id, q) pairs in which the filter_modality is present (num_chunks>0)
    # All modalities' rows for those pairs are kept.
    if filter_modality is not None:
        sel = (pattern_df["mod"] == modality_map[filter_modality]) & (pattern_df["num_chunks"] > 0)
        pairs = pattern_df.loc[sel, ["unique_id", "q"]].drop_duplicates()
        pattern_df = pattern_df.merge(pairs, on=["unique_id", "q"], how="inner")

    check_nonempty(pattern_df, "filtering by time_axis and modality")

    #get all the values of the case_id column 
    unique_case_ids = pattern_df['case_id'].unique()
    #get all the unique_ids with case_control==True 
    unique_case_ids_after_filtering = pattern_df[pattern_df['case_control'] == True]['unique_id'].unique()
    #get the unique_case_ids that are no more present
    missing_case_ids = set(unique_case_ids) - set(unique_case_ids_after_filtering)
    print(len(unique_case_ids), len(unique_case_ids_after_filtering), len(missing_case_ids))
    print(f"[DEBUG] Missing case_ids after filtering: {missing_case_ids}; removing those and controls")
    #remove all the rows with case_id in missing_case_ids
    pattern_df = pattern_df[~pattern_df['case_id'].isin(missing_case_ids)]

    #build the control sequences, they always intersect the case
    # -> select only control_id,q groups that have at least one modality in common with the case (i.e. num_intersection>0)
    #cases are always kept, since they will always intersect with themselves
    group_has_intersection = (
        (pattern_df["num_intersection"] > 0)
        .groupby([pattern_df["unique_id"], pattern_df["q"]])
        .transform("any")
    )
    pattern_df = pattern_df[group_has_intersection]

    #keep only the unique_id and group columns, give the frequencies of the group sizes
    group_sizes = pattern_df[['unique_id', 'group']].drop_duplicates().groupby('group').size()
    print(f"[DEBUG] Group sizes: {group_sizes.value_counts().sort_index()}")


    sampler = PatternSampler.from_df(pattern_df, case_pattern_matching=case_pattern_matching, n_q=13) #cause the max_q is 12 after filtering with pre_diag and 
    #i want anyway to keep the max_q as 13

    # once, e.g. at the top of _make_subject_sequence_builder
    key_cols = ["unique_id", "q", "mod"]
    assert not pattern_df.duplicated(key_cols).any(), "several rows for the same (unique_id, q, mod)"

    pd_ = pattern_df.fillna({"num_chunks": 0, "num_intersection": 0})
    chunk_lookup = dict(zip(
        zip(pd_["unique_id"], pd_["q"].astype(int), pd_["mod"]),
        zip(pd_["num_chunks"].astype(int), pd_["num_intersection"].astype(int)),
    ))
    #use num_chunks, num_intersection = chunk_lookup.get((subject_id, X, mod), (0, 0))

    return sampler, chunk_lookup

def check_nonempty(df, step):
    if df.empty:
        raise ValueError(f"pattern_df is empty after: {step}")
    print(f"[DEBUG] after {step}: {len(df)} rows, {df['unique_id'].nunique()} subjects")
    return df

class PatternSampler:
    def __init__(self, bank, uids, pools, seed=None):
        """
        bank:  (S, L) bool array, row i = own pattern of uids[i]
        uids:  list of S unique_ids
        pools: dict uid -> list of uids whose patterns form its training pool
               (subjects missing from `pools` train on their own pattern)
        """
        self.bank = bank
        self.uids = np.asarray(uids, dtype=object)   # bank row i  <->  self.uids[i]
        self.row = {u: i for i, u in enumerate(uids)}

        pool_idx, ptr = [], [0]
        for u in uids:
            members = pools.get(u) or [u]          # empty/missing pool -> own pattern
            pool_idx.extend(self.row[m] for m in members)
            ptr.append(len(pool_idx))
        self.pool_idx = np.asarray(pool_idx)
        self.ptr = np.asarray(ptr)
        self.rng = np.random.default_rng(seed)
        self._rng_pid = os.getpid()

    def __contains__(self, uid):
        return uid in self.row

    def _ensure_worker_rng(self):
        # First call inside a new worker process: reseed from torch's per-worker seed,
        # which differs per worker and per epoch, and is reproducible under seed_everything.
        if os.getpid() != self._rng_pid:
            self.rng = np.random.default_rng(torch.initial_seed() % 2**32)
            self._rng_pid = os.getpid()

    @classmethod
    def from_df(cls, df, n_q=None, seed=None, case_pattern_matching="random_controls"):
        #get unique_controls
        unique_controls = df[df['case_control'] == False]['unique_id'].unique()

        n_q = int(df["q"].max()) if n_q is None else n_q
        q = df["q"].to_numpy().astype(int)
        assert q.min() >= 1 and q.max() <= n_q, "q must be in 1..n_q"

        # Own pattern for every subject: bank[s, q-1] = 1 if any row has that q
        uids = pd.Index(df["unique_id"].unique())
        bank = np.zeros((len(uids), n_q), dtype=bool)
        bank[uids.get_indexer(df["unique_id"]), q - 1] = True #sets the own pattern for each subject in the bank

        # Subject -> group (each subject must belong to exactly one group)
        grp = df.drop_duplicates("unique_id").set_index("unique_id")["group"]
        assert df.groupby("unique_id")["group"].nunique().max() == 1

        controls = set(unique_controls)
        is_ctrl = grp.index.isin(list(controls))
        ctrl_by_group = grp[is_ctrl].groupby(grp[is_ctrl]).groups   # group -> control uids

        pools = {}
        if case_pattern_matching == "random_controls":
            for u, g in grp[~is_ctrl].items():                         # cases
                members = list(ctrl_by_group.get(g, []))
                if not members:
                    print(f"warning: case {u} (group {g}) has no controls; using its own pattern")
                pools[u] = members
        elif case_pattern_matching == "own":
            for u, g in grp[~is_ctrl].items():                         # cases
                pools[u] = [u]  # only own pattern
        else:
            raise ValueError(f"Unknown case_pattern_matching: {case_pattern_matching}")

        return cls(bank, list(uids), pools, seed=seed)

    def sample(self, uids, split, return_source=False):
        self._ensure_worker_rng()
        single = not isinstance(uids, (list, tuple, np.ndarray, pd.Index))
        if single:
            uids = [uids]

        rows = np.fromiter((self.row[u] for u in uids), dtype=int, count=len(uids))
        if split == "val":
            src = rows                                   # own pattern
        else:
            lo, hi = self.ptr[rows], self.ptr[rows + 1]
            pick = lo + (self.rng.random(len(rows)) * (hi - lo)).astype(int)
            src = self.pool_idx[pick]                    # row of the subject whose pattern was drawn

        out = self.bank[src]
        src_ids = self.uids[src]

        if single:
            out, src_ids = out[0], src_ids[0]
        return (out, src_ids) if return_source else out
    
    def all_patterns(self, uids, split="train", return_source=False):
        """
        All candidate patterns for each subject, instead of one random draw.
        split="train": every pattern in the subject's pool  -> (P, n_q), P = pool size
        split="val":   only the own pattern                 -> (1, n_q)
        Single uid -> one array; list of uids -> list of arrays (pool sizes differ).
        """
        single = not isinstance(uids, (list, tuple, np.ndarray, pd.Index))
        if single:
            uids = [uids]

        outs, srcs = [], []
        for u in uids:
            r = self.row[u]
            if split == "val":
                src = np.array([r])
            else:
                src = self.pool_idx[self.ptr[r]:self.ptr[r + 1]]
            outs.append(self.bank[src])
            srcs.append(self.uids[src])

        if single:
            outs, srcs = outs[0], srcs[0]
        return (outs, srcs) if return_source else outs

