import os
import zlib
import multiprocessing as mp
from multiprocessing.context import get_spawning_popen
import pandas as pd
import numpy as np
import torch
import re

from src.utils.data_loading.absolute_path_helpers import return_pattern_df_path, return_risk_dt_path

RISK_CENSORING = "risk_censoring"

# names used in data_modality / filter_modality -> 'mod' column of the pattern table
MODALITY_MAP = {
    'text': 'hand',
    'X': 'X',
    'digit': 'number_random',
    'digit_ordered': 'number',
    'digitOrdered': 'number',
    'sent': 'hand_sentences_full',
    'hand_sentences_full': 'hand_sentences_full',
}


def table_modality(name):
    """'mod' value of the pattern table for the name of a view ('digit_window', 'digit_original' -> 'number_random')
    or for a 'mod' value itself ('number', 'number_original' -> 'number')."""
    clean = name.lstrip('_')                           # '_X_window': an X view with other augmentations
    known = {**{mod: mod for mod in MODALITY_MAP.values()}, **MODALITY_MAP}
    keys = [k for k in known if clean == k or clean.startswith(k + '_')]
    if not keys:
        raise ValueError(f"data_modality {name!r}: no modality of the pattern table for it "
                         f"(known names: {sorted(known)})")
    return known[max(keys, key=len)]                   # 'digit_ordered_window' is digit_ordered, not digit


def used_modalities(data_modality):
    """'mod' values of the modalities the model reads: ['X_window', 'digit_window'] -> {'X', 'number_random'}.
    None (= all of them) when data_modality is not a list of names."""
    if not data_modality or isinstance(data_modality, str):
        return None
    return {table_modality(name) for name in set(data_modality)}


def build_pattern_sampler(params, legacy=None):
    #legacy=True: val patterns use only drop==0 steps, as before the drop column (train is unchanged)
    #if not passed it is read from params['legacy_pattern_sampling'] (default False)
    if legacy is None:
        legacy = bool(params.get('legacy_pattern_sampling', False))
    time_axis = params.get('time_axis', None) #can be case (time before diagnosis for the case), control (time before diagnosis for the control), or age
    years_before_diagnosis = params.get('censor_time', None) #pre_diagnosis, all_matched, 5y, ..

    case_pattern_matching = params.get('case_pattern_matching', None) #random_controls
    #random_controls  -> selects at random from any available control pattern (cycles through all controls' patterns across epochs)
        #set the option random_controls_iid=True to get the old independent random draw per sample (defaults to false)
    #own -> selects the case pattern 
    #None -> keep_questionnaires sampling
    #paired_control -> selects one control pattern per case per epoch (the control changes every epoch, cycling through the group)
    
    filter_modality = params.get('filter_modality', None) #if not None, it will filter the pattern_df to only keep the specified modality (hand_sentences_full, hand, X, number, number_random)
    min_steps = params.get('min_available_steps', None) #if not None, subjects with fewer steps than this (after the time and
    #filter modality filters) are removed from train and val; the controls of a removed case are removed with it
    #if any of the above parameters is None the pattern sampler cannot be built, return None
    if any(x is None for x in [time_axis, years_before_diagnosis, case_pattern_matching, filter_modality]):
        print("[DEBUG] Not building pattern sampler, some parameters are None")
        return None

    pattern_df_path = return_pattern_df_path(params['list_of_ids_paths'])
    pattern_df = pd.read_csv(pattern_df_path)
    print(pattern_df.head())

    #num_to_use = num_chunks only where the sample is available and filled, else 0 (src/one_off/build_pattern_df.py):
    #from here on num_chunks means num_to_use
    if "num_to_use" not in pattern_df.columns:
        raise ValueError(f"{pattern_df_path} has no num_to_use column: rebuild it with src/one_off/build_pattern_df.py")
    pattern_df["num_chunks"] = pattern_df["num_to_use"]
    pattern_df = pattern_df.drop(columns="num_to_use")

    pattern_df['group'] = pattern_df['unique_id'].str.split('_').str[1]

    #force the time_axis
    time_column_map = {
        'case': 'case_dt',
        'control': 'case_dt_case',
    }
    pattern_df['time_axis'] = pattern_df[time_column_map.get(time_axis, 'case_dt')]

    elimination = EliminationLog(pattern_df)

    #steps with the filter modality, looked up before the unused modalities go: the filter modality may be one of them
    has_filter = (pattern_df["mod"] == MODALITY_MAP[filter_modality]) & (pattern_df["num_chunks"] > 0)
    pattern_df["has_filter"] = has_filter.groupby([pattern_df["unique_id"], pattern_df["q"]]).transform("any")

    #keep only the modalities the model uses
    mods = used_modalities(params.get('data_modality', None))
    if mods is None:
        print("[DEBUG] No list of views in data_modality: the pattern sampler considers every modality")
    else:
        pattern_df = pattern_df[pattern_df["mod"].isin(mods)].copy()
        check_nonempty(pattern_df, f"keeping the used modalities {sorted(mods)}")
    elimination.add("no chunks in the used modalities", pattern_df)

    #risk_censoring: the sampler is built as with pre_diagnosis, then each control's own pattern is
    #extended with its steps after the index date (see _risk_extension_rows)
    risk_censoring = years_before_diagnosis == RISK_CENSORING
    raw_pattern_df = pattern_df.copy() if risk_censoring else None

    #exclude rows with time_axis outside the defined interval
    pattern_df = filter_by_censor_time(pattern_df, years_before_diagnosis)
    elimination.add(f"censor_time = {years_before_diagnosis}", pattern_df)

    # Keep only (unique_id, q) pairs in which the filter_modality is present (num_chunks>0), in train and val.
    # All modalities' rows for those pairs are kept.
    pattern_df = pattern_df[pattern_df["has_filter"]].copy()
    elimination.add(f"steps without the filter modality ({filter_modality})", pattern_df)
    check_nonempty(pattern_df, "filtering by time_axis and modality")

    if min_steps:
        pattern_df, too_short_cases = remove_short_cases(pattern_df, elimination.initial_cases, int(min_steps))
        elimination.add(f"case with fewer than {min_steps} steps, and its controls", pattern_df)
        pattern_df = remove_short_subjects(pattern_df, int(min_steps))
        elimination.add(f"control with fewer than {min_steps} steps", pattern_df)
        print(f"[DEBUG] min_available_steps={min_steps}: {len(too_short_cases)} cases removed with their controls")
        check_nonempty(pattern_df, f"min_available_steps={min_steps}")

    #from here on nothing is removed: drop=1 marks the steps used in val but not in train
    pattern_df['drop'] = 0

    kept = pattern_df["drop"] == 0
    #get all the values of the case_id column (among rows still kept)
    unique_case_ids = pattern_df.loc[kept, "case_id"].unique()
    #get all the unique_ids with case_control==True (among rows still kept)
    unique_case_ids_after_filtering = pattern_df.loc[kept & (pattern_df["case_control"] == True), "unique_id"].unique()
    #get the unique_case_ids that are no more present
    missing_case_ids = set(unique_case_ids) - set(unique_case_ids_after_filtering)
    print(len(unique_case_ids), len(unique_case_ids_after_filtering), len(missing_case_ids))
    print(f"[DEBUG] Missing case_ids after filtering: {missing_case_ids}; flagging those and controls")
    #flag all the rows with case_id in missing_case_ids
    pattern_df.loc[pattern_df["case_id"].isin(missing_case_ids), "drop"] = 1

    #build the control sequences, they always intersect the case
    # -> flag control_id,q groups that have no modality in common with the case (i.e. num_intersection==0)
    #cases are always kept, since they will always intersect with themselves
    kept = pattern_df["drop"] == 0
    group_has_intersection = (
        ((pattern_df["num_intersection"] > 0) & kept)
        .groupby([pattern_df["unique_id"], pattern_df["q"]])
        .transform("any")
    )
    pattern_df.loc[~group_has_intersection, "drop"] = 1

    #keep only the unique_id and group columns, give the frequencies of the group sizes (kept rows only)
    kept = pattern_df["drop"] == 0
    group_sizes = pattern_df.loc[kept, ["unique_id", "group"]].drop_duplicates().groupby("group").size()
    print(f"[DEBUG] Group sizes: {group_sizes.value_counts().sort_index()}")


    if risk_censoring:
        pattern_df["ext"] = 0
        risk_dt_long = load_risk_dt_long(params['list_of_ids_paths'])
        ext_rows = _risk_extension_rows(raw_pattern_df, pattern_df, risk_dt_long)
        pattern_df = pd.concat([pattern_df, ext_rows], ignore_index=True)
        n_ext = ext_rows[["unique_id", "q"]].drop_duplicates()
        print(f"[DEBUG] risk_censoring: {len(n_ext)} post-index steps added to the own patterns of "
              f"{n_ext['unique_id'].nunique()} controls")

    print(f"[DEBUG] Pattern sampler legacy mode: {legacy}")
    sampler = PatternSampler.from_df(pattern_df, case_pattern_matching=case_pattern_matching, n_q=13,
                                     legacy=legacy) #cause the max_q is 12 after filtering with pre_diag and 
    #i want anyway to keep the max_q as 13
    sampler.elimination = elimination
    if case_pattern_matching == "paired_control":
        sampler.enable_pairing(seed=params.get('seed', 0))
        print(f"[DEBUG] Paired sampling on: {sampler.count_pairs()} cases with at least one control")
    elif case_pattern_matching == "random_controls":
        if params.get('random_controls_iid', False):
            print("[DEBUG] random_controls: independent random draw per sample (random_controls_iid)")
        else:
            sampler.enable_cycling(seed=params.get('seed', 0))
            print("[DEBUG] random_controls: each case cycles through all its controls' patterns across epochs")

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

# MARK: risk censoring
def load_risk_dt_long(list_of_ids_path):
    """(unique_id, q, risk_dt) from the risk_dt file (risk_dt_dateq1..13): years from questionnaire q to the
    subject's own end of follow-up (diagnosis for cases and for controls who later got PD, exit otherwise);
    positive before it, negative after."""
    risk_df = pd.read_parquet(return_risk_dt_path(list_of_ids_path))
    cols = [f"risk_dt_dateq{i}" for i in range(1, 14)]
    long = risk_df[["unique_id"] + cols].melt(id_vars="unique_id", var_name="q", value_name="risk_dt")
    long["q"] = long["q"].str.replace("risk_dt_dateq", "", regex=False).astype(int)
    return long


def _risk_extension_rows(raw_df: pd.DataFrame, built_df: pd.DataFrame, risk_dt_long: pd.DataFrame) -> pd.DataFrame:
    """Steps after the index date that extend each control's OWN training pattern (risk_censoring).

    Kept: rows of controls that still have a pre-index step in the built sampler (so they are in their
    case's pool), with time_axis > 0 (after the case's diagnosis), risk_dt > 0 (before the control's own
    end of follow-up, i.e. before its own diagnosis for a control that later got PD) and the filter
    modality present at that step (has_filter). All modalities of a kept step are returned, as for
    the pre-index steps.

    These steps are only ever used by the control itself (a case draws the pre-index bank), so
    num_intersection is set to the control's own num_chunks: update_num_chunks then loads the
    control's own chunks instead of imputing modalities the case does not have after diagnosis.
    """
    kept_pre = built_df[built_df["drop"] == 0]
    eligible = set(kept_pre.loc[kept_pre["case_control"] == False, "unique_id"])

    ext = raw_df[(raw_df["case_control"] == False) & raw_df["unique_id"].isin(eligible)]
    ext = ext.dropna(subset=["time_axis"])
    ext = ext[ext["time_axis"] > 0]
    ext = ext.merge(risk_dt_long, on=["unique_id", "q"], how="left")
    ext = ext[ext["risk_dt"] > 0]                              # NaN (no date) is left out too

    ext = ext[ext["has_filter"]].drop(columns=["risk_dt"]).copy()

    ext["num_chunks"] = ext["num_chunks"].fillna(0)
    ext["num_intersection"] = ext["num_chunks"]              # own chunks, no matching with the case
    ext["drop"] = 0
    ext["ext"] = 1
    return ext


# MARK: interval helpers
def _parse_val(token: str, allow_post: bool) -> float:
    s = token.strip()
    if s.startswith("+"):
        if not allow_post:
            raise ValueError(f"Post-diagnosis value not allowed here: {token!r}")
        if not s[1:].endswith("y"):
            raise ValueError(f"Expected +<number>y, got {token!r}")
        return float(s[1:-1])
    if not s.endswith("y"):
        raise ValueError(f"Expected <number>y, got {token!r}")
    return -float(s[:-1])


def filter_by_censor_time(pattern_df: pd.DataFrame, censor_time: str) -> pd.DataFrame:
    pattern_df = pattern_df.dropna(subset=["time_axis"])

    if censor_time in {"all", "all_matched"}:
        return pattern_df
    if censor_time in ("pre_diagnosis", RISK_CENSORING):   # risk_censoring: extended afterwards
        return pattern_df[pattern_df["time_axis"] <= 0]

    if ":" in censor_time:
        left, right = censor_time.split(":", 1)
        t_min = -np.inf if left == "" else _parse_val(left, allow_post=True)
        t_max = np.inf if right == "" else _parse_val(right, allow_post=True)
        print(f"[DEBUG] Filtering pattern_df to {t_min} <= time_axis <= {t_max}")
        return pattern_df[(pattern_df["time_axis"] >= t_min) & (pattern_df["time_axis"] <= t_max)]

    # Single value: Xy -> time_axis <= -X, +Xy -> time_axis <= +X
    if censor_time.startswith("+"):
        cutoff = _parse_val(censor_time, allow_post=True)
        print(f"[DEBUG] Filtering pattern_df to time_axis <= {cutoff}")
        return pattern_df[pattern_df["time_axis"] <= cutoff]

    cutoff = _parse_val(censor_time, allow_post=False)
    print(f"[DEBUG] Filtering pattern_df to time_axis <= {cutoff}")
    return pattern_df[pattern_df["time_axis"] <= cutoff]

# MARK: minimum number of steps
def _n_steps(df):
    """Steps (questionnaires) with at least one chunk in any modality, per subject."""
    return df[df["num_chunks"] > 0].groupby("unique_id")["q"].nunique()


def remove_short_cases(df, case_ids, min_steps):
    """Remove the whole set (case and controls) of every case with fewer than min_steps steps.
    case_ids: all the cases before any filter, so that a case with no row left counts as 0 steps."""
    short = {c for c, n in _n_steps(df).reindex(list(case_ids), fill_value=0).items() if n < min_steps}
    return df[~df["case_id"].isin(short)].copy(), short


def remove_short_subjects(df, min_steps):
    n = _n_steps(df)
    return df[df["unique_id"].isin(n.index[n >= min_steps])].copy()


class EliminationLog:
    """Subjects and steps left after each filter of build_pattern_sampler (see sampler_report.py)."""
    def __init__(self, pattern_df):
        subjects = pattern_df.drop_duplicates("unique_id").set_index("unique_id")
        self.is_case = subjects["case_control"].astype(bool)
        self.initial_cases = list(self.is_case.index[self.is_case])
        self.stages = [("initial", self._steps(pattern_df).reindex(self.is_case.index, fill_value=0))]

    @staticmethod
    def _steps(df):
        return _n_steps(df)

    def add(self, name, df):
        """name: the filter just applied; a subject is left while it has a step with chunks."""
        self.stages.append((name, self._steps(df)))


def check_nonempty(df, step):
    if df.empty:
        raise ValueError(f"pattern_df is empty after: {step}")
    print(f"[DEBUG] after {step}: {len(df)} rows, {df['unique_id'].nunique()} subjects")
    return df

class PatternSampler:
    def __init__(self, bank, uids, pools, seed=None, val_bank=None, legacy=False, own_bank=None):
        """
        bank:     (S, L) bool array, row i = own pattern of uids[i], built from drop==0 rows (used for train)
        own_bank: (S, L) bool array used for train when a subject uses its OWN pattern; with risk_censoring
                  it adds each control's post-index steps to `bank`. Cases drawing a control's pattern
                  always get `bank` (pre-index steps only). Defaults to `bank`.
        val_bank: (S, L) bool array, row i = own pattern of uids[i], built from every row with
                  num_chunks>0, flagged or not (used for val). Defaults to `bank`.
        legacy:   default for sample/all_patterns: if True the val split uses `bank`
                  (drop==0 steps only), as before the drop column.
        uids:     list of S unique_ids (rows of both banks)
        pools:    dict uid -> list of uids whose patterns form its training pool
                  (subjects missing from `pools` train on their own pattern)
        """
        self.bank = bank
        self.own_bank = bank if own_bank is None else own_bank
        self.val_bank = bank if val_bank is None else val_bank
        self.legacy = bool(legacy)
        assert self.val_bank.shape == self.bank.shape, "bank and val_bank must have the same shape"
        assert self.own_bank.shape == self.bank.shape, "bank and own_bank must have the same shape"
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

        # cases and their real controls (used by the epoch-aware modes)
        self._case_controls = {self.row[u]: [self.row[m] for m in members]
                               for u, members in pools.items() if members and members != [u]}
        self.cycling = False      # random_controls: the case's pattern rotates through its pool across epochs
        self.pairing = False      # paired_control: rotation + only the picked control is used
        self._epoch = None

    # MARK: epoch-aware sampling
    def enable_cycling(self, seed=0, epoch=None):
        """
        Cycled mode for the train split of sample() (default for random_controls): instead of an
        independent random draw, each case uses the pattern of one control of its pool per epoch,
        following a random order that is reshuffled every n_controls epochs. So every control's
        pattern is used exactly once every n_controls epochs. Controls train on their own pattern
        and every subject is used, as before. Val and all_patterns are unchanged.

        The choice depends only on (seed, epoch, case id), so dataloader workers agree without
        talking to each other. The epoch is a shared integer: set it with set_epoch() in the
        main process (the SamplerEpoch callback in train_PD_model.py does it); workers see the
        new value. If it is never set, epoch 0 is used and a warning is printed.
        """
        self.cycling = True
        self._pair_seed = int(seed) if seed is not None else 0
        if self._epoch is None:
            self._epoch = mp.Value("i", -1 if epoch is None else int(epoch))
        elif epoch is not None:
            self.set_epoch(epoch)
        self._cycle_pool = {case: np.asarray(controls, dtype=int)
                            for case, controls in self._case_controls.items()}

    def enable_pairing(self, seed=0, epoch=None):
        """
        Paired mode for the train split of sample(): the cycled rotation (see enable_cycling), but
        each epoch every case is used together with ONLY the control picked for it, and both get
        that control's pattern. The other controls of the group are skipped (sample returns None).
        """
        self.enable_cycling(seed=seed, epoch=epoch)
        self.pairing = True
        self.exclude_from_pairing(())

    def exclude_from_pairing(self, uids):
        """Drop subjects (e.g. the training exclusion set) from pairing; a case with no control left is skipped."""
        excluded = {self.row[u] for u in uids if u in self.row}
        self._pair_pool, self._case_of = {}, {}
        for case, controls in self._case_controls.items():
            if case in excluded:
                continue
            pool = np.asarray([c for c in controls if c not in excluded], dtype=int)
            if len(pool):
                self._pair_pool[case] = pool
                for c in pool:
                    self._case_of[int(c)] = case

    def disable_pairing(self):
        """Stop skipping controls (e.g. when evaluating every training subject); cases keep cycling."""
        self.pairing = False

    def set_epoch(self, epoch):
        self._epoch.value = int(epoch)

    @property
    def epoch(self):
        value = int(self._epoch.value)
        if value < 0:
            if not getattr(self, "_warned_epoch", False):
                print("[pattern sampler] warning: epoch never set (is the SamplerEpoch callback missing?); "
                      "using epoch 0, so the control rotation does not advance", flush=True)
                self._warned_epoch = True
            return 0
        return value

    def count_pairs(self, uids=None):
        """Number of cases (optionally only among `uids`) that have a control to pair with (paired mode)."""
        if uids is None:
            return len(self._pair_pool)
        rows = {self.row[u] for u in uids if u in self.row}
        return sum(r in rows for r in self._pair_pool)

    def control_for(self, case_uid, epoch=None):
        """Control (unique_id) whose pattern this case uses in this epoch, or None if it has none."""
        src = self._cycled_row(self.row[case_uid], epoch)
        return None if src < 0 else self.uids[src]

    def paired_control(self, case_uid, epoch=None):
        """Same as control_for (kept for compatibility)."""
        return self.control_for(case_uid, epoch)

    def _rotation_pool(self, case_row):
        if self.pairing:
            return self._pair_pool.get(case_row)          # exclusions applied
        return self._cycle_pool.get(case_row)             # full pool, as random_controls

    def _cycled_row(self, case_row, epoch=None):
        pool = self._rotation_pool(case_row)
        if pool is None:
            return -1
        e = self.epoch if epoch is None else int(epoch)
        cycle, k = divmod(e, len(pool))
        key = zlib.crc32(str(self.uids[case_row]).encode())
        order = np.random.default_rng([self._pair_seed, cycle, key]).permutation(len(pool))
        return int(pool[order[k]])

    def _cycled_src(self, row, epoch=None):
        """Cycled mode: row whose pattern this subject uses (cases -> control of the epoch, others -> own)."""
        src = self._cycled_row(row, epoch)
        return src if src >= 0 else int(self.pool_idx[self.ptr[row]])

    def _paired_src(self, row, epoch=None):
        """Paired mode: row whose pattern this subject uses in this epoch, or -1 if it is not used."""
        if row in self._pair_pool:                          # case -> its control of the epoch
            return self._cycled_row(row, epoch)
        case = self._case_of.get(row)                       # control -> used only if picked
        if case is not None and self._cycled_row(case, epoch) == row:
            return row
        return -1

    def __getstate__(self):
        state = self.__dict__.copy()
        # a shared Value can only be passed to a process being started (dataloader workers);
        # anywhere else (saving to disk, deepcopy) keep the current epoch as a plain number
        if state.get("_epoch") is not None and get_spawning_popen() is None:
            state["_epoch"] = _FixedEpoch(state["_epoch"].value)
        return state

    def usable(self, uid, split):
        """Whether sample(uid, split) can give a pattern with at least one step."""
        if uid not in self:
            return False
        patterns = self.all_patterns(uid, split="val" if split == "val" else "train")
        return bool(np.asarray(patterns).any())

    def __contains__(self, uid):
        return uid in self.row

    def _ensure_worker_rng(self):
        # First call inside a new worker process: reseed from torch's per-worker seed,
        # which differs per worker and per epoch, and is reproducible under seed_everything.
        if os.getpid() != self._rng_pid:
            self.rng = np.random.default_rng(torch.initial_seed() % 2**32)
            self._rng_pid = os.getpid()

    def _train_patterns(self, src, rows):
        """Train patterns: `own_bank` where a subject uses its own pattern, `bank` where it uses another's."""
        own_bank = getattr(self, "own_bank", self.bank)      # samplers pickled before own_bank existed
        out = self.bank[src].copy()
        own = np.asarray(src) == np.asarray(rows)
        out[own] = own_bank[np.asarray(src)[own]]
        return out

    @classmethod
    def from_df(cls, df, n_q=None, seed=None, case_pattern_matching="random_controls",
                drop_column="drop", chunks_column="num_chunks", legacy=False, ext_column="ext"):
        n_q = int(df["q"].max()) if n_q is None else n_q
        q = df["q"].to_numpy().astype(int)
        assert q.min() >= 1 and q.max() <= n_q, "q must be in 1..n_q"

        # rows used for train (drop==0) and for val (num_chunks>0, whatever drop says)
        if drop_column in df.columns:
            kept = (df[drop_column] == 0).to_numpy()
        else:
            kept = np.ones(len(df), dtype=bool)
        has_chunks = (df[chunks_column].fillna(0) > 0).to_numpy()
        # risk_censoring: post-index steps of controls, used only in their own train pattern
        ext = (df[ext_column] == 1).to_numpy() if ext_column in df.columns else np.zeros(len(df), dtype=bool)

        # one bank row per subject seen in df (flagged or not), shared by both banks
        uids = pd.Index(df["unique_id"].unique())
        row_of = uids.get_indexer(df["unique_id"])

        # train bank: bank[s, q-1] = 1 if any kept row has that q (same rule as before)
        base = kept & ~ext
        bank = np.zeros((len(uids), n_q), dtype=bool)
        bank[row_of[base], q[base] - 1] = True

        # own-pattern train bank: bank + the extension steps (== bank without risk_censoring)
        own_bank = bank.copy()
        own_bank[row_of[kept & ext], q[kept & ext] - 1] = True

        # val bank: val_bank[s, q-1] = 1 if any row with num_chunks>0 has that q (extension steps excluded:
        # validation stays as with pre_diagnosis)
        vrows = has_chunks & ~ext
        val_bank = np.zeros((len(uids), n_q), dtype=bool)
        val_bank[row_of[vrows], q[vrows] - 1] = True

        # Subject -> group (each subject must belong to exactly one group)
        assert df.groupby("unique_id")["group"].nunique().max() == 1

        # pools are built from kept pre-index rows only, so flagged controls never enter a case's pool
        df_kept = df[base]
        grp = df_kept.drop_duplicates("unique_id").set_index("unique_id")["group"]
        controls = set(df_kept.loc[df_kept["case_control"] == False, "unique_id"])
        is_ctrl = grp.index.isin(list(controls))
        ctrl_by_group = grp[is_ctrl].groupby(grp[is_ctrl]).groups   # group -> control uids

        pools = {}
        if case_pattern_matching in ("random_controls", "paired_control"):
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

        return cls(bank, list(uids), pools, seed=seed, val_bank=val_bank, legacy=legacy, own_bank=own_bank)

    def _own_bank(self, legacy=None):
        # bank used for the val split: drop==0 steps (legacy) or every step with num_chunks>0
        if legacy is None:
            legacy = getattr(self, "legacy", False)   # samplers pickled before this attribute existed
        return self.bank if legacy else self.val_bank

    def sample(self, uids, split, return_source=False, legacy=None):
        """
        One pattern per subject.
        split="val":   own pattern; every step with num_chunks>0, flagged or not
                       (legacy=True: own drop==0 steps only, as before the drop column;
                        legacy=None uses the value set when the sampler was built)
        otherwise:     the subject's pool, drop==0 steps only (own pattern: + its risk_censoring
                       extension steps): an independent random draw, or
                       (cycled mode, see enable_cycling) the case's control of this epoch
                       (paired mode, see enable_pairing: case -> the control of this epoch,
                        control -> its own pattern if picked this epoch, else None;
                        for a list of uids, skipped subjects get an all-False row and source None)
        """
        self._ensure_worker_rng()
        single = not isinstance(uids, (list, tuple, np.ndarray, pd.Index))
        if single:
            uids = [uids]

        rows = np.fromiter((self.row[u] for u in uids), dtype=int, count=len(uids))
        if split == "val":
            src = rows                                   # own pattern
            # every step with num_chunks>0, or drop==0 steps only in legacy mode
            out = self._own_bank(legacy)[src]
        elif getattr(self, "pairing", False):
            src = np.fromiter((self._paired_src(r) for r in rows), dtype=int, count=len(rows))
            skipped = src < 0
            if single and skipped[0]:
                return (None, None) if return_source else None
            out = self._train_patterns(np.where(skipped, 0, src), np.where(skipped, -1, rows))
            out[skipped] = False
            src_ids = self.uids[np.where(skipped, 0, src)]
            src_ids[skipped] = None
            if single:
                out, src_ids = out[0], src_ids[0]
            return (out, src_ids) if return_source else out
        elif getattr(self, "cycling", False):
            src = np.fromiter((self._cycled_src(r) for r in rows), dtype=int, count=len(rows))
            out = self._train_patterns(src, rows)
        else:
            lo, hi = self.ptr[rows], self.ptr[rows + 1]
            pick = lo + (self.rng.random(len(rows)) * (hi - lo)).astype(int)
            src = self.pool_idx[pick]                    # row of the subject whose pattern was drawn
            out = self._train_patterns(src, rows)        # drop==0 steps (+ own extension steps)

        src_ids = self.uids[src]

        if single:
            out, src_ids = out[0], src_ids[0]
        return (out, src_ids) if return_source else out

    def all_patterns(self, uids, split="train", return_source=False, legacy=None):
        """
        All candidate patterns for each subject, instead of one random draw.
        split="train": every pattern in the subject's pool (drop==0 rows) -> (P, n_q), P = pool size
        split="val":   only the own pattern (all num_chunks>0 rows)       -> (1, n_q)
                       legacy=True: own drop==0 rows only, as before the drop column
                       (legacy=None uses the value set when the sampler was built)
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
                outs.append(self._own_bank(legacy)[src])
            else:
                src = self.pool_idx[self.ptr[r]:self.ptr[r + 1]]
                outs.append(self._train_patterns(src, np.full(len(src), r)))
            srcs.append(self.uids[src])

        if single:
            outs, srcs = outs[0], srcs[0]
        return (outs, srcs) if return_source else outs


class _FixedEpoch:
    """Stand-in for the shared epoch counter in a sampler pickled outside a worker start."""
    def __init__(self, value):
        self.value = int(value)
