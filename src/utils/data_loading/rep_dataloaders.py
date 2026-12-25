"""Dataloaders for precomputed representations stored in a table (CSV / parquet / pickle).

One row = one 1-D representation of one subject, at one questionnaire `q` (0..12), from one
modality. Rows are grouped  subject -> tokens (one per q, sorted) -> views (modalities, in
`view_groups` order).

Each subject is emitted as the same 10-tuple the webdataset pipeline yields:
    (sequence, label, subject_id, questionnaires, modalities, resized_list,
     global_properties, local_properties, risk_properties, view_mask)
so `collate_variable_sequences_PD` can be reused as is. The only difference is that
`sequence` is (T, k, D) feature vectors instead of (T, k, C, H, W) images.

Step selection
  pattern_sampler is None : questionnaires_to_keep (censor_time), applied once to the table.
  pattern_sampler given   : the same rules as create_sequence_flattener_PD_multiview. Every
                            epoch, one pattern is drawn per subject with
                            sampler.sample(uid, "train" | "val"), and only the steps in it are
                            used. With match_modality_pattern / match_num_chunks a view whose
                            modality is missing in the pattern's source subject is masked
                            (the image pipeline imputes it). Subjects the sampler does not know,
                            or skipped this epoch (paired_control), are left out. The draw is
                            done in the main process by PatternEpochSampler, so batch sizes and
                            drop_last behave as usual.

On the model side, nothing changes except the vision model, which becomes the identity:
    ModularModel(nn.Identity(), feat_dim=D, n_slots=13, n_classes=...,
                 view_agg='hierarchical', view_groups=view_groups, ...)
`ModularModel._features` flattens (N, k, D) -> (N*k, D), the identity passes it through,
masked views become zeros, and `forward_subsets` / `forward_prefixes` work unchanged.
"""
from functools import partial

import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

from .pd_dataloaders import collate_variable_sequences_PD, modalities_map
from .matched_sets import MatchedSetBatchSampler
from .pd_shared_helpers import (questionnaires_to_keep, own_num_chunks, update_num_chunks, SubjectBatch,
                                get_properties, get_risk_properties,
                                _sample_cross_sectional_steps_per_subject)


# --------------------------------------------------------------------------- helpers

def parse_rep(x):
    """Table cell -> float32 vector.
    Accepts np.ndarray / list (parquet, pickle) or the strings pandas writes to CSV:
    '[0.1 0.2\\n 0.3]' (numpy repr) or '[0.1, 0.2, 0.3]'."""
    if isinstance(x, np.ndarray):
        return x.astype(np.float32, copy=False).ravel()
    if isinstance(x, (list, tuple)):
        return np.asarray(x, dtype=np.float32)
    s = str(x)
    if '...' in s:
        raise ValueError(
            'rep was truncated by numpy when the CSV was written ("..." in the cell). '
            'Re-save as parquet/pickle, or with np.set_printoptions(threshold=sys.maxsize).')
    return np.array(s.strip().strip('[]').replace(',', ' ').split(), dtype=np.float32)


def read_table(path_or_df):
    if isinstance(path_or_df, pd.DataFrame):
        return path_or_df
    p = str(path_or_df)
    if p.endswith('.parquet'):
        return pd.read_parquet(p)
    if p.endswith(('.pkl', '.pickle')):
        return pd.read_pickle(p)
    return pd.read_csv(p)

# --------------------------------------------------------------------------- questionnaire filtering
 
META_KEYS = ('last_avail_q', 'questionnaire_info', 'case_grid_pattern', 'rempli_seulq12')
META_DEFAULTS = dict(last_avail_q=None, questionnaire_info={}, case_grid_pattern=None, rempli_seulq12=1)
 
def meta_getter_from_df(meta_df, id_col='unique_id'):
    """{subject -> metadata dict} lookup from a table with one row per subject and columns
    last_avail_q, questionnaire_info, case_grid_pattern, rempli_seulq12 (the fields the webdataset
    json carried). questionnaire_info stored as a JSON string (CSV) is decoded."""
    import json
    cols = [c for c in META_KEYS if c in meta_df.columns]
    table = meta_df.drop_duplicates(id_col).set_index(id_col)[cols]
    table.index = table.index.astype(str)
    lookup = table.to_dict('index')
 
    def get_meta(sid):
        m = dict(META_DEFAULTS)
        m.update({k: v for k, v in lookup.get(str(sid), {}).items()
                  if not (np.isscalar(v) and pd.isna(v))})
        m['questionnaire_info'] = [] #placeholder, to change if you want to filter by case_dt (eg train only on 5 years before diagnosis)
        return m
    return get_meta

 
def filter_by_questionnaires(df, keep_fn, get_meta, censor_time, train_df=None,
                             subject_col='subject_id', q_col='q', drop_on_error=False,
                             verbose=True):
    """Keep only the rows whose q is among the steps `keep_fn` returns for their subject.
 
    keep_fn          : your questionnaires_to_keep(last_avail_q, censor_time, questionnaire_info,
                       train_df, subject_id, subject_images, case_grid_pattern, rempli_seulq12)
                       -> iterable of q (same indexing as the q column). None or empty drops
                       the subject, like build_sequence returning None in the image pipeline.
    get_meta         : subject_id -> dict with the META_KEYS (e.g. meta_getter_from_df(...)).
    subject_images_fn: builds the `subject_images` argument from the subject's rows; default
                       {q: [modalities]}. Swap it if your function expects another structure.
    """
    keep_pairs, dropped, errors = [], [], []
    subject_images = [q for q in range(14)]
    for sid, g in df.groupby(subject_col, sort=False):
        m = get_meta(sid)
        try:
            qs = keep_fn(m['last_avail_q'], censor_time, m['questionnaire_info'], train_df, sid,
                         subject_images,
                         m['case_grid_pattern'], m['rempli_seulq12'])
        except Exception as e:
            if not drop_on_error:
                raise RuntimeError(f'questionnaires_to_keep failed for subject {sid}') from e
            errors.append((sid, repr(e)))
            continue
        qs = [] if qs is None else [int(q) for q in qs]
        if not qs:
            dropped.append(sid)
            continue
        keep_pairs.extend((sid, q) for q in qs)
 
    keep = pd.MultiIndex.from_tuples(keep_pairs, names=[subject_col, q_col])
    idx = pd.MultiIndex.from_arrays([df[subject_col], df[q_col].astype(int)])
    out = df[idx.isin(keep)].reset_index(drop=True)
 
    if verbose:
        n_subj = df[subject_col].nunique()
        print(f'[filter_by_questionnaires] censor_time={censor_time!r}: '
              f'rows {len(df)} -> {len(out)}, subjects {n_subj} -> {out[subject_col].nunique()} '
              f'({len(dropped)} with no step kept, {len(errors)} errors)')
    return out


# --------------------------------------------------------------------------- dataset

class RepSequenceDataset(Dataset): 
    """
    view_groups : {modality: n_views}, e.g. {'modA': 1, 'modB': 2, 'modC': 1}. Must be the
                  SAME dict (same order) passed to the model. k = sum(n_views).
                  If a (subject, q, modality) cell has fewer rows than n_views the remaining
                  views are zero + view_mask=False; if it has more, `random_pick=True` samples
                  n_views of them each epoch (augmentation), otherwise the first n are taken.
                  E.g. reps extracted with 'all_windows' (12 X windows) and a model trained
                  on 'window_3x_2d_1t': train draws 3 of the 12 X windows at random every
                  epoch, val always uses windows 0, 1, 2 - the same windows the image
                  pipeline cuts in validation (chunks in order).
    index_col   : position of the view in the extracted step ('modality_index'); rows of a
                  cell are ordered by it, so "the first n" are the first windows cut. If the
                  column is missing the table order is used.
    present_col : False for views imputed with a blank image during extraction (modality
                  missing at that step). Those rows are dropped, so the views are zero +
                  view_mask=False, as in the image pipeline; the step itself is kept.
                  If the column is missing every row is treated as present.
    labels      : optional {subject_id: label}; otherwise read from `label_col` (one value
                  per subject). Subjects with label -1 / missing are dropped.
    """
    def __init__(self, df, view_groups, subject_col='subject_id', label_col='label', labels=None,
                 q_col='q', modality_col='modality', rep_col='rep',
                 index_col='modality_index', present_col='present',
                 exclusion_set=(), random_pick=False, train_df=None, exp_params=None,
                 verbose=True):
        self.names = list(view_groups) # ['X', 'digit', 'text']
        self.n_per = [int(view_groups[m]) for m in self.names] # [3,2,1]
        self.offsets = [int(o) for o in np.cumsum([0] + self.n_per)[:-1]] #[0, 3, 4] #starting indexes
        self.k = sum(self.n_per)
        self.random_pick = random_pick
        # modality name of each of the k view positions, e.g. ['modA', 'modB', 'modB', 'modC']
        self.view_names = [m for m, n in zip(self.names, self.n_per) for _ in range(n)]

        unknown = set(df[modality_col].unique()) - set(self.names)
        if unknown and verbose:
            print(f'[RepSequenceDataset] ignoring modalities not in view_groups: {sorted(unknown)}')
        df = df[df[modality_col].isin(self.names)].reset_index(drop=True)

        # imputed views (blank images) are not parsed: their cells stay empty -> masked
        if present_col in df.columns:
            present = df[present_col].fillna(True).astype(bool).to_numpy()
        else:
            present = np.ones(len(df), dtype=bool)
        n_imputed = int((~present).sum())

        # parse every representation once and keep them in one contiguous tensor
        reps = [parse_rep(r) for r in df.loc[present, rep_col]]
        dims = {r.shape[0] for r in reps}
        if len(dims) != 1:
            raise ValueError(f'representations have different lengths: {sorted(dims)}')
        self.reps = torch.from_numpy(np.stack(reps))              # (n_present_rows, D)
        self.feat_dim = self.reps.shape[1]

        # _row: position in self.reps (-1 for imputed rows, which keep only their step)
        row_idx = np.full(len(df), -1, dtype=np.int64)
        row_idx[present] = np.arange(int(present.sum()))
        df = df.assign(_row=row_idx,
                       _mod=df[modality_col].map({m: i for i, m in enumerate(self.names)}),
                       _q=df[q_col].astype(int))
        if index_col in df.columns:
            # groupby keeps this order inside every cell -> rows[:n] = first windows cut
            df = df.sort_values(index_col, kind='stable')
        elif verbose:
            print(f'[RepSequenceDataset] no {index_col!r} column: views of a cell keep the table order')
        n_short = {m: 0 for m in self.names}                  # cells with fewer rows than views

        self.items, n_excl, n_unlab = [], 0, 0
        for sid, g in df.groupby(subject_col, sort=True):
            sid = str(sid)
            if sid in exclusion_set:
                n_excl += 1
                continue
            if labels is not None:
                lab = labels.get(sid, -1)
            else:
                vals = g[label_col].dropna().unique()
                if len(vals) > 1:
                    raise ValueError(f'subject {sid} has several labels: {vals}')
                lab = vals[0] if len(vals) else -1
            if pd.isna(lab) or int(lab) == -1:
                n_unlab += 1
                continue
            qs = sorted(g['_q'].unique().tolist())          # steps, imputed rows included
            g = g[g['_row'] >= 0]
            cells = {key: torch.tensor(rows.to_numpy(), dtype=torch.long)
                     for key, rows in g.groupby(['_q', '_mod'])['_row']}
            for (_, m), rows in cells.items():
                if len(rows) < self.n_per[m]:
                    n_short[self.names[m]] += 1
            self.items.append((sid, int(lab), qs, cells))

        # covariates (global / local / risk properties), read from train_df as in the image
        # pipeline (get_properties / get_risk_properties in build_subject_sequence). Only the
        # rows of this split's subjects are kept, so the per-item lookup stays cheap.
        self.exp_params = exp_params or {}
        self._use_props = bool(self.exp_params.get('selected_properties'))
        self._use_risk = bool(self.exp_params.get('risk_columns') or self.exp_params.get('val_at_horizons')
                              or self.exp_params.get('step_time_weighting'))
        self.prop_rows = {}
        if (self._use_props or self._use_risk):
            if train_df is None:
                raise ValueError('selected_properties / risk_columns are set in exp_params but no '
                                 'train_df was given to RepSequenceDataset')
            ids = train_df['unique_id'].astype(str)
            wanted = {it[0] for it in self.items}
            sub = train_df[ids.isin(wanted)].assign(unique_id=ids[ids.isin(wanted)])
            self.prop_rows = {sid: g.iloc[:1] for sid, g in sub.groupby('unique_id', sort=False)}
            missing = wanted - set(self.prop_rows)
            if missing:
                raise ValueError(f'{len(missing)} subjects of the representation table are not in '
                                 f'train_df (unique_id), e.g. {sorted(missing)[:5]}')

        if verbose:
            print(f'[RepSequenceDataset] {len(self.items)} subjects, k={self.k}, D={self.feat_dim} '
                  f'(excluded {n_excl}, unlabelled {n_unlab}, {n_imputed} imputed views dropped), '
                  f'views {"random" if random_pick else "first n"}')
            short = {m: c for m, c in n_short.items() if c}
            if short:
                print(f'[RepSequenceDataset] cells with fewer extracted views than view_groups asks '
                      f'(missing ones are masked): {short}')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        """`i` is an index, or a (index, steps, blocked) entry of PatternEpochSampler:
        steps   = questionnaires to use this epoch (from the sampled pattern),
        blocked = (q, modality index) cells to mask, because the modality is missing in the
                  subject whose pattern was drawn (image pipeline: num=0 -> imputed view)."""
        steps, blocked = None, ()
        if isinstance(i, tuple):
            i, steps, blocked = i
        sid, label, qs, cells = self.items[i]
        if steps is not None:
            qs = list(steps)
        T = len(qs)
        seq = self.reps.new_zeros(T, self.k, self.feat_dim)
        mask = torch.zeros(T, self.k, dtype=torch.bool)
        for t, q in enumerate(qs):
            for m, (off, n) in enumerate(zip(self.offsets, self.n_per)):
                rows = cells.get((q, m))
                if rows is None or (q, m) in blocked:
                    continue
                if len(rows) > n:
                    rows = rows[torch.randperm(len(rows))[:n]] if self.random_pick else rows[:n]
                seq[t, off:off + len(rows)] = self.reps[rows]
                mask[t, off:off + len(rows)] = True

        # same helpers and same step list as the image pipeline -> same columns and order
        global_properties = local_properties = risk_properties = None
        row = self.prop_rows.get(sid)
        if self._use_props:
            global_properties, local_properties = get_properties(sid, row, self.exp_params, qs)
        if self._use_risk:
            risk_properties = get_risk_properties(sid, row, self.exp_params, qs)

        return (seq,                                   # (T, k, D)
                torch.tensor(label, dtype=torch.long),
                sid,
                qs,                                    # questionnaire index per token -> slot_ids
                [self.view_names] * T,                 # modality name of each view, per token
                [False] * T,                           # resized_list: nothing is resized here
                global_properties,                     # (m1,) or None
                local_properties,                      # (T, m2) or None
                risk_properties,                       # (T, n_risk) or None
                mask)                                  # view_mask (T, k), index 9 as in OPTIONAL_FIELD_SPECS


# --------------------------------------------------------------------------- pattern sampling

class PatternEpochSampler(Sampler):
    """Index sampler that applies the pattern sampler to a RepSequenceDataset.

    At the start of every epoch (in the main process) it draws one pattern per subject with
    sampler.sample(uids, split), exactly as _make_subject_sequence_builder does per subject:
      split="train": the subject's pool (random draw, or the control of this epoch when cycling /
                     pairing; in paired mode the controls not picked this epoch are skipped)
      split="val"  : the subject's own pattern
    Each yielded item is (dataset index, steps, blocked) and is passed to dataset.__getitem__.
    Subjects not in the sampler, skipped this epoch, or with no representation at any of the
    sampled steps are left out (the image pipeline's build_subject_sequence returns None).

    Random draws use a generator seeded from (seed, epoch, split), so they are reproducible and
    identical on every DDP rank. Cycled / paired modes read the sampler's own epoch, which the
    SamplerEpoch callback sets (as for the image pipeline).

    exp_params['cross_sectional_train']: one item per (subject, questionnaire) instead of one per
    subject, as _split_cross_sectional does in the image pipeline. In training only
    cross_sectional_steps_per_subject questionnaires per subject are drawn each epoch.
    """
    def __init__(self, dataset, pattern_sampler, split, shuffle=False, seed=0, exp_params=None,
                 verbose=True):
        self.ds = dataset
        self.sampler, self.chunk_lookup = pattern_sampler
        self.split = split                      # "train" or "val" (sampler.sample split)
        self.shuffle = shuffle
        self.seed = int(seed or 0)
        self.exp_params = exp_params or {}
        self.cross_sectional = bool(self.exp_params.get('cross_sectional_train', False))
        self.verbose = verbose
        self._epoch = None                      # set by Lightning through set_epoch
        self._n_iter = 0                        # fallback epoch counter (e.g. under a DDP wrapper)
        self._cache = (None, None)

        self._idx = [i for i, it in enumerate(dataset.items) if it[0] in self.sampler]
        self._uids = [dataset.items[i][0] for i in self._idx]
        n_unknown = len(dataset.items) - len(self._idx)
        if verbose:
            print(f'[PatternEpochSampler:{split}] {len(self._idx)} subjects in the pattern sampler'
                  f' ({n_unknown} not in it, left out)')

        # sampler modality name (chunk_lookup key) of every view group, as prepare_PD_dataset
        # does for the image pipeline: 'digit_window' -> 'digit' -> 'number_random'
        self._lookup_mods = [modalities_map.get(str(m).split('_')[0]) for m in dataset.names]
        unmapped = [m for m, b in zip(dataset.names, self._lookup_mods) if b is None]
        if unmapped and self.chunk_lookup is not None and verbose:
            print(f'[PatternEpochSampler:{split}] no sampler modality for {unmapped}: '
                  f'these views are never masked by the pattern')

    def set_epoch(self, epoch):
        self._epoch = int(epoch)

    def _next_epoch(self):
        return self._epoch if self._epoch is not None else self._n_iter

    def _sampler_epoch(self):
        if self.split == 'train' and getattr(self.sampler, 'cycling', False):
            return self.sampler.epoch
        return None

    def _blocked(self, lookup_id, steps):
        """(q, m) cells whose modality the source subject lacks (update_num_chunks -> 0)."""
        if self.chunk_lookup is None or lookup_id is None:
            return ()
        # validation: every subject keeps its own usable views
        own = self.split == 'val' and self.exp_params.get('val_own_chunks', True)
        out = []
        for q in steps:
            for m, mod in enumerate(self._lookup_mods):
                if mod is None:
                    continue
                # num=1: the subject has this view (it has a representation for it)
                n = (own_num_chunks(lookup_id, self.chunk_lookup, mod, q, 1) if own
                     else update_num_chunks(lookup_id, self.chunk_lookup, mod, q, 1, self.exp_params))
                if n <= 0:
                    out.append((q, m))
        return frozenset(out)

    def _plan(self, epoch):
        key = (self.split, epoch if self.split == 'train' else None, self._sampler_epoch())
        if self._cache[0] == key:
            return self._cache[1]
        plan = []
        if self._uids:
            # reproducible random draws (random_controls_iid): seed the sampler's generator
            # from (seed, epoch, split); restore it afterwards
            old_rng, old_pid = self.sampler.rng, getattr(self.sampler, '_rng_pid', None)
            self.sampler.rng = np.random.default_rng([self.seed, int(epoch), int(self.split == 'train')])
            self.sampler._rng_pid = os.getpid()
            try:
                masks, srcs = self.sampler.sample(self._uids, self.split, return_source=True)
            finally:
                self.sampler.rng, self.sampler._rng_pid = old_rng, old_pid
            masks = np.asarray(masks, dtype=bool)
            n_q = masks.shape[1]
            n_skipped = n_empty = n_subjects = 0
            step_rng = random.Random(f'{self.seed}-{int(epoch)}-{self.split}')
            for i, m, src in zip(self._idx, masks, srcs):
                if src is None:                                   # paired_control: not this epoch
                    n_skipped += 1
                    continue
                steps = tuple(q for q in self.ds.items[i][2] if 1 <= q <= n_q and m[q - 1])
                if not steps:                                     # no representation at those steps
                    n_empty += 1
                    continue
                n_subjects += 1
                if self.cross_sectional:                          # one-step sequences
                    steps = _sample_cross_sectional_steps_per_subject(
                        steps, self.exp_params.get('cross_sectional_steps_per_subject'), stage=self.split, rng=step_rng)
                    plan.extend((i, (q,), self._blocked(src, (q,))) for q in steps)
                else:
                    plan.append((i, steps, self._blocked(src, steps)))
            if self.verbose:
                print(f'[PatternEpochSampler:{self.split}] epoch {epoch}: {n_subjects} subjects, {len(plan)} sequences'
                      f' ({n_skipped} skipped by pairing, {n_empty} with no step left)', flush=True)
        self._cache = (key, plan)
        return plan

    def __iter__(self):
        epoch = self._next_epoch()
        plan = self._plan(epoch)
        self._n_iter += 1
        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed * 1_000_003 + int(epoch))
            order = torch.randperm(len(plan), generator=g).tolist()
        else:
            order = range(len(plan))
        for j in order:
            yield plan[j]

    def __len__(self):
        return len(self._plan(self._next_epoch()))


# --------------------------------------------------------------------------- builder

def prepare_rep_dataloaders(table_path, train_df, exp_params, view_groups, batch_size=4, splits=('train', 'val', 'test'),
                            split_col='split', subject_col='subject_id', label_col='label',
                            labels=None, q_col='q', modality_col='modality', rep_col='rep',
                            exclusion_set=(), num_workers=0, partial_batch=True, debug=False,
                            collate_fn=None, seed=None, pattern_sampler=None, val_exclusion_set=None,
                            index_col='modality_index', present_col='present', matched=None):
    """Returns {split: DataLoader}. `table` is a path (.csv/.parquet/.pkl) or a DataFrame.
    Train is shuffled and samples among extra reps per cell; val/test are deterministic
    and never drop the last partial batch.

    Views (windows / patches): when the table holds more views per (subject, q, modality)
    than view_groups asks for (e.g. extracted with 'all_windows', trained with
    'window_3x_2d_1t'), train draws the needed number at random every epoch, without
    replacement; val / test (and train with force_deterministic_sampling) take the first
    ones by `index_col`, i.e. the windows the image pipeline uses in validation.
    Views imputed during extraction (`present_col` False) are masked.

    pattern_sampler   : (sampler, chunk_lookup) from build_pattern_sampler, or None. When given,
                        the steps of every subject come from the sampled pattern (see the module
                        docstring) instead of questionnaires_to_keep, as in prepare_loaders_PD.
                        exp_params['force_deterministic_sampling'] makes train use the own
                        ("val") patterns too, like the image pipeline.
    exclusion_set     : subjects left out of train (and of every split if val_exclusion_set is None).
    val_exclusion_set : subjects left out of val / test, as in prepare_loaders_PD.
    matched           : {'sets_per_batch', 'controls_per_case'} -> batches of whole matched sets
                        (matched_sets.py); batch_size is not used. Needs the pattern sampler.
    """
    repr_df = read_table(table_path)

    if matched is not None and pattern_sampler is None:
        raise ValueError('matched sets need the pattern sampler (time_axis, case_pattern_matching)')
    if pattern_sampler is None and (exp_params or {}).get('cross_sectional_train', False):
        raise ValueError('cross_sectional_train with a representation file needs the pattern sampler '
                         '(time_axis, case_pattern_matching)')
    if pattern_sampler is None:
        # filter using the same logic as the image pipeline, so the model sees the same subjects
        get_meta = meta_getter_from_df(train_df, id_col='unique_id')
        df = filter_by_questionnaires(repr_df, questionnaires_to_keep, get_meta,
                                      exp_params['censor_time'], train_df=train_df)
    else:
        # the pattern sampler applies the censoring and the filter modality itself; the steps
        # are chosen per subject and per epoch by PatternEpochSampler
        df = repr_df
        q_vals = pd.to_numeric(df[q_col]).astype(int)
        if len(q_vals) and (q_vals.min() < 1 or q_vals.max() > 13):
            raise ValueError(f'{q_col} must hold questionnaire numbers 1..13 (as the pattern sampler), '
                             f'found {q_vals.min()}..{q_vals.max()}')

    if collate_fn is None:
        collate_fn = partial(collate_variable_sequences_PD, debug=debug)

    sampler_seed = seed if seed is not None else (exp_params or {}).get('seed', 0)
    force_val = bool((exp_params or {}).get('force_deterministic_sampling', False)) 
    excl = {'train': set(exclusion_set)}
    other_excl = set(exclusion_set) if val_exclusion_set is None else set(val_exclusion_set)

    loaders = {}
    for split in splits:
        is_train = split == 'train'
        ds = RepSequenceDataset(
            df[df[split_col] == split], view_groups,
            subject_col=subject_col, label_col=label_col, labels=labels, q_col=q_col,
            modality_col=modality_col, rep_col=rep_col,
            index_col=index_col, present_col=present_col,
            exclusion_set=excl.get(split, other_excl),
            random_pick=is_train and not force_val,   # val / test: always the first views
            train_df=train_df, exp_params=exp_params)
        common = dict(batch_size=batch_size, drop_last=is_train and not partial_batch,
                      collate_fn=collate_fn, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(),
                      persistent_workers=num_workers > 0)
        if pattern_sampler is None:
            gen = torch.Generator().manual_seed(seed) if (seed is not None and is_train) else None
            loaders[split] = DataLoader(ds, shuffle=is_train, generator=gen, **common)
        else:
            sample_split = 'train' if (is_train and not force_val) else 'val'
            index_sampler = PatternEpochSampler(ds, pattern_sampler, sample_split, shuffle=is_train,
                                                seed=sampler_seed, exp_params=exp_params)
            if matched is None or split == 'test':        # the test split is only predicted on
                loaders[split] = DataLoader(ds, sampler=index_sampler, **common)
            else:
                batches = MatchedSetBatchSampler(index_sampler, train=is_train, seed=sampler_seed, **matched)
                kw = {k: v for k, v in common.items() if k not in ('batch_size', 'drop_last')}
                loaders[split] = DataLoader(ds, batch_sampler=batches, **kw)
    return loaders

def read_rep_dim(table, rep_col='rep', n_check=100):
    """Representation length D, reading only the first `n_check` rows when possible
    (CSV / parquet); a pickle or DataFrame is loaded as is. Raises if those rows disagree."""
    if isinstance(table, pd.DataFrame):
        cells = table[rep_col].head(n_check)
    else:
        p = str(table)
        if p.endswith('.parquet'):
            import pyarrow.parquet as pq
            batch = next(pq.ParquetFile(p).iter_batches(batch_size=n_check, columns=[rep_col]))
            cells = batch.to_pandas()[rep_col]
        elif p.endswith(('.pkl', '.pickle')):
            cells = pd.read_pickle(p)[rep_col].head(n_check)
        else:
            cells = pd.read_csv(p, usecols=[rep_col], nrows=n_check)[rep_col]
    if len(cells) == 0:
        raise ValueError(f'no rows found in {table!r}')
    dims = {parse_rep(c).shape[0] for c in cells}
    if len(dims) != 1:
        raise ValueError(f'representations have different lengths in the first rows: {sorted(dims)}')
    return dims.pop()
# --------------------------------------------------------------------------- usage
#
# view_groups = {'modA': 1, 'modB': 2, 'modC': 1}
# loaders = prepare_rep_dataloaders('reps.csv', view_groups, batch_size=16, num_workers=4)
# D = loaders['train'].dataset.feat_dim
#
# model = ModularModel(nn.Identity(), feat_dim=D, n_slots=13, n_classes=2,
#                      d_model=256, seq_model='gru',
#                      view_agg='hierarchical', view_groups=view_groups,
#                      view_kwargs=dict(intra='attention', inter='concat', modality_dropout=0.3))
#
# The training loop is the same as for images: whatever _collate_subject_level returns
# (frames, seq_ids, slot_ids, lengths, labels, view_mask, ...) is fed to the model as before.