"""
Cohort selection, from final_table_with_all_info to the matched + unmatched pool:

  1. exclude aexclure == 1 (expected: the prevalent cases, cas_prev_dg1 == 1)
  2. exclude subjects with (rempli_seulq11 == 9 and rempli_seulq12 == 0) or rempli_seulq11 == 0
     (questionnaires not filled alone), applied to the subjects left after step 1
  3. what is left vs the subjects found in the training / unmatched files

Counts are given for all subjects and split by PD status (all_info's PD column if present).
Codes: rempli_seulq11/q12 NaN -> 9, as in the preprocessing of the matched files.
"""

import numpy as np
import pandas as pd

from . import config as C
from .plotting import save_csv


def _pd_status(ai, tables):
    pd_col = next((c for c in C.ALL_INFO_PD_COLS if c in ai.columns), None)
    if pd_col is not None:
        return (ai[pd_col] == 1), f"all_info {pd_col}"
    # fall back on the training file (unmatched subjects are non-PD)
    known = tables["pool"].set_index(C.PID)[C.PD]
    tables["notes"].add("all_info has no PD column: PD status from the training file only (subjects not in "
                        "the training file count as non-PD)", "warning")
    return ai.index.to_series().map(known).fillna(0).eq(1), "training file"


def _counts(mask, is_pd, step, detail=""):
    m = mask.fillna(False).astype(bool)
    return {"step": step, "detail": detail, "n": int(m.sum()), "n_PD": int((m & is_pd).sum()),
            "n_non_PD": int((m & ~is_pd).sum())}


def run(tables, out_dir):
    ai = tables.get("all_info")
    notes = tables["notes"]
    if ai is None:
        notes.add("no all_info file: cohort-selection statistics skipped", "warning")
        return None
    is_pd, pd_src = _pd_status(ai, tables)
    is_pd = is_pd.fillna(False).astype(bool)
    allm = pd.Series(True, index=ai.index)
    excl = ai[C.EXCLUDE_COL].eq(1) if C.EXCLUDE_COL in ai.columns else pd.Series(False, index=ai.index)
    prev = ai[C.PREVALENT_COL].eq(1) if C.PREVALENT_COL in ai.columns else pd.Series(np.nan, index=ai.index)
    for c in (C.EXCLUDE_COL, C.PREVALENT_COL):
        if c not in ai.columns:
            notes.add(f"all_info has no {c} column", "warning")
    q11 = ai["rempli_seulq11"] if "rempli_seulq11" in ai.columns else pd.Series(np.nan, index=ai.index)
    q12 = ai["rempli_seulq12"] if "rempli_seulq12" in ai.columns else pd.Series(np.nan, index=ai.index)
    rule_a = q11.eq(9) & q12.eq(0)
    rule_b = q11.eq(0)
    after1 = ~excl
    fill_excl = after1 & (rule_a | rule_b)
    after2 = after1 & ~fill_excl

    pool = tables["pool"]
    in_train = ai.index.isin(pool.loc[pool["source"] == "training", C.PID])
    as_case = ai.index.isin(pool.loc[pool["is_case"] == 1, C.PID])
    in_um = ai.index.isin(pool.loc[pool["source"] == "unmatched", C.PID])
    in_pool = pd.Series(in_train | in_um, index=ai.index)

    flow = pd.DataFrame([
        _counts(allm, is_pd, "1. all subjects in final_table_with_all_info"),
        _counts(excl, is_pd, "2. excluded: aexclure == 1"),
        _counts(excl & prev.eq(1), is_pd, "   of which prevalent", "cas_prev_dg1 == 1"),
        _counts(excl & ~prev.eq(1), is_pd, "   of which not prevalent", "cas_prev_dg1 != 1"),
        _counts(after1, is_pd, "3. remaining after aexclure"),
        _counts(fill_excl, is_pd, "4. excluded: questionnaires not filled alone",
                "(rempli_seulq11 == 9 & rempli_seulq12 == 0) | rempli_seulq11 == 0"),
        _counts(after1 & rule_a, is_pd, "   rempli_seulq11 == 9 & rempli_seulq12 == 0"),
        _counts(after1 & rule_b, is_pd, "   rempli_seulq11 == 0"),
        _counts(after2, is_pd, "5. remaining after both exclusions"),
        _counts(after2 & pd.Series(in_train, index=ai.index), is_pd, "   in the training file"),
        _counts(after2 & pd.Series(as_case, index=ai.index), is_pd, "      as the case of a set"),
        _counts(after2 & pd.Series(in_um, index=ai.index), is_pd, "   in the unmatched file"),
        _counts(after2 & ~in_pool, is_pd, "   in neither file"),
    ])

    # prevalent cases vs aexclure
    xt = pd.crosstab(excl.map({True: "aexclure = 1", False: "aexclure != 1"}),
                     prev.map({True: "prevalent", False: "not prevalent"}).fillna("prevalent: n/a"),
                     margins=True, margins_name="total").reset_index().rename(columns={C.EXCLUDE_COL: ""})
    xt.columns = ["aexclure"] + list(xt.columns[1:])

    # pool subjects that the selection should have removed, and pool subjects not in all_info
    pool_ids = pool[C.PID].astype(str)
    in_ai = pool_ids.isin(ai.index)
    chk = pd.DataFrame([
        {"check": "pool subjects not found in all_info", "n": int((~in_ai).sum())},
        {"check": "pool subjects with aexclure == 1", "n": int(pool_ids.map(excl).fillna(False).sum())},
        {"check": "pool subjects meeting the filling exclusion rule",
         "n": int(pool_ids.map(fill_excl).fillna(False).sum())},
        {"check": "prevalent cases (cas_prev_dg1 == 1) not flagged aexclure",
         "n": int((prev.eq(1) & ~excl).sum())},
        {"check": "PD subjects left after both exclusions but not the case of any set",
         "n": int((after2 & is_pd & ~pd.Series(as_case, index=ai.index)).sum())},
    ])
    for r in chk.itertuples():
        if r.n and r.check != "PD subjects left after both exclusions but not the case of any set":
            notes.add(f"cohort selection: {r.check} = {r.n}", "warning")
    notes.add(f"cohort selection: PD status from {pd_src}; {int(fill_excl.sum())} subjects "
              f"({int((fill_excl & is_pd).sum())} PD) excluded by the filling rule, "
              f"{int(excl.sum())} by aexclure ({int((excl & prev.eq(1)).sum())} prevalent)")

    save_csv(flow, out_dir, "cohort_flow")
    save_csv(xt, out_dir, "cohort_aexclure_vs_prevalent")
    save_csv(chk, out_dir, "cohort_checks")
    return {"flow": flow, "aexclure_vs_prevalent": xt, "checks": chk, "pd_source": pd_src}
