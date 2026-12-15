"""
Integrity and matching-quality checks: split leakage, subject reuse, matching ratio,
within-set agreement on the matching variables, and the filling-pattern rule
(strict: same rempli pattern before the case's diagnosis; at_least: control filled at
least the waves the case filled).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config as C
from .plotting import save, save_csv


def leakage(tables):
    m = tables["matched"]
    sp = m.groupby(C.PID)[C.SPLIT].agg(lambda s: ",".join(sorted(s.dropna().astype(str).unique())))
    multi = sp[sp.str.contains(",")]
    sets = m.groupby(C.SET).agg(n_rows=(C.UID, "size"), n_cases=(C.CASE, "sum"),
                                n_splits=(C.SPLIT, "nunique"))
    summary = {
        "subjects_in_training_file": m[C.PID].nunique(),
        "subjects_in_more_than_one_split": len(multi),
        "matched_sets": len(sets),
        "sets_not_exactly_one_case": int((sets["n_cases"] != 1).sum()),
        "sets_spanning_more_than_one_split": int((sets["n_splits"] > 1).sum()),
        "subjects_in_both_unmatched_and_training_files": tables.get("n_overlap_unmatched_training", 0),
    }
    rows = m[m[C.PID].isin(multi.index)][[C.UID, C.PID, C.SET, C.SPLIT, C.CASE, C.PD]]
    return summary, rows.sort_values([C.PID, C.SPLIT])


def reuse(tables):
    m = tables["matched"]
    ctrl = m[m[C.CASE] == 0]
    case_ids = set(m.loc[m[C.CASE] == 1, C.PID])
    per_ctrl = ctrl.groupby(C.PID).size()
    dist = per_ctrl.value_counts().sort_index().rename_axis("n_sets_as_control").reset_index(name="n_subjects")
    s = {
        "distinct_control_subjects": len(per_ctrl),
        "control_rows": len(ctrl),
        "mean_sets_per_control_subject": per_ctrl.mean(),
        "max_sets_per_control_subject": int(per_ctrl.max()) if len(per_ctrl) else 0,
        "cases_also_used_as_controls": len(case_ids & set(ctrl[C.PID])),
    }
    return s, dist


def ratio(tables):
    m = tables["matched"]
    ctrl = m[m[C.CASE] == 0]
    per_set = m.groupby(C.SET).agg(split=(C.SPLIT, "first"))
    per_set["n_controls"] = ctrl.groupby(C.SET).size().reindex(per_set.index).fillna(0).astype(int)
    per_set["n_at_least"] = ctrl.groupby(C.SET)[C.AT_LEAST].sum().reindex(per_set.index).fillna(0).astype(int)
    per_set["n_strict"] = per_set["n_controls"] - per_set["n_at_least"]
    rows = []
    for split in C.SPLITS:
        d = per_set if split == "all" else per_set[per_set["split"] == split]
        rows.append(dict(split=split, n_sets=len(d), mean_controls=d["n_controls"].mean(),
                         median_controls=d["n_controls"].median(), min_controls=d["n_controls"].min(),
                         max_controls=d["n_controls"].max(),
                         sets_with_0_controls=int((d["n_controls"] == 0).sum()),
                         sets_with_1_control=int((d["n_controls"] == 1).sum()),
                         share_at_least_controls=d["n_at_least"].sum() / max(d["n_controls"].sum(), 1),
                         sets_with_0_strict_controls=int((d["n_strict"] == 0).sum())))
    return pd.DataFrame(rows), per_set.reset_index()


def _same(a, b):
    out = np.where(a.isna() & b.isna(), "both missing",
                   np.where(a.isna() | b.isna(), "one missing", np.where(a == b, "same", "different")))
    return pd.Series(out, index=a.index)


def exactness(tables):
    m = tables["matched"]
    case = m[m[C.CASE] == 1].drop_duplicates(C.SET).set_index(C.SET)
    ctrl = m[m[C.CASE] == 0].copy()
    rows = pd.DataFrame({C.UID: ctrl[C.UID], C.SET: ctrl[C.SET], C.AT_LEAST: ctrl[C.AT_LEAST]})
    for v in ["etudegp", "profq2"] + C.AGREEMENT_INFO_VARIABLES:
        if v in m.columns:
            rows[f"{v}_agreement"] = _same(ctrl[v], ctrl[C.SET].map(case[v]))
    for v in ["relative_age", "follow_up_time", "birth_year", C.AGE_AT_INDEX, C.AGE_CENSOR, "age_q1"]:
        if v in m.columns:
            rows[f"delta_{v}"] = pd.to_numeric(ctrl[v], errors="coerce") - \
                pd.to_numeric(ctrl[C.SET].map(case[v]), errors="coerce")
    rows[C.FU_AFTER_INDEX] = pd.to_numeric(ctrl[C.FU_AFTER_INDEX], errors="coerce")
    if "delta_relative_age" in rows:
        rows["relative_age_within_tol"] = rows["delta_relative_age"].abs() <= C.RELATIVE_AGE_TOLERANCE + 1e-9

    # filling-pattern rule on the waves before the case's diagnosis (set timeline)
    obs = tables["obs"]
    pre = obs[obs["set_dt"] < 0][[C.UID, C.SET, C.CASE, "q", "rempli"]]
    cr = pre[pre[C.CASE] == 1][[C.SET, "q", "rempli"]].rename(columns={"rempli": "rempli_case"})
    cc = pre[pre[C.CASE] == 0].merge(cr, on=[C.SET, "q"], how="left")
    cc["eq"] = cc["rempli"] == cc["rempli_case"]
    cc["ge"] = cc["rempli"] >= cc["rempli_case"]
    g = cc.groupby(C.UID)
    pat = pd.DataFrame({"n_pre_waves": g.size(), "pattern_identical": g["eq"].all(),
                        "pattern_superset": g["ge"].all()})
    rows = rows.merge(pat, left_on=C.UID, right_index=True, how="left")

    summ = []
    for al in ["all", 0, 1]:
        d = rows if al == "all" else rows[rows[C.AT_LEAST] == al]
        r = {"at_least_warning": al, "control_rows": len(d)}
        for v in ["etudegp", "profq2"] + C.AGREEMENT_INFO_VARIABLES:
            c = f"{v}_agreement"
            if c in d:
                vc = d[c].value_counts(normalize=True)
                for k in ["same", "both missing", "one missing", "different"]:
                    r[f"{v}: {k}"] = vc.get(k, 0.0)
        if "relative_age_within_tol" in d:
            r["relative_age |delta| <= tol"] = d["relative_age_within_tol"].mean()
            r["relative_age max |delta|"] = d["delta_relative_age"].abs().max()
        for v in ["follow_up_time", "birth_year", C.AGE_AT_INDEX, C.AGE_CENSOR]:
            c = f"delta_{v}"
            if c in d:
                r[f"{v} mean |delta|"] = d[c].abs().mean()
                r[f"{v} p95 |delta|"] = d[c].abs().quantile(0.95)
        fu = d[C.FU_AFTER_INDEX]
        r["censored before the case's diagnosis"] = (fu < -1 / 365.25).mean() if fu.notna().any() else np.nan
        r["follow-up after the case's diagnosis, median (y)"] = fu.median()
        r["rempli pattern identical (pre-dx)"] = d["pattern_identical"].mean()
        r["rempli pattern superset (pre-dx)"] = d["pattern_superset"].mean()
        summ.append(r)
    s = pd.DataFrame(summ).set_index("at_least_warning").T.reset_index().rename(columns={"index": "check"})
    s.columns = [str(c) if c == "check" else f"at_least={c}" for c in s.columns]
    return s, rows


def ratio_plot(per_set, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    vc = per_set["n_controls"].value_counts().sort_index()
    axes[0].bar(vc.index, vc.values, color=C.COLORS["control"], width=0.7)
    axes[0].set_xlabel("controls in the matched set")
    axes[0].set_ylabel("matched sets")
    axes[0].set_title("Matching ratio")
    share = per_set["n_at_least"] / per_set["n_controls"].replace(0, np.nan)
    axes[1].hist(share.dropna(), bins=np.linspace(0, 1, 11), color=C.COLORS["control"], edgecolor="white")
    axes[1].set_xlabel("share of the set's controls selected with 'at least'")
    axes[1].set_ylabel("matched sets")
    axes[1].set_title("Relaxed (at least) controls per set")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, out_dir, "matching_ratio")


def run(tables, out_dir):
    leak_s, leak_rows = leakage(tables)
    reuse_s, reuse_dist = reuse(tables)
    ratio_t, per_set = ratio(tables)
    ex_s, ex_rows = exactness(tables)
    checks = pd.DataFrame([{"check": k, "value": v} for k, v in {**leak_s, **reuse_s}.items()])
    save_csv(checks, out_dir, "integrity_checks")
    save_csv(leak_rows, out_dir, "integrity_subjects_in_several_splits")
    save_csv(reuse_dist, out_dir, "integrity_control_reuse")
    save_csv(ratio_t, out_dir, "matching_ratio_summary")
    save_csv(per_set, out_dir, "matching_per_set")
    save_csv(ex_s, out_dir, "matching_exactness_summary")
    save_csv(ex_rows, out_dir, "matching_exactness_per_control")
    for k, v in leak_s.items():
        if k in ("subjects_in_more_than_one_split", "sets_not_exactly_one_case",
                 "sets_spanning_more_than_one_split", "subjects_in_both_unmatched_and_training_files") and v:
            tables["notes"].add(f"integrity: {k} = {v}", "warning")
    return {"checks": checks, "reuse": reuse_dist, "ratio": ratio_t, "exactness": ex_s,
            "figures": {"ratio": ratio_plot(per_set, out_dir)}}
