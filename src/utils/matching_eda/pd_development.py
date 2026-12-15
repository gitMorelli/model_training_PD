"""
PD development statistics for the cases: age and timing of diagnosis, questionnaires and
usable images before diagnosis, prodromal coverage, and PD subjects used as controls.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config as C
from .stats import describe
from .plotting import save, save_csv, legend_below


def row_counts(obs, modalities):
    """Per unique_id: counts of filled / grid / usable waves before and after the case's diagnosis,
    and the time span (years before diagnosis) covered by filled and by usable waves."""
    o = obs.copy()
    pre = o["pre_dx"] == 1
    measures = {"rempli": "rempli", "grid": "grid_any", "usable": "usable_any"}
    measures.update({f"usable_{m}": f"avail_{m}" for m in modalities if f"avail_{m}" in o.columns})
    out = {}
    for name, col in measures.items():
        hit = o[col] == 1
        out[f"n_{name}_pre"] = (hit & pre).groupby(o[C.UID]).sum()
        out[f"n_{name}_post"] = (hit & ~pre).groupby(o[C.UID]).sum()
    out["n_dt_pre"] = (o["case_dt"] < 0).groupby(o[C.UID]).sum()
    for name, col in [("rempli", "rempli"), ("usable", "usable_any")]:
        t = o["tbd"].where((o[col] == 1) & pre)
        out[f"earliest_{name}_years_before_dx"] = t.groupby(o[C.UID]).max()
        out[f"latest_{name}_years_before_dx"] = t.groupby(o[C.UID]).min()
    r = pd.DataFrame(out)
    r["span_rempli_years"] = r["earliest_rempli_years_before_dx"] - r["latest_rempli_years_before_dx"]
    r["last_obs_q"] = o[o["rempli"] == 1].groupby(C.UID)["q"].max().reindex(r.index)
    # interval of the case's diagnosis on the set timeline
    set_pre = o[(o["set_dt"] < 0)].groupby(C.UID)["q"].max().reindex(r.index)
    r["last_wave_before_dx"] = set_pre
    return r.reset_index().rename(columns={"index": C.UID})


def _dx_interval(k):
    if pd.isna(k):
        return "before q1"
    k = int(k)
    return "after q13" if k >= 13 else f"q{k}-q{k + 1}"


def case_table(tables):
    m, obs = tables["matched"], tables["obs"]
    cases = m[m[C.CASE] == 1].copy()
    rc = row_counts(obs[obs[C.CASE] == 1], tables["modalities"])
    cases = cases.merge(rc, on=C.UID, how="left")
    cases["dx_interval"] = cases["last_wave_before_dx"].map(_dx_interval)
    cases["age_at_dx"] = cases[C.AGE_DX]
    cases["age_at_censoring"] = cases[C.AGE_CENSOR]
    cases["censoring_minus_dx_years"] = cases[C.FU_AFTER_INDEX]
    cases["dx_year"] = cases["birth_year"] + cases["age_at_dx"]
    return cases


def summaries(cases):
    num = ["age_at_dx", "age_at_censoring", "censoring_minus_dx_years", "dx_year", "n_dt_pre"] + \
          [c for c in cases.columns if c.startswith("n_") and (c.endswith("_pre") or c.endswith("_post"))
           and c != "n_dt_pre" and c != "n_controls_in_set"] + \
          ["earliest_rempli_years_before_dx", "latest_rempli_years_before_dx", "span_rempli_years",
           "earliest_usable_years_before_dx", "latest_usable_years_before_dx", "last_obs_q", "n_controls_in_set"]
    num = [c for c in dict.fromkeys(num) if c in cases.columns]
    rows = []
    for split in C.SPLITS:
        d = cases if split == "all" else cases[cases[C.SPLIT] == split]
        for c in num:
            x = pd.to_numeric(d[c], errors="coerce")
            r = dict(split=split, variable=c, **describe(x))
            r["share_zero"] = (x == 0).mean() if len(x) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def prodromal_coverage(tables, cases):
    obs = tables["obs"]
    o = obs[(obs[C.CASE] == 1) & (obs["pre_dx"] == 1)].copy()
    bins = C.TBD_BINS
    labels = [f"{a}-{b}y" if b < 100 else f"{a}+y" for a, b in zip(bins[:-1], bins[1:])]
    o["tbd_bin"] = pd.cut(o["tbd"], bins=bins, labels=labels, right=False)
    measures = [("filled (rempli)", "rempli"), ("grid file (any modality)", "grid_any"),
                ("usable image (any modality)", "usable_any")]
    measures += [(f"usable: {m}", f"avail_{m}") for m in tables["modalities"] if f"avail_{m}" in o.columns]
    n_cases = cases[C.UID].nunique()
    rows = []
    for lab, col in measures:
        hit = o[o[col] == 1]
        g = hit.groupby("tbd_bin", observed=False)
        for b, n_subj, n_obs in zip(labels, g[C.UID].nunique().reindex(labels).fillna(0),
                                    g.size().reindex(labels).fillna(0)):
            rows.append(dict(measure=lab, years_before_dx=b, n_cases_with_obs=int(n_subj),
                             share_cases=n_subj / n_cases if n_cases else np.nan, n_observations=int(n_obs)))
    return pd.DataFrame(rows), labels


def future_cases_as_controls(tables):
    m, pool = tables["matched"], tables["pool"]
    ctrl = m[(m[C.CASE] == 0) & (m[C.PD] == 1)].copy()
    own_dx = m[m[C.CASE] == 1].groupby(C.PID)[C.AGE_DX].first()
    # own age at diagnosis: from the set where the subject is the case, else its own censoring age
    ctrl["own_age_at_dx"] = ctrl[C.PID].map(own_dx).fillna(ctrl[C.AGE_CENSOR])
    ctrl["years_from_index_to_own_dx"] = ctrl["own_age_at_dx"] - ctrl[C.AGE_AT_INDEX]
    never_case = pool[(pool[C.PD] == 1) & (pool["is_case"] == 0)]
    s = {
        "control_rows_with_PD": len(ctrl),
        "distinct_subjects": ctrl[C.PID].nunique(),
        "share_of_control_rows": len(ctrl) / max((m[C.CASE] == 0).sum(), 1),
        "sets_with_a_future_case_control": ctrl[C.SET].nunique(),
        "of_which_also_a_case_elsewhere": ctrl.loc[ctrl[C.PID].isin(own_dx.index), C.PID].nunique(),
        "PD_subjects_never_used_as_case": len(never_case),
        "rows_where_own_dx_not_after_index": int((ctrl["years_from_index_to_own_dx"] <= 0).sum()),
    }
    s.update(describe(ctrl["years_from_index_to_own_dx"], prefix="years_to_own_dx_"))
    return ctrl, s


def plots(cases, cov, labels, fut, modalities, out_dir):
    figs = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2))
    specs = [("age_at_dx", "age at diagnosis (years)", 1.0),
             ("dx_year", "calendar year of diagnosis (approx.)", 1.0),
             ("n_rempli_pre", "questionnaires filled before diagnosis", None),
             ("n_usable_pre", "waves with a usable image before diagnosis", None)]
    for ax, (c, lab, bw) in zip(axes.ravel(), specs):
        x = pd.to_numeric(cases.get(c, pd.Series(dtype=float)), errors="coerce").dropna()
        if x.empty:
            ax.text(0.5, 0.5, "not available", ha="center", transform=ax.transAxes, color=C.MUTED)
            ax.set_title(lab)
            continue
        if bw is None:
            b = np.arange(-0.5, max(x.max(), 1) + 1.5, 1)
        else:
            b = np.arange(np.floor(x.min()), np.ceil(x.max()) + bw, bw)
        ax.hist(x, bins=b, color=C.COLORS["case"], edgecolor="white", linewidth=1)
        ax.axvline(x.median(), color=C.INK, ls="--", lw=1)
        ax.set_title(f"{lab}\nn = {len(x)}, mean = {x.mean():.1f}, median = {x.median():.1f}", fontsize=9)
        ax.set_ylabel("cases")
        ax.grid(axis="x", visible=False)
    fig.suptitle("PD cases: diagnosis and pre-diagnosis questionnaires (dashed: median)")
    fig.tight_layout()
    figs["hist"] = save(fig, out_dir, "pd_cases_histograms")

    # diagnosis interval
    order = ["before q1"] + [f"q{k}-q{k + 1}" for k in range(1, 13)] + ["after q13"]
    vc = cases["dx_interval"].value_counts().reindex(order).fillna(0)
    vc = vc[vc.cumsum() > 0]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(range(len(vc)), vc.values, color=C.COLORS["case"], width=0.7)
    ax.set_xticks(range(len(vc)))
    ax.set_xticklabels(vc.index, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("cases")
    ax.set_title("Questionnaire interval in which the diagnosis falls")
    ax.grid(axis="x", visible=False)
    figs["interval"] = save(fig, out_dir, "pd_cases_dx_interval")

    # prodromal coverage
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    main = ["filled (rempli)", "grid file (any modality)", "usable image (any modality)"]
    per_mod = [f"usable: {m}" for m in modalities]
    for ax, ms, title in [(axes[0], main, "Availability funnel"), (axes[1], per_mod, "Usable image by modality")]:
        ms = [m for m in ms if m in cov["measure"].unique()]
        bw = 0.8 / max(len(ms), 1)
        for i, mname in enumerate(ms):
            d = cov[cov["measure"] == mname].set_index("years_before_dx").reindex(labels)
            ax.bar(np.arange(len(labels)) - 0.4 + bw * (i + 0.5), d["share_cases"].values * 100,
                   width=bw - 0.02, color=C.CATEGORICAL[i], label=mname)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_xlabel("years before diagnosis")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        legend_below(ax, ncol=2)
    axes[0].set_ylabel("% of cases with >= 1 observation")
    fig.suptitle("Prodromal coverage: share of cases observed in each window before diagnosis")
    fig.tight_layout()
    figs["coverage"] = save(fig, out_dir, "pd_prodromal_coverage")

    x = fut["years_from_index_to_own_dx"].dropna()
    if len(x):
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.hist(x, bins=np.arange(np.floor(x.min()), np.ceil(x.max()) + 1, 1), color=C.COLORS["control"],
                edgecolor="white")
        ax.set_xlabel("years from the case's diagnosis to the control's own PD diagnosis")
        ax.set_ylabel("control rows")
        ax.set_title(f"Future PD cases used as controls (n = {len(x)} rows)")
        ax.grid(axis="x", visible=False)
        figs["future"] = save(fig, out_dir, "pd_future_cases_as_controls")
    return figs


def run(tables, out_dir):
    cases = case_table(tables)
    n_dup = cases[C.PID].duplicated().sum()
    if n_dup:
        tables["notes"].add(f"{n_dup} subjects are the case of more than one matched set", "warning")
    summ = summaries(cases)
    cov, labels = prodromal_coverage(tables, cases)
    fut, fut_s = future_cases_as_controls(tables)
    interval = cases["dx_interval"].value_counts().rename_axis("dx_interval").reset_index(name="n_cases")
    save_csv(cases.drop(columns=[c for c in cases.columns if c.startswith(("case_dt_", "set_dt_", "age_q"))]),
             out_dir, "pd_cases_per_subject")
    save_csv(summ, out_dir, "pd_cases_summary")
    save_csv(cov, out_dir, "pd_prodromal_coverage")
    save_csv(interval, out_dir, "pd_dx_interval")
    save_csv(pd.DataFrame([fut_s]).T.reset_index().rename(columns={"index": "statistic", 0: "value"}),
             out_dir, "pd_future_cases_as_controls_summary")
    save_csv(fut[[C.UID, C.PID, C.SET, C.SPLIT, C.AGE_DX, C.AGE_AT_INDEX, C.AGE_CENSOR, "own_age_at_dx",
                  "years_from_index_to_own_dx"]],
             out_dir, "pd_future_cases_as_controls_rows")
    figs = plots(cases, cov, labels, fut, tables["modalities"], out_dir)
    return {"cases": cases, "summary": summ, "coverage": cov, "future": fut_s, "interval": interval,
            "figures": figs}
