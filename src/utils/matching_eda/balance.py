"""
Covariate balance and age-at-observation balance, before vs after matching.

Views
-----
pre        cases (subjects that are the case of a set) vs every other subject of the
           matched + unmatched pool (potential controls), one row per subject.
post       cases vs matched controls, controls weighted 1/k within their set.
post_unw   same, unweighted (each control row counts once): shows how much the
           variable matching ratio changes the picture.

SMD denominator: pooled SD (or binary SD for a category level) of the PRE view on the
whole pool, so that before/after values differ only through the means.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config as C
from .stats import wmean, smd, pooled_sd, binary_sd
from .plotting import save, save_csv, grouped_bxp, ecdf, legend_below


def reweight_controls(df):
    """Recompute control weights as 1/(controls of the set present in df)."""
    df = df.copy()
    k = df[df[C.CASE] == 0].groupby(C.SET)[C.UID].transform("count")
    df["weight"] = 1.0
    df.loc[k.index, "weight"] = 1.0 / k
    return df


def _views(tables, split="all"):
    pool, m = tables["pool"], tables["matched"]
    if split != "all":
        pool = pool[pool[C.SPLIT] == split]
        m = m[m[C.SPLIT] == split]
    pre1, pre0 = pool[pool["is_case"] == 1], pool[pool["is_case"] == 0]
    post1, post0 = m[m[C.CASE] == 1], m[m[C.CASE] == 0]
    return {
        "pre": (pre1, np.ones(len(pre1)), pre0, np.ones(len(pre0))),
        "post": (post1, post1["weight"].values, post0, post0["weight"].values),
        "post_unw": (post1, np.ones(len(post1)), post0, np.ones(len(post0))),
    }


def _col(df, c):
    return pd.to_numeric(df[c], errors="coerce").values if c in df.columns else np.full(len(df), np.nan)


def _levels(tables, var):
    vals = pd.concat([tables["pool"].get(var, pd.Series(dtype=float)),
                      tables["matched"].get(var, pd.Series(dtype=float))])
    lv = sorted(pd.to_numeric(vals, errors="coerce").dropna().unique())
    return lv + (["missing"] if vals.isna().any() else [])


def _indicator(df, var, level):
    x = pd.to_numeric(df[var], errors="coerce") if var in df.columns else pd.Series(np.nan, index=df.index)
    if level == "missing":
        return x.isna().astype(float).values
    return (x == level).astype(float).values


def variable_lists(tables):
    """Covariates present in the training file (a variable absent there cannot be compared after
    matching). Variables missing from the unmatched file are compared before matching on the
    subjects where they are available (see the data notes)."""
    m = tables["matched"]
    cat = [v for v in C.CATEGORICAL_COVARIATES if v in m.columns and m[v].notna().any()]
    cont = [v for v in C.CONTINUOUS_COVARIATES + [C.AGE_AT_INDEX] if v in m.columns and m[v].notna().any()]
    return cat, cont


def balance_table(tables, variables_cont=None, variables_cat=None):
    cat, cont = variable_lists(tables)
    cont = variables_cont if variables_cont is not None else cont
    cat = variables_cat if variables_cat is not None else cat
    # denominators from the full pre-matching pool
    p1, _, p0, _ = _views(tables)["pre"]
    den = {}
    for v in cont:
        den[(v, "")] = pooled_sd(_col(p1, v), None, _col(p0, v), None)
        if not np.isfinite(den[(v, "")]):          # e.g. age at index: only defined after matching
            m = tables["matched"]
            den[(v, "")] = pooled_sd(_col(m[m[C.CASE] == 1], v), None, _col(m[m[C.CASE] == 0], v), None)
    levels = {v: _levels(tables, v) for v in cat}
    for v in cat:
        for lv in levels[v]:
            den[(v, lv)] = binary_sd(np.mean(_indicator(p1, v, lv)), np.mean(_indicator(p0, v, lv)))

    rows = []
    for split in C.SPLITS:
        for view, (d1, w1, d0, w0) in _views(tables, split).items():
            for v in cont:
                x1, x0 = _col(d1, v), _col(d0, v)
                rows.append(dict(view=view, split=split, variable=v, level="", type="continuous",
                                 n_case=int(np.isfinite(x1).sum()), n_control=int(np.isfinite(x0).sum()),
                                 value_case=wmean(x1, w1), value_control=wmean(x0, w0),
                                 smd=smd(x1, w1, x0, w0, den[(v, "")])))
            for v in cat:
                for lv in levels[v]:
                    i1, i0 = _indicator(d1, v, lv), _indicator(d0, v, lv)
                    rows.append(dict(view=view, split=split, variable=v, level=lv, type="categorical",
                                     n_case=len(d1), n_control=len(d0),
                                     value_case=wmean(i1, w1), value_control=wmean(i0, w0),
                                     smd=smd(i1, w1, i0, w0, den[(v, lv)])))
    t = pd.DataFrame(rows)
    t["abs_smd"] = t["smd"].abs()
    t["imbalanced"] = t["abs_smd"] > C.SMD_THRESHOLD
    return t


def _label(r):
    lv = r["level"]
    if lv == "":
        return r["variable"]
    if isinstance(lv, float) and lv.is_integer():
        lv = int(lv)
    return f"{r['variable']} = {lv}"


def love_plot(t, out_dir):
    splits = [s for s in C.SPLITS if s in t["split"].unique()]
    a = t[t["split"] == "all"].copy()
    a["label"] = a.apply(_label, axis=1)
    order = (a[a["view"] == "pre"].set_index("label")["abs_smd"].fillna(0).sort_values().index.tolist())
    fig, axes = plt.subplots(1, len(splits), figsize=(3.2 * len(splits) + 1.5, 0.22 * len(order) + 1.6),
                             sharey=True)
    axes = np.atleast_1d(axes)
    y = {lab: i for i, lab in enumerate(order)}
    for ax, s in zip(axes, splits):
        d = t[t["split"] == s].copy()
        d["label"] = d.apply(_label, axis=1)
        for view, key, marker, label in [("pre", "pool_control", "o", "Before matching"),
                                         ("post", "control", "D", "After matching (set-weighted)")]:
            dv = d[d["view"] == view]
            ax.scatter(dv["abs_smd"], dv["label"].map(y), s=26, marker=marker, color=C.COLORS[key],
                       edgecolor="white", linewidth=0.8, label=label, zorder=3)
        ax.axvline(C.SMD_THRESHOLD, color=C.MUTED, ls=":", lw=1)
        ax.set_title(f"split = {s}")
        ax.set_xlabel("|standardized mean difference|")
        ax.set_xlim(left=0)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order, fontsize=7.5)
    axes[0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle("Covariate balance: cases vs controls (dotted line: |SMD| = 0.1)", y=1.0)
    fig.tight_layout()
    return save(fig, out_dir, "balance_love_plot")


def distribution_plots(tables, out_dir):
    cat, cont = variable_lists(tables)
    pool, m = tables["pool"], tables["matched"]
    p1, p0 = pool[pool["is_case"] == 1], pool[pool["is_case"] == 0]
    m0 = m[m[C.CASE] == 0]
    figs = {}

    # categorical: grouped bars of level proportions
    n = len(cat)
    if n:
        ncol = min(3, n)
        nrow = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.9 * nrow), squeeze=False)
        for ax, v in zip(axes.ravel(), cat):
            lv = _levels(tables, v)
            groups = [("case", p1, None), ("pool_control", p0, None), ("control", m0, m0["weight"].values)]
            bw = 0.8 / 3
            for i, (key, d, w) in enumerate(groups):
                props = [wmean(_indicator(d, v, l), w) for l in lv]
                ax.bar(np.arange(len(lv)) - 0.4 + bw * (i + 0.5), props, width=bw - 0.03,
                       color=C.COLORS[key], label=key)
            ax.set_xticks(range(len(lv)))
            ax.set_xticklabels([str(int(l)) if isinstance(l, float) and l.is_integer() else str(l) for l in lv],
                               fontsize=7.5)
            ax.set_title(v)
            ax.set_ylabel("proportion")
            ax.grid(axis="x", visible=False)
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        h = [plt.Rectangle((0, 0), 1, 1, color=C.COLORS[k]) for k in ["case", "pool_control", "control"]]
        fig.legend(h, ["Cases", "Potential controls (before matching)", "Matched controls (set-weighted)"],
                   loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        figs["categorical"] = save(fig, out_dir, "balance_categorical_distributions")

    # continuous: weighted ECDFs
    n = len(cont)
    if n:
        ncol = min(3, n)
        nrow = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False)
        for ax, v in zip(axes.ravel(), cont):
            ecdf(ax, _col(p1, v) if v in pool.columns else _col(m[m[C.CASE] == 1], v), None, "case")
            if v in pool.columns:
                ecdf(ax, _col(p0, v), None, "pool_control")
            ecdf(ax, _col(m0, v), m0["weight"].values, "control")
            ax.set_title(v)
            ax.set_ylabel("cumulative proportion")
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        h, lab = axes.ravel()[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        figs["continuous"] = save(fig, out_dir, "balance_continuous_ecdf")
    return figs


# ----------------------------------------------------------------------------
# Age at each observation q
# ----------------------------------------------------------------------------
AGE_SCOPES = [("all", "All waves"),
              ("pre_dx", "Waves before the case's diagnosis"),
              ("post_dx", "Waves after the case's diagnosis")]


def _scope(obs, scope):
    """Rows of the observation table in a scope (pre_dx = wave before the case's diagnosis, own time
    axis if the questionnaire exists, else the set timeline)."""
    if scope == "pre_dx":
        return obs[obs["pre_dx"] == 1]
    if scope == "post_dx":
        return obs[obs["pre_dx"] == 0]
    return obs


def age_by_q(tables, out_dir):
    """Age at each questionnaire, cases vs controls, on all waves and separately on the waves before
    and after the case's diagnosis. 'Before matching' exists only for all waves: potential controls
    have no index date. SMD denominator = pre-matching pooled SD at that q, the same for every scope."""
    pool, obs = tables["pool"], tables["obs"]
    p1, p0 = pool[pool["is_case"] == 1], pool[pool["is_case"] == 0]
    rows, wrows = [], []
    for q in C.QS:
        a = f"age_q{q}"
        if a not in pool.columns:
            continue
        den = pooled_sd(_col(p1, a), None, _col(p0, a), None)
        for scope, _ in AGE_SCOPES:
            oq = _scope(obs[obs["q"] == q], scope)
            subsets = {"pre": (p1[a].values, None, p0[a].values, None)} if scope == "all" else {}
            for name, mask in [("post", np.ones(len(oq), bool)),
                               ("post_observed", oq["rempli"].values == 1),
                               ("post_grid", oq["grid_any"].values == 1),
                               ("post_usable", oq["usable_any"].values == 1)]:
                d = reweight_controls(oq[mask])
                c1, c0 = d[d[C.CASE] == 1], d[d[C.CASE] == 0]
                subsets[name] = (c1["age"].values, c1["weight"].values, c0["age"].values, c0["weight"].values)
            for name, (x1, w1, x0, w0) in subsets.items():
                rows.append(dict(scope=scope, q=q, view=name,
                                 n_case=int(np.isfinite(pd.to_numeric(x1, errors="coerce")).sum()),
                                 n_control=int(np.isfinite(pd.to_numeric(x0, errors="coerce")).sum()),
                                 mean_age_case=wmean(x1, w1), mean_age_control=wmean(x0, w0),
                                 diff=wmean(x1, w1) - wmean(x0, w0), smd=smd(x1, w1, x0, w0, den)))
            # within-set differences: case age - mean age of its controls, sets with both present
            for name, d in [("all", oq), ("both_observed", oq[oq["rempli"] == 1])]:
                c1 = d[d[C.CASE] == 1].groupby(C.SET)["age"].mean()
                c0 = d[d[C.CASE] == 0].groupby(C.SET)["age"].mean()
                diff = (c1 - c0).dropna()
                ad = diff.abs()
                has = len(diff) > 0
                wrows.append(dict(scope=scope, q=q, subset=name, n_sets=len(diff), mean_diff=diff.mean(),
                                  sd_diff=diff.std(), median_diff=diff.median(),
                                  p5=diff.quantile(0.05) if has else np.nan,
                                  p95=diff.quantile(0.95) if has else np.nan,
                                  max_abs=ad.max() if has else np.nan,
                                  share_abs_gt_1y=(ad > 1).mean() if has else np.nan,
                                  share_abs_gt_2y=(ad > 2).mean() if has else np.nan,
                                  diff_values=diff.values))
    t = pd.DataFrame(rows)
    w = pd.DataFrame(wrows)
    save_csv(t, out_dir, "age_by_q_balance")
    save_csv(w.drop(columns="diff_values"), out_dir, "age_by_q_within_set_difference")
    figs = {}

    # SMD by q, one panel per scope
    lines = [("pre", "pool_control", "-", "Before matching (all waves only)"),
             ("post", "control", "-", "After matching"),
             ("post_observed", "control", "--", "After matching, questionnaire filled"),
             ("post_usable", "control", ":", "After matching, usable image (any modality)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0), sharey=True)
    for ax, (scope, title) in zip(axes, AGE_SCOPES):
        ax.axhspan(-C.SMD_THRESHOLD, C.SMD_THRESHOLD, color=C.GRID, alpha=0.6, lw=0)
        ax.axhline(0, color=C.MUTED, lw=0.8)
        for view, key, ls, lab in lines:
            d = t[(t["scope"] == scope) & (t["view"] == view)]
            if len(d):
                ax.plot(d["q"], d["smd"], color=C.COLORS[key], ls=ls, marker="o", ms=4, label=lab)
        ax.set_xticks(C.QS)
        ax.set_xlabel("questionnaire q")
        ax.set_title(title)
    axes[0].set_ylabel("SMD of age (cases - controls)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Age at each questionnaire: standardized difference (band: |SMD| < 0.1)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    figs["smd"] = save(fig, out_dir, "age_by_q_smd")

    # distributions by q, one row per scope
    fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True)
    for ax, (scope, title) in zip(axes, AGE_SCOPES):
        o = _scope(obs, scope)
        cases = {q: (o.loc[(o["q"] == q) & (o[C.CASE] == 1), "age"].values, None) for q in C.QS}
        ctrl = {}
        for q in C.QS:
            d = reweight_controls(o[o["q"] == q])
            d = d[d[C.CASE] == 0]
            ctrl[q] = (d["age"].values, d["weight"].values)
        groups = [("case", cases)]
        if scope == "all":
            groups.append(("pool_control", {q: (p0[f"age_q{q}"].values, None) for q in C.QS
                                            if f"age_q{q}" in p0.columns}))
        groups.append(("control", ctrl))
        grouped_bxp(ax, C.QS, groups)
        ax.set_ylabel("age at questionnaire (years)")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", fontsize=8, ncol=3)
    axes[-1].set_xlabel("questionnaire q")
    fig.suptitle("Age at each questionnaire (boxes p25-p75, whiskers p5-p95)")
    fig.tight_layout()
    figs["box"] = save(fig, out_dir, "age_by_q_distribution")

    # within-set differences, one row per scope
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, sharey=True)
    for ax, (scope, title) in zip(axes, AGE_SCOPES):
        ws = w[w["scope"] == scope]
        ax.axhline(0, color=C.MUTED, lw=0.8)
        groups = [(("All matched rows", C.COLORS["control"]),
                   {r.q: (r.diff_values, None) for r in ws[ws["subset"] == "all"].itertuples()}),
                  (("Case and control both filled q", C.COLORS["case"]),
                   {r.q: (r.diff_values, None) for r in ws[ws["subset"] == "both_observed"].itertuples()})]
        grouped_bxp(ax, C.QS, groups)
        ax.set_ylabel("case age - mean control age (years)")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", fontsize=8, ncol=2)
    axes[-1].set_xlabel("questionnaire q")
    fig.suptitle("Within matched set age difference at each questionnaire")
    fig.tight_layout()
    figs["within"] = save(fig, out_dir, "age_by_q_within_set_difference")
    return {"table": t, "within": w.drop(columns="diff_values"), "figures": figs}


def time_before_dx_by_q(tables, out_dir):
    obs = tables["obs"]
    rows = []
    for q in C.QS:
        oq = obs[obs["q"] == q]
        for g, d in [("case", oq[oq[C.CASE] == 1]), ("control", oq[oq[C.CASE] == 0])]:
            x = d["tbd"].dropna()
            rows.append(dict(q=q, group=g, n=len(x), mean_years_before_dx=x.mean(), median=x.median(),
                             p5=x.quantile(0.05) if len(x) else np.nan,
                             p95=x.quantile(0.95) if len(x) else np.nan,
                             share_pre_dx=(x > 0).mean() if len(x) else np.nan))
    t = pd.DataFrame(rows)
    save_csv(t, out_dir, "time_before_dx_by_q")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.axhline(0, color=C.MUTED, lw=0.8)
    groups = [("case", {q: (obs.loc[(obs.q == q) & (obs[C.CASE] == 1), "tbd"].values, None) for q in C.QS}),
              ("control", {q: (obs.loc[(obs.q == q) & (obs[C.CASE] == 0), "tbd"].values,
                               obs.loc[(obs.q == q) & (obs[C.CASE] == 0), "weight"].values) for q in C.QS})]
    grouped_bxp(ax, C.QS, groups)
    ax.set_xlabel("questionnaire q")
    ax.set_ylabel("years before the case's diagnosis")
    ax.set_title("Timing of each questionnaire relative to the case's diagnosis (> 0 = before diagnosis)")
    ax.grid(axis="x", visible=False)
    legend_below(ax, ncol=2)
    return {"table": t, "figures": {"tbd": save(fig, out_dir, "time_before_dx_by_q")}}


def run(tables, out_dir):
    t = balance_table(tables)
    save_csv(t, out_dir, "balance_covariates_all_views")
    wide = (t[t["split"] == "all"].pivot_table(index=["variable", "level"], columns="view",
                                                values=["value_case", "value_control", "smd"],
                                                aggfunc="first"))
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    keep = ["variable", "level", "value_case_pre", "value_control_pre", "value_case_post", "value_control_post",
            "smd_pre", "smd_post", "smd_post_unw"]
    wide = wide[[c for c in keep if c in wide.columns]]
    save_csv(wide, out_dir, "balance_covariates_summary")
    figs = {"love": love_plot(t, out_dir)}
    figs.update(distribution_plots(tables, out_dir))
    age = age_by_q(tables, out_dir)
    tbd = time_before_dx_by_q(tables, out_dir)
    return {"table": t, "summary": wide, "figures": figs, "age": age, "tbd": tbd}
