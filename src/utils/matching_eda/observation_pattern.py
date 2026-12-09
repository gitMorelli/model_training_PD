"""
Observation pattern: which questionnaires were filled (rempli), have a grid file (grid) and
a usable image with >0 chunks (avail), per q and modality, for cases vs matched controls.

Differences between cases and controls here are potential shortcuts: a model can learn
"how much / when / how long the subject wrote" instead of handwriting itself.
All case-control comparisons are within matched sets: controls weighted 1/k, CMH tests
stratified by set, paired differences = case - mean of its controls.
"""

import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import config as C
from .stats import wmean, smd, pooled_sd, cmh_test, within_set_diff, paired_summary
from .plotting import save, save_csv, ecdf, legend_below
from .pd_development import row_counts
from .balance import reweight_controls


def _measures(obs, modalities):
    ms = [("rempli", "any"), ("grid_any", "any"), ("usable_any", "any")]
    for m in modalities:
        ms += [(f"grid_{m}", m), (f"avail_{m}", m)]
    return [(c, mod) for c, mod in ms if c in obs.columns]


def funnel(tables):
    obs = tables["obs"]
    rows = []
    for scope, o in [("all", obs), ("pre_dx", obs[obs["pre_dx"] == 1])]:
        for q in C.QS:
            oq = reweight_controls(o[o["q"] == q])
            g1, g0 = oq[oq[C.CASE] == 1], oq[oq[C.CASE] == 0]
            for col, mod in _measures(obs, tables["modalities"]):
                r = dict(scope=scope, q=q, measure=col, modality=mod, n_case=len(g1), n_control=len(g0),
                         prop_case=wmean(g1[col], None), prop_control=wmean(g0[col], g0["weight"]))
                r["diff"] = r["prop_case"] - r["prop_control"]
                r.update(cmh_test(oq, C.SET, C.CASE, col))
                rows.append(r)
    return pd.DataFrame(rows)


def funnel_plot(f, modalities, out_dir):
    panels = ["any"] + list(modalities)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    ls_map = {"rempli": "-", "grid": "--", "usable": ":", "avail": ":"}
    d = f[f["scope"] == "pre_dx"]
    for ax, mod in zip(axes, panels):
        dm = d[d["modality"] == mod]
        for col in dm["measure"].unique():
            kind = col.split("_")[0]
            dc = dm[dm["measure"] == col]
            for grp, key in [("case", "case"), ("control", "control")]:
                ax.plot(dc["q"], dc[f"prop_{grp}"] * 100, color=C.COLORS[key], ls=ls_map.get(kind, "-"),
                        marker="o", ms=3)
        ax.set_title("all modalities" if mod == "any" else mod)
        ax.set_xticks(C.QS[::2])
        ax.set_xlabel("questionnaire q")
    axes[0].set_ylabel("% of matched rows (pre-diagnosis waves)")
    h = [Line2D([], [], color=C.COLORS["case"], lw=2, label="Cases"),
         Line2D([], [], color=C.COLORS["control"], lw=2, label="Matched controls (set-weighted)"),
         Line2D([], [], color=C.MUTED, ls="-", lw=1.5, label="filled (rempli)"),
         Line2D([], [], color=C.MUTED, ls="--", lw=1.5, label="grid file"),
         Line2D([], [], color=C.MUTED, ls=":", lw=1.5, label="usable image (>0 chunks)")]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Observation funnel per questionnaire, waves before the case's diagnosis")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save(fig, out_dir, "obs_funnel_by_q")


def count_comparison(tables):
    """Per-row counts (case vs set-weighted controls): SMD and within-set paired difference."""
    obs, m = tables["obs"], tables["matched"]
    rc = row_counts(obs, tables["modalities"])
    rc = rc.merge(m[[C.UID, C.SET, C.CASE, "weight", C.SPLIT]], on=C.UID, how="left")
    if "rempli_seulq12" in m.columns:
        rc = rc.merge(m[[C.UID, "rempli_seulq12"]], on=C.UID, how="left")
        rc["helped_q12"] = (rc["rempli_seulq12"] == 0).astype(float).where(rc["rempli_seulq12"].notna())
    cols = [c for c in rc.columns if c.startswith("n_") or c.startswith(("earliest_", "latest_"))
            or c in ("last_obs_q", "span_rempli_years", "helped_q12")]
    cols = [c for c in cols if c != "n_controls_in_set"]
    rows = []
    g1, g0 = rc[rc[C.CASE] == 1], rc[rc[C.CASE] == 0]
    for c in cols:
        r = dict(variable=c, mean_case=wmean(g1[c]), mean_control=wmean(g0[c], g0["weight"]),
                 smd=smd(g1[c].values, None, g0[c].values, g0["weight"].values,
                         pooled_sd(g1[c].values, None, g0[c].values, None)))
        r.update(paired_summary(within_set_diff(rc, c, C.SET, C.CASE)))
        if c == "helped_q12":
            r.update(cmh_test(rc, C.SET, C.CASE, c))
        rows.append(r)
    t = pd.DataFrame(rows)
    t["abs_smd"] = t["smd"].abs()
    return t, rc


def classify(p):
    if "1" not in p:
        return "never filled"
    if "0" not in p:
        return "complete"
    if re.fullmatch(r"1+0+", p):
        return "monotone dropout"
    if re.fullmatch(r"0+1+", p):
        return "late entry"
    if re.fullmatch(r"0+1+0+", p):
        return "late entry + dropout"
    return "intermittent"


def patterns(tables):
    obs = tables["obs"]
    o = obs.sort_values([C.UID, "q"])
    pr = o.groupby(C.UID)["rempli"].apply(lambda s: "".join(str(int(v)) for v in s)).rename("rempli_pattern")
    pu = o.groupby(C.UID)["usable_any"].apply(lambda s: "".join(str(int(v)) for v in s)).rename("usable_pattern")
    p = pd.concat([pr, pu], axis=1).reset_index()
    p = p.merge(tables["matched"][[C.UID, C.SET, C.CASE, "weight"]], on=C.UID, how="left")
    p["rempli_class"] = p["rempli_pattern"].map(classify)
    p["usable_class"] = p["usable_pattern"].map(classify)

    def _freq(col):
        rows = []
        for g, key in [(1, "case"), (0, "control")]:
            d = p[p[C.CASE] == g]
            w = d["weight"] if g == 0 else pd.Series(1.0, index=d.index)
            s = w.groupby(d[col]).sum() / w.sum()
            rows.append(s.rename(f"share_{key}"))
        t = pd.concat(rows, axis=1).fillna(0)
        t["diff"] = t["share_case"] - t["share_control"]
        return t.rename_axis(col).reset_index()

    cls = pd.concat([_freq("rempli_class").rename(columns={"rempli_class": "class"}).assign(measure="rempli"),
                     _freq("usable_class").rename(columns={"usable_class": "class"}).assign(measure="usable")])
    top = {}
    for col in ["rempli_pattern", "usable_pattern"]:
        t = _freq(col)
        t["max_share"] = t[["share_case", "share_control"]].max(axis=1)
        top[col] = t.sort_values("max_share", ascending=False).head(C.TOP_PATTERNS).drop(columns="max_share")
    return p, cls, top


def heatmap(tables, out_dir):
    obs = tables["obs"]
    state = np.select([obs["usable_any"] == 1, obs["grid_any"] == 1, obs["rempli"] == 1], [3, 2, 1], 0)
    o = obs.assign(state=state)
    mat = o.pivot(index=C.UID, columns="q", values="state")
    info = tables["matched"].set_index(C.UID)
    last_pre = o[o["set_dt"] < 0].groupby(C.UID)["q"].max().reindex(mat.index).fillna(0)
    key = mat.astype(int).astype(str).agg("".join, axis=1)
    rng = np.random.default_rng(C.SEED)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5))
    cmap = ListedColormap(C.SEQ_CMAP)
    for ax, (g, title) in zip(axes, [(1, "Cases"), (0, "Matched controls")]):
        ids = mat.index[info.loc[mat.index, C.CASE].values == g]
        if g == 0 and len(ids) > C.HEATMAP_MAX_ROWS:
            ids = pd.Index(rng.choice(ids, C.HEATMAP_MAX_ROWS, replace=False))
            title += f" (random {C.HEATMAP_MAX_ROWS})"
        order = pd.DataFrame({"lp": last_pre[ids].values, "k": key[ids].values}, index=ids) \
            .sort_values(["lp", "k"]).index
        ax.imshow(mat.loc[order].values, aspect="auto", interpolation="nearest", cmap=cmap, vmin=-0.5,
                  vmax=3.5, extent=(0.5, 13.5, len(order), 0))
        lp = last_pre[order].values
        ax.step(lp + 0.5, np.arange(len(order)) + 0.5, where="mid", color=C.INK, lw=1)
        ax.set_title(f"{title}, n = {len(order)}")
        ax.set_xticks(C.QS)
        ax.set_xlabel("questionnaire q")
        ax.set_yticks([])
        ax.grid(False)
    h = [Patch(color=c, label=l) for c, l in zip(C.SEQ_CMAP, ["not filled", "filled, no grid file",
                                                              "grid file, 0 chunks", "usable image"])]
    h.append(Line2D([], [], color=C.INK, lw=1, label="case's diagnosis (between waves)"))
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Observation state per subject and questionnaire (rows sorted by diagnosis position, pattern)")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return save(fig, out_dir, "obs_pattern_heatmap")


def chunks(tables, out_dir):
    if not tables["has_chunks"]:
        return None, None
    obs, mods = tables["obs"], tables["modalities"]
    rows = []
    fig, axes = plt.subplots(1, len(mods), figsize=(3.3 * len(mods), 3.2), squeeze=False)
    for ax, mod in zip(axes.ravel(), mods):
        c, a = f"num_chunks_{mod}", f"avail_{mod}"
        if c not in obs.columns:
            continue
        o = obs[(obs[a] == 1) & (obs["pre_dx"] == 1)]
        per = o.groupby(C.UID)[c].mean().rename("mean_chunks").reset_index()
        per = per.merge(tables["matched"][[C.UID, C.SET, C.CASE]], on=C.UID)
        per = reweight_controls(per)
        g1, g0 = per[per[C.CASE] == 1], per[per[C.CASE] == 0]
        r = dict(modality=mod, n_case=len(g1), n_control=len(g0), mean_case=wmean(g1["mean_chunks"]),
                 mean_control=wmean(g0["mean_chunks"], g0["weight"]),
                 smd=smd(g1["mean_chunks"].values, None, g0["mean_chunks"].values, g0["weight"].values))
        r.update(paired_summary(within_set_diff(per, "mean_chunks", C.SET, C.CASE)))
        rows.append(r)
        ecdf(ax, g1["mean_chunks"], None, "case")
        ecdf(ax, g0["mean_chunks"], g0["weight"], "control")
        ax.set_title(mod)
        ax.set_xlabel("mean chunks per usable pre-dx image")
    axes.ravel()[0].set_ylabel("cumulative proportion")
    h, lab = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Number of text chunks per image (pre-diagnosis, usable images)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return pd.DataFrame(rows), save(fig, out_dir, "obs_num_chunks_ecdf")


def class_plot(cls, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
    for ax, meas, title in [(axes[0], "rempli", "Filled questionnaires (rempli)"),
                            (axes[1], "usable", "Usable images (any modality)")]:
        d = cls[cls["measure"] == meas].sort_values("share_case")
        y = np.arange(len(d))
        ax.barh(y + 0.2, d["share_case"] * 100, height=0.38, color=C.COLORS["case"], label="Cases")
        ax.barh(y - 0.2, d["share_control"] * 100, height=0.38, color=C.COLORS["control"],
                label="Matched controls (set-weighted)")
        ax.set_yticks(y)
        ax.set_yticklabels(d["class"])
        ax.set_title(title)
        ax.set_xlabel("% of rows (all 13 waves)")
        ax.grid(axis="y", visible=False)
    legend_below(axes[0], ncol=2)
    fig.tight_layout()
    return save(fig, out_dir, "obs_pattern_classes")


def run(tables, out_dir):
    f = funnel(tables)
    save_csv(f, out_dir, "obs_funnel_by_q")
    cnt, rc = count_comparison(tables)
    save_csv(cnt, out_dir, "obs_counts_case_vs_control")
    p, cls, top = patterns(tables)
    save_csv(p, out_dir, "obs_patterns_per_row")
    save_csv(cls, out_dir, "obs_pattern_classes")
    for k, t in top.items():
        save_csv(t, out_dir, f"obs_top_{k}")
    figs = {"funnel": funnel_plot(f, tables["modalities"], out_dir), "heatmap": heatmap(tables, out_dir),
            "classes": class_plot(cls, out_dir)}
    ch, chf = chunks(tables, out_dir)
    if ch is not None:
        save_csv(ch, out_dir, "obs_num_chunks_case_vs_control")
        figs["chunks"] = chf
    return {"funnel": f, "counts": cnt, "classes": cls, "top": top, "chunks": ch, "figures": figs}
