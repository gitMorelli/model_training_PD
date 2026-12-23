import numpy as np
from .helpers import _population_curve, _slot_weights, significant_intervals, _interval_label, _adj_col
import pandas as pd

def _draw_difference(ax, cv, title, baseline_time=None):
    """Difference curve with simultaneous and pointwise bands, significant intervals shaded,
    and the onset (first time the simultaneous band excludes 0) marked - as in _plot_comparison."""
    ax.fill_between(cv["time"], cv["sim_lo"], cv["sim_hi"], alpha=0.25, color="grey",
                    label="simultaneous 95%")
    ax.fill_between(cv["time"], cv["pw_lo"], cv["pw_hi"], alpha=0.35, color="tab:green",
                    label="pointwise 95%")
    ax.plot(cv["time"], cv["delta"], color="k", lw=2)
    ax.axhline(0, color="k", ls=":")
    intervals = significant_intervals(cv)
    for a, b in intervals:
        ax.axvspan(a, b, color="tab:red", alpha=0.08)
    if intervals:
        onset = intervals[0][0]
        ax.plot(onset, np.interp(onset, cv["time"], cv["delta"]), "o", color="tab:red", ms=8,
                mec="white", mew=2, zorder=6)
    ax.text(0.98, 0.97, f"onset: {intervals[0][0]:.1f}" if intervals else "no onset",
            transform=ax.transAxes, va="top", ha="right", fontsize=9)
    if baseline_time is not None:
        ax.axvline(baseline_time, color="k", lw=1, ls="--")
    ax.set(title=title, xlabel="time", ylabel="Δ(t)")
    ax.legend(loc="upper left")

def collect_plot_data(df, full, curve, groups, model_split=False, by_value=None, growth=None,
                      baseline_time=None, changepoint=None, n_bins=15):
    """Everything the figures of run_analysis show, as plain tables: no model is needed to draw them.

    curve:       the gap itself (no baseline); sets the time grid
    growth:      optional Δ(t) − Δ(baseline_time)
    by_value:    optional {value: curve} from curves_by_value (gap at fixed n_quest)
    changepoint: dict(tau, ci, profile, by_class)"""
    col = _adj_col(model_split)
    tgrid = curve["time"].values
    bins = np.quantile(df["time"], np.linspace(0, 1, n_bins + 1))
    trajectories, binned = [], []
    for g in groups:
        trajectories.append(pd.DataFrame({"group": g, "time": tgrid,
                                          "y": _population_curve(full, df, tgrid, g, model_split)}))
        sub = df[df["group"] == g]
        b = sub.groupby(pd.cut(sub["time"], bins, include_lowest=True), observed=True)
        binned.append(pd.DataFrame({"group": g, "time": b["time"].mean().values, "y": b["y"].mean().values,
                                    "n": b.size().values}))
    return {"groups": list(groups), "adjustment_column": col, "baseline_time": baseline_time,
            "observations": df[["subject", "group", "time", "y"]].reset_index(drop=True),
            "trajectories": pd.concat(trajectories, ignore_index=True),
            "binned_means": pd.concat(binned, ignore_index=True),
            "gap": curve, "growth": growth, "by_value": by_value,
            "adjustment_mix": _mix_data(df, tgrid, col) if col else None,
            "changepoint": changepoint}


def _draw_trajectories(ax, data):
    colors = dict(zip(data["groups"], ["tab:blue", "tab:orange"]))
    for g in data["groups"]:
        obs, curve, b = (data[k][data[k]["group"] == g] for k in ("observations", "trajectories", "binned_means"))
        for _, s in obs.groupby("subject"):
            ax.plot(s["time"], s["y"], color=colors[g], alpha=0.12, lw=0.8)
        ax.plot(curve["time"], curve["y"], color=colors[g], lw=3, label=g)
        ax.plot(b["time"], b["y"], "o", color=colors[g], mec="k", ms=5, zorder=5)   # a visual fit check
    col = data["adjustment_column"]
    subtitle = f"\n(averaged over {col}, weighted by P({col} | t))" if col else ""
    ax.set(title="Population trajectories" + subtitle, xlabel="time", ylabel="y")
    ax.legend(title="class")


def _panels(data):
    """{name: function that draws the panel on an axis}, in the order of the combined figure."""
    groups, col, t0 = data["groups"], data["adjustment_column"], data["baseline_time"]
    panels = {"trajectories": lambda ax: _draw_trajectories(ax, data),
              "gap": lambda ax: _draw_difference(ax, data["gap"], f"Gap {groups[1]} − {groups[0]}")}
    if data["growth"] is not None:
        panels["gap_growth"] = lambda ax: _draw_difference(
            ax, data["growth"], f"Growth of the gap since baseline t = {t0:.1f}\n(dashed line = baseline)",
            baseline_time=t0)
    if data["by_value"]:
        panels[f"gap_at_fixed_{col}"] = lambda ax: plot_curves_by_value(ax, data["by_value"], col)
    if col:
        panels["adjustment_mix"] = lambda ax: _draw_mix(ax, data["adjustment_mix"], col, cases=True)
    return panels


def plot_results(data, path="results.png"):
    """Trajectories, gap and adjustment panels side by side. data: see collect_plot_data."""
    import matplotlib.pyplot as plt
    panels = _panels(data)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.5))
    for ax, draw in zip(axes, panels.values()):
        draw(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_panels(data, folder):
    """One image per panel of plot_results and plot_changepoints."""
    import os
    import matplotlib.pyplot as plt
    os.makedirs(folder, exist_ok=True)
    panels = _panels(data)
    if data["changepoint"]:
        panels["changepoint_profile"] = lambda ax: _draw_tau_profile(ax, data["changepoint"])
        if data["changepoint"]["by_class"]:
            panels["changepoint_bend"] = lambda ax: _draw_bend(ax, data["changepoint"])
    paths = []
    for name, draw in panels.items():
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        draw(ax)
        paths.append(os.path.join(folder, f"{name}.png"))
        fig.savefig(paths[-1], dpi=150, bbox_inches="tight")
        plt.close(fig)
    return paths


def _mix_data(df, tgrid, col, bw=None):
    """P(col | t) as a table: time, value, pooled (all subjects), cases (cases only)."""
    vals, W = _slot_weights(df, tgrid, bw=bw, col=col)
    cases = sorted(df["group"].unique())[1]
    _, Wc = _slot_weights(df[df["group"] == cases], tgrid, bw=bw, slots=vals, col=col)
    return pd.DataFrame({"time": np.tile(tgrid, len(vals)), "value": np.repeat(vals, len(tgrid)),
                         "pooled": W.T.ravel(), "cases": Wc.T.ravel()})


def _draw_mix(ax, mix, col, cases=False):
    """Stacked area of P(col | t): shows which slots / numbers of questionnaires the marginal
    curve averages over. cases=True draws the case mix as lines on top of the pooled areas."""
    vals = list(mix["value"].unique())
    tgrid = mix.loc[mix["value"] == vals[0], "time"].values
    ax.stackplot(tgrid, mix["pooled"].values.reshape(len(vals), -1), labels=[str(k) for k in vals], alpha=0.8)
    if cases:
        for c in np.cumsum(mix["cases"].values.reshape(len(vals), -1), axis=0)[:-1]:
            ax.plot(tgrid, c, color="k", lw=0.8, ls="--")
    ax.set(xlim=(tgrid.min(), tgrid.max()), ylim=(0, 1), xlabel="time", ylabel=f"P({col} | t)",
           title=f"Mix of {col} used for averaging" + ("\n(dashed: cases only)" if cases else ""))
    ax.legend(title=col, fontsize=7, ncol=2, frameon=False, loc="center left",
              bbox_to_anchor=(1.0, 0.5))


def plot_adjustment_mix(ax, df, tgrid, col="split", bw=None, by_group=False):
    _draw_mix(ax, _mix_data(df, tgrid, col, bw), col, cases=by_group)


def plot_slot_mix(ax, df, tgrid, bw=None, by_group=False):
    return plot_adjustment_mix(ax, df, tgrid, "split", bw, by_group)


def plot_curves_by_value(ax, curves, col="n_quest", cmap="viridis"):
    """Gap at fixed values of the adjustment column. Thin line = estimate, thick = simultaneous
    band excludes 0, dashed = simultaneous band. Each curve only spans times where that value
    is observed."""
    import matplotlib.pyplot as plt
    colors = plt.get_cmap(cmap)(np.linspace(0.1, 0.85, max(len(curves), 1)))
    for (v, cv), c in zip(curves.items(), colors):
        ax.plot(cv["time"], cv["delta"], color=c, lw=1.2, label=f"{col} = {v}")
        ax.plot(cv["time"], cv["delta"].where(cv["significant"]), color=c, lw=3.5)
        ax.plot(cv["time"], cv["sim_lo"], color=c, lw=0.7, ls="--")
        ax.plot(cv["time"], cv["sim_hi"], color=c, lw=0.7, ls="--")
    ax.axhline(0, color="k", ls=":", lw=1)
    ax.set(xlabel="time", ylabel="Δ(t)",
           title=f"Gap at fixed {col}\n(thick: simultaneous band excludes 0)")
    ax.legend(fontsize=8, frameon=False)

_CLASS_COLORS = ["#2a78d6", "#eb6834"]           # same class colours as the other plots
_INK, _MUTED = "#0b0b0b", "#52514e"


def _style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def _draw_tau_profile(ax, cp, level=0.95):
    """Profile log-likelihood of tau, each curve relative to its own maximum, so they share one scale:
         - both classes (black): when cases leave the shared (control) trajectory
         - each class on its own (by_class): when that class leaves its own earlier trend
       Dashed line = approximate 95% cut-off; dotted verticals = each tau estimate;
       grey band = CI of the two-group tau."""
    from scipy import stats
    profile, tau, ci = cp["profile"], cp["tau"], cp["ci"]
    ax.axvspan(ci[0], ci[1], color=_MUTED, alpha=0.10, lw=0)
    ax.plot(profile["tau"], profile["llf"] - profile["llf"].max(), "o-", ms=3, lw=2, color=_INK,
            label=f"both classes: τ = {tau:.1f} [{ci[0]:.1f}, {ci[1]:.1f}]")
    ax.axvline(tau, color=_INK, lw=1, ls=":")
    for (g, r), c in zip((cp["by_class"] or {}).items(), _CLASS_COLORS):
        pr = r["profile"]
        ax.plot(pr["tau"], pr["llf"] - pr["llf"].max(), "o-", ms=3, lw=1.5, color=c,
                label=f"class {g} alone: τ = {r['tau']:.1f} [{r['ci'][0]:.1f}, {r['ci'][1]:.1f}]")
        ax.axvline(r["tau"], color=c, lw=1, ls=":")
    ax.axhline(-stats.chi2.ppf(level, 1) / 2, color=_MUTED, lw=1, ls="--")
    ax.text(0.02, 0.04, f"dashed: approx. {level:.0%} cut-off", transform=ax.transAxes,
            fontsize=8, color=_MUTED)
    ax.set(xlabel="τ (time to diagnosis)", ylabel="log-likelihood − max",
           title="Change point: profile likelihood")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    _style(ax)


def _draw_bend(ax, cp):
    """Size of the bend delta at each tau, per class."""
    for (g, r), c in zip(cp["by_class"].items(), _CLASS_COLORS):
        ax.plot(r["profile"]["tau"], r["profile"]["delta"], "o-", ms=3, color=c, label=f"class {g}")
    ax.axvline(cp["tau"], color=_INK, lw=1, ls=":", label="τ, both classes")
    ax.axhline(0, color=_MUTED, lw=1, ls=":")
    ax.set(xlabel="τ (time to diagnosis)", ylabel="bend δ at τ",
           title="Within-class bend (change in slope after τ)")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)


def plot_changepoints(cp, path="changepoints.png"):
    """Change-point results in one figure, separate from the trajectory/difference plots.
    cp: dict(tau, ci, profile, by_class). Left: _draw_tau_profile; right: _draw_bend.

    Reading it: a peaked case curve and a flat control curve = case-specific bend. Controls peaking
    near the cases' tau = a time effect shared by everyone, not a disease effect.
    """
    import matplotlib.pyplot as plt
    ncols = 2 if cp["by_class"] else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.6), squeeze=False)
    _draw_tau_profile(axes[0, 0], cp)
    if cp["by_class"]:
        _draw_bend(axes[0, 1], cp)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path

def _plot_comparison(df, fits, curves, groups, table, baseline_time, ref_split, path, n_bins=15):
    """One row per model; columns: trajectories | gap | growth of the gap since baseline."""
    import matplotlib.pyplot as plt
 
    class_colors = dict(zip(groups, ["#2a78d6", "#eb6834"]))
    muted, band_sim, band_pw, sig = "#52514e", "#b9b8b2", "#1baf7a", "#e34948"
    n = len(fits)
    fig, ax = plt.subplots(n, 3, figsize=(16, 3.0 * n + 0.8), sharex=True, sharey="col",
                           squeeze=False)
    bins = np.quantile(df["time"], np.linspace(0, 1, n_bins + 1))
 
    for r, (name, (res, adjust)) in enumerate(fits.items()):
        row = table.loc[name]
        # column 0: population trajectories + raw binned means
        tgrid = curves[name]["gap"]["time"].values
        for g in groups:
            col = class_colors[g]
            ax[r, 0].plot(tgrid, _population_curve(res, df, tgrid, g, adjust), color=col, lw=2,
                          label=f"class {g}")
            sub = df[df["group"] == g]
            b = sub.groupby(pd.cut(sub["time"], bins, include_lowest=True), observed=True)
            ax[r, 0].plot(b["time"].mean(), b["y"].mean(), "o", color=col, mfc="white",
                          ms=6, mew=1.5, ls="none", zorder=5)
        ax[r, 0].set_ylabel(f"{name}\n\ny (logit)", fontsize=10)
        ax[r, 0].text(0.02, 0.97, f"dAIC {row['dAIC']:.1f}   dBIC {row['dBIC']:.1f}\n"
                                  f"gap changes in time: p = {row['trend_p']:.2g}",
                      transform=ax[r, 0].transAxes, va="top", fontsize=8, color=muted)
 
        # columns 1-2: difference curves
        for c, (kind, onset_col) in enumerate([("gap", "onset_gap"), ("growth", "onset_growth")], 1):
            cv, a = curves[name][kind], ax[r, c]
            a.fill_between(cv["time"], cv["sim_lo"], cv["sim_hi"], color=band_sim, alpha=0.5, lw=0,
                           label="simultaneous 95%")
            a.fill_between(cv["time"], cv["pw_lo"], cv["pw_hi"], color=band_pw, alpha=0.25, lw=0,
                           label="pointwise 95%")
            a.plot(cv["time"], cv["delta"], color="#0b0b0b", lw=2)
            for lo_, hi_ in significant_intervals(cv):
                a.axvspan(lo_, hi_, color=sig, alpha=0.08, lw=0)
            onset = row[onset_col]
            if np.isfinite(onset):
                a.plot(onset, np.interp(onset, cv["time"], cv["delta"]), "o", color=sig, ms=8,
                       mec="white", mew=2, zorder=6)
            a.text(0.02, 0.97, f"onset: {onset:.1f}" if np.isfinite(onset) else "no onset",
                   transform=a.transAxes, va="top", fontsize=8, color=muted)
            a.axhline(0, color=muted, ls=":", lw=1)
            if kind == "growth":
                a.axvline(baseline_time, color=muted, lw=1, ls="--")
 
    ax[0, 0].set_title("Population trajectories\n(dots: raw binned means; adjusted models "
                       "averaged over slot / n_quest by P(value | t))", fontsize=10)
    ax[0, 1].set_title(f"Gap {groups[1]} − {groups[0]}\n(adjusted models: averaged over slot / "
                       f"n_quest by P(value | t))", fontsize=10)
    ax[0, 2].set_title(f"Growth of the gap since baseline t = {baseline_time:.1f}\n"
                       "(dashed line = baseline)", fontsize=10)
    for c in range(3):
        ax[-1, c].set_xlabel("time to diagnosis")
    ax[0, 0].legend(fontsize=8, frameon=False, loc="lower right")
    ax[0, 1].legend(fontsize=8, frameon=False, loc="lower right")
 
    for a in ax.flat:
        a.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(labelbottom=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path

def _plot_range(ev, fits, curves, groups, summary, train_intervals, labels, eval_interval,
                baseline_time, ref_split, model_split, path, n_bins=12):
    """One row per training interval; columns: trajectories | gap | growth, on the evaluation interval."""
    import matplotlib.pyplot as plt
 
    class_colors = dict(zip(groups, ["#2a78d6", "#eb6834"]))
    muted, band_sim, band_pw, sig, train_c = "#52514e", "#b9b8b2", "#1baf7a", "#e34948", "#6250d6"
    n = len(fits)
    fig, ax = plt.subplots(n, 3, figsize=(16, 3.0 * n + 0.8), sharex=True, sharey="col", squeeze=False)
    bins = np.quantile(ev["time"], np.linspace(0, 1, n_bins + 1))
    x_lo, x_hi = ev["time"].min(), ev["time"].max()
 
    for r, (lab, iv) in enumerate(zip(labels, train_intervals)):
        res, _, _ = fits[lab]
        row = summary.loc[lab]
        tgrid = curves[lab]["gap"]["time"].values
        for g in groups:
            col = class_colors[g]
            ax[r, 0].plot(tgrid, _population_curve(res, ev, tgrid, g, model_split), color=col, lw=2,
                          label=f"class {g}")
            sub = ev[ev["group"] == g]
            b = sub.groupby(pd.cut(sub["time"], bins, include_lowest=True), observed=True)
            ax[r, 0].plot(b["time"].mean(), b["y"].mean(), "o", color=col, mfc="white",
                          ms=6, mew=1.5, ls="none", zorder=5)
        ax[r, 0].set_ylabel(f"trained on {lab}\n\ny (logit)", fontsize=10)
        se = "" if np.isnan(row["se_d_ll"]) else f" ± {row['se_d_ll']:.1f}"
        ax[r, 0].text(0.02, 0.97, f"held-out d_ll {row['d_ll']:.1f}{se}   "
                                  f"best in {int(row['folds_best'])} folds\nrmse {row['rmse']:.3f}",
                      transform=ax[r, 0].transAxes, va="top", fontsize=8, color=muted)
 
        for c, (kind, onset_col) in enumerate([("gap", "onset_gap"), ("growth", "onset_growth")], 1):
            cv, a = curves[lab][kind], ax[r, c]
            a.fill_between(cv["time"], cv["sim_lo"], cv["sim_hi"], color=band_sim, alpha=0.5, lw=0,
                           label="simultaneous 95%")
            a.fill_between(cv["time"], cv["pw_lo"], cv["pw_hi"], color=band_pw, alpha=0.25, lw=0,
                           label="pointwise 95%")
            a.plot(cv["time"], cv["delta"], color="#0b0b0b", lw=2)
            for lo_, hi_ in significant_intervals(cv):
                a.axvspan(lo_, hi_, color=sig, alpha=0.08, lw=0)
            onset = row[onset_col]
            if np.isfinite(onset):
                a.plot(onset, np.interp(onset, cv["time"], cv["delta"]), "o", color=sig, ms=8,
                       mec="white", mew=2, zorder=6)
            a.text(0.98, 0.97, f"onset: {onset:.1f}" if np.isfinite(onset) else "no onset",
                   transform=a.transAxes, va="top", ha="right", fontsize=8, color=muted)
            a.axhline(0, color=muted, ls=":", lw=1)
            if kind == "growth":
                a.axvline(baseline_time, color=muted, lw=1, ls="--")
        # training interval, drawn as a bar under each panel
        lo, hi = iv
        for a in ax[r]:
            a.axvspan(x_lo if lo is None else max(lo, x_lo), x_hi if hi is None else min(hi, x_hi),
                      ymin=0, ymax=0.025, color=train_c, alpha=0.8, lw=0)
 
    col = _adj_col(model_split)
    ref_txt = f"\n(averaged over {col} by P({col} | t))" if col else ""
    ax[0, 0].set_title("Population trajectories\n(dots: raw binned means in the evaluation interval)",
                       fontsize=10)
    ax[0, 1].set_title(f"Gap {groups[1]} − {groups[0]}{ref_txt}", fontsize=10)
    ax[0, 2].set_title(f"Growth of the gap since t = {baseline_time:.1f}\n(dashed line = baseline)",
                       fontsize=10)
    for c in range(3):
        ax[-1, c].set_xlabel(f"time to diagnosis (evaluation interval {_interval_label(eval_interval)};"
                             f" purple bar = training interval)", fontsize=9)
    ax[0, 0].legend(fontsize=8, frameon=False, loc="lower right")
    ax[0, 1].legend(fontsize=8, frameon=False, loc="lower right")
    for a in ax.flat:
        a.set_xlim(x_lo, x_hi)
        a.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(labelbottom=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path