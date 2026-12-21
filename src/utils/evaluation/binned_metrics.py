"""Binned discrimination metrics with pointwise and simultaneous confidence bands.

Metrics per bin of the time axis:
    mean_0, mean_1   mean signal in class 0 / class 1
    difference       mean_1 - mean_0
    roc_auc          unmatched AUC (all case rows vs all control rows in the bin)
    matched_cindex   concordance restricted to case/control pairs of the SAME group
    lr_plus          sens / (1 - spec) at `threshold`
    lr_minus         (1 - sens) / spec at `threshold`

Uncertainty comes from a cluster bootstrap that resamples whole case-control
groups (all their rows, in every bin). This respects the matching and keeps
the between-bin correlation, which is what the simultaneous band needs.

    pointwise     estimate +/- z_{1-alpha/2} * SE_boot          (per bin)
    simultaneous  estimate +/- c * SE_boot, c = (1-alpha) quantile of
                  max over bins |boot - estimate| / SE_boot      (sup-t band)

The simultaneous band covers the whole curve of ONE metric with probability
1-alpha; it is not adjusted across metrics. LR+ / LR- are handled on the log
scale (bands are back-transformed, `se` is the SE of log LR).
"""
import os
import json
from statistics import NormalDist

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ALL_METRICS = ("mean_0", "mean_1", "difference", "roc_auc",
               "matched_cindex", "lr_plus", "lr_minus")
_LOG_METRICS = ("lr_plus", "lr_minus")          # CI built on log scale
_UNIT_METRICS = ("roc_auc", "matched_cindex")   # bands clipped to [0, 1]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def _auc_prep(score, y, g, b, n_bins):
    """Per bin: rows sorted by score plus tie-block boundaries (done once)."""
    prep = []
    for k in range(n_bins):
        idx = np.flatnonzero(b == k)
        if idx.size == 0 or y[idx].min() == y[idx].max():
            prep.append(None)
            continue
        idx = idx[np.argsort(score[idx], kind="mergesort")]
        s = score[idx]
        new = np.r_[True, s[1:] != s[:-1]]
        first = np.maximum.accumulate(np.where(new, np.arange(s.size), 0))
        end = np.r_[np.flatnonzero(new)[1:], s.size]          # block end (exclusive)
        last_excl = end[np.cumsum(new) - 1]
        prep.append((g[idx], y[idx].astype(float), first, last_excl))
    return prep


def _auc_weighted(M, prep, max_cells=2e7):
    """Weighted Mann-Whitney AUC per bin. M: (R, G) group multiplicities."""
    R = M.shape[0]
    out = np.full((R, len(prep)), np.nan)
    for k, p in enumerate(prep):
        if p is None:
            continue
        gk, yk, first, last_excl = p
        step = max(1, int(max_cells // gk.size))
        for r0 in range(0, R, step):
            W = M[r0:r0 + step][:, gk].astype(float)
            wpos, wneg = W * yk, W * (1 - yk)
            c = np.concatenate([np.zeros((W.shape[0], 1)), np.cumsum(wneg, axis=1)], axis=1)
            below, ties = c[:, first], c[:, last_excl] - c[:, first]
            num = (wpos * (below + 0.5 * ties)).sum(axis=1)
            out[r0:r0 + step, k] = _safe_div(num, wpos.sum(axis=1) * wneg.sum(axis=1))
    return out


def _all_metrics(M, A, prep, metrics, lr_continuity):
    """All requested metrics for each row of M (R, G). Returns {metric: (R, K)}.
    LR metrics are returned on the log scale."""
    T = {k: M @ v for k, v in A.items()}                      # (R, K) totals
    out = {}
    m0, m1 = _safe_div(T["sum0"], T["n0"]), _safe_div(T["sum1"], T["n1"])
    if "mean_0" in metrics:
        out["mean_0"] = m0
    if "mean_1" in metrics:
        out["mean_1"] = m1
    if "difference" in metrics:
        out["difference"] = m1 - m0
    if "roc_auc" in metrics:
        out["roc_auc"] = _auc_weighted(M, prep)
    if "matched_cindex" in metrics:
        out["matched_cindex"] = _safe_div(T["conc"], T["pairs"])
    if "lr_plus" in metrics or "lr_minus" in metrics:
        c = lr_continuity
        both = (T["n0"] > 0) & (T["n1"] > 0)
        sens = (T["tp"] + c) / (T["n1"] + 2 * c)
        fpr = (T["fp"] + c) / (T["n0"] + 2 * c)
        with np.errstate(divide="ignore", invalid="ignore"):
            lp = np.where(both, np.log(sens) - np.log(fpr), np.nan)
            lm = np.where(both, np.log1p(-sens) - np.log1p(-fpr), np.nan)
        lp[~np.isfinite(lp)] = np.nan
        lm[~np.isfinite(lm)] = np.nan
        if "lr_plus" in metrics:
            out["lr_plus"] = lp
        if "lr_minus" in metrics:
            out["lr_minus"] = lm
    return out


def _bands(est, boot, alpha):
    """Pointwise (normal, bootstrap SE) and sup-t simultaneous bands."""
    with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        se = np.nanstd(boot, axis=0, ddof=1)
    ok = np.isfinite(est) & np.isfinite(se)
    use = ok & (se > 0)
    z = NormalDist().inv_cdf(1 - alpha / 2)
    crit = np.nan
    if use.any():
        t = np.abs(boot[:, use] - est[use]) / se[use]
        t = t[~np.isnan(t).all(axis=1)]
        tmax = np.nanmax(t, axis=1)
        crit = max(float(np.quantile(tmax, 1 - alpha)), z)
    se = np.where(ok, se, np.nan)
    c = crit if np.isfinite(crit) else z
    return se, est - z * se, est + z * se, est - c * se, est + c * se, crit


# --------------------------------------------------------------------------
# compute
# --------------------------------------------------------------------------
def binned_metrics(df, n_steps=20, step_is_years=False,
                   signal_column="probability_1", label_column="true_label",
                   time_column="case_dt", group_column="group",
                   metrics=ALL_METRICS, threshold=0.5, min_count=1,
                   alpha=0.05, n_boot=2000, lr_continuity=0.5, seed=0,
                   verbose=True, bin_edges=None):
    """Per-bin metrics with pointwise and simultaneous (1-alpha) bands.

    Parameters
    ----------
    group_column : case-control set id. Groups are the bootstrap unit and
        define the pairs of `matched_cindex`. Pass None to treat every row as
        independent (matched_cindex is then dropped).
    threshold : signal >= threshold is a positive call (LR+ / LR-).
    min_count : a bin needs at least this many rows of each class involved in
        a metric, otherwise that metric is NaN there and the bin is left out
        of its simultaneous band.
    lr_continuity : added to the 2x2 cells (Haldane correction) so LRs stay
        finite when a cell is empty. Set 0 to disable.
    bin_edges : explicit, increasing bin edges (overrides n_steps / step_is_years).
        Rows outside [bin_edges[0], bin_edges[-1]] are dropped. For an integer
        axis such as n_quest use np.arange(0.5, n_max + 1.5): one bin per value.

    Returns
    -------
    Long DataFrame, one row per (metric, bin): estimate, se, ci_low/ci_high
    (pointwise), sim_low/sim_high (simultaneous), crit (sup-t multiplier),
    plus bin geometry and counts (n_0, n_1 rows per class; n_groups = groups
    with any row in the bin; n_groups_no_case = groups with control rows but
    no case row in the bin; n_matched_sets = groups with >= 1 case-control
    pair in the bin). `df.attrs` holds alpha, n_boot, threshold and
    `bin_counts` (the same counts for every bin, including empty ones).
    """
    metrics = tuple(metrics)
    unknown = set(metrics) - set(ALL_METRICS)
    if unknown:
        raise ValueError(f"unknown metrics: {sorted(unknown)}")
    if group_column is None:
        metrics = tuple(m for m in metrics if m != "matched_cindex")

    cols = [signal_column, time_column, label_column] + ([group_column] if group_column else [])
    d = df.dropna(subset=cols).copy()
    if d.empty:
        raise ValueError(f"no rows with {', '.join(cols)}")
    if not set(np.unique(d[label_column])) <= {0, 1}:
        raise ValueError(f"{label_column} must be 0/1")

    # ---- binning (same rule as plot_probability_trajectories) ----
    if bin_edges is not None:
        edges = np.asarray(bin_edges, dtype=float)
        if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
            raise ValueError("bin_edges must be 1-D, increasing, with at least 2 values")
        d = d[(d[time_column] >= edges[0]) & (d[time_column] <= edges[-1])]
        if d.empty:
            raise ValueError(f"no rows of {time_column} inside bin_edges")
        lo, hi, n_steps = edges[0], edges[-1], edges.size - 1
    else:
        lo, hi = d[time_column].min(), d[time_column].max()
        if step_is_years:
            n_steps = max(1, int(np.ceil((hi - lo) / n_steps)))
        edges = np.linspace(lo, hi, n_steps + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    b = np.clip(np.digitize(d[time_column], edges) - 1, 0, n_steps - 1)
    if verbose:
        print(f"{n_steps} bins, {(hi - lo) / n_steps:.2f} wide, from {lo:.2f} to {hi:.2f}")

    y = d[label_column].to_numpy().astype(int)
    s = d[signal_column].to_numpy().astype(float)
    g = pd.factorize(d[group_column])[0] if group_column else np.arange(len(d))
    G, K = int(g.max()) + 1, n_steps

    # ---- per (group, bin) sufficient statistics: everything but AUC is additive ----
    def acc(values):
        out = np.zeros((G, K))
        np.add.at(out, (g, b), values)
        return out

    pred = s >= threshold
    A = {"n0": acc(y == 0), "n1": acc(y == 1),
         "sum0": acc(s * (y == 0)), "sum1": acc(s * (y == 1)),
         "tp": acc(pred & (y == 1)), "fp": acc(pred & (y == 0)),
         "conc": np.zeros((G, K)), "pairs": np.zeros((G, K))}

    if "matched_cindex" in metrics:
        t = pd.DataFrame({"g": g, "b": b, "s": s, "y": y})
        pr = t[t.y == 1].merge(t[t.y == 0], on=["g", "b"], suffixes=("_1", "_0"))
        if len(pr):
            c = (pr.s_1 > pr.s_0) + 0.5 * (pr.s_1 == pr.s_0)
            np.add.at(A["conc"], (pr.g.to_numpy(), pr.b.to_numpy()), c.to_numpy())
            np.add.at(A["pairs"], (pr.g.to_numpy(), pr.b.to_numpy()), 1.0)

    prep = _auc_prep(s, y, g, b, K) if "roc_auc" in metrics else None

    # ---- point estimates ----
    est = {m: v[0] for m, v in
           _all_metrics(np.ones((1, G)), A, prep, metrics, lr_continuity).items()}
    n0, n1 = A["n0"].sum(0), A["n1"].sum(0)
    n_pairs = A["pairs"].sum(0)
    n_sets = (A["pairs"] > 0).sum(0)
    n_groups_bin = ((A["n0"] + A["n1"]) > 0).sum(0)     # groups with any row in the bin
    n_no_case = ((A["n0"] > 0) & (A["n1"] == 0)).sum(0)  # controls only, case elsewhere
    need = {"mean_0": n0 >= min_count, "mean_1": n1 >= min_count}
    both = (n0 >= min_count) & (n1 >= min_count)
    for m in metrics:
        est[m] = np.where(need.get(m, both), est[m], np.nan)

    # ---- cluster bootstrap over groups ----
    rng = np.random.default_rng(seed)
    boot = {m: np.empty((n_boot, K)) for m in metrics}
    step = max(1, int(2e7 // G))
    for r0 in range(0, n_boot, step):
        R = min(step, n_boot - r0)
        M = rng.multinomial(G, np.full(G, 1 / G), size=R).astype(np.float32)
        for m, v in _all_metrics(M, A, prep, metrics, lr_continuity).items():
            boot[m][r0:r0 + R] = v

    # ---- assemble ----
    rows = []
    for m in metrics:
        se, pl, ph, sl, sh, crit = _bands(est[m], boot[m], alpha)
        e = est[m]
        if m in _LOG_METRICS:
            e, pl, ph, sl, sh = (np.exp(a) for a in (e, pl, ph, sl, sh))
        if m in _UNIT_METRICS:
            pl, ph, sl, sh = (np.clip(a, 0, 1) for a in (pl, ph, sl, sh))
        rows.append(pd.DataFrame({
            "metric": m, "_bin": np.arange(K), "center": centers,
            "bin_low": edges[:-1], "bin_high": edges[1:],
            "n_0": n0.astype(int), "n_1": n1.astype(int),
            "n_groups": n_groups_bin.astype(int),
            "n_groups_no_case": n_no_case.astype(int),
            "n_matched_sets": n_sets.astype(int), "n_matched_pairs": n_pairs.astype(int),
            "estimate": e, "se": se, "ci_low": pl, "ci_high": ph,
            "sim_low": sl, "sim_high": sh, "crit": crit,
        }))
    res = pd.concat(rows, ignore_index=True)
    res = res[res["estimate"].notna()].reset_index(drop=True)
    res.attrs.update(alpha=alpha, n_boot=n_boot, threshold=threshold, n_groups=G,
                     n_steps=n_steps, bin_width=float((hi - lo) / n_steps),
                     signal_column=signal_column, time_column=time_column,
                     has_groups=group_column is not None,
                     # counts for EVERY bin (incl. bins whose metrics were all NaN
                     # and dropped above); plain lists so attrs stay comparable
                     bin_counts={"center": centers.tolist(),
                                 "bin_low": edges[:-1].tolist(),
                                 "bin_high": edges[1:].tolist(),
                                 "n_0": n0.astype(int).tolist(),
                                 "n_1": n1.astype(int).tolist(),
                                 "n_groups": n_groups_bin.astype(int).tolist(),
                                 "n_groups_no_case": n_no_case.astype(int).tolist(),
                                 "n_matched_sets": n_sets.astype(int).tolist()})
    return res


# --------------------------------------------------------------------------
# plot
# --------------------------------------------------------------------------
_PANELS = {  # panel -> (metrics drawn, y label, reference line, log y)
    "means":          (("mean_0", "mean_1"), "mean {signal}", None, False),
    "difference":     (("difference",), "Δ mean ({pos} − {neg})", 0.0, False),
    "roc_auc":        (("roc_auc",), "ROC AUC", 0.5, False),
    "matched_cindex": (("matched_cindex",), "matched C-index", 0.5, False),
    "lr_plus":        (("lr_plus",), "LR+ (threshold {thr:g})", 1.0, True),
    "lr_minus":       (("lr_minus",), "LR− (threshold {thr:g})", 1.0, True),
}
_COLORS = {"mean_0": "#3B8BD4", "mean_1": "#D85A30", "difference": "#5B4B8A",
           "roc_auc": "#2A8C6E", "matched_cindex": "#B8860B",
           "lr_plus": "#C0408A", "lr_minus": "#4A6FA5"}
_COUNT_PANELS = {  # panel -> y label (drawn from res.attrs["bin_counts"])
    "counts": "rows per bin",
    "groups": "groups per bin",
}
_GROUP_COLORS = {"n_groups": "#8C8C8C", "n_matched_sets": "#B8860B",
                 "n_groups_no_case": "#3B8BD4"}


def _bin_counts(res):
    """Per-bin counts for every bin; falls back to res rows if attrs are missing."""
    bc = res.attrs.get("bin_counts")
    if bc is not None:
        return pd.DataFrame(bc)
    cols = ["center", "bin_low", "bin_high", "n_0", "n_1", "n_groups", "n_groups_no_case",
            "n_matched_sets"]
    return (res.drop_duplicates("_bin")[[c for c in cols if c in res]]
            .sort_values("center").reset_index(drop=True))


def _draw_counts(ax, bc, class_names):
    """Side-by-side bars: rows of class 0 and class 1 in each bin."""
    w = (bc["bin_high"] - bc["bin_low"]).to_numpy()
    x = bc["center"].to_numpy()
    for j, (col, mkey) in enumerate((("n_0", "mean_0"), ("n_1", "mean_1"))):
        off = (j - 0.5) * 0.4 * w
        ax.bar(x + off, bc[col], width=0.4 * w, color=_COLORS[mkey], alpha=0.85,
               label=class_names[j], edgecolor="none")
    ax.set_ylim(0, 1.25 * max(1, bc[["n_0", "n_1"]].to_numpy().max()))
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")


def _draw_groups(ax, bc, has_groups):
    """Bars: groups with any row in the bin. Lines: groups with >= 1 matched
    pair, and groups with controls but no case row in the bin."""
    w = (bc["bin_high"] - bc["bin_low"]).to_numpy()
    x = bc["center"].to_numpy()
    ax.bar(x, bc["n_groups"], width=0.8 * w, color=_GROUP_COLORS["n_groups"],
           alpha=0.6, edgecolor="none", label="groups with any row")
    if has_groups and "n_matched_sets" in bc:
        ax.plot(x, bc["n_matched_sets"], "o-", color=_GROUP_COLORS["n_matched_sets"],
                ms=3.5, lw=1.4, label="groups with a case–control pair")
    if has_groups and "n_groups_no_case" in bc:
        ax.plot(x, bc["n_groups_no_case"], "s--", color=_GROUP_COLORS["n_groups_no_case"],
                ms=3.5, lw=1.4, label="groups without the case (controls only)")
    ax.set_ylim(0, 1.4 * max(1, bc["n_groups"].max()))
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")


def plot_binned_metrics(res, class_names=("negative", "positive"), ncols=2,
                        panels=None, show_pointwise=True, show_simultaneous=True,
                        show_counts=True, show_groups=True, xlabel=None,
                        panel_size=(5.0, 3.0), title=None, save_path=None, save_name=None,
                        data_path=None):
    """Plot the output of `binned_metrics`, one panel per metric family.

    data_path : if given, `res` (estimates, bands, bin counts and settings) is saved
        there as .npz with save_binned_metrics, so the figure can be redrawn later
        (plot_binned_metrics(load_binned_metrics(data_path))) or superimposed on
        other runs (plot_binned_metrics_overlay).

    Pointwise bands are drawn as a filled area, simultaneous bands as dashed
    lines. Two extra panels (bottom row) show the support of each bin:
        counts  rows of each class per bin (side-by-side bars)
        groups  groups present in the bin (bars) and groups that contribute
                at least one case-control pair (solid line) and groups
                with controls but no case in the bin (dashed line)
    Set show_counts / show_groups to False to hide them, or pass `panels`
    explicitly (names from _PANELS plus "counts" / "groups").
    """
    if data_path is not None:
        save_binned_metrics(res, data_path)
    a = res.attrs
    signal = a.get("signal_column", "signal")
    thr = a.get("threshold", 0.5)
    alpha = a.get("alpha", 0.05)
    has_groups = a.get("has_groups", True)
    present = set(res["metric"])

    if panels is None:
        panels = [p for p, (ms, *_) in _PANELS.items() if any(m in present for m in ms)]
        if show_counts:
            panels.append("counts")
        if show_groups and has_groups:   # without groups every row is its own group
            panels.append("groups")
    panels = list(panels)
    unknown = set(panels) - set(_PANELS) - set(_COUNT_PANELS)
    if unknown:
        raise ValueError(f"unknown panels: {sorted(unknown)}")
    if not panels:
        raise ValueError("nothing to plot")

    ncols = max(1, min(ncols, len(panels)))
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, sharex=True, squeeze=False,
                             figsize=(panel_size[0] * ncols, panel_size[1] * nrows))
    axes = axes.ravel()
    bc = _bin_counts(res)
    lvl = f"{100 * (1 - alpha):g}%"

    for ax, p in zip(axes, panels):
        if p == "counts":
            _draw_counts(ax, bc, class_names)
            ax.set_ylabel(_COUNT_PANELS[p])
        elif p == "groups":
            _draw_groups(ax, bc, has_groups)
            ax.set_ylabel(_COUNT_PANELS[p])
        else:
            ms, ylab, ref, logy = _PANELS[p]
            for m in ms:
                d = res[res["metric"] == m].sort_values("center")
                if d.empty:
                    continue
                col = _COLORS[m]
                lab = {"mean_0": class_names[0], "mean_1": class_names[1]}.get(m, None)
                ax.plot(d["center"], d["estimate"], "o-", color=col, ms=3.5, lw=1.6, label=lab)
                if show_pointwise:
                    ax.fill_between(d["center"], d["ci_low"], d["ci_high"],
                                    color=col, alpha=0.2, lw=0)
                if show_simultaneous:
                    ax.plot(d["center"], d["sim_low"], "--", color=col, lw=0.9)
                    ax.plot(d["center"], d["sim_high"], "--", color=col, lw=0.9)
            if ref is not None:
                ax.axhline(ref, color="0.5", lw=0.8, ls=":")
            if logy:
                ax.set_yscale("log")
            if p == "means":
                ax.legend(frameon=False, fontsize=8)
            ax.set_ylabel(ylab.format(signal=signal, pos=class_names[1],
                                      neg=class_names[0], thr=thr))
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)

    for ax in axes[len(panels):]:
        ax.set_visible(False)
    # x labels on the lowest visible panel of each column
    for c in range(ncols):
        col_axes = [axes[r * ncols + c] for r in range(nrows) if r * ncols + c < len(panels)]
        if col_axes:
            col_axes[-1].set_xlabel(xlabel or a.get("time_column", "time"))
            col_axes[-1].xaxis.set_tick_params(labelbottom=True)

    note = f"shaded: pointwise {lvl} CI · dashed: simultaneous {lvl} band"
    fig.suptitle(title or "", fontsize=11)
    fig.text(0.99, 0.005, note, ha="right", va="bottom", fontsize=7.5, color="0.4")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97 if title else 1))
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(os.path.join(save_path, save_name) if save_name else save_path, dpi=150, bbox_inches="tight")
    return fig, axes

# --------------------------------------------------------------------------
# save / load / overlay
# --------------------------------------------------------------------------
def save_binned_metrics(res, data_path):
    """Save the output of `binned_metrics` (columns + attrs) to a .npz file."""
    os.makedirs(os.path.dirname(data_path) or ".", exist_ok=True)
    arrays = {f"col_{c}": res[c].to_numpy() for c in res.columns}
    arrays["col_metric"] = res["metric"].to_numpy().astype(str)       # no pickled objects
    attrs = json.dumps(res.attrs, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    np.savez_compressed(data_path, columns=np.array(list(res.columns)), attrs=np.array(attrs),
                        **arrays)
    return data_path


def load_binned_metrics(data_path):
    """Inverse of save_binned_metrics: the DataFrame with its attrs, ready for
    plot_binned_metrics / plot_binned_metrics_overlay."""
    with np.load(data_path, allow_pickle=False) as z:
        res = pd.DataFrame({c: z[f"col_{c}"] for c in z["columns"].tolist()})
        res.attrs.update(json.loads(str(z["attrs"])))
    return res


def plot_binned_metrics_overlay(results, labels=None, metrics=("roc_auc",), ncols=None,
                                show_pointwise=True, show_simultaneous=False, xlabel=None,
                                panel_size=(5.0, 3.2), title=None, save_path=None, colors=None):
    """Superimpose several runs, one panel per metric.

    results : list of `binned_metrics` outputs or paths to .npz files saved with
              save_binned_metrics / plot_binned_metrics(data_path=...).
    labels  : legend names (default: file names, or run 0, 1, ...).
    metrics : metric names from ALL_METRICS, e.g. ("roc_auc", "matched_cindex").
    Pointwise CIs are shaded; simultaneous bands (dashed) are off by default to
    keep the panels readable.
    """
    results = list(results)
    if labels is None:
        labels = [os.path.splitext(os.path.basename(r))[0] if isinstance(r, str) else f"run {i}"
                  for i, r in enumerate(results)]
    if len(labels) != len(results):
        raise ValueError("labels and results must have the same length")
    results = [load_binned_metrics(r) if isinstance(r, str) else r for r in results]
    metrics = list(metrics)
    unknown = set(metrics) - set(ALL_METRICS)
    if unknown:
        raise ValueError(f"unknown metrics: {sorted(unknown)}")
    if colors is None:
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    ncols = max(1, min(ncols or len(metrics), len(metrics)))
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, sharex=True, squeeze=False,
                             figsize=(panel_size[0] * ncols, panel_size[1] * nrows))
    axes = axes.ravel()
    ylabels = {"mean_0": "mean signal, class 0", "mean_1": "mean signal, class 1",
               "difference": "Δ mean (1 − 0)", "roc_auc": "ROC AUC",
               "matched_cindex": "matched C-index", "lr_plus": "LR+", "lr_minus": "LR−"}
    refs = {"difference": 0.0, "roc_auc": 0.5, "matched_cindex": 0.5, "lr_plus": 1.0, "lr_minus": 1.0}

    for ax, m in zip(axes, metrics):
        for i, (res, lab) in enumerate(zip(results, labels)):
            d = res[res["metric"] == m].sort_values("center")
            if d.empty:
                continue
            col = colors[i % len(colors)]
            ax.plot(d["center"], d["estimate"], "o-", color=col, ms=3, lw=1.5, label=lab)
            if show_pointwise:
                ax.fill_between(d["center"], d["ci_low"], d["ci_high"], color=col, alpha=0.15, lw=0)
            if show_simultaneous:
                ax.plot(d["center"], d["sim_low"], "--", color=col, lw=0.8)
                ax.plot(d["center"], d["sim_high"], "--", color=col, lw=0.8)
        if m in refs:
            ax.axhline(refs[m], color="0.5", lw=0.8, ls=":")
        if m in _LOG_METRICS:
            ax.set_yscale("log")
        ax.set_ylabel(ylabels[m])
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="best")
    for ax in axes[len(metrics):]:
        ax.set_visible(False)
    for c in range(ncols):
        col_axes = [axes[r * ncols + c] for r in range(nrows) if r * ncols + c < len(metrics)]
        if col_axes:
            col_axes[-1].set_xlabel(xlabel or results[0].attrs.get("time_column", "time"))
            col_axes[-1].xaxis.set_tick_params(labelbottom=True)

    alpha = results[0].attrs.get("alpha", 0.05)
    note = f"shaded: pointwise {100 * (1 - alpha):g}% CI" + (" · dashed: simultaneous band" if show_simultaneous else "")
    fig.suptitle(title or "", fontsize=11)
    fig.text(0.99, 0.005, note, ha="right", va="bottom", fontsize=7.5, color="0.4")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97 if title else 1))
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, axes
