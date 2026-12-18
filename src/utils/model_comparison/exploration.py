"""PR-AUC report built entirely from evaluation artifacts."""
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from .cohorts import common_scores
from .loading import censoring_label
from .separation import BANDS, NULL_VALUES


def heatmap(values, labels, groups, title, path, limit, delta=False):
    if values.empty:
        return
    fig, ax = plt.subplots(figsize=(max(7, len(values.columns) * .86 + 3),
                                   max(2, len(values) * .31 + 1.4)), layout="constrained")
    data = values.to_numpy(dtype=float)
    cmap = plt.get_cmap("RdBu" if delta else "YlGnBu").copy()
    cmap.set_bad("#eeeeee")
    norm = Normalize(-limit if delta else 0, limit)
    image = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(values.columns)), ["All" if t == "inf" else t for t in values])
    ax.set_yticks(range(len(values)), labels, fontsize=8)
    ax.xaxis.tick_top()
    ax.set_title(title, loc="left", pad=16, fontsize=11)
    for i, row in enumerate(data):
        if i and groups.iloc[i] != groups.iloc[i-1]:
            ax.axhline(i - .5, lw=2, color="#333333")
        for j, v in enumerate(row):
            if np.isfinite(v):
                dark = abs(v) > .6 * limit
                ax.text(j, i, format(v, "+.3f" if delta else ".3f"),
                        ha="center", va="center", fontsize=8, color="white" if dark else "#151515")
    if any(float(t) > 0 for t in values) and any(float(t) <= 0 for t in values):
        ax.axvline(sum(float(t) <= 0 for t in values) - .5, color="black", lw=1.5)
    fig.colorbar(image, ax=ax, shrink=.55)
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def panels(group, curves, metric, band, path, delta=False):
    files = list(group.groupby("config", sort=False))
    if not any(run in curves for run in group.run):
        path.unlink(missing_ok=True)
        return
    cols = min(2, len(files))
    fig, axes = plt.subplots((len(files)+cols-1)//cols, cols, squeeze=False, sharex=True,
                             sharey=True, figsize=(6*cols, 3.8*((len(files)+cols-1)//cols)),
                             layout="constrained")
    low, high = BANDS[band]
    for ax, (name, rows) in zip(axes.flat, files):
        ax.set_title(name, loc="left", fontsize=10)
        ax.axvline(0, color=".7", lw=.9)
        if delta or metric != "pr_auc":
            ax.axhline(0 if delta else NULL_VALUES[metric][0], color=".6", ls=":", lw=1)
        else:
            baseline = curves[rows.run.iloc[0]]
            ax.plot(baseline.center, baseline.prevalence, color=".45", ls=":", label="Prevalence")
        ref = None
        for row in rows.itertuples():
            if row.run not in curves:
                continue
            data = curves[row.run]
            d = data[data.metric == metric].sort_values("center")
            if row.config_key == "0" and row.reference == row.run:
                ref = d
        best = rows.score.idxmax() if rows.score.notna().any() else None
        for i, row in rows.iterrows():
            if row.run not in curves:
                continue
            d = curves[row.run]
            d = d[d.metric == metric].sort_values("center")
            base = row.config_key == "0"
            if delta:
                if base or ref is None:
                    continue
                d = d.merge(ref[["bin_low", "bin_high", "estimate"]], on=["bin_low", "bin_high"],
                            suffixes=("", "_ref"))
                d["estimate"] = d.estimate - d.estimate_ref
            if d.empty:
                continue
            line, = ax.plot(d.center, d.estimate, "o--" if base else "o-", ms=3,
                            color="black" if base else None, lw=2 if base else 1.3, label=row.code)
            if not delta and (base or i == best):
                ax.fill_between(d.center, d[low], d[high], color=line.get_color(), alpha=.1)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, ncol=4, frameon=False)
        else:
            ax.text(.5, .5, "No comparable bins", transform=ax.transAxes, ha="center")
    for ax in list(axes.flat)[len(files):]:
        ax.remove()
    fig.supxlabel("Years relative to diagnosis", fontsize=10)
    fig.supylabel(("Change vs C0 · " if delta else "") + metric, fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def effects_plot(effects, labels, path):
    if effects.empty:
        path.unlink(missing_ok=True)
        return
    windows = list(effects.window.unique())
    height = sum(.25 + .16 * label.count("\n") for label in labels)
    fig, axes = plt.subplots(1, len(windows), sharex=True, sharey=True, squeeze=False,
                             figsize=(3.6 * len(windows) + 4, max(3, height + 1.5)),
                             layout="constrained")
    for ax, window in zip(axes.flat, windows):
        ax.set_title(window, fontsize=10)
        ax.axvline(0, color=".6", ls="--", lw=1)
        ax.grid(axis="y", alpha=.14)
        sub = effects[effects.window == window]
        ax.hlines(sub.position, sub.low, sub.high, color="#506577")
        ax.scatter(sub.delta, sub.position, c=np.where(sub.delta >= 0, "#036a85", "#b74736"), s=18)
    axes[0,0].set_yticks(range(len(labels)), labels, fontsize=8)
    axes[0,0].invert_yaxis()
    fig.supxlabel("Mean change in AP vs C0 · paired 95% intervals where available", fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _effects(board, delta, boot, windows):
    rows, labels = [], []
    for i, row in board.iterrows():
        if not row.reference or row.config_key == "0":
            continue
        ref = board.index[board.run == row.reference][0]
        position = len(labels)
        detail = textwrap.shorten(row.changes, width=110, placeholder=" …")
        labels.append(row.short + ("\n" + textwrap.fill(detail, width=60) if detail else ""))
        for window, times in windows.items():
            if not times or delta.loc[i, times].isna().any():
                continue
            lo = hi = np.nan
            valid = 0
            if all(t in boot for t in times):
                draws = np.mean([boot[t][:, i] - boot[t][:, ref] for t in times], axis=0)
                valid = np.isfinite(draws).sum()
                if valid >= max(30, .8*len(draws)):
                    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
            rows.append(dict(run=row.run, config=row.config, config_key=row.config_key,
                             changes=row.changes, position=position, window=window,
                             horizons=",".join(times), delta=delta.loc[i, times].mean(),
                             low=lo, high=hi, valid_draws=valid))
    return pd.DataFrame(rows), labels


def explore(runs, table, curves, out_dir, split, modality, metric, band, n_boot, dates_path, score_times):
    if table.empty:
        return {}
    out = Path(out_dir)
    board = table[["run", "config_group", "config", "config_key", "label"]].copy()
    board["config_group"] = board.config_group.fillna("unmapped")
    board["config"] = board.config.fillna(board.run)
    board["config_key"] = board.config_key.fillna("?").astype(str)
    board["code"] = "C" + board.config_key
    duplicate = board.duplicated(["config", "config_key"], keep=False)
    board.loc[duplicate, "code"] += " " + board.loc[duplicate, "run"]
    board["short"] = board.config.str.replace(r"[.]ya?ml$", "", regex=True) + " · " + board.code
    changes = runs.set_index("run").differences
    board["changes"] = [" ".join(f"{k}={v}" for k,v in changes[r].items()) for r in board.run]
    board["key_number"] = pd.to_numeric(board.config_key, errors="coerce")
    board = board.sort_values(["config_group", "config", "key_number", "config_key"]).reset_index(drop=True)
    board.drop(columns="key_number", inplace=True)
    runs = runs.set_index("run").loc[board.run].reset_index()
    table = table.set_index("run").loc[board.run].reset_index()
    saved = sorted([k[7:] for k in table if k.startswith("pr_auc@")], key=float)
    requested = list(dict.fromkeys(censoring_label(t) for t in score_times))
    horizons = sorted(set(saved + requested + ["0"]), key=float)
    boot, counts, ap_curves = {}, {}, {}
    note = "Common IDs across models at each cutoff. Eligibility can vary by cutoff."
    try:
        ap, boot, counts, bins = common_scores(runs, split, modality, horizons, n_boot, dates_path)
        bins.to_csv(out/"binned_pr_auc.csv", index=False)
        ap_curves = dict(tuple(bins.groupby("run")))
    except (OSError, KeyError, ValueError, ImportError) as exc:
        (out/"binned_pr_auc.csv").unlink(missing_ok=True)
        print(f"[WARNING] using saved summaries only: {exc}")
        note = "Saved summary AP. Cohort overlap unverified. Paired intervals unavailable."
        ap = pd.DataFrame({t: table[f"pr_auc@{t}"] for t in saved})
    if ap.empty:
        print("[WARNING] no AP summaries or usable dated predictions")
        return {}
    usable = [t for t in ap if ap[t].notna().any()]
    selection = [t for t in requested if t in usable]
    if len(selection) != len(requested):
        selection = [t for t in usable if float(t) < 0]
        note += " Incomplete requested grid. Using all available prediagnostic cutoffs."
    note += " Ranking requires all selected horizons: " + (", ".join(selection) or "none available")
    print("[AP]", note)
    refs = board[board.config_key == "0"].drop_duplicates("config", keep=False)
    board["reference"] = board.config.map(refs.set_index("config").run).fillna("")
    delta = ap.copy() * np.nan
    for i, ref in board.reference.items():
        if ref:
            delta.loc[i] = ap.loc[i] - ap.loc[board.index[board.run == ref][0]]
    board["score"] = ap[selection].mean(axis=1, skipna=False)
    board["rank"] = board.score.rank(ascending=False, method="min")
    board["mean_delta"] = delta[selection].mean(axis=1, skipna=False)
    board["worst_delta"] = delta[selection].min(axis=1, skipna=False)
    board["score_horizons"] = ",".join(selection)
    board["cohort"] = "common" if counts else "summary"
    board[f"sustained_{metric}_{band}"] = table[f"sep_sustained_{band}"] if f"sep_sustained_{band}" in table else np.nan
    for t in ap:
        board[f"AP@{t}"] = ap[t]
        board[f"delta@{t}"] = delta[t]
        board[f"n@{t}"], board[f"prevalence@{t}"] = counts.get(t, (np.nan, table.get(f"prevalence@{t}", np.nan)))
    board.sort_values("rank").to_csv(out/"leaderboard.csv", index=False)
    windows = {"Selection": selection, "Early [−20, −10)": [t for t in usable if -20 <= float(t) < -10],
               "Middle [−10, −5)": [t for t in usable if -10 <= float(t) < -5],
               "Late [−5, 0]": [t for t in usable if -5 <= float(t) <= 0]}
    effects, labels = _effects(board, delta, boot, windows)
    if effects.empty:
        effects = pd.DataFrame(columns=["run", "config", "config_key", "changes", "position",
                                        "window", "horizons", "delta", "low", "high", "valid_draws"])
    effects.to_csv(out/"parameter_effects.csv", index=False)
    effects_plot(effects, labels, out/"parameter_effects.png")
    limit = max(.001, ap.max().max()) if usable else 1
    dlimit = max(.001, delta.abs().max().max())
    def maps(rows, dest):
        for values, name, vmax, change in [(ap, "pr_auc", limit, False), (delta, "delta_pr_auc", dlimit, True)]:
            title = "Change in AP vs C0" if change else "Average precision"
            heatmap(values.loc[rows.index], rows.short, rows.config_group,
                    title + " by cutoff · years relative to diagnosis", dest/f"{name}_heatmap.png", vmax, change)
    maps(board, out)
    for group, rows in board.groupby("config_group"):
        folder = re.sub(r"[^\w.-]", "_", group)
        dest = out/"groups"/(folder if folder not in {"", ".", ".."} else "unmapped")
        dest.mkdir(parents=True, exist_ok=True)
        rows.to_csv(dest/"configurations.csv", index=False)
        maps(rows, dest)
        panels(rows, ap_curves, "pr_auc", "pointwise", dest/"binned_pr_auc.png")
        panels(rows, ap_curves, "pr_auc", "pointwise", dest/"binned_pr_auc_changes.png", delta=True)
        panels(rows, curves, metric, band, dest/"binned_curves.png")
        panels(rows, curves, metric, band, dest/"binned_changes.png", delta=True)
    winners = board[board.score.notna() & (board.score == board.groupby("config_group").score.transform("max"))]
    if not winners.empty:
        heatmap(ap.loc[winners.index], winners.short, winners.config_group, "Highest mean AP in each group",
                out/"best_per_group.png", limit)
    else:
        (out/"best_per_group.png").unlink(missing_ok=True)
    from .dashboard import write_dashboard
    write_dashboard(out, board, list(ap), note, split, metric, band, effects)
    print(f"[AP] Open {out / 'report.html'}")
    return dict(leaderboard=board, effects=effects, dashboard=str(out/"report.html"))
