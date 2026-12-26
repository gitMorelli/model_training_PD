"""PR-AUC report built entirely from evaluation artifacts."""
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from .loading import censoring_label
from .parameters import differences, export_parameters, parameter_matrix, reference_run
from .separation import BANDS, NULL_VALUES


def _change(values, reference, relative):
    diff = values - reference
    if relative:
        return 100 * diff / reference.where(reference != 0)
    return diff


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


def panels(group, curves, metric, band, path, ref_name, delta=False, relative=False):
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
        ax.axhline(0 if delta else NULL_VALUES[metric][0], color=".6", ls=":", lw=1)
        ref_id = rows.reference.iloc[0]
        ref = curves.get(ref_id)
        if ref is not None:
            ref = ref[ref.metric == metric].sort_values("center")
            if not delta and ref_id not in set(rows.run) and not ref.empty:
                ax.plot(ref.center, ref.estimate, "o--", color="black", ms=3, lw=2, label="Ref")
                ax.fill_between(ref.center, ref[low], ref[high], color="black", alpha=.1)
        best = rows.score.idxmax() if rows.score.notna().any() else None
        for i, row in rows.iterrows():
            if row.run not in curves:
                continue
            d = curves[row.run]
            d = d[d.metric == metric].sort_values("center")
            base = row.run == ref_id
            if delta:
                if base or ref is None:
                    continue
                d = d.merge(ref[["bin_low", "bin_high", "estimate"]], on=["bin_low", "bin_high"],
                            suffixes=("", "_ref"))
                d["estimate"] = _change(d.estimate, d.estimate_ref, relative)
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
    fig.suptitle(f"Reference · {ref_name}", fontsize=10)
    unit = " (%)" if relative and delta else ""
    fig.supylabel(("Change in " if delta else "") + metric + unit, fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def effects_plot(effects, labels, path, ref_name, unit):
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
        ax.scatter(sub.delta, sub.position, c=np.where(sub.delta >= 0, "#036a85", "#b74736"), s=18)
    axes[0,0].set_yticks(range(len(labels)), labels, fontsize=8)
    axes[0,0].invert_yaxis()
    fig.supxlabel(f"Mean change in AP{unit} vs {ref_name} · saved cutoffs", fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _effects(board, delta, windows):
    rows, labels = [], []
    for i, row in board.iterrows():
        if not row.reference or row.run == row.reference:
            continue
        position = len(labels)
        detail = textwrap.shorten(row.changes, width=110, placeholder=" …")
        labels.append(row.short + ("\n" + textwrap.fill(detail, width=60) if detail else ""))
        for window, times in windows.items():
            if not times or delta.loc[i, times].isna().any():
                continue
            rows.append(dict(run=row.run, reference=row.reference, config=row.config, config_key=row.config_key,
                             changes=row.changes, position=position, window=window,
                             horizons=",".join(times), delta=delta.loc[i, times].mean()))
    return pd.DataFrame(rows), labels


def _folder(group):
    folder = re.sub(r"[^\w.-]", "_", group)
    return folder if folder not in {"", ".", ".."} else "unmapped"


def explore(runs, table, curves, out_dir, split, metric, band,
            score_times, score_window, effect_windows, t_min, t_max, reference=None, relative=False, axis="case_dt"):
    if table.empty:
        return {}
    out = Path(out_dir)
    unit = " (%)" if relative else ""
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
    table = table.set_index("run").loc[board.run].reset_index()
    refs = board[board.config_key == "0"].drop_duplicates("config", keep=False)
    board["local_reference"] = board.config.map(refs.set_index("config").run).fillna("")
    selected = reference_run(board, reference)
    ref_name = "each YAML's C0"
    matrix = parameter_matrix(runs, board)
    board["reference"] = board.local_reference
    if selected:
        ref_name = board.loc[board.run == selected, "short"].iloc[0]
        board["reference"] = selected
        board["changes"] = [differences(matrix, run, selected) for run in board.run]
        board["label"] = board.short + " | " + board.changes
        board.loc[board.run == selected, "label"] = ref_name + " (reference)"
        out = out/"references"/_folder(selected)
        out.mkdir(parents=True, exist_ok=True)
    export_parameters(out, board, matrix)
    saved = sorted([k[7:] for k in table if k.startswith("pr_auc@")], key=float)
    ap = pd.DataFrame({t: table[f"pr_auc@{t}"] for t in saved})
    if ap.empty:
        print("[WARNING] no saved AP at the chosen threshold")
        for group, rows in board.groupby("config_group"):
            rows = rows.assign(score=np.nan)
            dest = out/"groups"/_folder(group)
            dest.mkdir(parents=True, exist_ok=True)
            panels(rows, curves, metric, band, dest/"binned_curves.png", ref_name)
            panels(rows, curves, metric, band, dest/"binned_changes.png", ref_name, delta=True, relative=relative)
        return {}

    def cutoffs(bounds):
        start, end = bounds
        return [t for t in saved if start <= float(t) <= end]

    if score_times is not None:
        selection = list(dict.fromkeys(censoring_label(t) for t in score_times))
        absent = [t for t in selection if t not in saved]
        if absent:
            raise ValueError(f"Missing requested AP cutoffs {absent}. Saved cutoffs: {saved}")
    elif score_window is not None:
        selection = cutoffs(score_window)
    else:
        selection = [t for t in saved if float(t) < 0]
    windows = {"Selection": selection}
    for name, bounds in (effect_windows or {}).items():
        windows[f"{name} [{bounds[0]:g}, {bounds[1]:g}]"] = cutoffs(bounds)
    for name, times in windows.items():
        if not times:
            print(f"[WARNING] no saved AP cutoffs for {name}. Available: {saved}")
    note = (f"Saved post-hoc AP. Time axis: {axis}. Each score requires every selected cutoff. "
            f"Binned analysis [{t_min:g}, {t_max:g}]. " +
            " · ".join(f"{name}: {', '.join(times) or 'unavailable'}" for name, times in windows.items()))
    print("[AP]", note)
    delta = ap.copy() * np.nan
    for i, ref in board.reference.items():
        if ref:
            baseline = ap.loc[board.index[board.run == ref][0]]
            delta.loc[i] = _change(ap.loc[i], baseline, relative)
    board["delta_unit"] = "percent" if relative else "absolute"
    board["score"] = ap[selection].mean(axis=1, skipna=False)
    board["rank"] = board.score.rank(ascending=False, method="min")
    board["mean_delta"] = delta[selection].mean(axis=1, skipna=False)
    board["worst_delta"] = delta[selection].min(axis=1, skipna=False)
    board["score_horizons"] = ",".join(selection)
    board["cohort"] = "summary"
    board[f"sustained_{metric}_{band}"] = table[f"sep_sustained_{band}"] if f"sep_sustained_{band}" in table else np.nan
    for t in ap:
        board[f"AP@{t}"] = ap[t]
        board[f"delta@{t}"] = delta[t]
        board[f"prevalence@{t}"] = table.get(f"prevalence@{t}", np.nan)
    board.sort_values("rank").to_csv(out/"leaderboard.csv", index=False)
    effects, labels = _effects(board, delta, windows)
    if effects.empty:
        effects = pd.DataFrame(columns=["run", "reference", "config", "config_key", "changes", "position",
                                        "window", "horizons", "delta"])
    effects["delta_unit"] = "percent" if relative else "absolute"
    effects.to_csv(out/"parameter_effects.csv", index=False)
    effects_plot(effects, labels, out/"parameter_effects.png", ref_name, unit)
    limit = max(.001, ap.max().max())
    dlimit = max(.001, delta.abs().max().max())
    def maps(rows, dest):
        for values, name, vmax, change in [(ap, "pr_auc", limit, False), (delta, "delta_pr_auc", dlimit, True)]:
            title = f"Change in AP{unit} vs {ref_name}" if change else "Average precision"
            heatmap(values.loc[rows.index], rows.short, rows.config_group,
                    title + " by cutoff · years relative to diagnosis", dest/f"{name}_heatmap.png", vmax, change)
    maps(board, out)
    for group, rows in board.groupby("config_group"):
        dest = out/"groups"/_folder(group)
        dest.mkdir(parents=True, exist_ok=True)
        rows.to_csv(dest/"configurations.csv", index=False)
        export_parameters(dest, rows, {run: matrix[run] for run in rows.run if run in matrix})
        maps(rows, dest)
        panels(rows, curves, metric, band, dest/"binned_curves.png", ref_name)
        panels(rows, curves, metric, band, dest/"binned_changes.png", ref_name, delta=True, relative=relative)
    winners = board[board.score.notna() & (board.score == board.groupby("config_group").score.transform("max"))]
    if not winners.empty:
        heatmap(ap.loc[winners.index], winners.short, winners.config_group, "Highest mean AP in each group",
                out/"best_per_group.png", limit)
    else:
        (out/"best_per_group.png").unlink(missing_ok=True)
    from .dashboard import write_dashboard
    write_dashboard(out, board, list(ap), note, split, metric, band, windows, matrix, selected, relative)
    print(f"[AP] Open {out / 'report.html'}")
    return dict(leaderboard=board, effects=effects, reference=selected, dashboard=str(out/"report.html"))
