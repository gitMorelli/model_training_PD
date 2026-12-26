"""Compare the runs of a comparison folder on one modality / split / axis / threshold."""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.evaluation.binned_metrics import plot_binned_metrics_overlay
from .discovery import find_runs
from .loading import (load_summary, load_binned, censoring_sort_key, censoring_label,
                      find_posthoc_folder)
from .separation import separation_times, NULL_VALUES

# axes in years from diagnosis (negative before it): the AP report is made for these
REPORT_AXES = ("case_dt", "censoring_dt")

# summary.pkl metrics, in the order they appear in the table
SUMMARY_METRICS = ["roc_auc", "pr_auc", "balanced_acc", "sensitivity", "specificity",
                   "precision_positive", "matched_acc", "threshold", "prevalence"]


def compare_models(comparison_dir, modality="X_window+digit_window+text_window", split="val",
                   axis="case_dt", threshold="youden", metric="roc_auc", upperbound=0,
                   band="pointwise", t_max=0.0, out_dir=None, runs=None, verbose=True,
                   configs_folder="configs/comparison_DL", t_min=-np.inf, score_times=None,
                   score_window=None, effect_windows=None, reference=None, relative=False, exclude_groups=(),
                   posthoc_folder="auto"):
    """Compare every run of `comparison_dir`.

    summary   : the summary.pkl metrics of each run, for every censoring horizon, at
                `threshold` (e.g. youden, target_sensitivity, fixed).
    binned    : the binned `metric` (e.g. roc_auc) of the file
                binned_metrics_upperbound=<upperbound>.npz (0: data before diagnosis),
                overlaid for all runs.
    separation: per run, when that curve separates from its null value in
                [t_min, t_max] (see separation.py), with pointwise and
                simultaneous bands. The overlay marks the `band` onset of each run.

    posthoc_folder: "auto" reads posthoc_analysis_calibrated for each run that has it and
    posthoc_analysis otherwise (with a warning if the runs end up mixed). Give a folder
    name to read only that one; the default out_dir then gets a subfolder of that name.

    Writes to out_dir (default <comparison_dir>/model_comparison/<split>/<modality>/
    axis_<axis>/threshold_<threshold>):
        comparison_<metric>_ub<upperbound>.csv     one row per run (wide)
        comparison_<metric>_ub<upperbound>.txt     the same, readable
        summary_long.csv                           run, censoring, metric, value
        binned_<metric>_ub<upperbound>.png         overlay with separation onsets
    For case_dt and censoring_dt also generate an offline report, per-group panels, AP heatmaps,
    rankings and changes vs config 0. Pass reference as a run ID or group/file.yaml:key
    to save the AP comparison under references/<run ID>. The global overlay is limited
    to five runs.
    Returns dict(table, long, figure, out_dir, missing) plus available AP results.
    """
    if reference and axis not in REPORT_AXES:
        raise ValueError(f"the reference AP report requires --axis {' or '.join(REPORT_AXES)}")
    if not t_min < t_max:
        raise ValueError("t_min must be below t_max")
    if score_times is not None and score_window is not None:
        raise ValueError("choose either score_times or score_window")
    if "Selection" in (effect_windows or {}):
        raise ValueError("Selection is reserved for the ranking cutoffs")
    bounds = list((effect_windows or {}).values())
    if score_window is not None:
        bounds.append(score_window)
    if any(not start <= end for start, end in bounds):
        raise ValueError("AP window start must be at or below its end")
    if metric not in NULL_VALUES:
        raise ValueError(f"binned metric must be one of {sorted(NULL_VALUES)}, got {metric!r}")
    runs = find_runs(comparison_dir, configs_folder=configs_folder, posthoc_only=True) if runs is None else runs
    if runs.empty:
        raise FileNotFoundError(f"no runs (…/*_model_results/checkpoints*/v_*/evaluation_on_*/*/posthoc_analysis*) "
                                f"in {comparison_dir}")
    excluded = {exclude_groups} if isinstance(exclude_groups, str) else set(exclude_groups or ())
    if excluded:
        groups = runs["config_group"].fillna("unmapped")
        unknown = excluded.difference(groups)
        if unknown:
            raise ValueError(f"Unknown groups {sorted(unknown)}. Available: {sorted(groups.unique())}")
        runs = runs.loc[~groups.isin(excluded)].copy()
        if runs.empty:
            raise ValueError("Group exclusions removed all runs")
    if out_dir is None:
        out_dir = os.path.join(comparison_dir, "model_comparison", split, modality,
                               f"axis_{axis}", f"threshold_{threshold}")
        if excluded:
            from .exploration import _folder
            out_dir = os.path.join(out_dir, "excluding_" + "_".join(_folder(g) for g in sorted(excluded)))
        if relative:
            out_dir = os.path.join(out_dir, "relative")
        if posthoc_folder != "auto":
            out_dir = os.path.join(out_dir, posthoc_folder)
    os.makedirs(out_dir, exist_ok=True)
    ub = censoring_label(upperbound)

    long_rows, table_rows, curves, missing = [], [], [], []
    binned = {}
    sources = {}   # post-hoc folder -> runs read from it
    for _, r in runs.iterrows():
        folder = posthoc_folder
        if folder == "auto":
            folder = find_posthoc_folder(r["run_dir"], split, modality, axis)
        summ = res = None
        if folder is not None:
            summ = load_summary(r["run_dir"], split, modality, axis, folder)
            res = load_binned(r["run_dir"], split, modality, axis, threshold, upperbound, folder)
        if summ is None and res is None:
            missing.append((r["run"], "no post-hoc results"))
            continue
        sources.setdefault(folder, []).append(r["run"])
        identity = {"run": r["run"], "label": r["label"],
                    "config_group": r.get("config_group"),
                    "config": r.get("config"), "config_key": r.get("config_key")}
        row = identity.copy()
        row.update({f"cfg.{k}": "null" if v is None else v for k, v in r["differences"].items()})

        if summ is not None:
            s = summ[summ["threshold"] == threshold]
            if s.empty:
                missing.append((r["run"], f"threshold {threshold!r} not in summary.pkl "
                                          f"(has {sorted(summ['threshold'].unique())})"))
            for c, m, v in s[["censoring", "metric", "value"]].itertuples(index=False):
                long_rows.append(dict(**identity, censoring=c, metric=m, value=v))
                row[f"{m}@{c}"] = v
        else:
            missing.append((r["run"], "no summary.pkl"))

        if res is not None:
            inside = (res.bin_low >= t_min - 1e-9) & (res.bin_high <= t_max + 1e-9)
            selected = res.loc[inside].copy()
            if not selected.empty:
                binned[r["run"]] = selected
            for b in ("pointwise", "simultaneous"):
                st = separation_times(res, metric, band=b, t_min=t_min, t_max=t_max)
                row[f"sep_first_{b}"] = st["first"]
                row[f"sep_sustained_{b}"] = st["sustained"]
                row[f"sep_bins_{b}"] = f"{st['n_separated']}/{st['n_bins']}"   # separated / pre-dx bins
            pre = selected[selected["metric"] == metric]
            row[f"binned_{metric}_mean_pre"] = float(pre["estimate"].mean()) if len(pre) else np.nan
            if len(pre):
                curves.append((r["label"], selected, row[f"sep_sustained_{band}"]))
        else:
            missing.append((r["run"], f"no binned_metrics_upperbound={ub}.npz for threshold {threshold!r}"))
        table_rows.append(row)

    table = pd.DataFrame(table_rows)
    info_cols = ["run", "label", "config_group", "config", "config_key"]
    long = pd.DataFrame(long_rows, columns=info_cols + ["censoring", "metric", "value"])

    # column order: run info, config differences, summary metrics by horizon, separation
    if not table.empty:
        horizons = sorted(long["censoring"].unique(), key=censoring_sort_key) if len(long) else []
        cfg_cols = [c for c in table.columns if c.startswith("cfg.")]
        summ_cols = [f"{m}@{c}" for m in SUMMARY_METRICS for c in horizons if f"{m}@{c}" in table]
        summ_cols += [c for c in table.columns if "@" in c and c not in summ_cols]
        rest = [c for c in table.columns if c not in info_cols + cfg_cols + summ_cols]
        table = table[info_cols + cfg_cols + summ_cols + rest]

    source_text = "post-hoc folder: " + (", ".join(f"{f} ({len(s)} runs)" for f, s in sorted(sources.items())) or "none")
    if len(sources) > 1:
        source_text += ("\n[WARNING] calibrated and uncalibrated runs are mixed: thresholds are on different scales"
                        + "".join(f"\n  {f}: {', '.join(s)}" for f, s in sorted(sources.items())))

    base = f"{metric}_ub{ub}"
    table.to_csv(os.path.join(out_dir, f"comparison_{base}.csv"), index=False)
    long.to_csv(os.path.join(out_dir, "summary_long.csv"), index=False)
    with open(os.path.join(out_dir, f"comparison_{base}.txt"), "w") as f:
        f.write(f"comparison_dir: {comparison_dir}\nmodality: {modality}  split: {split}  "
                f"axis: {axis}  threshold: {threshold}\nbinned metric: {metric}  "
                f"(binned_metrics_upperbound={ub}.npz), separation from "
                f"{NULL_VALUES[metric][0]:g} in bins contained in [{t_min:g}, {t_max:g}]\n"
                f"{source_text}\n\n")
        f.write(_readable(table, metric))
        if missing:
            f.write("\n\nmissing:\n" + "\n".join(f"  {r}: {why}" for r, why in missing))

    fig_path = None
    if curves and (axis not in REPORT_AXES or len(curves) <= 5):
        fig_path = os.path.join(out_dir, f"binned_{base}.png")
        _overlay(curves, metric, band, threshold, split, modality, fig_path)

    if verbose:
        print(_readable(table, metric))
        for r, why in missing:
            print(f"[WARNING] {r}: {why}")
        print(f"[INFO] {source_text}")
        print(f"[INFO] results in {out_dir}")
    result = dict(table=table, long=long, figure=fig_path, out_dir=out_dir, missing=missing)
    if axis in REPORT_AXES:
        from .exploration import explore
        result.update(explore(runs, table, binned, out_dir, split, metric, band,
                              score_times, score_window, effect_windows, t_min, t_max, reference, relative, axis))
    else:
        print(f"[WARNING] report.html and groups/ are only made for {' and '.join(REPORT_AXES)}, not for axis {axis!r}")
    return result


def _readable(table, metric):
    """Main columns only: summary roc/pr AUC per horizon and the separation times."""
    if table.empty:
        return "(no runs with results)"
    keep = ["label"] + [c for c in table.columns if c.startswith(("roc_auc@", "pr_auc@", "balanced_acc@"))]
    keep += [c for c in table.columns if c.startswith("sep_") or c.startswith("binned_")]
    with pd.option_context("display.width", 250, "display.max_columns", None,
                           "display.max_colwidth", None):
        return table[keep].set_index("label").round(3).to_string()


def _overlay(curves, metric, band, threshold, split, modality, path):
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    labels = [c[0] for c in curves]
    fig, axes = plot_binned_metrics_overlay([c[1] for c in curves], labels=labels, metrics=(metric,),
                                            show_simultaneous=(band == "simultaneous"),
                                            colors=colors, panel_size=(7.5, 4.2),
                                            title=f"{modality} · {split} · threshold {threshold}")
    ax = axes[0]
    for i, (_, _, onset) in enumerate(curves):
        if np.isfinite(onset):
            ax.axvline(onset, color=colors[i % len(colors)], ls=":", lw=1.3)
    fig.text(0.01, 0.005, f"dotted verticals: sustained separation from {NULL_VALUES[metric][0]:g} "
                          f"({band} band)", ha="left", va="bottom", fontsize=7.5, color="0.4")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
