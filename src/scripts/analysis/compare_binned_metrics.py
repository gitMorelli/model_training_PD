"""Overlay the binned metrics of several models.

post_hoc_analysis.process_single saves, for every run and modality,

    <run_dir>/evaluation_on_<split>/<modality>/posthoc_analysis/axis_<axis>/
        binned_metrics/threshold_<t>/binned_metrics_upperbound=<u>.npz          binned on <axis>
        binned_metrics/threshold_<t>/n_quest/binned_metrics_upperbound=<u>.npz  binned on n_quest

(outputs of `binned_metrics`, written by plot_binned_metrics(data_path=...)).
This script loads those files from several runs for the SAME split, modality,
time axis, threshold and censoring upper bound and draws all models on the
same panels:
    - one panel per metric vs the time axis (+ rows per bin)
    - the mean probability of the two classes vs n_quest, the number of
      questionnaires used for the prediction (+ rows per bin)

    python -m src.scripts.analysis.compare_binned_metrics \
        --models FE=/home/.../trained_models/cv_xgb/v_16 \
                 convnext=/home/.../convnext_tiny_model_results/checkpoints_2/v_2 \
        --modality X_window+digit_window+text_window --split val --axis case_dt \
        --threshold youden --upperbound 0 \
        --metrics means roc_auc matched_cindex lr_plus lr_minus

A model is given as LABEL=PATH (or just PATH, then the label is built from the
path). PATH can be:
    - a run folder (the `input_folder` of post_hoc_analysis, holding evaluation_on_<split>/)
    - a modality folder (evaluation_on_<split>/<modality>, or the single-file case
      of post_hoc_analysis where posthoc_analysis/ sits directly in the folder)
    - an .npz file saved by plot_binned_metrics (the n_quest file is then looked
      for in the n_quest/ folder next to it)
Give several --upperbound values to get one set of figures per value.
For a risk model re-scored in post_hoc_analysis (risk_score_horizon), pass
--posthoc_folder posthoc_analysis_risk<H> to read those results.

Panels: any metric of ALL_METRICS, "means" (mean probability of both classes in
one panel: solid = positives, dashed = negatives) and "counts" (rows per bin).

Outputs, in <out_dir>/upperbound=<u>/:
    all_panels.<fmt>              every panel in one figure
    <axis>_<panel>.<fmt>          one figure per panel binned on the time axis
    n_quest_<panel>.<fmt>         one figure per panel binned on n_quest
    binned_metrics.csv            all loaded rows, with `model` and `x_axis` columns
    sources.txt                   which .npz each model came from

Each model keeps its own threshold (the one post_hoc_analysis chose on val for
that model), so LR+ / LR- compare models at their own operating points; the
threshold is shown in the legend of those panels. Time-axis bin edges are
computed per model from its own data range, so they can differ slightly
between models; a warning is printed when they do. n_quest has one bin per value.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from src.utils.evaluation.binned_metrics import ALL_METRICS, load_binned_metrics
from src.utils.model_comparison.loading import binned_metrics_path, censoring_label

# fixed categorical order (validated light palette): the i-th model of --models always gets slot i
MODEL_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600",
                "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")

N_QUEST = "n_quest"
PANEL_CHOICES = list(ALL_METRICS) + ["means", "counts"]
YLABELS = {"mean_0": "mean probability, negatives", "mean_1": "mean probability, positives",
           "means": "mean predicted probability",
           "difference": "Δ mean (positive − negative)", "roc_auc": "ROC AUC",
           "matched_cindex": "matched C-index", "lr_plus": "LR+", "lr_minus": "LR−",
           "counts": "rows per bin"}
REFERENCE = {"difference": 0.0, "roc_auc": 0.5, "matched_cindex": 0.5,
             "lr_plus": 1.0, "lr_minus": 1.0}
LOG_METRICS = ("lr_plus", "lr_minus")
THRESHOLD_METRICS = ("lr_plus", "lr_minus")  # depend on each model's threshold
XLABELS = {"case_dt": "years from diagnosis", "censoring_dt": "years before censoring",
           "age": "age (years)", N_QUEST: "number of questionnaires used"}
CLASS_STYLE = {"positives": ("mean_1", "n_1", "-", "o"),
               "negatives": ("mean_0", "n_0", "--", "s")}

DEFAULT_HOME = "/home/a_morelli/models/model_training_logs/PD/"
DEFAULT_MODELS = [
    f"FE={DEFAULT_HOME}feature_extraction/from_shards/09-12-26/trained_models/cv_xgb/v_16",
    f"convnext_tiny={DEFAULT_HOME}convnext_tiny_model_results/checkpoints_2/v_2",
]


# MARK: loading
def parse_model_spec(spec):
    """'label=path' -> (label, path); 'path' -> (label from the path, path)."""
    head = spec.split("=", 1)[0]
    if "=" in spec and os.sep not in head and not os.path.exists(spec):
        label, path = spec.split("=", 1)
        return label.strip(), os.path.expanduser(path.strip())
    path = os.path.expanduser(spec)
    parts = [p for p in os.path.normpath(path).split(os.sep) if p]
    return "/".join(parts[-3:]), path


def candidate_paths(path, split, modality, axis, threshold, upperbound, n_quest=False,
                    posthoc_folder="posthoc_analysis"):
    """Where the .npz can be, from the most to the least specific layout."""
    u = censoring_label(upperbound)
    name = f"binned_metrics_upperbound={u}.npz"
    if path.endswith(".npz"):
        if not n_quest:
            return [path]
        return [os.path.join(os.path.dirname(path), N_QUEST, name)]
    in_run_dir = binned_metrics_path(path, split, modality, axis, threshold, upperbound)
    if posthoc_folder != "posthoc_analysis":
        in_run_dir = in_run_dir.replace(f"{os.sep}posthoc_analysis{os.sep}", f"{os.sep}{posthoc_folder}{os.sep}")
    in_modality_dir = os.path.join(path, posthoc_folder, f"axis_{axis}", "binned_metrics",
                                   f"threshold_{threshold}", name)
    if n_quest:
        return [os.path.join(os.path.dirname(p), N_QUEST, name) for p in (in_run_dir, in_modality_dir)]
    return [in_run_dir, in_modality_dir]


def load_models(model_specs, split, modality, axis, threshold, upperbound, posthoc_folder="posthoc_analysis"):
    """One dict per model: label, color, and for each x axis ('time', 'n_quest')
    the loaded result and its path (None when the file is missing)."""
    models, labels = [], set()
    for i, spec in enumerate(model_specs):
        label, path = parse_model_spec(spec)
        if label in labels:
            raise ValueError(f"duplicate model label {label!r}; use LABEL=PATH to name them")
        labels.add(label)
        m = {"label": label, "color": MODEL_COLORS[i % len(MODEL_COLORS)]}
        for source, nq in (("time", False), (N_QUEST, True)):
            candidates = candidate_paths(path, split, modality, axis, threshold, upperbound, n_quest=nq,
                                         posthoc_folder=posthoc_folder)
            found = next((c for c in candidates if os.path.isfile(c)), None)
            m[source] = load_binned_metrics(found) if found else None
            m[f"{source}_path"] = found
            if found is None:
                hint = " (rerun post_hoc_analysis to create it)" if nq else ""
                print(f"[WARNING] {label}: no {'n_quest ' if nq else ''}binned metrics found{hint}, "
                      "looked for:\n    " + "\n    ".join(candidates))
            else:
                r = m[source]
                print(f"[INFO] {label}: loaded {found} "
                      f"(threshold {r.attrs.get('threshold', float('nan')):.4g}, "
                      f"{r.attrs.get('n_groups', '?')} groups)")
        models.append(m)
    if len(model_specs) > len(MODEL_COLORS):
        print(f"[WARNING] more than {len(MODEL_COLORS)} models: colors repeat")
    return models


def check_consistency(models, source):
    """Warn when the runs were binned or set up differently."""
    have = [m for m in models if m[source] is not None]

    def attr(k):
        return {m["label"]: m[source].attrs.get(k) for m in have}

    for key in ("time_column", "signal_column", "alpha", "n_steps"):
        values = attr(key)
        if len(set(map(str, values.values()))) > 1:
            print(f"[WARNING] [{source}] '{key}' differs between models: {values}")
    widths = {lab: v for lab, v in attr("bin_width").items() if v is not None}
    if widths and np.ptp(list(widths.values())) > 1e-3 * max(abs(w) for w in widths.values()):
        print(f"[WARNING] [{source}] bin edges differ between models (bin width {widths}); "
              "curves are drawn at each model's own bin centers")
    groups = attr("n_groups")
    if len(set(groups.values())) > 1:
        print(f"[WARNING] [{source}] number of case-control groups differs between models: "
              f"{groups} (different subjects contribute; compare with care)")


def bin_counts(res):
    bc = res.attrs.get("bin_counts")
    if bc is not None:
        return pd.DataFrame(bc)
    return res.drop_duplicates("_bin").sort_values("center")[["center", "n_0", "n_1"]]


# MARK: plotting
def _class_key():
    return [Line2D([], [], color="0.35", ls=ls, marker=mk, ms=3, label=name)
            for name, (_, _, ls, mk) in CLASS_STYLE.items()]


def _model_key(models):
    return [Line2D([], [], color=m["color"], lw=1.6, label=m["label"]) for m in models]


def draw_panel(ax, panel, models, source, show_pointwise=True, show_simultaneous=False,
               x_range=None, xlabel=None):
    """One panel (a metric, 'means' or 'counts') of every model that has `source` data."""
    have = [m for m in models if m[source] is not None]
    if panel == "counts":
        for m in have:
            bc = bin_counts(m[source])
            for _, (_, col, ls, mk) in CLASS_STYLE.items():
                ax.plot(bc["center"], bc[col], ls=ls, marker=mk, color=m["color"], ms=3, lw=1.4)
        ax.set_ylim(bottom=0)
        ax.legend(handles=_model_key(have) + _class_key(), frameon=False, fontsize=8, loc="best")
    elif panel == "means":
        for m in have:
            for _, (metric, _, ls, mk) in CLASS_STYLE.items():
                d = m[source][m[source]["metric"] == metric].sort_values("center")
                if d.empty:
                    continue
                ax.plot(d["center"], d["estimate"], ls=ls, marker=mk, color=m["color"], ms=3.5, lw=1.6)
                if show_pointwise:
                    ax.fill_between(d["center"], d["ci_low"], d["ci_high"],
                                    color=m["color"], alpha=0.12, lw=0)
                if show_simultaneous:
                    ax.plot(d["center"], d["sim_low"], ":", color=m["color"], lw=0.8)
                    ax.plot(d["center"], d["sim_high"], ":", color=m["color"], lw=0.8)
        ax.legend(handles=_model_key(have) + _class_key(), frameon=False, fontsize=8, loc="best")
    else:
        for m in have:
            res = m[source]
            d = res[res["metric"] == panel].sort_values("center")
            if d.empty:
                print(f"[WARNING] {m['label']}: no '{panel}' rows ({source})")
                continue
            name = m["label"]
            if panel in THRESHOLD_METRICS and "threshold" in res.attrs:
                name = f"{name} (thr {res.attrs['threshold']:.3g})"
            ax.plot(d["center"], d["estimate"], "o-", color=m["color"], ms=3.5, lw=1.6, label=name)
            if show_pointwise:
                ax.fill_between(d["center"], d["ci_low"], d["ci_high"],
                                color=m["color"], alpha=0.15, lw=0)
            if show_simultaneous:
                ax.plot(d["center"], d["sim_low"], "--", color=m["color"], lw=0.8)
                ax.plot(d["center"], d["sim_high"], "--", color=m["color"], lw=0.8)
        if panel in REFERENCE:
            ax.axhline(REFERENCE[panel], color="0.5", lw=0.8, ls=":")
        if panel in LOG_METRICS:
            ax.set_yscale("log")
        ax.legend(frameon=False, fontsize=8, loc="best")

    ax.set_ylabel(YLABELS[panel])
    time_column = have[0][source].attrs.get("time_column", source) if have else source
    ax.set_xlabel(xlabel or XLABELS.get(time_column, time_column))
    if source == N_QUEST:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    elif x_range is not None:
        ax.set_xlim(*x_range)
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def _note(models, show_pointwise, show_simultaneous):
    alpha = next((m[s].attrs.get("alpha", 0.05) for m in models for s in ("time", N_QUEST)
                  if m[s] is not None), 0.05)
    lvl = f"{100 * (1 - alpha):g}%"
    parts = ([f"shaded: pointwise {lvl} CI"] if show_pointwise else []) + \
            ([f"dashed/dotted: simultaneous {lvl} band"] if show_simultaneous else [])
    return " · ".join(parts)


def _finish(fig, title, note):
    fig.suptitle(title or "", fontsize=11)
    fig.text(0.99, 0.005, note, ha="right", va="bottom", fontsize=7.5, color="0.4")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96 if title else 1))


def plot_all(models, panels, ncols=2, panel_size=(5.0, 3.2), title=None, **kw):
    """All (panel, source) pairs in one figure; each panel has its own x axis."""
    ncols = max(1, min(ncols, len(panels)))
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(panel_size[0] * ncols, panel_size[1] * nrows))
    axes = axes.ravel()
    for ax, (panel, source) in zip(axes, panels):
        draw_panel(ax, panel, models, source, **kw)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    _finish(fig, title, _note(models, kw.get("show_pointwise", True), kw.get("show_simultaneous", False)))
    return fig


def plot_single(models, panel, source, panel_size=(6.0, 4.0), title=None, **kw):
    fig, ax = plt.subplots(figsize=panel_size)
    draw_panel(ax, panel, models, source, **kw)
    _finish(fig, title, _note(models, kw.get("show_pointwise", True), kw.get("show_simultaneous", False)))
    return fig


def combined_table(models):
    frames = []
    for m in models:
        for source in ("time", N_QUEST):
            res = m[source]
            if res is None:
                continue
            d = res.copy()
            d.insert(0, "x_axis", res.attrs.get("time_column", source))
            d.insert(0, "model", m["label"])
            d["threshold"] = res.attrs.get("threshold", np.nan)
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


# MARK: main
def get_args():
    p = argparse.ArgumentParser(description="Overlay the binned metrics of several models")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, metavar="LABEL=PATH",
                   help="run folders, modality folders or .npz files (LABEL= is optional)")
    p.add_argument("--modality", default="X_window+digit_window+text_window",
                   help="subfolder of evaluation_on_<split> (ignored for modality folders / .npz)")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--axis", default="case_dt", help="case_dt, censoring_dt, age")
    p.add_argument("--threshold", default="youden", help="youden, target_sensitivity, fixed")
    p.add_argument("--posthoc_folder", default="posthoc_analysis",
                   help="posthoc_analysis, or posthoc_analysis_risk<H> for a risk model re-scored at horizon H")
    p.add_argument("--upperbound", nargs="+", default=["0"],
                   help="censoring upper bound(s) of the saved files, e.g. -5 0 inf")
    p.add_argument("--metrics", nargs="+", choices=PANEL_CHOICES,
                   default=["means", "roc_auc", "matched_cindex", "lr_plus", "lr_minus"],
                   help="panels vs the time axis")
    p.add_argument("--n_quest_panels", nargs="+", choices=PANEL_CHOICES, default=["means", "counts"],
                   help="panels vs n_quest (number of questionnaires used)")
    p.add_argument("--no_n_quest", action="store_true", help="skip the n_quest panels")
    p.add_argument("--no_counts", action="store_true", help="hide the rows-per-bin panel of the time axis")
    p.add_argument("--no_pointwise", action="store_true", help="hide the pointwise CI")
    p.add_argument("--simultaneous", action="store_true", help="draw the simultaneous bands")
    p.add_argument("--ncols", type=int, default=2, help="columns of the all-panels figure")
    p.add_argument("--x_range", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                   help="x limits of the time-axis panels")
    p.add_argument("--title", default=None, help="default: built from the settings")
    p.add_argument("--out_dir", default=None,
                   help="default: ./binned_metrics_comparison/<split>/<modality>/axis_<axis>/threshold_<t>")
    p.add_argument("--format", default="png", help="png, pdf, svg")
    return p.parse_args()


def main():
    a = get_args()
    out_root = a.out_dir or os.path.join("binned_metrics_comparison", a.split, a.modality,
                                         f"axis_{a.axis}", f"threshold_{a.threshold}")
    time_panels = list(dict.fromkeys(a.metrics + ([] if a.no_counts else ["counts"])))
    nq_panels = [] if a.no_n_quest else list(dict.fromkeys(a.n_quest_panels))
    kw = dict(show_pointwise=not a.no_pointwise, show_simultaneous=a.simultaneous, x_range=a.x_range)

    for ub in a.upperbound:
        u = censoring_label(ub)
        print(f"\n[INFO] upperbound={u}")
        models = load_models(a.models, a.split, a.modality, a.axis, a.threshold, ub, a.posthoc_folder)
        panels = []
        for source, names in (("time", time_panels), (N_QUEST, nq_panels)):
            if not names:
                continue
            if not any(m[source] is not None for m in models):
                print(f"[WARNING] no model has {source} binned metrics for upperbound={u}, "
                      "skipping those panels")
                continue
            check_consistency(models, source)
            panels += [(p, source) for p in names]
        if not panels:
            print(f"[WARNING] nothing to plot for upperbound={u}, skipping")
            continue

        out_dir = os.path.join(out_root, f"upperbound={u}")
        os.makedirs(out_dir, exist_ok=True)
        title = a.title or (f"{a.modality} · {a.split} · axis {a.axis} · "
                            f"threshold {a.threshold} · upper bound {u}")

        fig = plot_all(models, panels, ncols=a.ncols, title=title, **kw)
        fig.savefig(os.path.join(out_dir, f"all_panels.{a.format}"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        for panel, source in panels:
            prefix = a.axis if source == "time" else N_QUEST
            fig = plot_single(models, panel, source, title=title, **kw)
            fig.savefig(os.path.join(out_dir, f"{prefix}_{panel}.{a.format}"), dpi=150,
                        bbox_inches="tight")
            plt.close(fig)

        combined_table(models).to_csv(os.path.join(out_dir, "binned_metrics.csv"), index=False)
        with open(os.path.join(out_dir, "sources.txt"), "w") as f:
            for m in models:
                for source in ("time", N_QUEST):
                    res = m[source]
                    thr = res.attrs.get("threshold") if res is not None else None
                    f.write(f"{m['label']}\t{source}\t{m[f'{source}_path']}\tthreshold={thr}\n")
        print(f"[INFO] saved {len(panels) + 1} figures in {out_dir}")


if __name__ == "__main__":
    main()
