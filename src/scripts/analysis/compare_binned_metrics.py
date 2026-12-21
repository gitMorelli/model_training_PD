"""Overlay the binned metrics of several models on one figure.

post_hoc_analysis.process_single saves, for every run and modality,

    <run_dir>/evaluation_on_<split>/<modality>/posthoc_analysis/axis_<axis>/
        binned_metrics/threshold_<t>/binned_metrics_upperbound=<u>.npz

(the output of `binned_metrics`, written by plot_binned_metrics(data_path=...)).
This script loads that file from several runs for the SAME split, modality,
time axis, threshold and censoring upper bound, and draws all models on the
same panels (one panel per metric, plus an optional support panel).

    python -m src.scripts.analysis.compare_binned_metrics \
        --models FE=/home/.../trained_models/cv_xgb/v_16 \
                 convnext=/home/.../convnext_tiny_model_results/checkpoints_2/v_2 \
        --modality X_window+digit_window+text_window --split val --axis case_dt \
        --threshold youden --upperbound 0 \
        --metrics roc_auc matched_cindex lr_plus lr_minus

A model is given as LABEL=PATH (or just PATH, then the label is built from the
path). PATH can be:
    - a run folder (the `input_folder` of post_hoc_analysis, holding evaluation_on_<split>/)
    - a modality folder (evaluation_on_<split>/<modality>, or the single-file case
      of post_hoc_analysis where posthoc_analysis/ sits directly in the folder)
    - an .npz file saved by plot_binned_metrics (used as is)
Give several --upperbound values to get one figure per value.

Outputs (in --out_dir):
    binned_metrics_comparison_upperbound=<u>.png   the overlay
    binned_metrics_comparison_upperbound=<u>.csv   all loaded rows, with a `model` column
    sources_upperbound=<u>.txt                     which .npz each model came from

Each model keeps its own threshold (the one post_hoc_analysis chose on val for
that model), so LR+ / LR- compare models at their own operating points; the
threshold is shown in the legend of those panels. Bin edges are computed per
model from its own data range, so they can differ slightly between models; a
warning is printed when they do.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from src.utils.evaluation.binned_metrics import ALL_METRICS, load_binned_metrics
from src.utils.model_comparison.loading import binned_metrics_path, censoring_label

# fixed categorical order (validated light palette): model i always gets slot i
MODEL_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600",
                "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")

YLABELS = {"mean_0": "mean signal, negatives", "mean_1": "mean signal, positives",
           "difference": "Δ mean (positive − negative)", "roc_auc": "ROC AUC",
           "matched_cindex": "matched C-index", "lr_plus": "LR+", "lr_minus": "LR−"}
REFERENCE = {"difference": 0.0, "roc_auc": 0.5, "matched_cindex": 0.5,
             "lr_plus": 1.0, "lr_minus": 1.0}
LOG_METRICS = ("lr_plus", "lr_minus")
THRESHOLD_METRICS = ("lr_plus", "lr_minus")  # depend on each model's threshold
XLABELS = {"case_dt": "years from diagnosis", "censoring_dt": "years before censoring",
           "age": "age (years)"}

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


def candidate_paths(path, split, modality, axis, threshold, upperbound):
    """Where the .npz can be, from the most to the least specific layout."""
    if path.endswith(".npz"):
        return [path]
    u = censoring_label(upperbound)
    in_modality_dir = os.path.join(path, "posthoc_analysis", f"axis_{axis}", "binned_metrics",
                                   f"threshold_{threshold}", f"binned_metrics_upperbound={u}.npz")
    return [binned_metrics_path(path, split, modality, axis, threshold, upperbound),
            in_modality_dir]


def load_models(model_specs, split, modality, axis, threshold, upperbound):
    """[(label, res, npz_path)] for the models that have the file; warns for the others."""
    loaded, labels = [], set()
    for spec in model_specs:
        label, path = parse_model_spec(spec)
        if label in labels:
            raise ValueError(f"duplicate model label {label!r}; use LABEL=PATH to name them")
        labels.add(label)
        candidates = candidate_paths(path, split, modality, axis, threshold, upperbound)
        found = next((c for c in candidates if os.path.isfile(c)), None)
        if found is None:
            print(f"[WARNING] {label}: no binned metrics found, looked for:\n    "
                  + "\n    ".join(candidates))
            continue
        res = load_binned_metrics(found)
        print(f"[INFO] {label}: loaded {found} "
              f"(threshold {res.attrs.get('threshold', float('nan')):.4g}, "
              f"{res.attrs.get('n_groups', '?')} groups)")
        loaded.append((label, res, found))
    return loaded


def check_consistency(loaded):
    """Warn when the runs were binned or set up differently."""
    def attr(k):
        return {lab: res.attrs.get(k) for lab, res, _ in loaded}

    for key in ("time_column", "signal_column", "alpha", "n_steps"):
        values = attr(key)
        if len(set(map(str, values.values()))) > 1:
            print(f"[WARNING] '{key}' differs between models: {values}")
    widths = {lab: v for lab, v in attr("bin_width").items() if v is not None}
    if widths and np.ptp(list(widths.values())) > 1e-3 * max(abs(w) for w in widths.values()):
        print(f"[WARNING] bin edges differ between models (bin width {widths}); "
              "curves are drawn at each model's own bin centers")
    groups = attr("n_groups")
    if len(set(groups.values())) > 1:
        print(f"[WARNING] number of case-control groups differs between models: {groups} "
              "(different subjects contribute; compare with care)")


def bin_counts(res):
    bc = res.attrs.get("bin_counts")
    if bc is not None:
        return pd.DataFrame(bc)
    return res.drop_duplicates("_bin").sort_values("center")[["center", "n_0", "n_1"]]


# MARK: plotting
def plot_comparison(loaded, metrics, show_pointwise=True, show_simultaneous=False,
                    show_counts=True, ncols=2, panel_size=(5.0, 3.2), title=None,
                    x_range=None, xlabel=None):
    panels = list(metrics) + (["counts"] if show_counts else [])
    ncols = max(1, min(ncols, len(panels)))
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, sharex=True, squeeze=False,
                             figsize=(panel_size[0] * ncols, panel_size[1] * nrows))
    axes = axes.ravel()
    colors = {lab: MODEL_COLORS[i % len(MODEL_COLORS)] for i, (lab, _, _) in enumerate(loaded)}
    if len(loaded) > len(MODEL_COLORS):
        print(f"[WARNING] more than {len(MODEL_COLORS)} models: colors repeat")

    for ax, p in zip(axes, panels):
        if p == "counts":
            for lab, res, _ in loaded:
                bc = bin_counts(res)
                ax.plot(bc["center"], bc["n_1"], "o-", color=colors[lab], ms=3, lw=1.5)
                ax.plot(bc["center"], bc["n_0"], "s--", color=colors[lab], ms=3, lw=1.2)
            ax.set_ylim(bottom=0)
            ax.set_ylabel("rows per bin")
            style_key = [Line2D([], [], color="0.35", ls="-", marker="o", ms=3, label="positives"),
                         Line2D([], [], color="0.35", ls="--", marker="s", ms=3, label="negatives")]
            ax.legend(handles=style_key, frameon=False, fontsize=8, loc="best")
        else:
            for lab, res, _ in loaded:
                d = res[res["metric"] == p].sort_values("center")
                if d.empty:
                    print(f"[WARNING] {lab}: no '{p}' rows")
                    continue
                col = colors[lab]
                name = lab
                if p in THRESHOLD_METRICS and "threshold" in res.attrs:
                    name = f"{lab} (thr {res.attrs['threshold']:.3g})"
                ax.plot(d["center"], d["estimate"], "o-", color=col, ms=3.5, lw=1.6, label=name)
                if show_pointwise:
                    ax.fill_between(d["center"], d["ci_low"], d["ci_high"],
                                    color=col, alpha=0.15, lw=0)
                if show_simultaneous:
                    ax.plot(d["center"], d["sim_low"], "--", color=col, lw=0.8)
                    ax.plot(d["center"], d["sim_high"], "--", color=col, lw=0.8)
            if p in REFERENCE:
                ax.axhline(REFERENCE[p], color="0.5", lw=0.8, ls=":")
            if p in LOG_METRICS:
                ax.set_yscale("log")
            ax.set_ylabel(YLABELS[p])
            ax.legend(frameon=False, fontsize=8, loc="best")
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        if x_range is not None:
            ax.set_xlim(*x_range)

    for ax in axes[len(panels):]:
        ax.set_visible(False)
    time_column = loaded[0][1].attrs.get("time_column", "time")
    for c in range(ncols):
        col_axes = [axes[r * ncols + c] for r in range(nrows) if r * ncols + c < len(panels)]
        if col_axes:
            col_axes[-1].set_xlabel(xlabel or XLABELS.get(time_column, time_column))
            col_axes[-1].xaxis.set_tick_params(labelbottom=True)

    alpha = loaded[0][1].attrs.get("alpha", 0.05)
    lvl = f"{100 * (1 - alpha):g}%"
    note = []
    if show_pointwise:
        note.append(f"shaded: pointwise {lvl} CI")
    if show_simultaneous:
        note.append(f"dashed: simultaneous {lvl} band")
    fig.suptitle(title or "", fontsize=11)
    fig.text(0.99, 0.005, " · ".join(note), ha="right", va="bottom", fontsize=7.5, color="0.4")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96 if title else 1))
    return fig, axes


def combined_table(loaded):
    frames = []
    for lab, res, path in loaded:
        d = res.copy()
        d.insert(0, "model", lab)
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
    p.add_argument("--upperbound", nargs="+", default=["0"],
                   help="censoring upper bound(s) of the saved files, e.g. -5 0 inf")
    p.add_argument("--metrics", nargs="+", default=["roc_auc", "matched_cindex", "lr_plus", "lr_minus"],
                   choices=list(ALL_METRICS))
    p.add_argument("--no_counts", action="store_true", help="hide the rows-per-bin panel")
    p.add_argument("--no_pointwise", action="store_true", help="hide the pointwise CI")
    p.add_argument("--simultaneous", action="store_true", help="draw the simultaneous bands")
    p.add_argument("--ncols", type=int, default=2)
    p.add_argument("--x_range", type=float, nargs=2, default=None, metavar=("MIN", "MAX"))
    p.add_argument("--title", default=None, help="default: built from the settings")
    p.add_argument("--out_dir", default=None,
                   help="default: ./binned_metrics_comparison/<split>/<modality>/axis_<axis>/threshold_<t>")
    p.add_argument("--format", default="png", help="png, pdf, svg")
    return p.parse_args()


def main():
    a = get_args()
    out_dir = a.out_dir or os.path.join("binned_metrics_comparison", a.split, a.modality,
                                        f"axis_{a.axis}", f"threshold_{a.threshold}")
    os.makedirs(out_dir, exist_ok=True)

    for ub in a.upperbound:
        u = censoring_label(ub)
        print(f"\n[INFO] upperbound={u}")
        loaded = load_models(a.models, a.split, a.modality, a.axis, a.threshold, ub)
        if not loaded:
            print(f"[WARNING] no model has binned metrics for upperbound={u}, skipping")
            continue
        check_consistency(loaded)

        title = a.title or (f"{a.modality} · {a.split} · axis {a.axis} · "
                            f"threshold {a.threshold} · upper bound {u}")
        fig, _ = plot_comparison(loaded, a.metrics, show_pointwise=not a.no_pointwise,
                                 show_simultaneous=a.simultaneous, show_counts=not a.no_counts,
                                 ncols=a.ncols, title=title, x_range=a.x_range)
        stem = f"binned_metrics_comparison_upperbound={u}"
        fig_path = os.path.join(out_dir, f"{stem}.{a.format}")
        fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        combined_table(loaded).to_csv(os.path.join(out_dir, f"{stem}.csv"), index=False)
        with open(os.path.join(out_dir, f"sources_upperbound={u}.txt"), "w") as f:
            for lab, res, path in loaded:
                f.write(f"{lab}\t{path}\tthreshold={res.attrs.get('threshold')}\n")
        print(f"[INFO] saved {fig_path}")


if __name__ == "__main__":
    main()
