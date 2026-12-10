"""Evaluation of the discrete-time risk model from its per-step predictions.

Input: the per_step_predictions.csv written by PD_model_evaluation.py for a risk
model (one row per image: unique_id, slot, true_label, time, hazard_0..hazard_{K-1},
...) and the risk_intervals.json written next to it (interval_cuts, horizon).

Analyses (each saved as <name>.csv and <name>.png, plus summary.json):
  1. auc_by_years_before_dx  AUC of the horizon risk for case images grouped by
     years before diagnosis, against (a) all control images and (b) control images
     at the same distance from their index date.
  2. auc_by_horizon          ROC-AUC and PR-AUC of the risk within H years, for every
     cut H, with time-aware labels (as the val_h{H} training metrics).
  3. km_by_risk_quartile     Kaplan-Meier curves of time to diagnosis by quartile of
     the horizon risk; hazard ratio of the top vs bottom quartile (Cox, group only).
  4. timing_heatmap          for case images, where the model puts the diagnosis:
     mean predicted share per interval, by the interval the diagnosis really fell in.
Every interval is a subject-level (cluster) bootstrap over ident_projet, since a
person contributes several images (and can appear in several matched sets).

Conventions match the training code (losses/risk.py): intervals are [a, b);
time is years from the questionnaire to diagnosis (cases) or censoring (controls);
rows with a negative or missing time are left out and counted in summary.json.
Absolute risks are not population risks (case-control sampling, pos_weight), so
there is no calibration plot: compare groups and rankings only.
"""
from __future__ import annotations

import json
import math
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ---- palette (validated: categorical slots 1-2; ordinal blue ramp for the quartiles) ----
BLUE, ORANGE = "#257de0", "#f47230"
QUARTILE_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]      # low -> high risk
SEQ_CMAP_STEPS = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---------------------------------------------------------------------------- loading
def load_step_table(pred_csv: str, intervals_json: Optional[str] = None,
                    cuts: Optional[Sequence[float]] = None, horizon: Optional[float] = None,
                    require_present: bool = True) -> Tuple[pd.DataFrame, List[float], float, dict]:
    """-> (rows usable for the analysis, cuts, horizon, counts of rows left out)."""
    df = pd.read_csv(pred_csv)
    meta = {}
    if intervals_json is None:
        candidate = os.path.join(os.path.dirname(pred_csv), "risk_intervals.json")
        intervals_json = candidate if os.path.exists(candidate) else None
    if intervals_json is not None:
        with open(intervals_json) as f:
            meta = json.load(f)
    cuts = [float(c) for c in (cuts if cuts is not None else meta.get("interval_cuts", []))]
    if not cuts:
        raise ValueError("interval cuts unknown: pass risk_intervals.json or --cuts")
    horizon = float(horizon if horizon is not None else meta.get("horizon", 10.0))
    horizon_index(cuts, horizon)

    hazard_cols = sorted((c for c in df.columns if c.startswith("hazard_")), key=lambda c: int(c.split("_")[1]))
    if len(hazard_cols) != len(cuts) + 1:
        raise ValueError(f"{len(hazard_cols)} hazard columns for {len(cuts)} cuts (expected {len(cuts) + 1}); "
                         "is this the per-step table of a risk model, with the matching risk_intervals.json?")
    for col in ("unique_id", "true_label", "time"):
        if col not in df.columns:
            raise ValueError(f"column {col!r} missing from {pred_csv}")

    n_rows = len(df)
    left_out = {}
    if require_present and "has_modality_data" in df.columns:
        keep = df["has_modality_data"].astype(bool)
        left_out["no_modality_data"] = int((~keep).sum())
        df = df[keep]
    missing = ~np.isfinite(df["time"].astype(float))
    left_out["missing_time"] = int(missing.sum())
    df = df[~missing]
    negative = df["time"] < 0
    left_out["after_diagnosis_or_index"] = int(negative.sum())
    df = df[~negative].copy()

    df["event"] = df["true_label"].astype(int)
    df["ident_projet"] = df["unique_id"].astype(str).str.split("_").str[0]
    df["set_id"] = df["unique_id"].astype(str).str.split("_").str[1]
    df.attrs["hazard_cols"] = hazard_cols
    left_out["rows_in_file"] = n_rows
    left_out["rows_used"] = len(df)
    return df.reset_index(drop=True), cuts, horizon, left_out


# ---------------------------------------------------------------------------- risk maths
def horizon_index(cuts: Sequence[float], horizon: float) -> int:
    for i, c in enumerate(cuts):
        if math.isclose(float(c), float(horizon)):
            return i + 1
    raise ValueError(f"horizon {horizon} must be one of the cuts {list(cuts)}")


def interval_names(cuts: Sequence[float]) -> List[str]:
    edges = [0.0] + list(cuts)
    return [f"{a:g}-{b:g}" for a, b in zip(edges, edges[1:])] + [f"{edges[-1]:g}+"]


def interval_index(time: np.ndarray, cuts: Sequence[float]) -> np.ndarray:
    """[cuts[i-1], cuts[i]) -> i, same as torch.bucketize(..., right=True) in training."""
    return np.searchsorted(np.asarray(cuts, dtype=float), np.asarray(time, dtype=float), side="right")


def hazards(df: pd.DataFrame) -> np.ndarray:
    return df[df.attrs["hazard_cols"]].to_numpy(dtype=float)


def risk_within(haz: np.ndarray, cuts: Sequence[float], horizon: float) -> np.ndarray:
    """P(diagnosis within `horizon` years) = 1 - prod over the intervals before it of (1 - h)."""
    n = horizon_index(cuts, horizon)
    return 1.0 - np.prod(1.0 - haz[:, :n], axis=1)


def interval_mass(haz: np.ndarray) -> np.ndarray:
    """P(diagnosis in interval k) = h_k * prod_{j<k} (1 - h_j), shape (N, K)."""
    surv_before = np.cumprod(np.concatenate([np.ones((len(haz), 1)), 1.0 - haz[:, :-1]], axis=1), axis=1)
    return surv_before * haz


def horizon_labels(event: np.ndarray, time: np.ndarray, horizon: float) -> Tuple[np.ndarray, np.ndarray]:
    """Same rule as the val_h{H} metrics: positive = event and time < H; negative =
    time >= H; left out = censored before H. -> (labels, keep)."""
    event = np.asarray(event).astype(bool)
    time = np.asarray(time, dtype=float)
    pos = event & (time < horizon)
    neg = time >= horizon
    return pos.astype(int), pos | neg


# ---------------------------------------------------------------------------- statistics
def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC with ties counted as 1/2; NaN without both classes."""
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(np.asarray(s, dtype=float)).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Step-wise average precision (sklearn's definition); NaN without positives."""
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    order = np.argsort(-np.asarray(s, dtype=float), kind="mergesort")
    s_sorted, y_sorted = np.asarray(s, dtype=float)[order], y[order]
    last_of_tie = np.r_[np.diff(s_sorted) != 0, True]          # thresholds at distinct scores
    tp = np.cumsum(y_sorted)[last_of_tie]
    fp = np.cumsum(1 - y_sorted)[last_of_tie]
    precision, recall = tp / (tp + fp), tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def kaplan_meier(time: np.ndarray, event: np.ndarray, return_at_risk: bool = False):
    """-> (event times with 0 prepended, share still undiagnosed just after each
    [, number at risk at each of those times])."""
    time, event = np.asarray(time, dtype=float), np.asarray(event).astype(bool)
    t_events = np.unique(time[event])
    surv, at_risk_list, s = [1.0], [len(time)], 1.0
    for t in t_events:
        at_risk = np.sum(time >= t)
        d = np.sum((time == t) & event)
        s *= 1.0 - d / at_risk
        surv.append(s)
        at_risk_list.append(int(at_risk))
    if return_at_risk:
        return np.r_[0.0, t_events], np.asarray(surv), np.asarray(at_risk_list)
    return np.r_[0.0, t_events], np.asarray(surv)


def cox_hazard_ratio(time_a, event_a, time_b, event_b, max_iter: int = 50) -> float:
    """Hazard ratio of group a vs b from a Cox model with the group as its only covariate
    (Breslow ties), fitted by Newton's method. NaN if a group has no events."""
    time = np.r_[time_a, time_b].astype(float)
    event = np.r_[event_a, event_b].astype(bool)
    in_a = np.r_[np.ones(len(time_a), bool), np.zeros(len(time_b), bool)]
    if not (event & in_a).any() or not (event & ~in_a).any():
        return float("nan")
    t_ev = np.unique(time[event])
    order = np.sort(time)
    order_a = np.sort(time[in_a])
    n = len(time) - np.searchsorted(order, t_ev, side="left")            # at risk at each event time
    n_a = in_a.sum() - np.searchsorted(order_a, t_ev, side="left")
    d = np.array([np.sum((time == t) & event) for t in t_ev])
    d_a = np.array([np.sum((time == t) & event & in_a) for t in t_ev])
    beta = 0.0
    for _ in range(max_iter):
        w = n_a * math.exp(beta)
        s0 = (n - n_a) + w
        score = np.sum(d_a - d * w / s0)
        info = np.sum(d * w * (n - n_a) / s0 ** 2)
        if info <= 0:
            return float("nan")
        step = score / info
        beta += step
        if abs(step) < 1e-9:
            break
    return float(math.exp(beta))


class ClusterBootstrap:
    """Resamples whole subjects (ident_projet) with replacement."""

    def __init__(self, df: pd.DataFrame, n_boot: int = 500, seed: int = 0, cluster_col: str = "ident_projet"):
        self.df = df
        self.n_boot = n_boot
        groups = df.groupby(cluster_col).indices
        self.members = list(groups.values())
        rng = np.random.default_rng(seed)
        self.draws = [rng.integers(0, len(self.members), len(self.members)) for _ in range(n_boot)]

    def samples(self):
        for draw in self.draws:
            yield np.concatenate([self.members[i] for i in draw])

    def interval(self, stat: Callable[[np.ndarray], float]) -> Tuple[float, float, float]:
        """-> (estimate on all rows, 2.5th, 97.5th percentile). `stat` gets row indices."""
        point = stat(np.arange(len(self.df)))
        values = np.array([stat(idx) for idx in self.samples()], dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < max(20, self.n_boot // 10):
            return point, float("nan"), float("nan")
        return point, float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


# ---------------------------------------------------------------------------- analyses
def auc_by_years_before_dx(df, cuts, horizon, boot: ClusterBootstrap) -> pd.DataFrame:
    """Case images per interval of years before diagnosis vs control images."""
    score = risk_within(hazards(df), cuts, horizon)
    bins = interval_index(df["time"].to_numpy(), cuts)
    event = df["event"].to_numpy().astype(bool)
    rows = []
    for k, name in enumerate(interval_names(cuts)):
        cases_k = event & (bins == k)
        for comparison, controls in (("all controls", ~event), ("controls at same time to index", ~event & (bins == k))):
            def stat(idx, cases_k=cases_k, controls=controls):
                sel = idx[cases_k[idx] | controls[idx]]
                return roc_auc(cases_k[sel], score[sel])
            est, lo, hi = boot.interval(stat)
            rows.append(dict(years_before_dx=name, comparison=comparison, auc=est, ci_low=lo, ci_high=hi,
                             n_case_images=int(cases_k.sum()), n_control_images=int(controls.sum()),
                             n_case_subjects=int(df.loc[cases_k, "ident_projet"].nunique())))
    return pd.DataFrame(rows)


def auc_by_horizon(df, cuts, boot: ClusterBootstrap) -> pd.DataFrame:
    haz, event, time = hazards(df), df["event"].to_numpy(), df["time"].to_numpy()
    rows = []
    for h in cuts:
        score = risk_within(haz, cuts, h)
        labels, keep = horizon_labels(event, time, h)
        row = dict(horizon_years=h, n_pos=int(labels[keep].sum()), n_used=int(keep.sum()),
                   n_left_out=int((~keep).sum()))
        for name, fn in (("roc_auc", roc_auc), ("pr_auc", average_precision)):
            est, lo, hi = boot.interval(lambda idx: fn(labels[idx][keep[idx]], score[idx][keep[idx]]))
            row.update({name: est, f"{name}_ci_low": lo, f"{name}_ci_high": hi})
        row["pr_auc_chance"] = row["n_pos"] / row["n_used"] if row["n_used"] else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def km_by_risk_quartile(df, cuts, horizon, boot: ClusterBootstrap, min_at_risk: int = 10):
    """-> (curves DataFrame, summary dict with the top-vs-bottom hazard ratio).
    Each curve stops once fewer than `min_at_risk` images remain at risk (the tail of a
    Kaplan-Meier curve is otherwise driven by one or two images)."""
    score = risk_within(hazards(df), cuts, horizon)
    quartile = pd.qcut(pd.Series(score).rank(method="first"), 4, labels=False).to_numpy()
    time, event = df["time"].to_numpy(), df["event"].to_numpy().astype(bool)
    curves = []
    for q in range(4):
        m = quartile == q
        t, s, n_risk = kaplan_meier(time[m], event[m], return_at_risk=True)
        shown = n_risk >= min_at_risk
        curves.append(pd.DataFrame(dict(quartile=q + 1, time=t[shown], share_undiagnosed=s[shown],
                                        at_risk=n_risk[shown], n_images=int(m.sum()),
                                        n_events=int(event[m].sum()))))

    def hr(idx):
        top, bottom = idx[quartile[idx] == 3], idx[quartile[idx] == 0]
        return cox_hazard_ratio(time[top], event[top], time[bottom], event[bottom])
    est, lo, hi = boot.interval(hr)
    edges = [float(np.min(score))] + [float(np.max(score[quartile == q])) for q in range(4)]
    return pd.concat(curves, ignore_index=True), dict(hazard_ratio_top_vs_bottom=est, ci_low=lo, ci_high=hi,
                                                      quartile_score_edges=edges, min_at_risk=min_at_risk)


def timing_heatmap(df, cuts) -> pd.DataFrame:
    """Rows: interval the diagnosis really fell in (case images) and a controls row.
    Columns: mean predicted share of the diagnosis in each interval, given diagnosis."""
    mass = interval_mass(hazards(df))
    share = mass / np.clip(mass.sum(axis=1, keepdims=True), 1e-12, None)
    names = interval_names(cuts)
    bins = interval_index(df["time"].to_numpy(), cuts)
    event = df["event"].to_numpy().astype(bool)
    rows = []
    for k, name in enumerate(names):
        m = event & (bins == k)
        rows.append(dict(actual=f"cases {name}", n_images=int(m.sum()),
                         **{f"pred {n}": (share[m, j].mean() if m.any() else np.nan) for j, n in enumerate(names)}))
    m = ~event
    rows.append(dict(actual="controls", n_images=int(m.sum()),
                     **{f"pred {n}": (share[m, j].mean() if m.any() else np.nan) for j, n in enumerate(names)}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- figures
def _style(ax, xlabel, ylabel):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)


def _finish(fig, title, subtitle, path):
    """Title and wrapped subtitle at fixed distances from the top; axes laid out below them."""
    import textwrap
    import matplotlib.pyplot as plt
    w, h = fig.get_size_inches()
    sub = textwrap.fill(subtitle, width=int(w * 15))
    n_lines = sub.count("\n") + 1
    fig.text(0.015, 1 - 0.12 / h, title, ha="left", va="top", color=INK, fontsize=12, fontweight="bold")
    fig.text(0.015, 1 - 0.40 / h, sub, ha="left", va="top", color=INK_2, fontsize=9, linespacing=1.3)
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.55 + 0.17 * n_lines) / h))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_auc_by_years(table: pd.DataFrame, horizon: float, path: str):
    import matplotlib.pyplot as plt
    names = list(dict.fromkeys(table["years_before_dx"]))
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for (comparison, color, dx) in (("all controls", BLUE, -0.08), ("controls at same time to index", ORANGE, 0.08)):
        t = table[table["comparison"] == comparison].set_index("years_before_dx").loc[names]
        ax.plot(x + dx, t["auc"], color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, label=f"vs {comparison}", zorder=3)
        ax.vlines(x + dx, t["ci_low"], t["ci_high"], color=color, linewidth=2, alpha=0.6, zorder=2)
    n_cases = table[table["comparison"] == "all controls"].set_index("years_before_dx").loc[names, "n_case_images"]
    ax.set_xticks(x, [f"{n}\n(n={c})" for n, c in zip(names, n_cases)])
    ax.axhline(0.5, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_ylim(0.3, 1.0)
    ax.set_xlim(-0.5, len(names) - 0.2)
    _style(ax, "Years from questionnaire to diagnosis (case images)", "ROC-AUC")
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    _finish(fig, "How early is PD detectable?",
           f"AUC of the {horizon:g}-year risk: case images grouped by years to diagnosis, against control "
           "images. Bars: 95% subject-bootstrap intervals. Dashed: chance. Bins with few case images are unreliable.", path)


def plot_auc_by_horizon(table: pd.DataFrame, path: str):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    x = table["horizon_years"].to_numpy()
    for ax, metric, label in ((axes[0], "roc_auc", "ROC-AUC"), (axes[1], "pr_auc", "PR-AUC")):
        ax.plot(x, table[metric], color=BLUE, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.vlines(x, table[f"{metric}_ci_low"], table[f"{metric}_ci_high"], color=BLUE, linewidth=2, alpha=0.6)
        if metric == "roc_auc":
            ax.axhline(0.5, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
        else:
            ax.plot(x, table["pr_auc_chance"], color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_ylim(0, 1)
        ax.set_xticks(x, [f"{xi:g}\n{p}/{u}" for xi, p, u in zip(x, table["n_pos"], table["n_used"])])
        _style(ax, "Horizon H (years)", label)
    _finish(fig, "Discrimination by horizon",
           "Positive: diagnosed within H years of the image. Negative: diagnosed later, or PD-free for at least "
           "H years. Under each H: positive / usable images (controls censored before H are left out). "
           "Dashed: chance.", path)


def plot_km(curves: pd.DataFrame, summary: dict, horizon: float, path: str):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for q in range(1, 5):
        c = curves[curves["quartile"] == q]
        name = {1: "Q1 lowest risk", 4: "Q4 highest risk"}.get(q, f"Q{q}")
        ax.step(c["time"], c["share_undiagnosed"], where="post", color=QUARTILE_RAMP[q - 1], linewidth=2,
                label=f"{name} ({int(c['n_events'].iloc[0])} cases / {int(c['n_images'].iloc[0])} images)")
        ax.annotate(f"Q{q}", (c["time"].iloc[-1], c["share_undiagnosed"].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    _style(ax, "Years after the questionnaire", "Share still undiagnosed")
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    hr, lo, hi = summary["hazard_ratio_top_vs_bottom"], summary["ci_low"], summary["ci_high"]
    _finish(fig, f"Time to diagnosis by quartile of {horizon:g}-year risk",
           f"Kaplan-Meier on images; hazard ratio Q4 vs Q1 = {hr:.2f} (95% subject bootstrap {lo:.2f}-{hi:.2f}). "
           f"Shares are within this case-control sample, not population risks. "
           f"Curves stop when fewer than {summary['min_at_risk']} images remain at risk.", path)


def plot_timing_heatmap(table: pd.DataFrame, path: str):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cols = [c for c in table.columns if c.startswith("pred ")]
    values = table[cols].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 2.5, 0.55 * len(table) + 1.8))
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_CMAP_STEPS)
    im = ax.imshow(values, cmap=cmap, vmin=0, vmax=max(np.nanmax(values), 1e-9), aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if np.isfinite(v):
                dark = v > 0.55 * np.nanmax(values)
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if dark else INK)
    ax.set_xticks(range(len(cols)), [c.removeprefix("pred ") for c in cols], fontsize=9, color=INK_2)
    ax.set_yticks(range(len(table)), [f"{a} (n={n})" for a, n in zip(table["actual"], table["n_images"])],
                  fontsize=9, color=INK_2)
    ax.set_xlabel("Predicted interval of diagnosis (years after the image)", color=INK_2, fontsize=10)
    ax.set_ylabel("Actual interval", color=INK_2, fontsize=10)
    for side in ax.spines.values():
        side.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=8, colors=INK_2)
    cb.outline.set_visible(False)
    _finish(fig, "Does the model know when?",
           "Mean predicted share of the diagnosis in each interval, given a diagnosis. A dark diagonal means the "
           "model has learned when, not only whether.", path)


# ---------------------------------------------------------------------------- driver
def run_risk_analysis(pred_csv: str, out_dir: Optional[str] = None, intervals_json: Optional[str] = None,
                      cuts: Optional[Sequence[float]] = None, horizon: Optional[float] = None,
                      n_boot: int = 500, seed: int = 0, require_present: bool = True) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    df, cuts, horizon, left_out = load_step_table(pred_csv, intervals_json, cuts, horizon, require_present)
    out_dir = out_dir or os.path.join(os.path.dirname(pred_csv), "risk_analysis")
    os.makedirs(out_dir, exist_ok=True)
    boot = ClusterBootstrap(df, n_boot=n_boot, seed=seed)

    by_years = auc_by_years_before_dx(df, cuts, horizon, boot)
    by_years.to_csv(os.path.join(out_dir, "auc_by_years_before_dx.csv"), index=False)
    plot_auc_by_years(by_years, horizon, os.path.join(out_dir, "auc_by_years_before_dx.png"))

    by_horizon = auc_by_horizon(df, cuts, boot)
    by_horizon.to_csv(os.path.join(out_dir, "auc_by_horizon.csv"), index=False)
    plot_auc_by_horizon(by_horizon, os.path.join(out_dir, "auc_by_horizon.png"))

    curves, km_summary = km_by_risk_quartile(df, cuts, horizon, boot)
    curves.to_csv(os.path.join(out_dir, "km_by_risk_quartile.csv"), index=False)
    plot_km(curves, km_summary, horizon, os.path.join(out_dir, "km_by_risk_quartile.png"))

    timing = timing_heatmap(df, cuts)
    timing.to_csv(os.path.join(out_dir, "timing_heatmap.csv"), index=False)
    plot_timing_heatmap(timing, os.path.join(out_dir, "timing_heatmap.png"))

    summary = dict(source=os.path.abspath(pred_csv), interval_cuts=cuts, horizon=horizon,
                   n_boot=n_boot, seed=seed, rows=left_out,
                   n_subjects=int(df["ident_projet"].nunique()),
                   n_case_images=int(df["event"].sum()), n_control_images=int((df["event"] == 0).sum()),
                   auc_by_horizon=by_horizon.to_dict(orient="records"),
                   km=km_summary)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    return summary
