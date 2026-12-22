"""How the cases' predictions evolve with the years from diagnosis (case_dt or censoring_dt). Only cases are drawn.

A. Within-person change: mean change in log-odds of a case versus her own level before
   `baseline_dt`. Subject fixed effects (logit = subject + time bin) are used because different
   cases contribute to different bins: averaging the raw scores would mix a real change with a
   change in who is observed. The curve depends on the cases only, so it also contains what
   changes with time in everybody (age, questionnaire version, longer sequences). The reference
   is therefore not 0 but the same quantity in the controls: the change expected from time
   alone. The band is that of the gap between the two.
B. Sensitivity at a fixed specificity: in every bin the cut is the `specificity` quantile of
   the controls of that bin. Reference 1 - specificity = what an uninformative score gives.
   A drift shared by cases and controls moves the cut too, so it does not show up here.

Bands are simultaneous over the bins (sup-t, bootstrap over matched sets), so one can scan
the curve for the first change without a multiple-testing problem. The onset is the first
pre-diagnosis bin whose band is above the reference and stays above it up to diagnosis: when the
change becomes detectable with this sample, not when it begins.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .binned_metrics import _bands
from .calibration import logit

_CASE_COLOR = "#257de0"      # positives, as in the other plots


def _bin_edges(t, width):
    """Edges aligned at 0, so that no bin mixes pre- and post-diagnosis rows."""
    return np.arange(np.floor(t.min() / width), np.floor(t.max() / width) + 2) * width


def _within_person(d, bins, G, n_bins, weights):
    """Change versus column 0 (baseline) from logit = subject + bin, for each row of set weights.
    The within-subject normal equations are additive over sets, so each resample is one solve."""
    subject = pd.factorize(d["unique_id"])[0]
    S = subject.max() + 1
    N, Y = np.zeros((S, n_bins)), np.zeros((S, n_bins))
    np.add.at(N, (subject, bins), 1.0)
    np.add.at(Y, (subject, bins), d["_z"].to_numpy())
    n = N.sum(1, keepdims=True)
    A = N[:, :, None] * np.eye(n_bins) - N[:, :, None] * N[:, None, :] / n[:, :, None]
    b = Y - N * Y.sum(1, keepdims=True) / n
    set_of = np.zeros(S, dtype=int)
    set_of[subject] = d["_g"].to_numpy()
    A_set, b_set = np.zeros((G, n_bins, n_bins)), np.zeros((G, n_bins))
    np.add.at(A_set, set_of, A)
    np.add.at(b_set, set_of, b)
    A_w = np.tensordot(weights, A_set, axes=1)[:, 1:, 1:] + 1e-9 * np.eye(n_bins - 1)
    b_w = (weights @ b_set)[:, 1:]
    return np.linalg.solve(A_w, b_w[:, :, None])[:, :, 0]


def _sensitivity(z, y, g, weights, specificity):
    """Share of cases above the `specificity` quantile of the controls, per row of set weights."""
    order = np.argsort(z[y == 0])
    controls, g0 = z[y == 0][order], g[y == 0][order]
    out = np.empty(len(weights))
    for i in range(0, len(weights), 100):
        W = weights[i:i + 100]
        cum = np.cumsum(W[:, g0], axis=1)
        cut = controls[np.argmax(cum >= specificity * cum[:, -1:] - 1e-9, axis=1)]
        w1 = W[:, g[y == 1]]
        with np.errstate(invalid="ignore"):
            out[i:i + 100] = (w1 * (z[y == 1][None, :] > cut[:, None])).sum(1) / w1.sum(1)
    return out


def _onset(t):
    """Start of the first pre-diagnosis bin above the reference with all later ones above it too."""
    pre = t[t["bin_high"] <= 0].sort_values("bin_low")
    above = (pre["low"] > pre["reference"]).to_numpy()
    stays = np.logical_and.accumulate(above[::-1])[::-1]
    return float(pre["bin_low"].to_numpy()[stays][0]) if stays.any() else None


def case_evolution(df, baseline_dt=-10.0, bin_years=2.0, specificity=0.9, min_cases=20,
                   n_boot=2000, alpha=0.05, seed=0, time_column="case_dt"):
    """Table with one row per (panel, bin); onsets in df.attrs["onset"] (None = never).

    df needs unique_id, set, true_label, probability_1 (raw or calibrated) and time_column
    (years from diagnosis, negative before it)."""
    d = df.dropna(subset=[time_column, "probability_1"])
    if "has_modality_data" in d.columns:
        d = d[d["has_modality_data"].astype(bool)]
    d = d.assign(_z=logit(d["probability_1"]), _g=pd.factorize(d["set"])[0])
    G = int(d["_g"].max()) + 1
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(G), rng.multinomial(G, np.full(G, 1 / G), size=n_boot)]).astype(float)
    cases = d["true_label"] == 1
    edges = _bin_edges(d[time_column], bin_years)
    d["_bin"] = np.digitize(d[time_column], edges) - 1
    n_cases = d[cases].groupby("_bin")["unique_id"].nunique()
    bins = [int(k) for k in n_cases.index[n_cases >= min_cases]]

    def table(panel, ks, est, boot, reference):
        _, _, _, low, high, _ = _bands(est, boot, alpha)
        return pd.DataFrame({"panel": panel, "bin_low": edges[ks], "bin_high": edges[np.array(ks) + 1],
                             "n_cases": n_cases.loc[ks].to_numpy(), "estimate": est,
                             "low": low, "high": high, "reference": reference})
    tables = []

    # A: bins entirely before baseline_dt are pooled into column 0
    is_base = d[time_column] < baseline_dt
    later = [k for k in bins if edges[k] >= baseline_dt]
    n_base = d.loc[cases & is_base, "unique_id"].nunique()
    if n_base >= min_cases and later:
        column = d["_bin"].map({k: j + 1 for j, k in enumerate(later)}).where(~is_base, 0)
        change = {}
        for label in (1, 0):
            use = (d["true_label"] == label) & column.notna()
            change[label] = _within_person(d[use], column[use].astype(int).to_numpy(), G, len(later) + 1, weights)
        gap, expected = change[1] - change[0], change[0][0]
        t = table("within_person_change", later, gap[0], gap[1:], 0.0)
        for col in ("estimate", "low", "high", "reference"):      # gap -> scale of the cases' change
            t[col] += expected
        tables.append(t)
    else:
        print(f"[case evolution] {n_base} cases before baseline_dt={baseline_dt}: within-person panel skipped")

    # B
    if bins:
        S = np.column_stack([_sensitivity(d.loc[d["_bin"] == k, "_z"].to_numpy(),
                                          d.loc[d["_bin"] == k, "true_label"].to_numpy(),
                                          d.loc[d["_bin"] == k, "_g"].to_numpy(), weights, specificity) for k in bins])
        t = table("sensitivity", bins, S[0], S[1:], 1 - specificity)
        tables.append(t.assign(low=t["low"].clip(0, 1), high=t["high"].clip(0, 1)))
    if not tables:
        raise ValueError(f"no time bin with at least {min_cases} cases")
    res = pd.concat(tables, ignore_index=True)
    res.attrs.update(baseline_dt=baseline_dt, n_baseline=int(n_base), specificity=specificity, time_column=time_column,
                     onset={p: _onset(t) for p, t in res.groupby("panel")})
    return res


def plot_case_evolution(res, title=None):
    import matplotlib.pyplot as plt
    a = res.attrs
    labels = {"within_person_change": ("Change in each case's log-odds vs her own baseline",
                                       "change in log-odds", "expected from\ntime alone"),
              "sensitivity": (f"Share of cases detected at {a['specificity']:.0%} specificity",
                              "sensitivity", "chance")}
    panels = [p for p in labels if (res["panel"] == p).any()]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 3.3 * len(panels) + 0.5), sharex=True, squeeze=False)
    x_min, x_max = res["bin_low"].min(), res["bin_high"].max()
    for ax, panel in zip(axes[:, 0], panels):
        t = res[res["panel"] == panel].sort_values("bin_low")
        heading, ylabel, ref_name = labels[panel]
        x, ref = (t["bin_low"] + t["bin_high"]) / 2, t["reference"]
        ax.fill_between(x, t["low"], t["high"], color=_CASE_COLOR, alpha=0.18, lw=0)
        ax.plot(x, t["estimate"], color=_CASE_COLOR, lw=2, marker="o", ms=6)
        ax.plot(x, ref, color="0.35", lw=1.2, ls="--")
        ax.annotate(ref_name, (1.01, ref.iloc[-1]), xycoords=("axes fraction", "data"), va="center", fontsize=8.5, color="0.35")
        if panel == "within_person_change":
            ax.axvspan(x_min, a["baseline_dt"], color="0.93", lw=0, zorder=0)
            ax.text((x_min + a["baseline_dt"]) / 2, 0.93, f"baseline\n({a['n_baseline']} cases)", fontsize=8.5,
                    color="0.35", ha="center", va="top", transform=ax.get_xaxis_transform())
        ax.axvline(0, color="0.6", lw=1)
        onset = a["onset"][panel]
        if onset is not None:
            ax.axvline(onset, color="0.15", lw=1.2, ls=":")
        found = "not detected before diagnosis" if onset is None else f"detectable from {onset:g} years"
        ax.set_title(f"{heading}: {found}", fontsize=10, loc="left")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="0.92", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlim(x_min, x_max)
    axes[-1, 0].set_xlabel(f"years from diagnosis ({a['time_column']})")
    if title:
        fig.suptitle(title, fontsize=10.5, x=0.01, ha="left")
    note = "band: 95% simultaneous, bootstrap over matched sets · dotted: first bin whose band stays above the dashed reference"
    fig.text(0.01, 0.008, note, fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig
