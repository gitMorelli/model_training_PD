"""Post-hoc (Platt) calibration of per_step_predictions.csv, one calibrator per modality file.

    logit(p_cal) = intercept + slope * logit(p_raw)

Fit on val, saved next to the predictions, loaded unchanged on test:
    evaluation_on_val/<modality>/calibration/axis_<time axis>/platt.json

Rows of a subject are repeated measures and subjects come in matched sets, so
    - each subject has total weight 1 in the fit, however many questionnaires it has;
    - standard errors are clustered on the set and out-of-fold folds never split a set.

The calibrated probabilities refer to the case:control ratio of the split (about 1:10, fixed by
the matching), not to the incidence of the disease. `shift_prior` moves them to another ratio,
e.g. 0.5 for the matched 1:1 analysis: same calibrator, no second fit.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

EPS = 1e-6
RAW, OOF = "raw_probability_1", "oof_probability_1"   # must not start with "probability_" (read as classes)


# MARK: math
def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def shift_prior(p, prior_from, prior_to):
    """Probability (or threshold) p stated at prevalence prior_from, restated at prior_to."""
    out = sigmoid(logit(p) + logit(prior_to) - logit(prior_from))
    return float(out) if np.ndim(out) == 0 else out


def fit_platt(p, y, weights=None, clusters=None, iters=100):
    """Weighted logistic fit of y on logit(p) -> dict(intercept, slope and their SEs).
    SEs are cluster-robust on `clusters` (every row its own cluster when None)."""
    z, y = logit(p), np.asarray(y, dtype=float)
    if len(np.unique(y)) < 2:
        raise ValueError("calibration needs both classes")
    w = np.ones_like(z) if weights is None else np.asarray(weights, dtype=float)
    X = np.column_stack([np.ones_like(z), z])

    def loss(b):
        eta = X @ b
        return float(np.sum(w * (np.logaddexp(0, eta) - y * eta)))

    def hessian(b):
        q = sigmoid(X @ b)
        return (X * (w * q * (1 - q))[:, None]).T @ X + 1e-9 * np.eye(2)

    beta = np.array([logit(np.average(y, weights=w)), 0.0])
    for _ in range(iters):
        step = np.linalg.solve(hessian(beta), X.T @ (w * (y - sigmoid(X @ beta))))
        t, current = 1.0, loss(beta)
        while loss(beta + t * step) > current + 1e-12 and t > 1e-6:   # damped Newton
            t /= 2
        beta = beta + t * step
        if np.abs(t * step).max() < 1e-9:
            break
    else:
        raise RuntimeError("Platt fit did not converge (classes separable?)")

    score = X * (w * (y - sigmoid(X @ beta)))[:, None]
    g = np.arange(len(y)) if clusters is None else pd.factorize(np.asarray(clusters))[0]
    S = np.zeros((g.max() + 1, 2))
    np.add.at(S, g, score)
    H_inv = np.linalg.inv(hessian(beta))
    se = np.sqrt(np.diag(H_inv @ (S.T @ S) @ H_inv))
    return {"intercept": float(beta[0]), "slope": float(beta[1]),
            "intercept_se": float(se[0]), "slope_se": float(se[1])}


def apply_platt(p, cal):
    return sigmoid(cal["intercept"] + cal["slope"] * logit(p))


# MARK: per-step predictions
def _fit_rows(df, reference_dt, time_column):
    """Rows the calibrator is fit on: before reference_dt, with data for the modality."""
    keep = df[time_column] < reference_dt                 # NaN -> False
    if "has_modality_data" in df.columns:
        blank = ~df["has_modality_data"].astype(bool)
        print(f"[calibration] {int((keep & blank).sum())} of {int(keep.sum())} rows have no data for this "
              f"modality: left out of the fit")
        keep &= ~blank
    return keep


def _fit(rows):
    w = 1.0 / rows.groupby("unique_id")["unique_id"].transform("size")
    cal = fit_platt(rows["probability_1"], rows["true_label"], w, clusters=rows["set"])
    cal["prevalence"] = float(np.average(rows["true_label"], weights=w))
    cal["n_subjects"], cal["n_sets"] = int(rows["unique_id"].nunique()), int(rows["set"].nunique())
    return cal


def _with_calibrated(df, p_cal):
    out = df.copy()
    out[RAW] = df["probability_1"]
    out["probability_1"], out["probability_0"] = p_cal, 1 - p_cal
    return out


def calibrate_val(df, save_dir, reference_dt=-1.0, n_folds=5, seed=0, time_column="case_dt"):
    """Fit on val, save platt.json, return (df with calibrated probability_0/1, calibrator).

    Extra columns: raw_probability_1, and oof_probability_1 from calibrators fit without the
    row's set, to judge the calibration on val. df needs unique_id, set, true_label and
    time_column: years from diagnosis, negative before it (case_dt or censoring_dt)."""
    keep = _fit_rows(df, reference_dt, time_column)
    cal = _fit(df[keep])
    if cal["slope"] <= 0:
        raise ValueError(f"calibration slope {cal['slope']:.3f} <= 0: the scores do not rank cases above controls")
    cal["reference_dt"], cal["time_column"] = float(reference_dt), time_column
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "platt.json"), "w") as f:
        json.dump(cal, f, indent=2)

    sets = np.random.default_rng(seed).permutation(df["set"].unique())
    fold = df["set"].map({s: i % n_folds for i, s in enumerate(sets)})
    oof = np.full(len(df), np.nan)
    for k in range(n_folds):
        held = (fold == k).to_numpy()
        oof[held] = apply_platt(df.loc[held, "probability_1"], _fit(df[keep & ~held]))
    out = _with_calibrated(df, apply_platt(df["probability_1"], cal))
    out[OOF] = oof
    print(f"[calibration] slope {cal['slope']:.3f} (SE {cal['slope_se']:.3f}), intercept {cal['intercept']:.3f} "
          f"(SE {cal['intercept_se']:.3f}), prevalence {cal['prevalence']:.3f}, {cal['n_subjects']} subjects")
    return out, cal


def calibrate_test(df, val_dir):
    """Apply the calibrator saved on val."""
    path = os.path.join(val_dir, "platt.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run the val split first, with the same time axis")
    with open(path) as f:
        cal = json.load(f)
    print(f"[calibration] loaded from {val_dir}: {cal}")
    return _with_calibrated(df, apply_platt(df["probability_1"], cal)), cal


# MARK: report
def _metrics(p, y, sets):
    p, y = np.clip(np.asarray(p, float), EPS, 1 - EPS), np.asarray(y, float)
    pi = y.mean()
    brier = np.mean((p - y) ** 2)
    refit = fit_platt(p, y, clusters=sets)
    return {"n": len(y), "prevalence": pi, "mean_p": p.mean(), "brier": brier,
            "brier_skill": 1 - brier / (pi * (1 - pi)),           # < 0: worse than predicting the prevalence
            "log_loss": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
            "slope": refit["slope"], "slope_lo": refit["slope"] - 1.96 * refit["slope_se"],
            "slope_hi": refit["slope"] + 1.96 * refit["slope_se"]}


def calibration_report(rows_by_horizon, matched_ids, cal, save_dir, train_prior=0.5):
    """Calibration before/after per horizon, full cohort and matched 1:1 -> calibration.csv / .png.

    rows_by_horizon: {horizon: one row per subject}, the rows behind summary.pkl.
    On val the calibrated values are out-of-fold; on test they come from the val calibrator.
    'prior_shift' only corrects the class ratio (slope 1): the gain of Platt over it is the
    correction of over-/under-confidence."""
    table, curves = [], {}
    for horizon, rows in rows_by_horizon.items():
        p_cal = rows[OOF] if OOF in rows.columns else rows["probability_1"]
        is_matched = rows["unique_id"].isin(matched_ids).to_numpy()
        everyone = np.ones(len(rows), dtype=bool)
        versions = [
            ("full", "raw", rows[RAW], everyone),
            ("full", "prior_shift", shift_prior(rows[RAW], train_prior, cal["prevalence"]), everyone),
            ("full", "platt", p_cal, everyone),
            ("matched", "raw", rows[RAW], is_matched),
            ("matched", "platt", shift_prior(p_cal, cal["prevalence"], 0.5), is_matched)]
        for cohort, version, p, sel in versions:
            p, y = np.asarray(p, float)[sel], rows["true_label"].to_numpy()[sel]
            if len(np.unique(y)) < 2:
                continue
            table.append({"horizon": horizon, "cohort": cohort, "version": version,
                          **_metrics(p, y, rows["set"].to_numpy()[sel])})
            curves[(horizon, cohort, version)] = (p, y)
    table = pd.DataFrame(table)
    os.makedirs(save_dir, exist_ok=True)
    table.to_csv(os.path.join(save_dir, "calibration.csv"), index=False)
    _plot_reliability(curves, list(rows_by_horizon), os.path.join(save_dir, "calibration.png"))
    print(table.round(3).to_string(index=False))
    return table


def _plot_reliability(curves, horizons, path, n_bins=8):
    import matplotlib.pyplot as plt
    style = {"raw": ("#f47230", "--", "s"), "platt": ("#257de0", "-", "o")}
    fig, axes = plt.subplots(2, len(horizons), figsize=(2.9 * len(horizons), 6), squeeze=False)
    for i, cohort in enumerate(("full", "matched")):
        for j, h in enumerate(horizons):
            ax, top = axes[i, j], 0.0
            for version, (color, ls, marker) in style.items():
                if (h, cohort, version) not in curves:
                    continue
                p, y = curves[(h, cohort, version)]
                bins = np.array_split(np.argsort(p), min(n_bins, len(p)))       # equal-count bins
                x, obs = [p[b].mean() for b in bins], [y[b].mean() for b in bins]
                ax.plot(x, obs, color=color, ls=ls, marker=marker, ms=4, lw=1.5, label=version)
                top = max(top, *x, *obs)
            ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls=":")
            ax.set_xlim(0, min(1, 1.05 * top) or 1)
            ax.set_ylim(0, min(1, 1.05 * top) or 1)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{cohort} · horizon {h}", fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("mean predicted probability", fontsize=9)
    fig.supylabel("observed share of cases", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
