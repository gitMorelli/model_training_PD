import time
from tkinter.font import names
import os
import pandas as pd
import time
import numpy as np 
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Optional, Sequence
import contextlib
import io
import yaml
from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import norm

from src.utils.data_loading import prepare_exclusion_sets_PD, return_file_paths, return_dt_path, return_censoring_dt_path
from src.utils.evaluation import  analyze_results, plot_probability_trajectories, roc_auc_over_time
from sklearn.inspection import permutation_importance
from src.utils.file_utils import tee_stdout
from src.scripts.archive.t_on_representations import balance_data, reshape_features, mask_features, add_info_to_df
from src.utils.evaluation.helpers import build_modality_names
from src.utils.longitudinal_analysis import run_discrimination
from src.utils.longitudinal_analysis import run_analysis, compare_models, compare_range
from src.utils.evaluation.binned_metrics import binned_metrics, plot_binned_metrics
from src.utils.others import set_randomicity
from src.scripts.post_hoc_analysis import load_external_data
from src.utils.evaluation.risk_rescoring import (TIME_MATCHED, horizon_tag, load_baseline, load_cuts, rescore_risk_horizon,
                                                 rescore_time_matched)


HOME_PATH = "/home/a_morelli/models/model_training_logs/PD/"
VERBOSE = True
SAVE_PATH = "/home/a_morelli/vscode_projects/model_training/data/time_series_analysis"

def main(path=None):
    args = get_args()
    config_path = args.config_path 

    params = load_config(config_path)
    EXPERIMENT = params['experiment']
    params['input_file'] = get_input_file_path(params)

    params['list_of_ids_paths'], params['data_folder'], params['grid_dict_path'] = return_file_paths('PD', 
                                                                                                    False, False)

    os.makedirs(SAVE_PATH, exist_ok=True)

    set_randomicity(params['seed'])

    local_save_path = os.path.join(os.path.dirname(params['input_file']),"time_series_analysis", params['time_axis'],params['split_to_examine'], EXPERIMENT)
    risk_score_horizon = params.get('risk_score_horizon', None) #risk models only: a cut, 'inf' or 'time_matched' (see risk_rescoring.py)
    if risk_score_horizon is not None:
        local_save_path = os.path.join(local_save_path, f"risk{horizon_tag(risk_score_horizon)}")
    os.makedirs(local_save_path, exist_ok=True)

    df = load_file(params) 

    #preprocess according to the type of input
    if params["type_of_input_file"] == "statistics": 
        df,properties = preprocess_feature_file(df, params)
    elif params["type_of_input_file"] == "DL":
        df,properties = preprocess_dl_file(df, params)
    elif params["type_of_input_file"] == "FE":
        df,properties = preprocess_ML_on_features_file(df, params)

    df = load_external_data(df, params, params) #selects split_to_examine, add all time columns (age, case_dt, censoring_dt)
    if risk_score_horizon is not None:
        folder = os.path.dirname(params['input_file'])
        if risk_score_horizon == TIME_MATCHED:
            df = rescore_time_matched(df, load_cuts(folder), load_baseline(folder))
        else:
            df = rescore_risk_horizon(df, risk_score_horizon, cuts=load_cuts(folder))
        print(f"[INFO] probability_1 recomputed from the hazards: {risk_score_horizon}", flush=True)
    #flips the sign of censoring_dt to be consistent with case_dt (negative = before diagnosis)
    #names of the config should be the same as those used in post_hoc_analysis 

    df , min_str, max_str, min_time, max_time = common_preprocessing(df, params)

    print(EXPERIMENT)
    if EXPERIMENT == "time_series_comparison":
        n=5
        compare_signals(df, signal_columns=properties, n_steps=n, step_is_years=False,
                    class_names=("negative", "positive"), min_count=1, power=2,
                    save_path=local_save_path, save_name=f"signal_comparison_{n}", only_common_rows=False)
    elif EXPERIMENT == "plot_property":
        for n in [5, 10]:
            statistics,diff = plot_probability_trajectories(df, n_steps=n, ax=None,
                                                class_names=("negative", "positive"),
                                                min_count=1, save_path=local_save_path, 
                                                save_name=f"probability_trajectories_{min_str}_{max_str}_{n}_{params['signal_column']}", 
                                                signal_column=params['signal_column'], plot_difference=True, show_points=False)
            score = weighted_abs_diff_sum(diff)
            print(f"Score for {params['signal_column']}: {score}")

        if params['signal_column'] == 'probability_1':
            #compute the ROC AUC over time
            res,_ = roc_auc_over_time(
                df, step=2,window=2, pred_col=params['signal_column'], true_col="true_label",
                save_path=local_save_path, save_name="roc_auc_over_time.png",percentiles=(5, 99)
            )
    elif EXPERIMENT == "binned_metrics":
        res = binned_metrics(df, n_steps=2,step_is_years=True, group_column="set",
                     threshold=0.44, alpha=0.05, n_boot=2000)
        plot_binned_metrics(res, save_path=local_save_path, save_name=f"binned_metrics_{min_str}_{max_str}_{params['signal_column']}")
    elif EXPERIMENT == "time_resolved_discrimination":
        table, info = run_discrimination(df, time_sign=-1, t_min=0, t_max=-min_time, width=3, step=1,
                                         path=os.path.join(local_save_path, f"time_resolved_discrimination_{min_str}_{0}_{params['signal_column']}.png"))
    elif EXPERIMENT == "statistical_analysis": 
        plot_save_path = os.path.join(local_save_path,params['type_of_analysis'])
        os.makedirs(plot_save_path, exist_ok=True)

        dof_spline = params['dof_spline']
        title=f"min_{min_str}_max_{max_str}_{params['time_model']}_{dof_spline}"
        log_path = os.path.join(plot_save_path, f"{title}.txt") #copy prints also to a log file in the checkpoint folder
        with tee_stdout(log_path):
            plot_save_path = os.path.join(plot_save_path, f"{title}.png")
            columns={"subject": "unique_id", "time": params['time_axis'], "y": params['signal_column'], "group": "true_label",
                     "set": "set", "n_quest": "n_quest"}
            if params['use_split']:
                columns["split"] = "q"
            if params['type_of_analysis'] == 'single_model':
                run_analysis(df, columns=columns, 
                                logit=True, eps=1e-4, path=plot_save_path, spline_df=dof_spline, 
                                time_model=params['time_model'], run_permutation_test=False, n_perm=5, run_bootstrap=False, n_boot=200,
                                model_split=params['use_split'], use_baseline=True,
                                adjust=params['adjust'], n_form=params.get('n_form', 'linear'),
                                run_changepoint=params.get('run_changepoint', True), n_jobs=params.get('n_jobs', -1))
            elif params['type_of_analysis'] == 'compare_models':
                compare_models(df, columns=columns,
                                    logit=True, eps=1e-4, path=plot_save_path, baseline_quantile=0.1, nested_comparison=True,
                                    n_form=params['n_form'])
            elif params['type_of_analysis'] == 'compare_steps':
                summary, scores, curves = compare_range(
                    df, columns=columns, logit=True, eps=1e-4, path=plot_save_path, spline_df=dof_spline,
                    train_intervals=[(None, 0), (None, None), (-12, 0),(-10,10)],   # pre-diagnosis, full axis, last 12 years
                    eval_interval=(-12, 0),
                    time_model="spline", model_split=params['use_split'], matched_sets=False,
                    adjust=params['adjust'], n_form=params['n_form'],
                )


# MARK: path helpers
def get_input_file_path(params):
    name = params['type_of_input_file']

    version=params.get('version', 1)
    model_name=params.get('model_name', 'convnext_tiny')
    split = params.get('split_to_examine', 'val')
    modality = params.get('modality', 'all')
    feature_file = params.get('feature_file', None)

    if name=="statistics":
        input_file = os.path.join(HOME_PATH, "feature_extraction/from_shards",f"{feature_file}")
        #get the csv file in the folder, if more than one raise an error
        csv_files = [f for f in os.listdir(input_file) if f.endswith('.csv')]
        if len(csv_files) == 0:
            raise FileNotFoundError("No CSV file found in the specified folder")
        elif len(csv_files) > 1:
            raise ValueError("Multiple CSV files found in the specified folder")
        input_file = os.path.join(input_file, csv_files[0])
    elif name=="FE":
        input_file = os.path.join(HOME_PATH, "feature_extraction/from_shards",f"{feature_file}/trained_models",
                                  f"cv_{model_name}", f"v_{version}/evaluation_on_{split}",
                                  f"{modality}/per_step_predictions.csv")
    elif name=="DL":
        parallel_run=params.get('parallel_run', 1)
        parallel_run_ext = f"_{parallel_run}" if parallel_run>1 else ""
        input_file = os.path.join(HOME_PATH, f"{model_name}_model_results/",
                                f"checkpoints{parallel_run_ext}/v_{version}/evaluation_on_{split}/",
                                f"{modality}/per_step_predictions.csv")
    return input_file

def load_config(path="config.yaml"):
    with Path(path).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config or {}  # an empty file returns None, so fall back to {}

# MARK: preprocessing helpers
def preprocess_feature_file(df_source, params):
    df = df_source.copy()
    df = balance_data(df, params)
    df,properties = reshape_features(df, keep_cols=["split"])
    if params["mask_features"]:
        df,keep_dict  = mask_features(df, params) #masking features for the representation
    df = add_info_to_df(df, params, additional_cols=[]) #adding the class_col to the df
    #print("[DEBUG: Columns]",df.columns)
    #print(df.head())
    #returns a df with the following columns: ['subject_id', 'split', 'q', 'modality', 'rep', 'unique_id','diag_park_final1_quest'],
    #position in rep is given by the properties list, which is a list of tuples (prop_name, prop_value)
    print("[DEBUG] Properties:", properties)
    df = df[df['split'] == params['split_to_examine']] #only keep validation set for the analysis
    #normalize the signal columns to be between 0 and 1, using min-max normalization
    print("[DEBUG] Normalizing signal columns to be between 0 and 1")
    for p in properties:
        df[p] = (df[p] - df[p].min()) / (df[p].max() - df[p].min())
    return df, properties

def preprocess_dl_file(df_source, params):
    df = df_source.copy()
    #print([col for col in df.columns]) #-> ['unique_id', 'slot', 'true_label', 'predicted_label', 'probability_0', 'probability_1', 'case_dt']
    params['signal_column']='probability_1'
    properties = None
    return df, properties

def preprocess_ML_on_features_file(df_source, params):
    #print([col for col in df.columns]) #-> ['unique_id', 'slot', 'true_label', 'predicted_label', 'probability_0', 'probability_1', 'case_dt']
    df = df_source.copy()
    params['signal_column']='probability_1'
    properties = None
    return df, properties

def common_preprocessing(df_source, params):
    df = df_source.copy()
    time_axis = params['time_axis']

    df['set'] = df['unique_id'].str.split('_').str[1]
    #convert the set column to int
    df['set'] = df['set'].astype(int)

    if 'q' in df.columns:
        df = df.sort_values(["unique_id", "q"])
        df["n_quest"] = df.groupby("unique_id").cumcount() + 1   # 1st, 2nd, 3rd... completed questionnaire
    else:
        raise ValueError("Column 'q' not found in the dataframe. Cannot compute 'n_quest'. Probably error in the preprocessing/merging")

    min_str='smallest'
    max_str='largest'
    min_time=params.get('min_time', None)
    max_time=params.get('max_time', None)
    if min_time is not None:
        min_str = f"{int(min_time)}"
        df = df[df[time_axis] > min_time]
        print(f"Filtering df to only include rows with {time_axis} > {min_time}. New length: {len(df)}")
    else:
        min_time = df[time_axis].min()
    if max_time is not None:
        max_str = f"{int(max_time)}"
        df = df[df[time_axis] < max_time]
        print(f"Filtering df to only include rows with {time_axis} < {max_time}. New length: {len(df)}")
    else:
        max_time = df[time_axis].max()
    return df, min_str, max_str, min_time, max_time
# ----------------------------------------------------------------------------
# helpers signal comaprison
# ----------------------------------------------------------------------------
def force_case_dt(df_source, time_df,params):
    """Force the case_dt to the value from time_df (because it may be wrong in files before 19/10/26)"""
    df = df_source.copy()

    #froce slot to be integer
    df['slot'] = df['slot'].astype(int)

    #remove duplicate unique_id and slot combinations 
    df = df.drop_duplicates(subset=['unique_id', 'slot'])

    long = time_df.melt(
        id_vars='unique_id',
        value_vars=[f'case_dt_dateq{i}' for i in range(1, 14)],
        var_name='slot',
        value_name='case_dt',
    )
    long['slot'] = long['slot'].str.removeprefix('case_dt_dateq').astype(int)-1

    # Replace case_dt in df with the matching value
    df = df.drop(columns='case_dt', errors='ignore').merge(long, on=['unique_id', 'slot'], how='left')
    return df

def _resolve_edges(case_dt, n_steps, step_is_years):
    """Same binning logic as plot_probability_trajectories."""
    lo, hi = case_dt.min(), case_dt.max()
    if step_is_years:
        n_steps = int(np.ceil((hi - lo) / n_steps))
    return np.linspace(lo, hi, n_steps + 1), n_steps


def _binned_diff(d, sig, edges, min_count):
    """Per-bin class-1 minus class-0 difference, without plotting."""
    n_bins = len(edges) - 1
    centers = 0.5 * (edges[:-1] + edges[1:])
    bins = np.clip(np.digitize(d["case_dt"], edges) - 1, 0, n_bins - 1)

    st = (d.assign(_bin=bins)
           .groupby(["true_label", "_bin"])[sig]
           .agg(mean="mean", std="std", n="count")
           .reset_index())
    st["sem"] = st["std"] / np.sqrt(st["n"])
    st = st[st["n"] >= min_count]

    s0 = st[st["true_label"] == 0].set_index("_bin")
    s1 = st[st["true_label"] == 1].set_index("_bin")
    common = s0.index.intersection(s1.index).sort_values().to_numpy()

    diff = pd.DataFrame({
        "_bin": common,
        "center": centers[common],
        "mean_0": s0.loc[common, "mean"].to_numpy(),
        "mean_1": s1.loc[common, "mean"].to_numpy(),
        "sem_0": s0.loc[common, "sem"].to_numpy(),
        "sem_1": s1.loc[common, "sem"].to_numpy(),
        "n_0": s0.loc[common, "n"].to_numpy(),
        "n_1": s1.loc[common, "n"].to_numpy(),
    })
    diff["diff"] = diff["mean_1"] - diff["mean_0"]
    diff["sem"] = np.sqrt(diff["sem_0"].fillna(0) ** 2 + diff["sem_1"].fillna(0) ** 2)
    return diff


def _bh_qvalues(p):
    """Benjamini-Hochberg adjusted p-values (NaNs preserved)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q

def compare_signals(df, signal_columns, n_steps=20, step_is_years=False,
                    class_names=("negative", "positive"), min_count=1, power=2,
                    top_k=8, heatmap_value="z",
                    pages=True, per_page=6, max_page_signals=None,
                    save_path=None, save_name="signal_comparison", only_common_rows=False):
    """Compare class separation across many signals.

    Outputs
    -------
    summary  : DataFrame, one row per signal, ranked by weighted z
               (score, se, z, p, BH q-value, n_bins)
    heatmap  : signals (rows, ranked) x bins (columns), colored by per-bin
               z = diff/sem (heatmap_value="z") or raw diff ("diff")
    overlay  : all difference curves in light gray, top_k highlighted+labeled
    pages    : multi-page PDF with the full curves + difference plot per
               signal, in rank order, `per_page` signals per page
               (only written if save_path is given)

    Returns (summary, diffs, figs).
    """
    signal_columns = list(signal_columns)

    if only_common_rows:
        # only keep rows where all signals are present
        d = df.dropna(subset=signal_columns + ["case_dt", "true_label"])
    else:
        d = df.copy()
    print(f"Using {len(d)} rows with all {len(signal_columns)} signals present "
          f"(dropped {len(df) - len(d)}).")

    edges, n_steps_eff = _resolve_edges(d["case_dt"], n_steps, step_is_years)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # ---- compute everything (no plotting) ----
    diffs, rows = {}, []
    for sig in signal_columns:
        diff = _binned_diff(d, sig, edges, min_count)
        diffs[sig] = diff
        if diff.empty:
            rows.append({"signal": sig, "score": np.nan, "se": np.nan,
                         "z": np.nan, "n_bins": 0})
            continue
        score, se = weighted_abs_diff_sum(diff, power=power, return_se=True)
        rows.append({"signal": sig, "score": score, "se": se,
                     "z": score / se if se > 0 else np.nan,
                     "n_bins": len(diff)})

    summary = pd.DataFrame(rows)
    summary["p"] = 2 * norm.sf(summary["z"])
    summary["q_bh"] = _bh_qvalues(summary["p"])
    summary = (summary.sort_values("z", ascending=False, na_position="last")
                      .reset_index(drop=True))
    ranked = summary["signal"].tolist()
    figs = {}

    # ---- 1. heatmap: signals x bins ----
    mat = np.full((len(ranked), len(centers)), np.nan)
    for i, sig in enumerate(ranked):
        dd = diffs[sig]
        if dd.empty:
            continue
        if heatmap_value == "z":
            vals = dd["diff"] / dd["sem"].replace(0, np.nan)
        else:
            vals = dd["diff"]
        mat[i, dd["_bin"].to_numpy()] = vals.to_numpy()

    finite = np.abs(mat[np.isfinite(mat)])
    vmax = np.percentile(finite, 98) if finite.size else 1.0
    vmax = vmax if vmax > 0 else 1.0

    fig_h, ax_h = plt.subplots(
        figsize=(max(6, 0.5 * len(centers) + 3), max(4, 0.16 * len(ranked) + 1.5)))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e0e0e0")  # gray = bin missing for one of the classes
    im = ax_h.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap=cmap,
                     vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax_h.set_yticks(range(len(ranked)))
    ax_h.set_yticklabels(ranked, fontsize=6)
    step = max(1, len(centers) // 10)
    ax_h.set_xticks(range(0, len(centers), step))
    ax_h.set_xticklabels([f"{c:.1f}" for c in centers[::step]], fontsize=8)
    ax_h.set_xlabel("case_dt (bin center)")
    cbar = fig_h.colorbar(im, ax=ax_h, pad=0.01)
    cbar.set_label(("per-bin z (diff / SEM)" if heatmap_value == "z" else "diff")
                   + f"  [{class_names[1]} − {class_names[0]}]")
    ax_h.set_title("Signals ranked by weighted z (top = strongest separation)")
    fig_h.tight_layout()
    figs["heatmap"] = fig_h

    # ---- 2. overlay: gray background + highlighted top_k ----
    top = [s for s in ranked[:top_k] if not diffs[s].empty]
    others = [s for s in ranked if s not in top and not diffs[s].empty]

    fig_o, ax_o = plt.subplots(figsize=(11, 5.5))
    for sig in others:
        dd = diffs[sig]
        ax_o.plot(dd["center"], dd["diff"], color="0.75", lw=0.7,
                  alpha=0.6, zorder=1)
    tab = plt.get_cmap("tab10")
    for k, sig in enumerate(top):
        dd = diffs[sig]
        x, m, e = dd["center"].to_numpy(), dd["diff"].to_numpy(), dd["sem"].to_numpy()
        c = tab(k % 10)
        ax_o.fill_between(x, m - e, m + e, color=c, alpha=0.15, linewidth=0, zorder=2)
        ax_o.plot(x, m, "o-", color=c, lw=1.8, ms=4, zorder=3,
                  label=f"#{k + 1} {sig}")
    if others:
        ax_o.plot([], [], color="0.75", lw=0.8, label=f"other {len(others)} signals")
    ax_o.axhline(0, color="gray", lw=0.7, ls="--", alpha=0.6)
    ax_o.set_xlabel("case_dt (binned)")
    ax_o.set_ylabel(f"Δ signal ({class_names[1]} − {class_names[0]})")
    ax_o.grid(True, axis="y", alpha=0.25, linewidth=0.5)
    ax_o.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    fig_o.tight_layout()
    figs["overlay"] = fig_o

    # ---- save ----
    if save_path:
        fig_h.savefig(os.path.join(save_path, f"{save_name}_heatmap.png"),
                      dpi=300, bbox_inches="tight")
        fig_o.savefig(os.path.join(save_path, f"{save_name}_overlay.png"),
                      dpi=300, bbox_inches="tight")
        summary.to_csv(os.path.join(save_path, f"{save_name}_summary.csv"),
                       index=False)

    # ---- 3. paged detail plots (PDF) ----
    if pages and save_path:
        sigs = ranked if max_page_signals is None else ranked[:max_page_signals]
        pdf_path = os.path.join(save_path, f"{save_name}_pages.pdf")
        with PdfPages(pdf_path) as pdf:
            for start in range(0, len(sigs), per_page):
                chunk = sigs[start:start + per_page]
                fig_p, axes = plt.subplots(len(chunk), 2,
                                           figsize=(12, 2.6 * len(chunk)),
                                           squeeze=False)
                for i, sig in enumerate(chunk):
                    rank = start + i  # summary is sorted, index == rank - 1
                    with contextlib.redirect_stdout(io.StringIO()):  # silence prints
                        plot_probability_trajectories(
                            d, n_steps=n_steps_eff, step_is_years=False,
                            ax=axes[i, 0], diff_ax=axes[i, 1],
                            plot_difference=True, signal_column=sig,
                            class_names=class_names, min_count=min_count,
                            show_points=False, save_path=None)
                    axes[i, 0].set_title(f"#{rank + 1}  {sig}", fontsize=9, loc="left")
                    axes[i, 1].set_title(f"z = {summary.loc[rank, 'z']:.2f}   "
                                         f"q = {summary.loc[rank, 'q_bh']:.3g}",
                                         fontsize=9, loc="left")
                    for a in axes[i]:
                        if i > 0 and a.get_legend() is not None:
                            a.get_legend().remove()
                        if i < len(chunk) - 1:
                            a.set_xlabel("")
                fig_p.tight_layout()
                pdf.savefig(fig_p)
                plt.close(fig_p)
        print(f"Saved {len(sigs)} signal pages to {pdf_path}")
    elif pages:
        print("pages=True needs save_path; skipped the PDF.")

    if save_path:
        print(f"Saved heatmap, overlay and summary to {save_path}")

    return summary, diffs, figs

def weighted_abs_diff_sum(diff, power=2, normalize=True, min_sem=None,
                          return_se=False):
    """|sum_i w_i * diff_i| over bins, with w_i = 1 / sem_i**power.

    Parameters
    ----------
    diff : DataFrame
        Output of plot_probability_trajectories(..., plot_difference=True),
        needs columns "diff" and "sem".
    power : float
        Weight exponent. 2 = inverse-variance weighting (statistically optimal
        for independent bins), 1 = inverse-SEM weighting (milder down-weighting).
    normalize : bool
        If True, divide by sum(w): the result is a weighted mean difference,
        in the same units as the signal and comparable across n_steps.
        If False, return the raw weighted sum (scales with number of bins
        and with the size of the weights).
    min_sem : float or None
        Floor applied to SEMs before weighting. Bins with SEM = 0 (single-
        subject bins) would otherwise get infinite weight. Default: the
        smallest positive SEM present.
    return_se : bool
        If True, also return the standard error of the signed weighted
        sum/mean (before taking the absolute value), assuming independent bins.

    Returns
    -------
    float, or (float, float) if return_se.
    """
    d = diff[["diff", "sem"]].dropna()
    if d.empty:
        raise ValueError("no bins with both diff and sem")

    vals = d["diff"].to_numpy(dtype=float)
    sem = d["sem"].to_numpy(dtype=float)

    if min_sem is None:
        positive = sem[sem > 0]
        if positive.size == 0:
            raise ValueError("all SEMs are zero; pass min_sem explicitly")
        min_sem = positive.min()
    sem = np.maximum(sem, min_sem)

    w = sem ** (-float(power))
    total = np.sum(w * vals)
    se = np.sqrt(np.sum((w * sem) ** 2))  # error propagation, independent bins

    if normalize:
        total /= w.sum()
        se /= w.sum()  # for power=2 this equals 1 / sqrt(sum(w))

    result = abs(total)
    return (result, se) if return_se else result

def add_case_dt(result_df, train_df, properties, n_slots=13):
    """Attach case_dt to result_df by matching (unique_id, slot=i) to
    train_df's case_dt_dateq{i+1}. 
    Rename columns for using the trajectory analysis function"""
    cols = [f"case_dt_dateq{i}" for i in range(1, n_slots + 1)]

    long = (train_df[["unique_id", *cols]]
            .melt(id_vars="unique_id", value_vars=cols,
                var_name="_col", value_name="case_dt"))
    long["q"] = long["_col"].str.removeprefix("case_dt_dateq").astype(int) - 1
    #rename columns to match result_df
    long = long.rename(columns={"unique_id": "subject_id"})

    results_df = result_df.merge(long[["subject_id", "q", "case_dt"]],
                        on=["subject_id", "q"], how="left")
    
    results_df = results_df.rename(columns={"diag_park_final1_quest": "true_label"})

    for p in properties:
        #get index of the property of interest in the properties list
        prop_index = properties.index(p)
        #build a column for that  property using the rep column
        results_df[p] = results_df["rep"].apply(lambda x: x[prop_index])
    #drop the rep column
    results_df = results_df.drop(columns=["rep"])
    return results_df

def get_args():
    import argparse
    parser = argparse.ArgumentParser(description="I/O Benchmark for Multi-Tar Dataset")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of DataLoader workers")
    parser.add_argument("--config_path", type=str, default="config.yaml", help="Path to the configuration file")
    return parser.parse_args()

def load_file(params):
    path = params['input_file']
    #check extension of the input file
    _, ext = os.path.splitext(path)
    #if the extension is .csv, load it with pandas read_csv if it is .parquet, load it with pandas read_parquet
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    return df



if __name__ == "__main__":
    main()
    