"""Uses a trained deep SCM: soundness checks, size of the disease effect by stage, counterfactual images.

    python -m src.scripts.deepscm.run_counterfactuals --version 1 --split val --num_workers 10
    python -m src.scripts.deepscm.run_counterfactuals --version 1 --split val --ids A6K2W8Y9_0001 A8I0J0Q5_0001

Writes to <output_dir>/v_<n>/counterfactuals_<split>/ :
    soundness.json         composition and effectiveness (see evaluate in src/utils/deepscm/training.py)
    ink_per_form.csv       per form and view: ink area of the real form, its reconstruction, do(no PD), do(PD at its
                           own tau) and do(PD, tau = t) for every --taus
    effect_by_stage.csv    disease / no-disease ink ratio per 5-year bin of tau, with 95% intervals (bootstrap of the
    effect_by_stage.png    matched sets), from the two counterfactuals and from real cases vs real controls
    examples/*.png         one form per subject: real, reconstruction, do(no PD) and the sweep over --taus
    images/*.npz           with --save_images: the counterfactual images of every form, uint8, ink = 255
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.utils.deepscm import evaluate, iterate, load_run, tau_sweep, version_folder
from src.utils.deepscm.data import PDData, load_matched_df

OUTPUT_DIR = "/home/a_morelli/models/model_training_logs/PD/deepscm"
INDEX_CSV = "/home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_id_to_shard_offsets.csv"
BINS = np.arange(-20, 21, 5)
# label -> (numerator, denominator), each (column of ink_per_form, D of the forms)
ESTIMATES = {"disease added to controls": (("pd_own_tau", 0), ("reconstruction", 0)),
             "disease removed from cases": (("reconstruction", 1), ("no_pd", 1)),
             "real cases vs real controls": (("reconstruction", 1), ("reconstruction", 0))}
COLORS = ("#257de0", "#f47230", "#00b894")    # the validated palette of matching_eda
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"


def main(args=None):
    args = args or get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = version_folder(args.output_dir, args.version)
    model, predictors, params, categories = load_run(folder, device)
    out_dir = os.path.join(folder, f"counterfactuals_{args.split}")
    os.makedirs(os.path.join(out_dir, "examples"), exist_ok=True)
    data = PDData(params, load_matched_df(params), categories=categories, num_workers=args.num_workers)
    views = _view_names(params["data_modality"])

    if args.ids:
        loader = data.subjects_loader(args.ids, args.split, args.index_csv)
        for raw in loader:
            for batch in iterate([raw], data.adapt, device):
                _example(model, batch, data.adapt.ids(raw), 0, views, args.taus, out_dir)
        print(f"[deepscm] examples written to {out_dir}/examples", flush=True)
        return out_dir

    loader, _ = data.loader(args.split)
    soundness = evaluate(model, predictors["eval"], loader, data.adapt, device, args.max_batches)
    with open(os.path.join(out_dir, "soundness.json"), "w") as f:
        json.dump(soundness, f, indent=2)
    print("\n".join(f"  {k:28s} {v:.3f}" for k, v in soundness.items()), flush=True)

    tables, n_examples = [], {0: 0, 1: 0}
    for i, raw in enumerate(loader):
        if args.max_batches is not None and i >= args.max_batches:
            break
        for batch in iterate([raw], data.adapt, device):
            ids = data.adapt.ids(raw)
            images = _counterfactuals(model, batch, args.taus)
            tables.append(_ink_table(images, batch, ids, views))
            if args.save_images:
                _save_images(images, ids, views, os.path.join(out_dir, "images"), i)
            for s in range(len(raw.subject_ids)):
                rows = (batch["subject"] == s).nonzero()[:, 0]
                if len(rows) and n_examples[int(batch["D"][rows[0]])] < args.n_examples:
                    n_examples[int(batch["D"][rows[0]])] += 1
                    _example(model, batch, ids, s, views, args.taus, out_dir)
    ink = pd.concat(tables, ignore_index=True)
    ink.to_csv(os.path.join(out_dir, "ink_per_form.csv"), index=False)
    effect = effect_by_stage(ink, args.n_boot)
    effect.to_csv(os.path.join(out_dir, "effect_by_stage.csv"), index=False)
    plot_effect(effect, os.path.join(out_dir, "effect_by_stage.png"))
    print(f"[deepscm] {ink[['unique_id', 'q']].drop_duplicates().shape[0]} forms of {ink['unique_id'].nunique()} subjects; "
          f"results in {out_dir}", flush=True)
    return out_dir


# ---- Counterfactuals -----------------------------------------------------------------------
@torch.no_grad()
def _counterfactuals(model, batch, taus):
    """{query: (N, k, h, w)}: age, wave, covariates, writer style and image noise are those of the real form."""
    D, tau = batch["D"].float(), batch["tau"]
    out = {"real": batch["x"], "reconstruction": model.counterfactual(batch, D, tau),
           "no_pd": model.counterfactual(batch, torch.zeros_like(D), tau),
           "pd_own_tau": model.counterfactual(batch, torch.ones_like(D), tau)}
    out.update({f"pd_{t:+g}y": x for t, x in zip(taus, tau_sweep(model, batch, taus))})
    return out


def _ink_table(images, batch, ids, views):
    """One row per form and real view. Ink area: summed intensity above the faint background."""
    ink = {q: (x - 0.1).clamp(min=0).flatten(2).sum(2).cpu().numpy() for q, x in images.items()}
    meta = ids.assign(D=batch["D"].int().cpu().numpy(), tau=batch["tau"].cpu().numpy(), age=batch["age"].cpu().numpy())
    present = batch["mod_mask"].cpu().numpy()
    return pd.concat([meta.assign(view=v, **{q: a[:, j] for q, a in ink.items()})[present[:, j]]
                      for j, v in enumerate(views)], ignore_index=True)


def _save_images(images, ids, views, folder, i):
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(os.path.join(folder, f"batch_{i:05d}.npz"), unique_id=ids["unique_id"].to_numpy(str),
                        q=ids["q"].to_numpy(), views=np.array(views),
                        **{q: (x.clamp(0, 1) * 255).round().byte().cpu().numpy() for q, x in images.items()})


def _view_names(modalities):
    """'X_window', or 'X_window_1', 'X_window_2', ... when a view is repeated."""
    seen, out = {}, []
    for m in modalities:
        seen[m] = seen.get(m, 0) + 1
        out.append(m if modalities.count(m) == 1 else f"{m}_{seen[m]}")
    return out


# ---- Size of the effect --------------------------------------------------------------------
def effect_by_stage(ink: pd.DataFrame, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Disease / no-disease ratio of mean ink area per view and bin of tau, three ways (ESTIMATES).

    If the SCM is right the two counterfactual estimates follow the real one. Intervals resample whole
    matched sets, so they allow for the correlation between forms of a woman and women of a set.
    """
    ink = ink.assign(bin=pd.cut(ink["tau"], BINS, labels=False, include_lowest=True), set_id=ink["unique_id"].str.split("_").str[1])
    ink = ink.dropna(subset=["bin"])
    rng, rows = np.random.default_rng(seed), []
    for (view, b), g in ink.groupby(["view", "bin"]):
        for name, parts in ESTIMATES.items():
            sums = [g[g["D"] == d].groupby("set_id")[col].agg(["sum", "count"]) for col, d in parts]
            if min(int(s["count"].sum()) for s in sums) < 5:
                continue
            sets = sums[0].index.union(sums[1].index)
            num, den = (s.reindex(sets, fill_value=0).to_numpy(float) for s in sums)
            def ratio(w):
                n, d = w @ num, w @ den
                with np.errstate(divide="ignore", invalid="ignore"):
                    return (n[..., 0] / n[..., 1]) / (d[..., 0] / d[..., 1])
            boot = ratio(rng.multinomial(len(sets), np.full(len(sets), 1 / len(sets)), size=n_boot).astype(float))
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            rows.append(dict(view=view, tau_from=BINS[int(b)], tau_to=BINS[int(b) + 1], estimate=name,
                             ratio=float(ratio(np.ones(len(sets)))), low=lo, high=hi, sets=len(sets),
                             forms=int(max(s["count"].sum() for s in sums))))
    return pd.DataFrame(rows)


def plot_effect(effect: pd.DataFrame, path: str):
    if effect.empty:
        print("[deepscm] too few forms per stage bin for the effect plot", flush=True)
        return
    views = list(effect["view"].unique())
    fig, axes = plt.subplots(1, len(views), figsize=(4.2 * len(views) + 0.6, 4.2), sharey=True, squeeze=False)
    for ax, view in zip(axes[0], views):
        ax.axhline(1, color=MUTED, lw=1)
        ax.axvline(0, color=GRID, lw=1)
        for k, (name, color) in enumerate(zip(ESTIMATES, COLORS)):
            g = effect[(effect["view"] == view) & (effect["estimate"] == name)]
            x = (g["tau_from"] + g["tau_to"]) / 2 + 0.7 * (k - 1)
            ax.errorbar(x, g["ratio"], yerr=[g["ratio"] - g["low"], g["high"] - g["ratio"]], color=color, lw=2,
                        elinewidth=1, marker="os^"[k], ms=7, mec="white", mew=1, label=name)
        ax.set_title(view, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("years from diagnosis", color=MUTED)
        ax.set_xticks(BINS[::2])
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0][0].set_ylabel("ink area, disease / no disease", color=MUTED)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=3 if len(views) > 1 else 1, frameon=False, labelcolor=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92 if len(views) > 1 else 0.82))
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---- Example subjects ----------------------------------------------------------------------
def _example(model, batch, ids, subject, views, taus, out_dir):
    """Figure of the subject's last form in the batch: one row per view, one column per query."""
    rows = (batch["subject"] == subject).nonzero()[:, 0]
    if len(rows) == 0:
        return
    r = int(rows[-1])
    images = _counterfactuals(model, batch, taus)
    del images["pd_own_tau"]
    titles = {"real": "real", "reconstruction": "reconstruction", "no_pd": "do(no PD)"}
    fig, axes = plt.subplots(len(views), len(images), figsize=(1.7 * len(images), 1.8 * len(views) + 0.6), squeeze=False)
    for c, (query, x) in enumerate(images.items()):
        for v, view in enumerate(views):
            ax = axes[v][c]
            ax.imshow(1 - x[r, v].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            for side in ax.spines.values():
                side.set_color(GRID)
            if v == 0:
                ax.set_title(titles.get(query, f"do(PD, {query[3:-1]} y)"), fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(view, fontsize=9, color=MUTED)
    uid, q, is_case = ids["unique_id"].iloc[r], int(ids["q"].iloc[r]), bool(batch["D"][r] > 0.5)
    fig.suptitle(f"{uid}, q{q}: {'PD case' if is_case else 'control'}, {float(batch['tau'][r]):+.1f} y from "
                 f"{'diagnosis' if is_case else 'the diagnosis of her case'}", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out_dir, "examples", f"{'case' if is_case else 'control'}_{uid}_q{q}.png"), dpi=140)
    plt.close(fig)


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", type=int, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--ids", nargs="*", default=None, help="only draw the example figures of these unique_ids")
    p.add_argument("--taus", type=float, nargs="+", default=[-15, -5, 0, 5, 10], help="years from diagnosis of the sweep")
    p.add_argument("--n_examples", type=int, default=8, help="example figures per group (cases, controls)")
    p.add_argument("--n_boot", type=int, default=500)
    p.add_argument("--max_batches", type=int, default=None, help="only the first batches, for a quick look")
    p.add_argument("--save_images", action="store_true")
    p.add_argument("--output_dir", default=OUTPUT_DIR)
    p.add_argument("--index_csv", default=INDEX_CSV, help="shard offset index, only used with --ids")
    return p.parse_args(argv)


if __name__ == "__main__":
    main()
