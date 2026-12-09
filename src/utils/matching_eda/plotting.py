"""Shared matplotlib helpers: one quiet style, grouped weighted box plots, weighted ECDFs."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config as C  # noqa: E402
from .stats import bxp_stats, _clean  # noqa: E402

LABELS = {"case": "Cases", "pool_control": "Potential controls (before matching)",
          "control": "Matched controls (set-weighted)"}


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": C.MUTED, "axes.labelcolor": C.INK, "text.color": C.INK,
        "xtick.color": C.MUTED, "ytick.color": C.MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": C.GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def save(fig, out_dir, name):
    path = os.path.join(out_dir, "figures", f"{name}.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def save_csv(df, out_dir, name, index=False):
    path = os.path.join(out_dir, "tables", f"{name}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=index)
    return path


def grouped_bxp(ax, positions, groups, width=0.8):
    """groups: list of (key, {position: (x, w)}) where key is a C.COLORS key or a
    (label, color) tuple. Draws side-by-side weighted boxes (p5-p25-p50-p75-p95) per position."""
    k = len(groups)
    bw = width / k
    for i, (key, data) in enumerate(groups):
        if isinstance(key, tuple):
            label, col = key
        else:
            label, col = LABELS.get(key, key), C.COLORS[key]
        stats, pos = [], []
        for p in positions:
            if p not in data:
                continue
            x, w = data[p]
            xc, _ = _clean(x, w)
            if len(xc) == 0:
                continue
            stats.append(bxp_stats(x, w))
            pos.append(p - width / 2 + bw * (i + 0.5))
        if not stats:
            continue
        ax.bxp(stats, positions=pos, widths=bw * 0.8, showfliers=False, patch_artist=True, manage_ticks=False,
               boxprops=dict(facecolor=col, edgecolor=col, alpha=0.55, linewidth=1),
               medianprops=dict(color=C.INK, linewidth=1.5),
               whiskerprops=dict(color=col, linewidth=1), capprops=dict(color=col, linewidth=1))
        ax.plot([], [], color=col, linewidth=6, alpha=0.55, label=label)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(p) for p in positions])
    ax.set_xlim(min(positions) - 0.6, max(positions) + 0.6)


def ecdf(ax, x, w=None, key="case", label=None, ls="-"):
    xc, wc = _clean(x, w)
    if len(xc) == 0:
        return
    o = np.argsort(xc)
    y = np.cumsum(wc[o]) / wc.sum()
    ax.step(xc[o], y, where="post", color=C.COLORS[key], label=label or LABELS.get(key, key), ls=ls,
            linewidth=1.8)


def legend_below(ax, ncol=3):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=ncol, fontsize=8)
