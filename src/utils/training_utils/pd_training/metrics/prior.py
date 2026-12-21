"""Where the model's outputs sit relative to the class prior.

A model trained with balanced sampling or class weights is calibrated to an
effective training prior (0.5 with full balancing), not to the prevalence it
is evaluated at. When its inputs carry little information (short sequences,
early prefixes) its output falls back toward that prior. PriorMonitor tracks
this during training and writes it to TensorBoard under:

    prior/...             scalars at every validation run (calibration in the large,
                          logit offset to the prevalence, calibration slope,
                          head bias, train-side means)
    prior_by_len/...      mean probability per class by number of tokens (full sequences)
    prior_by_prefix/...   mean probability per class by prefix length
                          (model.forward_prefixes on the first `prefix_batches` val batches)
    prior_hist/...        histograms of the validation logits per class
    prior_fig/...         a figure with the three curves (tokens, last slot, prefix length)

Enable with exp_params['prior_monitor'] = True (see EvalConfig.prior_monitor).
Binary problems only (a BCE head or a 2-class CE head).

How to read it
    prior/val_logit_offset      a with mean sigmoid(logit + a) = val prevalence.
                                Compare with prior/expected_offset = logit(pi_val) - logit(pi_train):
                                equal -> the model learned its training prior;
                                more negative -> outputs sit above even the training prior.
    prior/val_calib_slope       logistic fit of y on the logit: < 1 over-confident, > 1 timid.
    prior/val_bce_minus_base    unweighted BCE minus the BCE of always predicting the
                                prevalence: > 0 means worse than the constant predictor.
    prior_by_len / prior_by_prefix
                                both classes falling with length -> a length-dependent
                                offset shared by the classes, not a lean toward one class.
"""
from __future__ import annotations

import logging
import math
from typing import Dict, Optional, Sequence

import torch

log = logging.getLogger(__name__)

# fixed categorical slots (validated light palette): positives, negatives
_POS_COLOR, _NEG_COLOR = "#257de0", "#f47230"


# MARK: pure functions
def binary_logit(score_logits: torch.Tensor) -> Optional[torch.Tensor]:
    """(N,) logit of the positive class from a 1-logit or 2-logit head, else None."""
    z = score_logits.detach().float()
    if z.dim() == 1 or z.size(-1) == 1:
        return z.reshape(-1)
    if z.size(-1) == 2:
        return z[:, 1] - z[:, 0]
    return None


def effective_prior(class_counts: Sequence[float], pos_weight=None, class_weights=None) -> float:
    """Prevalence the weighted loss is calibrated to: w1*n1 / (w1*n1 + w0*n0)."""
    n0, n1 = float(class_counts[0]), float(class_counts[1])
    w0, w1 = 1.0, 1.0
    if pos_weight is not None:
        w1 = float(torch.as_tensor(pos_weight).reshape(-1)[0])
    elif class_weights is not None:
        cw = torch.as_tensor(class_weights).reshape(-1)
        w0, w1 = float(cw[0]), float(cw[1])
    den = w1 * n1 + w0 * n0
    return w1 * n1 / den if den > 0 else float("nan")


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def logit_offset(z: torch.Tensor, target: float, weights: Optional[torch.Tensor] = None,
                 lo: float = -30.0, hi: float = 30.0, iters: int = 60) -> float:
    """a such that the (weighted) mean of sigmoid(z + a) equals `target` (bisection)."""
    if z.numel() == 0 or not 0.0 < target < 1.0:
        return float("nan")
    z = z.double()
    w = torch.ones_like(z) if weights is None else weights.double()
    w = w / w.sum()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if float((torch.sigmoid(z + mid) * w).sum()) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def logistic_calibration(z: torch.Tensor, y: torch.Tensor, iters: int = 25, ridge: float = 1e-6):
    """(intercept, slope) of P(y=1) = sigmoid(intercept + slope * z), Newton-Raphson."""
    if z.numel() < 2 or y.min() == y.max():
        return float("nan"), float("nan")
    X = torch.stack([torch.ones_like(z), z], 1).double()
    y = y.double()
    beta = torch.zeros(2, dtype=torch.float64)
    eye = torch.eye(2, dtype=torch.float64) * ridge
    for _ in range(iters):
        p = torch.sigmoid(X @ beta)
        grad = X.T @ (y - p) - ridge * beta
        hess = X.T @ (X * (p * (1 - p)).unsqueeze(1)) + eye
        step = torch.linalg.solve(hess, grad)
        beta = beta + step
        if float(step.abs().max()) < 1e-8:
            break
    return float(beta[0]), float(beta[1])


def bce(z: torch.Tensor, y: torch.Tensor) -> float:
    return float(torch.nn.functional.binary_cross_entropy_with_logits(z.double(), y.double()))


def base_rate_bce(pi: float) -> float:
    """BCE of always predicting the prevalence pi (its binary entropy, in nats)."""
    if not 0.0 < pi < 1.0:
        return float("nan")
    return -(pi * math.log(pi) + (1 - pi) * math.log(1 - pi))


def bucket_labels(edges: Sequence[int]):
    """[1, 3, 6, 9] -> ['1-2', '3-5', '6-8', '9+']."""
    out = []
    for i, e in enumerate(edges):
        if i + 1 < len(edges):
            hi = edges[i + 1] - 1
            out.append(f"{e}" if hi == e else f"{e}-{hi}")
        else:
            out.append(f"{e}+")
    return out


def bucketize(values: torch.Tensor, edges: Sequence[int]) -> torch.Tensor:
    """Bucket index per value (-1 below the first edge)."""
    e = torch.as_tensor(list(edges), dtype=values.dtype)
    return torch.bucketize(values, e, right=True) - 1


def prefix_lengths(seq_ids: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
    """1-based position of each token within its subject, in time order (same stable
    order as SequenceModularHead.forward_prefixes)."""
    n_slots = int(slot_ids.max()) + 1 if slot_ids.numel() else 1
    order = torch.argsort(seq_ids * n_slots + slot_ids, stable=True)
    s = seq_ids[order]
    counts = torch.bincount(s)
    offs = torch.cumsum(counts, 0) - counts
    rank = torch.empty_like(order)
    rank[order] = torch.arange(order.numel(), device=order.device) - offs[s]
    return rank + 1


def last_slots(seq_ids: torch.Tensor, slot_ids: torch.Tensor, n_subjects: int) -> torch.Tensor:
    out = torch.full((n_subjects,), -1, dtype=torch.long, device=slot_ids.device)
    return out.scatter_reduce(0, seq_ids.long(), slot_ids.long(), "amax", include_self=True)


# MARK: accumulator
class _Buffer:
    """Logits, labels and up to two integer keys (e.g. length, last slot) per row."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.z, self.y, self.keys = [], [], {}

    def add(self, z, y, **keys):
        self.z.append(z.detach().float().cpu().view(-1))
        self.y.append(y.detach().long().cpu().view(-1))
        for k, v in keys.items():
            self.keys.setdefault(k, []).append(v.detach().long().cpu().view(-1))

    def get(self):
        if not self.z:
            return None
        return (torch.cat(self.z), torch.cat(self.y),
                {k: torch.cat(v) for k, v in self.keys.items()})


class PriorMonitor:
    """Collects subject logits (train and val) and prefix logits (val), and writes the
    prior diagnostics at each validation run. Plain object: no state in checkpoints."""

    def __init__(self, class_counts, pos_weight=None, class_weights=None,
                 len_edges: Sequence[int] = (1, 3, 6, 9), prefix_batches: int = 10,
                 min_count: int = 5, histograms: bool = True, figures: bool = True):
        self.pi_train = effective_prior(class_counts, pos_weight, class_weights)
        self.pos_weight = (float(torch.as_tensor(pos_weight).reshape(-1)[0])
                           if pos_weight is not None else None)
        self.len_edges = tuple(int(e) for e in len_edges)
        self.prefix_batches = int(prefix_batches)
        self.min_count = int(min_count)
        self.histograms, self.figures = histograms, figures
        self.train, self.val, self.prefix = _Buffer(), _Buffer(), _Buffer()
        self._warned = set()

    # ---- collection ----------------------------------------------------------------
    def update(self, stage: str, z: torch.Tensor, labels: torch.Tensor,
               lengths: torch.Tensor, last_slot: torch.Tensor):
        buf = self.train if stage == "train" else self.val
        buf.add(z, labels, length=lengths, last_slot=last_slot)

    def set_train_prior(self, pi: float):
        """Replace the effective training prior (e.g. with per-step window labels, where the share of
        positive steps, not the subject counts, sets what the loss is calibrated to)."""
        if pi is not None and 0.0 < float(pi) < 1.0:
            self.pi_train = float(pi)

    def update_prefix(self, z: torch.Tensor, labels: torch.Tensor, prefix_len: torch.Tensor):
        self.prefix.add(z, labels, prefix_len=prefix_len)

    def reset_val(self):
        self.val.reset()
        self.prefix.reset()

    def warn_once(self, key, msg):
        if key not in self._warned:
            self._warned.add(key)
            log.warning(msg)

    # ---- summaries -------------------------------------------------------------------
    def _curve(self, z, y, key, edges=None):
        """{(cls, bucket_label): (mean prob, n)} grouped by `key` (bucketized if edges)."""
        p = torch.sigmoid(z)
        if edges is not None:
            idx, names = bucketize(key, edges), bucket_labels(edges)
        else:
            idx = key
            names = {int(v): str(int(v)) for v in torch.unique(key)}
        out = {}
        for cls, cname in ((1, "pos"), (0, "neg")):
            for b in (range(len(names)) if edges is not None else names):
                sel = (idx == b) & (y == cls)
                n = int(sel.sum())
                if n >= self.min_count:
                    label = names[b]
                    out[(cname, label)] = (float(p[sel].mean()), n)
        return out

    def summarize(self, head_bias: Optional[float] = None) -> Dict[str, float]:
        """All scalar diagnostics for the current validation run (val and train buffers)."""
        s = {"prior/train_effective": self.pi_train}
        if self.pos_weight is not None:
            s["prior/pos_weight"] = self.pos_weight
        if head_bias is not None:
            s["prior/head_bias"] = head_bias

        val = self.val.get()
        if val is not None:
            z, y, keys = val
            p = torch.sigmoid(z)
            pi = float(y.float().mean())
            s["prior/val_prevalence"] = pi
            s["prior/val_mean_prob"] = float(p.mean())
            for cls, name in ((1, "pos"), (0, "neg")):
                if (y == cls).any():
                    s[f"prior/val_mean_prob_{name}"] = float(p[y == cls].mean())
                    s[f"prior/val_mean_logit_{name}"] = float(z[y == cls].mean())
            s["prior/val_logit_offset"] = logit_offset(z, pi)
            s["prior/expected_offset"] = _logit(pi) - _logit(self.pi_train)
            a, b = logistic_calibration(z, y.float())
            s["prior/val_calib_intercept"], s["prior/val_calib_slope"] = a, b
            s["prior/val_bce"] = bce(z, y.float())
            s["prior/val_bce_base_rate"] = base_rate_bce(pi)
            s["prior/val_bce_minus_base"] = s["prior/val_bce"] - s["prior/val_bce_base_rate"]
            for (c, lab), (m, _) in self._curve(z, y, keys["length"], self.len_edges).items():
                s[f"prior_by_len/val_{c}_{lab}"] = m

        pre = self.prefix.get()
        if pre is not None:
            z, y, keys = pre
            for (c, lab), (m, _) in self._curve(z, y, keys["prefix_len"], self.len_edges).items():
                s[f"prior_by_prefix/val_{c}_{lab}"] = m

        tr = self.train.get()
        if tr is not None:
            z, y, _ = tr
            p = torch.sigmoid(z)
            for cls, name in ((1, "pos"), (0, "neg")):
                if (y == cls).any():
                    s[f"prior/train_mean_prob_{name}"] = float(p[y == cls].mean())
            w = torch.ones_like(p)
            if self.pos_weight is not None:
                w = torch.where(y == 1, torch.full_like(p, self.pos_weight), w)
            # equals pi_train when the model is calibrated to its weighted training loss
            s["prior/train_weighted_mean_prob"] = float((p * w).sum() / w.sum())
        return {k: v for k, v in s.items() if v is not None and math.isfinite(v)}

    def figure(self):
        """Mean probability per class vs tokens, last slot and prefix length."""
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator

        val, pre = self.val.get(), self.prefix.get()
        if val is None:
            return None
        z, y, keys = val
        pi = float(y.float().mean())
        panels = [("number of tokens (full sequence)", self._curve(z, y, keys["length"])),
                  ("last questionnaire (slot + 1)",
                   {(c, str(int(k) + 1)): v for (c, k), v in self._curve(z, y, keys["last_slot"]).items()})]
        if pre is not None:
            zp, yp, kp = pre
            panels.append(("prefix length (first val batches)", self._curve(zp, yp, kp["prefix_len"])))

        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.2), squeeze=False)
        for ax, (xlabel, curve) in zip(axes[0], panels):
            for cname, color, ls, mk, label in (("pos", _POS_COLOR, "-", "o", "positives"),
                                                ("neg", _NEG_COLOR, "--", "s", "negatives")):
                pts = sorted((int(lab), m) for (c, lab), (m, _) in curve.items() if c == cname)
                if pts:
                    xs, ys = zip(*pts)
                    ax.plot(xs, ys, ls=ls, marker=mk, color=color, ms=3.5, lw=1.6, label=label)
            ax.axhline(pi, color="0.45", lw=0.8, ls=":")
            ax.axhline(self.pi_train, color="0.45", lw=0.8, ls="-.")
            ax.set_xlabel(xlabel)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.25, lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0][0].set_ylabel("mean predicted probability")
        handles = [Line2D([], [], color=_POS_COLOR, ls="-", marker="o", ms=3.5, label="positives"),
                   Line2D([], [], color=_NEG_COLOR, ls="--", marker="s", ms=3.5, label="negatives"),
                   Line2D([], [], color="0.45", ls=":", label=f"val prevalence {pi:.3f}"),
                   Line2D([], [], color="0.45", ls="-.", label=f"training prior {self.pi_train:.3f}")]
        axes[0][0].legend(handles=handles, frameon=False, fontsize=7.5, loc="best")
        fig.text(0.99, 0.01, f"bins with < {self.min_count} subjects (tokens for prefixes) per class are hidden",
                 ha="right", va="bottom", fontsize=7, color="0.4")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        return fig

    # ---- writing -----------------------------------------------------------------------
    def write(self, logger, step: int, head_bias: Optional[float] = None):
        """Log everything for this validation run, then clear the buffers."""
        if logger is None:
            self.reset_val(); self.train.reset()
            return
        logger.log_metrics(self.summarize(head_bias), step=step)
        writer = getattr(logger, "experiment", None)
        val = self.val.get()
        if val is not None and writer is not None:
            z, y, _ = val
            if self.histograms and hasattr(writer, "add_histogram"):
                for cls, name in ((1, "pos"), (0, "neg")):
                    if (y == cls).any():
                        writer.add_histogram(f"prior_hist/val_logits_{name}", z[y == cls], step)
            if self.figures and hasattr(writer, "add_figure"):
                fig = self.figure()
                if fig is not None:
                    writer.add_figure("prior_fig/mean_prob_by_length", fig, step, close=True)
        self.reset_val()
        self.train.reset()
