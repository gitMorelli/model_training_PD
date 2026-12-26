"""Training stages, counterfactual queries and soundness checks of the handwriting SCM.

Every function takes any re-iterable of batches; `adapt` maps what the loader yields to the dict
described in model.py (data.BatchAdapter for the project's SubjectBatch).

    fit_base(model, controls_loader, ...)            base model, women without PD only
    fit_predictor(predictor, matched_loader, ...)    disease-stage predictor on the matched set
    fit_disease(model, predictor, matched_loader)    disease pathway only, base model frozen
    evaluate(model, eval_predictor, val_loader)      eval_predictor: one that fit_disease never saw
"""
from __future__ import annotations

import contextlib
import math
import os
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.utils.deepscm.model import Batch, HandwritingSCM, StagePredictor

Adapt = Optional[Callable[[object], Batch]]
TAU_EDGES = (-5.0, 2.0)   # stage bins of the counterfactual loss: < -5y, -5y to +2y, > +2y


# ---- Helpers -------------------------------------------------------------------------------
def to_device(batch: Batch, device) -> Batch:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def group_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of `values` over the rows in `mask`; zero if the mask is empty."""
    m = mask.to(values.dtype)
    return (values * m).sum() / m.sum().clamp(min=1.0)


def _autocast(device, amp: bool):
    """bf16 autocast (no gradient scaler needed), or nothing."""
    if not amp:
        return contextlib.nullcontext()
    return torch.autocast(torch.device(device).type, dtype=torch.bfloat16)


def iterate(loader: Iterable, adapt: Adapt, device, max_batches: Optional[int] = None):
    for i, raw in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            return
        batch = to_device(adapt(raw) if adapt else raw, device)
        if len(batch["x"]):                       # the adapter may drop every form of a small batch
            yield batch


def _set_grads(params: Sequence[torch.nn.Parameter], loss: torch.Tensor, clip: float, retain: bool = False):
    grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=retain)
    for p, g in zip(params, grads):
        p.grad = g
    torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], clip)


def _run(name: str, module: torch.nn.Module, groups: List[dict], compute: Callable, loader: Iterable, steps: int, *,
         adapt: Adapt = None, device="cuda", amp: bool = False, warmup: int = 0, validate: Optional[Callable] = None,
         val_every: int = 1000, log_every: int = 100, log: Optional[Callable] = None,
         on_epoch: Optional[Callable] = None, folder: Optional[str] = None) -> None:
    """Shared loop. compute(batch, step) sets the gradients and returns numbers to log.

    One pass over the loader is an epoch: on_epoch(epoch) is called before each one (the pattern
    sampler needs it to rotate the controls). The learning rate warms up, then follows a cosine.
    With validate, the weights with the lowest value are the ones left in `module` at the end.
    With folder, <name>_last.pt is rewritten at every validation and a killed job resumes from it.
    """
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    base_lrs = [g["lr"] for g in opt.param_groups]
    step, epoch, best, best_state = 0, 0, math.inf, None
    last = os.path.join(folder, f"{name}_last.pt") if folder else None
    if last and os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        module.load_state_dict(ck["module"])
        opt.load_state_dict(ck["opt"])
        step, epoch, best, best_state = ck["step"], ck["epoch"] + 1, ck["best"], ck["best_state"]
        print(f"[{name}] resuming at step {step} of {steps}", flush=True)
    log = log or (lambda stage, s, values: print(
        f"[{stage} {s}] " + "  ".join(f"{k} {v:.4f}" for k, v in values.items()), flush=True))

    def checkpoint(value):
        nonlocal best, best_state
        if value is not None and value < best:
            best = value
            best_state = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
        if last:
            torch.save(dict(module=module.state_dict(), opt=opt.state_dict(), step=step, epoch=epoch,
                            best=best, best_state=best_state), last + ".tmp")
            os.replace(last + ".tmp", last)            # a job killed while saving keeps the old file

    while step < steps:
        if on_epoch:
            on_epoch(epoch)
        module.train()
        n_batches = 0
        for batch in iterate(loader, adapt, device):
            n_batches += 1
            step += 1
            factor = min(1.0, step / max(warmup, 1)) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / steps)))
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * factor
            opt.zero_grad(set_to_none=True)
            values = compute(batch, step)
            opt.step()
            if log_every and step % log_every == 0:
                log(name, step, {k: float(torch.as_tensor(v).detach()) for k, v in values.items()})
            if step % val_every == 0 or step >= steps:
                value = None
                if validate:
                    metrics = validate()
                    value = metrics["objective"]
                    log(f"{name}_val", step, metrics)
                    module.train()
                checkpoint(value)
            if step >= steps:
                break
        if n_batches == 0:
            raise ValueError(f"[{name}] the loader yielded no batches")
        epoch += 1
    if best_state is not None:
        module.load_state_dict(best_state)
        print(f"[{name}] kept the weights with the lowest validation objective ({best:.4f})", flush=True)
    module.eval()


# ---- Base model on women without PD --------------------------------------------------------
def fit_base(model: HandwritingSCM, loader: Iterable, steps: int, lr: float = 2e-4, kl_warmup_steps: int = 2000,
             val_loader: Optional[Iterable] = None, max_val_batches: Optional[int] = None, name: str = "base",
             adapt: Adapt = None, device="cuda", amp: bool = False, clip: float = 1.0, **run_kwargs) -> None:
    """Trains everything except the disease pathway. Batches must contain only D = 0 rows.

    The KL weight rises linearly from 0 to cfg.beta over kl_warmup_steps. If the logged kl stays
    at 0, the latent has collapsed: reconstructions are blank and counterfactuals meaningless.
    """
    model.to(device)
    params = model.base_parameters()

    def compute(batch, step):
        if bool((batch["D"] > 0.5).any()):
            raise ValueError("the base model must not see PD cases: it is the no-disease mechanism")
        with _autocast(device, amp):
            out = model.loss(batch, beta=model.cfg.beta * min(1.0, step / max(kl_warmup_steps, 1)))
        _set_grads(params, out["neg_elbo"].mean(), clip)
        return {"nll": out["nll"].mean(), "kl": out["kl"].mean()}

    @torch.no_grad()
    def validate():
        model.eval()
        sums, n = {"objective": 0.0, "nll": 0.0, "kl": 0.0, "recon_l1": 0.0, "blank_l1": 0.0}, 0
        for batch in iterate(val_loader, adapt, device, max_val_batches):
            controls = batch["D"] < 0.5
            with _autocast(device, amp):
                out = model.loss(batch)
            recon = _masked(out["mean"].clamp(0, 1), batch)
            per_row = {"objective": out["neg_elbo"], "nll": out["nll"], "kl": out["kl"],
                       "recon_l1": (recon - batch["x"]).abs().flatten(1).mean(1),
                       "blank_l1": batch["x"].abs().flatten(1).mean(1)}
            for k, v in per_row.items():
                sums[k] += float(v[controls].sum())
            n += int(controls.sum())
        if n == 0:
            raise ValueError("the validation loader yielded no controls")
        return {k: v / n for k, v in sums.items()}

    _run(name, model, [{"params": params, "lr": lr}], compute, loader, steps, adapt=adapt, device=device, amp=amp,
         validate=validate if val_loader is not None else None, **run_kwargs)


# ---- Stage predictor on the matched set ----------------------------------------------------
def predictor_loss(predictor: StagePredictor, batch: Batch, tau_rows: str = "cases") -> torch.Tensor:
    """Classification of D (cases and controls weighted equally) plus regression of tau.

    tau_rows="cases": regress tau on case rows (what fit_disease and evaluate need).
    tau_rows="all":   regress tau on every row with a finite tau; with a controls-only loader
                      this trains the placebo predictor (see tau_r2).
    """
    D, tau = batch["D"].float(), batch["tau"]
    logit, tau_hat = predictor(batch["x"], batch["age"], batch["wave"])
    bce = F.binary_cross_entropy_with_logits(logit, D, reduction="none")
    loss = group_mean(bce, D > 0.5) + group_mean(bce, D < 0.5)
    rows = torch.isfinite(tau) & ((D > 0.5) if tau_rows == "cases" else torch.ones_like(D, dtype=torch.bool))
    s = predictor.TAU_SCALE
    reg = F.smooth_l1_loss(tau_hat / s, torch.nan_to_num(tau) / s, reduction="none")
    return loss + group_mean(reg, rows)


def fit_predictor(predictor: StagePredictor, loader: Iterable, steps: int, lr: float = 2e-4, tau_rows: str = "cases",
                  val_loader: Optional[Iterable] = None, max_val_batches: Optional[int] = None,
                  name: str = "predictor", adapt: Adapt = None, device="cuda", amp: bool = False, clip: float = 1.0,
                  **run_kwargs) -> None:
    predictor.to(device)
    params = list(predictor.parameters())

    def compute(batch, step):
        with _autocast(device, amp):
            loss = predictor_loss(predictor, batch, tau_rows)
        _set_grads(params, loss, clip)
        return {"loss": loss, "case_forms": (batch["D"] > 0.5).sum(), "control_forms": (batch["D"] < 0.5).sum()}

    def validate():
        m = predictor_metrics(predictor, val_loader, adapt, device, max_val_batches)
        return {"objective": m["balanced_bce"], **m}

    _run(name, predictor, [{"params": params, "lr": lr}], compute, loader, steps, adapt=adapt, device=device, amp=amp,
         validate=validate if val_loader is not None else None, **run_kwargs)


@torch.no_grad()
def predictor_metrics(predictor: StagePredictor, loader: Iterable, adapt: Adapt = None, device="cuda",
                      max_batches: Optional[int] = None) -> Dict[str, float]:
    """Per-form ROC AUC of case vs control (overall and per stage bin) and tau error on cases."""
    predictor.to(device).eval()
    cols: Dict[str, list] = {"logit": [], "tau_hat": [], "D": [], "tau": []}
    for batch in iterate(loader, adapt, device, max_batches):
        logit, tau_hat = predictor(batch["x"], batch["age"], batch["wave"])
        for k, v in zip(cols, (logit, tau_hat, batch["D"], batch["tau"])):
            cols[k].append(v.float().cpu())
    logit, tau_hat, D, tau = (torch.cat(v) for v in cols.values())
    bce = F.binary_cross_entropy_with_logits(logit, D, reduction="none")
    out = {"balanced_bce": float(0.5 * (group_mean(bce, D > 0.5) + group_mean(bce, D < 0.5))),
           "auc": roc_auc(logit, D > 0.5)}
    for label, rows in _stage_bins(tau, TAU_EDGES):
        out[f"auc_{label}"] = roc_auc(logit[rows], D[rows] > 0.5)
    cases = (D > 0.5) & torch.isfinite(tau)
    out["case_tau_mae"] = float((tau_hat - tau)[cases].abs().mean()) if bool(cases.any()) else math.nan
    return out


def roc_auc(score: torch.Tensor, positive: torch.Tensor) -> float:
    """Probability that a positive scores above a negative (ties count one half); NaN if a class is missing."""
    pos, neg = score[positive].double(), score[~positive].double().sort().values
    if len(pos) == 0 or len(neg) == 0:
        return math.nan
    below = torch.searchsorted(neg, pos, right=False) + torch.searchsorted(neg, pos, right=True)
    return float(below.double().mean() / (2 * len(neg)))


def _stage_bins(tau: torch.Tensor, edges: Sequence[float]):
    """[(label, row mask), ...], one per stage bin, over the rows with a known tau."""
    stage = torch.bucketize(torch.nan_to_num(tau), torch.as_tensor(edges, dtype=tau.dtype, device=tau.device))
    known = torch.isfinite(tau)
    labels = ([f"tau_below_{edges[0]:g}"] + [f"tau_{a:g}_to_{b:g}" for a, b in zip(edges[:-1], edges[1:])]
              + [f"tau_above_{edges[-1]:g}"])
    return [(label, known & (stage == b)) for b, label in enumerate(labels)]


# ---- Disease pathway on the matched set ----------------------------------------------------
def _masked(x: torch.Tensor, batch: Batch) -> torch.Tensor:
    return x * batch["mod_mask"].to(x.dtype)[:, :, None, None] if "mod_mask" in batch else x


def _mean_gap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Unbiased estimate of |E[a] - E[b]|^2 per feature (linear-kernel MMD), b held constant.
    The plain squared difference of batch means would also reward shrinking the spread of a."""
    n, mb = a.shape[0], b.mean(0)
    total = a.sum(0)
    aa = ((total * total).sum() - (a * a).sum()) / (n * (n - 1))
    return (aa - 2.0 * (a.mean(0) * mb).sum() + (mb * mb).sum()) / a.shape[1]


def _features(model: HandwritingSCM, predictor: StagePredictor, x, age, wave) -> torch.Tensor:
    """Disease-specific features (predictor) plus general appearance features (style encoder).
    The predictor alone is nearly blind to changes it never needed, e.g. larger-than-normal writing."""
    return torch.cat([predictor.embed(x, age, wave), model.style_enc(x)], dim=1).float()


def stage_gap(flipped: torch.Tensor, ref: torch.Tensor, D: torch.Tensor, tau: torch.Tensor,
              tau_edges: Sequence[float]) -> Optional[torch.Tensor]:
    """Distance between forms moved to a disease status and real forms in that status, averaged over
    the stage bins that hold at least two cases and two controls. None if there is no such bin."""
    known = torch.isfinite(tau)
    if int(known.sum()) < 4:
        return None
    mean, std = ref[known].mean(0), ref[known].std(0).clamp(min=1e-3)
    flipped, ref = (flipped - mean) / std, (ref - mean) / std
    terms = []
    for _, rows in _stage_bins(tau, tau_edges):
        cases, controls = rows & (D > 0.5), rows & (D < 0.5)
        if int(cases.sum()) >= 2 and int(controls.sum()) >= 2:
            terms.append(_mean_gap(flipped[cases], ref[controls]))      # disease removed vs controls
            terms.append(_mean_gap(flipped[controls], ref[cases]))      # disease added vs cases
    return torch.stack(terms).mean() if terms else None


def _flip_features(model, predictor, batch, recon):
    """Features of every form with its disease status flipped at its own tau, and of its reconstruction."""
    D, tau, age, wave = batch["D"].float(), batch["tau"], batch["age"], batch["wave"]
    with torch.no_grad():
        ref = _features(model, predictor, recon, age, wave)
    return _features(model, predictor, model.counterfactual(batch, 1.0 - D, tau), age, wave), ref


def counterfactual_loss(model: HandwritingSCM, predictor: StagePredictor, batch: Batch, recon: torch.Tensor,
                        tau_edges: Sequence[float] = TAU_EDGES) -> torch.Tensor:
    """Makes counterfactuals follow the real distribution at the stage they were moved to.

        cases under do(D = 0)             should be distributed like controls of the same stage bin;
        controls under do(D = 1, tau)     should be distributed like cases of the same stage bin.

    The comparison is legitimate because controls are matched to cases. It does two jobs the
    likelihood cannot do alone: it stops the encoder hiding the disease in the image noise z (first
    line), and it sets the size of the effect stage by stage, including "no effect" where early
    cases look like controls (second line). Asking the predictor to simply classify the flipped
    forms correctly exaggerates the effect instead.

    Reference forms are reconstructions (`recon`), so both sides went through the decoder. Bins with
    fewer than two cases or controls in the batch are skipped: use paired_control batches.
    """
    gap = stage_gap(*_flip_features(model, predictor, batch, recon), batch["D"], batch["tau"], tau_edges)
    return batch["x"].new_zeros(()) if gap is None else gap


def fit_disease(model: HandwritingSCM, predictor: StagePredictor, loader: Iterable, steps: int, lr: float = 1e-4,
                lam_cf: float = 2.0, tau_edges: Sequence[float] = TAU_EDGES, val_loader: Optional[Iterable] = None,
                max_val_batches: Optional[int] = None, name: str = "disease", adapt: Adapt = None, device="cuda",
                amp: bool = False, clip: float = 1.0, **run_kwargs) -> None:
    """Trains the disease pathway D * h(tau) on matched cases and controls. The base model is frozen,
    so the outputs for controls do not change by a single bit.

    The log shows case_forms and control_forms of the batch: with too few of either, the step teaches
    little; raise batch_size or shuffle_buffer.

    lam_cf: weight of counterfactual_loss. With 0 the likelihood alone still learns the shape of the
    effect over tau, but underestimates its size, because part of the disease stays in z.
    """
    model.to(device)
    predictor.to(device).eval()
    params, frozen = model.disease_parameters(), model.base_parameters() + list(predictor.parameters())
    for p in frozen:
        p.requires_grad_(False)

    def compute(batch, step):
        is_case = batch["D"] > 0.5
        with _autocast(device, amp):
            out = model.loss(batch)
            recon = _masked(out["mean"].detach().clamp(0.0, 1.0), batch)
            cf = (counterfactual_loss(model, predictor, batch, recon, tau_edges) if lam_cf > 0
                  else out["nll"].new_zeros(()))
        loss = group_mean(out["neg_elbo"], is_case) + lam_cf * cf
        if loss.requires_grad:
            _set_grads(params, loss, clip)
        return {"case_nll": group_mean(out["nll"], is_case), "cf": cf, "effect": group_mean(out["effect"], is_case),
                "case_forms": is_case.sum(), "control_forms": (~is_case).sum()}

    @torch.no_grad()
    def validate():
        """Same objective as in training, with the gap computed on all validation forms at once."""
        model.eval()
        elbo, n, parts = 0.0, 0, []
        for batch in iterate(val_loader, adapt, device, max_val_batches):
            is_case = batch["D"] > 0.5
            with _autocast(device, amp):
                elbo += float(model.loss(batch)["neg_elbo"][is_case].sum())
                recon = model.counterfactual(batch, batch["D"].float(), batch["tau"])
                flipped, ref = _flip_features(model, predictor, batch, recon)
            n += int(is_case.sum())
            parts.append((flipped.cpu(), ref.cpu(), batch["D"].cpu(), batch["tau"].cpu()))
        gap = stage_gap(*(torch.cat(p) for p in zip(*parts)), tau_edges) if parts else None
        if n == 0 or gap is None:
            raise ValueError("the validation set needs cases and controls in at least one stage bin")
        return {"objective": elbo / n + lam_cf * float(gap), "case_neg_elbo": elbo / n, "cf": float(gap)}

    try:
        _run(name, model, [{"params": params, "lr": lr}], compute, loader, steps, adapt=adapt, device=device, amp=amp,
             validate=validate if val_loader is not None else None, **run_kwargs)
    finally:
        for p in frozen:
            p.requires_grad_(True)


# ---- Counterfactual queries and soundness checks -------------------------------------------
@torch.no_grad()
def tau_sweep(model: HandwritingSCM, batch: Batch, taus: Sequence[float]) -> torch.Tensor:
    """do(D = 1, tau = t) for every t: returns (len(taus), N, k, h, w). The handwriting
    trajectory each form would have followed across disease stages, age held fixed."""
    model.eval()
    ones = torch.ones_like(batch["D"], dtype=torch.float)
    return torch.stack([model.counterfactual(batch, ones, torch.full_like(ones, float(t))) for t in taus])


@torch.no_grad()
def time_shift(model: HandwritingSCM, batch: Batch, years: float, wave_cf: Optional[torch.Tensor] = None) -> torch.Tensor:
    """"Time passes": age and tau move together, disease status unchanged. Compare the result
    with the subject's real later forms (feature distributions, not pixels)."""
    model.eval()
    return model.counterfactual(batch, batch["D"].float(), batch["tau"] + years,
                                age_cf=batch["age"] + years, wave_cf=wave_cf)


@torch.no_grad()
def evaluate(model: HandwritingSCM, predictor: StagePredictor, loader: Iterable, adapt: Adapt = None,
             device="cuda", max_batches: Optional[int] = None) -> Dict[str, float]:
    """Composition and effectiveness, averaged over forms. Use a predictor that fit_disease never saw.

    composition_l1               mean |x - x_cf| under the null intervention (reconstruction error)
    blank_l1                     the same for a blank page: composition_l1 must be well below it
    real_case_detected           share of real case forms the predictor calls PD
    real_control_detected        share of real control forms it calls PD (false positives)
    cf_case_to_control_detected  share of do(D = 0) counterfactuals of cases it calls PD;
                                 should come down to real_control_detected
    cf_control_to_case_detected  share of do(D = 1, tau = pseudo-tau) counterfactuals of controls it
                                 calls PD; should match real_case_detected. Higher means the model
                                 exaggerates the disease.
    real_case_tau_mae            |predicted - true tau| on real case forms, in years
    cf_control_to_case_tau_mae   the same on those counterfactuals; should match real_case_tau_mae
    """
    model.to(device).eval()
    predictor.to(device).eval()
    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}

    def add(name, values, mask=None):
        values = values if mask is None else values[mask]
        sums[name] = sums.get(name, 0.0) + float(values.sum())
        counts[name] = counts.get(name, 0) + values.numel()

    for batch in iterate(loader, adapt, device, max_batches):
        x, D, tau, age, wave = batch["x"], batch["D"].float(), batch["tau"], batch["age"], batch["wave"]
        is_case = D > 0.5
        to_case = (D < 0.5) & torch.isfinite(tau)
        add("composition_l1", (model.counterfactual(batch, D, tau) - x).abs().flatten(1).mean(1))
        add("blank_l1", x.abs().flatten(1).mean(1))
        logit, tau_hat = predictor(x, age, wave)
        add("real_case_detected", (logit > 0).float(), is_case)
        add("real_control_detected", (logit > 0).float(), ~is_case)
        add("real_case_tau_mae", (tau_hat - torch.nan_to_num(tau)).abs(), is_case & torch.isfinite(tau))
        logit_cf, tau_hat_cf = predictor(model.counterfactual(batch, 1.0 - D, tau), age, wave)
        add("cf_case_to_control_detected", (logit_cf > 0).float(), is_case)
        add("cf_control_to_case_detected", (logit_cf > 0).float(), to_case)
        add("cf_control_to_case_tau_mae", (tau_hat_cf - torch.nan_to_num(tau)).abs(), to_case)
    return {k: sums[k] / counts[k] if counts[k] else math.nan for k in sums}


@torch.no_grad()
def tau_r2(predictor: StagePredictor, loader: Iterable, adapt: Adapt = None, device="cuda",
           rows: str = "controls", max_batches: Optional[int] = None) -> float:
    """R^2 of predicted vs true tau on the chosen rows ("controls", "cases" or "all").

    Placebo test: train one StagePredictor(cfg) and one StagePredictor(cfg, use_image=False)
    on control rows only (fit_predictor(..., tau_rows="all")), then compare tau_r2 of the two
    on held-out controls. Handwriting should add nothing to age and wave; if it does, the
    pseudo-tau of controls is predictable from ageing or scan artefacts.
    """
    predictor.to(device).eval()
    preds, targets = [], []
    for batch in iterate(loader, adapt, device, max_batches):
        D, tau = batch["D"].float(), batch["tau"]
        keep = torch.isfinite(tau)
        if rows != "all":
            keep = keep & ((D < 0.5) if rows == "controls" else (D > 0.5))
        _, tau_hat = predictor(batch["x"], batch["age"], batch["wave"])
        preds.append(tau_hat[keep].cpu())
        targets.append(tau[keep].cpu())
    pred, target = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return float(1.0 - np.sum((pred - target) ** 2) / max(np.sum((target - target.mean()) ** 2), 1e-8))
