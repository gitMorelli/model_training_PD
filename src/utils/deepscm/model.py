"""Deep SCM for longitudinal handwriting: networks and counterfactual inference.

Causal graph (the image is the only descendant of the disease stage):

    age, wave, education/laterality/profession, writer style  ->  image
    disease stage (D, tau)                                    ->  image

Batch: a dict of tensors with one row per (subject, questionnaire), N = sum_i T_i rows. It is
built from the project's SubjectBatch by data.BatchAdapter.

    x         (N, k, h, w) float in [0, 1]   k views of the questionnaire, ink = 1, paper = 0
    subject   (N,) long in [0, B)            which subject of the batch each row belongs to
    wave      (N,) long in [0, 13)           questionnaire slot (q1..q13 -> 0..12)
    age       (N,) float                     age in years when the form was filled; NaN = unknown
    D         (N,) float in {0, 1}           1 for PD cases
    tau       (N,) float                     years from the case's diagnosis (controls: from the
                                             diagnosis of their matched case); NaN if unmatched
    cat       (N, n_cat) long    optional    categorical covariates, 0 = unknown
    mod_mask  (N, k) bool        optional    False where a view was imputed (view_mask)

h and w must be divisible by 2 ** (len(widths) - 1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

Batch = Dict[str, torch.Tensor]


@dataclass
class SCMConfig:
    in_channels: int = 3                       # k views, e.g. X_window, digit_window, text_window
    n_waves: int = 13
    cat_cardinalities: Sequence[int] = ()      # one per covariate, 'unknown' (code 0) included
    widths: Sequence[int] = (32, 64, 128, 256)  # one resolution per entry, halved between entries
    z_channels: int = 16                       # channels of the spatial latent (exogenous image noise)
    ctx_dim: int = 128
    style_dim: int = 64
    disease_dim: int = 32
    # Knots of the disease-stage basis h(tau), denser between -10 and +5 years.
    tau_knots: Sequence[float] = (-20, -14, -10, -7, -4.5, -2.5, -1, 0.5, 2.5, 5, 10, 20)
    age_center: float = 60.0
    age_scale: float = 15.0
    # Writer style is pooled only from forms with tau < style_tau_max (or tau = NaN), so the
    # style vector is not itself a consequence of the disease.
    style_tau_max: float = -5.0
    style_dropout: float = 0.1                 # P(replace style by the "unknown writer" vector) in training
    style_pool_drop: float = 0.3               # P(drop a form from the style pool) in training
    beta: float = 1.0                          # weight of the KL term
    min_logsigma: float = -4.0                 # floor of the learned pixel noise (log std)


def _mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_out), nn.SiLU())


class TauBasis(nn.Module):
    """Smooth basis of time-from-diagnosis, with an explicit kink at tau = 0.

    Normalised radial basis functions on the knots, plus a post-diagnosis indicator and a
    post-diagnosis slope so the curve is free to change abruptly when treatment starts.
    NaN is mapped to tau = 0; callers multiply the result by D, so it never matters.
    """

    def __init__(self, knots: Sequence[float]):
        super().__init__()
        k = torch.tensor(sorted(float(v) for v in knots))
        gaps = k[1:] - k[:-1]
        width = torch.empty_like(k)
        width[0], width[-1] = gaps[0], gaps[-1]
        width[1:-1] = 0.5 * (gaps[1:] + gaps[:-1])
        self.register_buffer("knots", k)
        self.register_buffer("width", width)
        self.out_dim = len(k) + 2

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        tau = torch.nan_to_num(tau.float(), nan=0.0)
        tau = tau.clamp(float(self.knots[0]), float(self.knots[-1]))
        d = (tau[:, None] - self.knots) / self.width
        rbf = torch.softmax(-0.5 * d * d, dim=1)
        post = (tau > 0).float()[:, None]
        slope = F.relu(tau)[:, None] / float(self.knots[-1])
        return torch.cat([rbf, post, slope], dim=1)


class DiseasePath(nn.Module):
    """Disease code e = D * f(h(tau), context). Exactly zero whenever D == 0."""

    def __init__(self, tau_dim: int, ctx_dim: int, out_dim: int):
        super().__init__()
        self.net = _mlp(tau_dim + ctx_dim, 2 * out_dim, out_dim)

    def forward(self, D: torch.Tensor, tau_feats: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return D.float()[:, None] * self.net(torch.cat([tau_feats, ctx], dim=1))


class FiLMBlock(nn.Module):
    """Residual block modulated by the base context and, additively, by the disease code.

    The disease head has no bias and starts at zero, so with e = 0 the block is exactly the
    base block.
    """

    def __init__(self, ch: int, ctx_dim: int, dis_dim: int):
        super().__init__()
        groups = 8 if ch % 8 == 0 else 1
        self.norm1 = nn.GroupNorm(groups, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.film = nn.Linear(ctx_dim, 2 * ch)
        self.dis = nn.Linear(dis_dim, 2 * ch, bias=False)
        nn.init.zeros_(self.dis.weight)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, h: torch.Tensor, ctx: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        gamma, beta = (self.film(ctx) + self.dis(e)).chunk(2, dim=1)
        y = self.conv1(F.silu(self.norm1(h)))
        y = self.norm2(y) * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return h + self.conv2(F.silu(y))


class Encoder(nn.Module):
    """q(z | x, parents): abduction of the image noise."""

    def __init__(self, cfg: SCMConfig):
        super().__init__()
        w = list(cfg.widths)
        self.stem = nn.Conv2d(cfg.in_channels, w[0], 3, padding=1)
        self.blocks = nn.ModuleList(FiLMBlock(c, cfg.ctx_dim, cfg.disease_dim) for c in w)
        self.downs = nn.ModuleList(nn.Conv2d(w[i], w[i + 1], 3, stride=2, padding=1) for i in range(len(w) - 1))
        self.out = nn.Conv2d(w[-1], 2 * cfg.z_channels, 1)

    def forward(self, x, ctx, e) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        for i, block in enumerate(self.blocks):
            h = block(h, ctx, e)
            if i < len(self.downs):
                h = self.downs[i](h)
        mu, logvar = self.out(F.silu(h)).chunk(2, dim=1)
        return mu.float(), logvar.float().clamp(-12.0, 4.0)   # float32 under autocast too


class Decoder(nn.Module):
    """Image mechanism: x = f(parents, z)."""

    def __init__(self, cfg: SCMConfig):
        super().__init__()
        w = list(cfg.widths)[::-1]
        self.stem = nn.Conv2d(cfg.z_channels, w[0], 3, padding=1)
        self.blocks = nn.ModuleList(FiLMBlock(c, cfg.ctx_dim, cfg.disease_dim) for c in w)
        self.ups = nn.ModuleList(nn.Conv2d(w[i], w[i + 1], 3, padding=1) for i in range(len(w) - 1))
        self.out = nn.Conv2d(w[-1], cfg.in_channels, 3, padding=1)

    def forward(self, z, ctx, e) -> torch.Tensor:
        h = self.stem(z)
        for i, block in enumerate(self.blocks):
            h = block(h, ctx, e)
            if i < len(self.ups):
                h = self.ups[i](F.interpolate(h, scale_factor=2.0, mode="nearest"))
        # Linear output: a sigmoid here saturates on the white background and stops learning.
        return self.out(F.silu(h)).float()


class ImageFeatures(nn.Module):
    """Small CNN -> one vector per image. Used by the style encoder and the stage predictor."""

    def __init__(self, in_channels: int, widths: Sequence[int], out_dim: int):
        super().__init__()
        layers, c = [], in_channels
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, stride=2, padding=1), nn.GroupNorm(8 if w % 8 == 0 else 1, w), nn.SiLU()]
            c = w
        self.cnn = nn.Sequential(*layers)
        self.head = nn.Linear(c, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.cnn(x).mean(dim=(2, 3)))


def _age_features(age: torch.Tensor, cfg: SCMConfig) -> torch.Tensor:
    """(N, 2): standardised age (0 when unknown) and an 'age is known' flag."""
    known = torch.isfinite(age)
    a = (torch.nan_to_num(age.float(), nan=cfg.age_center) - cfg.age_center) / cfg.age_scale
    return torch.stack([a, known.float()], dim=1)


class CovariateEmbed(nn.Module):
    """Embeds age, questionnaire wave and the static covariates into one vector."""

    FREQS = (0.5, 1.0, 2.0)

    def __init__(self, cfg: SCMConfig):
        super().__init__()
        self.cfg = cfg
        self.wave = nn.Embedding(cfg.n_waves, 16)
        self.cats = nn.ModuleList(nn.Embedding(c, 8) for c in cfg.cat_cardinalities)
        self.out_dim = 16 + 8 * len(self.cats) + 2 + 2 * len(self.FREQS)

    def forward(self, age, wave, cat=None) -> torch.Tensor:
        a = _age_features(age, self.cfg)
        feats = [a]
        for f in self.FREQS:
            feats += [torch.sin(math.pi * f * a[:, :1]), torch.cos(math.pi * f * a[:, :1])]
        feats.append(self.wave(wave))
        if len(self.cats):
            if cat is None:
                raise ValueError("config declares categorical covariates but the batch has no 'cat'")
            feats += [emb(cat[:, j]) for j, emb in enumerate(self.cats)]
        return torch.cat(feats, dim=1)


class HandwritingSCM(nn.Module):
    """Conditional VAE playing the role of the image mechanism of the SCM.

    Base model (trained on non-PD subjects): image | age, wave, covariates, writer style, z.
    Disease pathway (trained on the matched set): additive modulation driven by D * h(tau),
    identically zero for controls, so do(D = 0) is "decode with the base model".
    """

    def __init__(self, cfg: SCMConfig):
        super().__init__()
        self.cfg = cfg
        self.down = 2 ** (len(cfg.widths) - 1)
        self.tau_basis = TauBasis(cfg.tau_knots)
        self.style_enc = ImageFeatures(cfg.in_channels, cfg.widths, cfg.style_dim)
        self.null_style = nn.Parameter(torch.zeros(cfg.style_dim))
        self.cov = CovariateEmbed(cfg)
        self.ctx_net = _mlp(self.cov.out_dim + cfg.style_dim, 2 * cfg.ctx_dim, cfg.ctx_dim)
        self.dis_enc = DiseasePath(self.tau_basis.out_dim, cfg.ctx_dim, cfg.disease_dim)
        self.dis_dec = DiseasePath(self.tau_basis.out_dim, cfg.ctx_dim, cfg.disease_dim)
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
        self.log_sigma = nn.Parameter(torch.full((cfg.in_channels,), -2.0))

    # ---- parameter groups -------------------------------------------------------------
    def disease_parameters(self):
        params = list(self.dis_enc.parameters()) + list(self.dis_dec.parameters())
        for m in self.modules():
            if isinstance(m, FiLMBlock):
                params += list(m.dis.parameters())
        return params

    def base_parameters(self):
        disease = {id(p) for p in self.disease_parameters()}
        return [p for p in self.parameters() if id(p) not in disease]

    # ---- writer style -----------------------------------------------------------------
    def style(self, batch: Batch) -> torch.Tensor:
        """Leave-one-out writer style: mean feature of the subject's *other* eligible forms."""
        x, subject, tau = batch["x"], batch["subject"], batch["tau"]
        feats = self.style_enc(x)
        eligible = torch.isnan(tau) | (tau < self.cfg.style_tau_max)
        if self.training and self.cfg.style_pool_drop > 0:
            eligible = eligible & (torch.rand_like(feats[:, 0]) > self.cfg.style_pool_drop)
        w = eligible.to(feats.dtype)[:, None]
        n_subjects = int(subject.max().item()) + 1
        sums = feats.new_zeros(n_subjects, feats.shape[1]).index_add_(0, subject, feats * w)
        counts = feats.new_zeros(n_subjects, 1).index_add_(0, subject, w)
        loo_sum = sums[subject] - feats * w
        loo_count = counts[subject] - w
        known = loo_count > 0.5
        if self.training and self.cfg.style_dropout > 0:
            known = known & (torch.rand_like(loo_count) > self.cfg.style_dropout)
        pooled = loo_sum / loo_count.clamp(min=1.0)
        return torch.where(known, pooled, self.null_style.expand_as(pooled))

    def context(self, batch: Batch, style: torch.Tensor, age=None, wave=None) -> torch.Tensor:
        cov = self.cov(
            batch["age"] if age is None else age,
            batch["wave"] if wave is None else wave,
            batch.get("cat"),
        )
        return self.ctx_net(torch.cat([cov, style], dim=1))

    # ---- mechanism --------------------------------------------------------------------
    def encode(self, x, ctx, D, tau):
        return self.encoder(x, ctx, self.dis_enc(D, self.tau_basis(tau), ctx))

    def decode(self, z, ctx, D, tau):
        return self.decoder(z, ctx, self.dis_dec(D, self.tau_basis(tau), ctx))

    def _check(self, x: torch.Tensor):
        if x.shape[-2] % self.down or x.shape[-1] % self.down:
            raise ValueError(f"image height and width must be divisible by {self.down}, got {tuple(x.shape[-2:])}")

    def loss(self, batch: Batch, beta: Optional[float] = None) -> Dict[str, torch.Tensor]:
        """Per-row negative ELBO, divided by the number of pixels so values are comparable.
        beta overrides cfg.beta (used for the KL warm-up in stage A)."""
        x, D, tau = batch["x"], batch["D"], batch["tau"]
        self._check(x)
        ctx = self.context(batch, self.style(batch))
        tau_feats = self.tau_basis(tau)
        e_enc, e_dec = self.dis_enc(D, tau_feats, ctx), self.dis_dec(D, tau_feats, ctx)
        mu, logvar = self.encoder(x, ctx, e_enc)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        mean = self.decoder(z, ctx, e_dec)
        # Size of the disease modulation (mean squared FiLM shift), zero for controls.
        effect = sum(b.dis(e_enc).pow(2).mean(1) for b in self.encoder.blocks) \
            + sum(b.dis(e_dec).pow(2).mean(1) for b in self.decoder.blocks)
        log_sigma = self.log_sigma.clamp(min=self.cfg.min_logsigma)[None, :, None, None]
        nll = 0.5 * ((x - mean) / log_sigma.exp()) ** 2 + log_sigma + 0.5 * math.log(2 * math.pi)
        if "mod_mask" in batch:
            nll = nll * batch["mod_mask"].to(nll.dtype)[:, :, None, None]
        n_dims = x[0].numel()
        nll = nll.flatten(1).sum(1) / n_dims
        kl = 0.5 * (mu ** 2 + logvar.exp() - 1.0 - logvar).flatten(1).sum(1) / n_dims
        beta = self.cfg.beta if beta is None else beta
        return {"neg_elbo": nll + beta * kl, "nll": nll, "kl": kl, "mean": mean, "effect": effect}

    # ---- counterfactuals --------------------------------------------------------------
    def counterfactual(
        self,
        batch: Batch,
        D_cf: torch.Tensor,
        tau_cf: torch.Tensor,
        age_cf: Optional[torch.Tensor] = None,
        wave_cf: Optional[torch.Tensor] = None,
        sample: bool = False,
        keep_residual: bool = False,
    ) -> torch.Tensor:
        """Abduction -> action -> prediction for every row of the batch.

        Writer style and the image noise z are inferred from the factual form and held fixed.
        D_cf / tau_cf set the disease stage; age_cf / wave_cf (optional) move the form in time,
        e.g. age_cf = age + 5 and tau_cf = tau + 5 for "five years later".
        keep_residual re-applies the factual pixel residual (sharper, but ghosts if strokes move).
        """
        x, D, tau = batch["x"], batch["D"], batch["tau"]
        self._check(x)
        style = self.style(batch)
        ctx = self.context(batch, style)
        mu, logvar = self.encode(x, ctx, D, tau)                       # abduction
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        moved = age_cf is not None or wave_cf is not None
        ctx_cf = self.context(batch, style, age_cf, wave_cf) if moved else ctx
        x_cf = self.decode(z, ctx_cf, D_cf, tau_cf)                    # action + prediction
        if keep_residual:
            x_cf = x_cf + (x - self.decode(z, ctx, D, tau))
        x_cf = x_cf.clamp(0.0, 1.0)
        if "mod_mask" in batch:    # a modality missing on the factual form stays missing
            x_cf = x_cf * batch["mod_mask"].to(x_cf.dtype)[:, :, None, None]
        return x_cf


class StagePredictor(nn.Module):
    """Anti-causal predictor of disease stage from a form: P(D = 1 | x) and E[tau | x].

    Sees age and wave so it cannot score by reading them off the handwriting. Train it on the
    matched set only. One copy gives the feature space of the counterfactual loss; a second,
    independently trained copy is kept for evaluation.
    """

    TAU_SCALE = 10.0

    def __init__(self, cfg: SCMConfig, feat_dim: int = 128, use_image: bool = True):
        super().__init__()
        self.cfg = cfg
        self.use_image = use_image   # False = age-and-wave-only baseline for the placebo test
        self.features = ImageFeatures(cfg.in_channels, cfg.widths, feat_dim)
        self.wave = nn.Embedding(cfg.n_waves, 16)
        self.head = nn.Sequential(nn.Linear(feat_dim + 18, feat_dim), nn.SiLU(), nn.Linear(feat_dim, 2))

    def embed(self, x, age, wave) -> torch.Tensor:
        """Last hidden layer: the features in which counterfactuals are compared with real forms."""
        feats = self.features(x)
        if not self.use_image:
            feats = torch.zeros_like(feats)
        return self.head[1](self.head[0](torch.cat([feats, _age_features(age, self.cfg), self.wave(wave)], dim=1)))

    def forward(self, x, age, wave) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.head[2](self.embed(x, age, wave)).float()
        return out[:, 0], out[:, 1] * self.TAU_SCALE   # logit of D, predicted tau in years
