"""
Family 4 - texture.  Computed on the cell crop (plus ``texture_pad`` px)
with ink made bright, so the polarity of the input does not matter.

Not implemented: LBP runs (LBPruns), wavelet-domain LBP, curvelet transform
and HMM-based models.  On our near-binary ~60 px cells they would mostly
duplicate LBP / wavelet energy; they can be added as new registered
features if needed.
"""
import numpy as np
from scipy import ndimage as ndi

from ..core import (NAN, cell_feature, debug_view, f_, ink_runs,
                    interior_gap_runs, mean_std, pooled_feature)


# --------------------------------------------------------------------------- #
# run lengths (Bulacu f5)
# --------------------------------------------------------------------------- #
@cell_feature("run_length_stats", group="generic", family="texture",
              keys=("ink_run_h_mean", "ink_run_h_std", "gap_run_h_mean", "gap_run_h_std",
                    "ink_run_v_mean", "ink_run_v_std", "gap_run_v_mean", "gap_run_v_std"),
              ref="legacy")
def run_length_stats(ctx):
    """(legacy) mean/std of ink runs and of interior background runs,
    horizontally and vertically, inside the bounding box."""
    out = {}
    for axis, tag in ((0, "h"), (1, "v")):
        out[f"ink_run_{tag}_mean"], out[f"ink_run_{tag}_std"] = mean_std(ink_runs(ctx.crop, axis))
        out[f"gap_run_{tag}_mean"], out[f"gap_run_{tag}_std"] = mean_std(interior_gap_runs(ctx.crop, axis))
    return out


def _rl_hist(values, n):
    v = np.minimum(np.asarray(values, dtype=np.int64), n) - 1
    return np.bincount(v[v >= 0], minlength=n).astype(np.float64)


def _register_rl(name, which, axis, doc):
    def fn(ctx):
        runs_ = ink_runs(ctx.crop, axis) if which == "ink" else interior_gap_runs(ctx.crop, axis)
        return _rl_hist(runs_, ctx.cfg.run_length_bins)
    fn.__doc__ = doc
    pooled_feature(name, group="generic", family="texture",
                   size=lambda c: c.run_length_bins,
                   ref="bulacuTextIndependentWriterIdentification2007,djeddiWriterRecognitionArabic2012")(fn)


_register_rl("ink_run_h_pdf", "ink", 0, "PDF of horizontal ink run lengths (1..N-1, >=N px): stroke width.")
_register_rl("ink_run_v_pdf", "ink", 1, "PDF of vertical ink run lengths.")
_register_rl("gap_run_h_pdf", "gap", 0, "PDF of horizontal interior background runs: letter spacing / loop width.")
_register_rl("gap_run_v_pdf", "gap", 1, "PDF of vertical interior background runs.")


# --------------------------------------------------------------------------- #
# GLCM, LBP, GLBP
# --------------------------------------------------------------------------- #
_GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")


@cell_feature("glcm", group="generic", family="texture",
              keys=tuple(f"glcm_{p}_d{d}" for d in (1, 2) for p in _GLCM_PROPS),
              ref="bouadjenekAgeGenderHandedness2015a,gornaleBehavioralBiometricData2021")
def glcm(ctx):
    """Grey-level co-occurrence matrix (8 levels, distances 1 and 2, averaged
    over 0/45/90/135 deg): contrast, dissimilarity, homogeneity, energy,
    correlation."""
    from skimage.feature import graycomatrix, graycoprops
    L = ctx.cfg.glcm_levels
    q = np.minimum((ctx.gray_pad * L).astype(np.uint8), L - 1)
    P = graycomatrix(q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=L, symmetric=True, normed=True)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for p in _GLCM_PROPS:
            v = graycoprops(P, p)            # (n_dist, n_angle)
            for i, d in enumerate((1, 2)):
                out[f"glcm_{p}_d{d}"] = f_(np.nanmean(v[i]))
    return out


def _lbp_hist(img_u8, region):
    from skimage.feature import local_binary_pattern
    codes = local_binary_pattern(img_u8, P=8, R=1, method="uniform").astype(int)
    return np.bincount(codes[region], minlength=10)[:10].astype(np.float64)


@pooled_feature("lbp_pdf", group="generic", family="texture", size=10,
                ref="bouadjenekAgeGenderHandedness2015a,gornaleBehavioralBiometricData2021")
def lbp_pdf(ctx):
    """Uniform LBP (P=8, R=1) histogram over the ink and its 1-px border."""
    return _lbp_hist(ctx.gray_pad_u8, ctx.texture_region)


@pooled_feature("glbp_pdf", group="generic", family="texture", size=10,
                ref="bouadjenekAgeGenderHandedness2015a,gornaleBehavioralBiometricData2021",
                note="LBP of the gradient-magnitude image.")
def glbp_pdf(ctx):
    """Gradient LBP: uniform LBP computed on the gradient magnitude."""
    g = np.hypot(ndi.sobel(ctx.gray_pad, 0), ndi.sobel(ctx.gray_pad, 1))
    g = np.round(255 * g / g.max()).astype(np.uint8) if g.max() > 0 else g.astype(np.uint8)
    return _lbp_hist(g, ctx.texture_region)


# --------------------------------------------------------------------------- #
# autocorrelation, local statistics, intensity
# --------------------------------------------------------------------------- #
@pooled_feature("autocorr_h", group="generic", family="texture",
                size=lambda c: c.autocorr_lags, pool="mean",
                ref="bulacuTextIndependentWriterIdentification2007")
def autocorr_h(ctx):
    """Normalised autocorrelation of the pixel rows for shifts 1..K (mean
    over rows): regularity of the horizontal stroke pattern."""
    K = ctx.cfg.autocorr_lags
    x = ctx.crop.astype(np.float64)
    den = (x * x).sum()
    if den == 0:
        return np.full(K, np.nan)
    out = np.zeros(K)
    for k in range(1, K + 1):
        if k < x.shape[1]:
            out[k - 1] = (x[:, :-k] * x[:, k:]).sum() / den
    return out


@cell_feature("local_stats", group="generic", family="texture",
              keys=("local_std_mean", "local_range_mean", "local_entropy_mean"),
              ref="gornaleBehavioralBiometricData2021")
def local_stats(ctx):
    """Local standard deviation, range and entropy (5x5 window), averaged
    over the ink region."""
    from skimage.filters.rank import entropy
    g, reg = ctx.gray_pad, ctx.texture_region
    m = ndi.uniform_filter(g, 5)
    sd = np.sqrt(np.maximum(ndi.uniform_filter(g * g, 5) - m * m, 0))
    rng = ndi.maximum_filter(g, 5) - ndi.minimum_filter(g, 5)
    ent = entropy(ctx.gray_pad_u8, np.ones((5, 5), dtype=bool))
    return {"local_std_mean": f_(sd[reg].mean()), "local_range_mean": f_(rng[reg].mean()),
            "local_entropy_mean": f_(ent[reg].mean())}


@cell_feature("ink_intensity", group="generic", family="texture",
              keys=("ink_gray_mean", "ink_gray_std", "ink_gray_skew"),
              ref="gornaleBehavioralBiometricData2021",
              note="Degenerate (std 0, skew nan) on already binarised images.")
def ink_intensity(ctx):
    """Distribution of the grey level (ink = bright) inside the ink mask:
    mean, std, skewness (pen pressure / ink density proxy)."""
    from scipy.stats import skew
    v = ctx.gray_pad[ctx.mask_pad]
    m, s = mean_std(v)
    return {"ink_gray_mean": m, "ink_gray_std": s,
            "ink_gray_skew": f_(skew(v)) if s and s > 1e-6 else NAN}


# --------------------------------------------------------------------------- #
# transform based
# --------------------------------------------------------------------------- #
def _gabor_keys(cfg):
    return tuple(f"gabor_f{i}_o{j}" for i in range(len(cfg.gabor_frequencies)) for j in range(4))


@cell_feature("gabor_energy", group="generic", family="texture", keys=_gabor_keys,
              ref="akbariWaveletbasedGenderDetection2017a")
def gabor_energy(ctx):
    """Energy of the Gabor responses (frequencies x 4 orientations),
    normalised to sum to 1: dominant stroke orientations / widths."""
    from scipy.signal import fftconvolve
    from skimage.filters import gabor_kernel
    g = ctx.gray_pad - ctx.gray_pad.mean()
    E = []
    for f in ctx.cfg.gabor_frequencies:
        for th in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            k = gabor_kernel(f, theta=th)
            re = fftconvolve(g, np.real(k), mode="same")
            im = fftconvolve(g, np.imag(k), mode="same")
            E.append(float((re ** 2 + im ** 2).mean()))
    E = np.array(E)
    E = E / E.sum() if E.sum() > 0 else np.full_like(E, np.nan)
    return dict(zip(_gabor_keys(ctx.cfg), E))


@cell_feature("fourier_spectrum", group="generic", family="texture",
              keys=tuple(f"fft_ring_{i}" for i in range(4)) + tuple(f"fft_sector_{i}" for i in range(4)))
def fourier_spectrum(ctx):
    """Share of the power spectrum (DC removed) in 4 frequency rings
    (<1/16, <1/8, <1/4, <1/2 cycles/px) and 4 orientation sectors
    (0/45/90/135 deg)."""
    g = ctx.gray_pad - ctx.gray_pad.mean()
    n = int(2 ** np.ceil(np.log2(max(g.shape + (16,)))))
    P = np.abs(np.fft.fft2(g, s=(n, n))) ** 2
    ring, sec = _fft_bins(n)
    P[0, 0] = 0.0
    tot = P.sum()
    if tot <= 0:
        return {}
    rs = np.bincount(ring.ravel(), weights=P.ravel(), minlength=5)
    ss = np.bincount(sec.ravel(), weights=P.ravel(), minlength=4)
    out = {f"fft_ring_{i}": f_(rs[i + 1] / tot) for i in range(4)}
    out.update({f"fft_sector_{i}": f_(ss[i] / tot) for i in range(4)})
    return out


_FFT_BINS = {}


def _fft_bins(n):
    """Ring (1-4, 0 = DC) and orientation-sector (0-3) index of every
    frequency of an n x n FFT (unshifted layout), cached per n."""
    if n not in _FFT_BINS:
        f = np.fft.fftfreq(n)
        fy, fx = np.meshgrid(f, f, indexing="ij")
        r = np.hypot(fx, fy)
        ring = np.searchsorted(np.array([1 / 16, 1 / 8, 1 / 4]), r, side="right") + 1
        ring[r == 0] = 0
        th = np.degrees(np.arctan2(-fy, fx)) % 180.0
        _FFT_BINS[n] = (ring, (((th + 22.5) % 180.0) // 45).astype(int))
    return _FFT_BINS[n]


def _haar2(x):
    if x.shape[0] % 2:
        x = np.pad(x, ((0, 1), (0, 0)))
    if x.shape[1] % 2:
        x = np.pad(x, ((0, 0), (0, 1)))
    a, b = x[0::2, 0::2], x[0::2, 1::2]
    c, d = x[1::2, 0::2], x[1::2, 1::2]
    return (a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2


@cell_feature("wavelet_energy", group="generic", family="texture",
              keys=tuple(f"wav_l{l}_{b}" for l in (1, 2) for b in ("lh", "hl", "hh")),
              ref="akbariWaveletbasedGenderDetection2017a")
def wavelet_energy(ctx):
    """2-level Haar wavelet: share of the detail energy in each sub-band
    (LH ~ vertical edges, HL ~ horizontal, HH ~ diagonal)."""
    x = ctx.gray_pad
    E = []
    for _ in range(2):
        x, lh, hl, hh = _haar2(x)
        E += [float((lh ** 2).sum()), float((hl ** 2).sum()), float((hh ** 2).sum())]
    E = np.array(E)
    if E.sum() <= 0:
        return {}
    E /= E.sum()
    keys = [f"wav_l{l}_{b}" for l in (1, 2) for b in ("lh", "hl", "hh")]
    return dict(zip(keys, E))


# --------------------------------------------------------------------------- #
# model based: fractal dimension
# --------------------------------------------------------------------------- #
def box_count_dimension(mask):
    h, w = mask.shape
    sizes = [s for s in (1, 2, 4, 8, 16, 32) if s <= min(h, w)]
    if len(sizes) < 3:
        return NAN
    N = []
    for s in sizes:
        H, W = int(np.ceil(h / s)) * s, int(np.ceil(w / s)) * s
        m = np.zeros((H, W), dtype=bool)
        m[:h, :w] = mask
        N.append(m.reshape(H // s, s, W // s, s).any(axis=(1, 3)).sum())
    N = np.array(N, dtype=np.float64)
    if np.any(N <= 0):
        return NAN
    return f_(-np.polyfit(np.log(sizes), np.log(N), 1)[0])


@cell_feature("fractal_dimension", group="generic", family="texture",
              keys=("fractal_dim_ink", "fractal_dim_contour"),
              ref="rabaevAutomatedGenderClassification2023")
def fractal_dimension(ctx):
    """Box-counting fractal dimension of the ink and of its contour."""
    return {"fractal_dim_ink": box_count_dimension(ctx.crop),
            "fractal_dim_contour": box_count_dimension(ctx.boundary)}


# --------------------------------------------------------------------------- #
# local symmetry: oriented Basic Image Features (oBIFs)
# --------------------------------------------------------------------------- #
OBIF_NAMES = (["flat"] + [f"slope_{i}" for i in range(8)] + ["dark_blob", "light_blob"]
              + [f"dark_line_{i}" for i in range(4)] + [f"light_line_{i}" for i in range(4)]
              + [f"saddle_{i}" for i in range(4)])


def obif_labels(g, sigma, eps):
    """Per-pixel oBIF index (0..22, order of OBIF_NAMES) at scale sigma."""
    def d(oy, ox):
        return ndi.gaussian_filter(g, sigma, order=(oy, ox))
    s00 = d(0, 0)
    sy, sx = -d(1, 0), d(0, 1)                    # y up
    syy, sxx, sxy = d(2, 0), d(0, 2), -d(1, 1)
    lam = sigma ** 2 * (sxx + syy)
    gam = sigma ** 2 * np.sqrt((sxx - syy) ** 2 + 4 * sxy ** 2)
    grad = sigma * np.hypot(sx, sy)
    c = np.stack([eps * s00, 2 * grad, lam, -lam, (gam + lam) / np.sqrt(2),
                  (gam - lam) / np.sqrt(2), gam], axis=0)
    t = np.argmax(c, axis=0)                      # 0 flat 1 slope 2 dblob 3 lblob 4 dline 5 lline 6 saddle
    slope_dir = (np.round(np.degrees(np.arctan2(sy, sx)) / 45.0).astype(int)) % 8
    line_dir = (np.round((np.degrees(0.5 * np.arctan2(2 * sxy, sxx - syy)) % 180.0) / 45.0)
                .astype(int)) % 4
    lab = np.zeros(g.shape, dtype=np.int64)
    lab[t == 1] = 1 + slope_dir[t == 1]
    lab[t == 2] = 9
    lab[t == 3] = 10
    lab[t == 4] = 11 + line_dir[t == 4]
    lab[t == 5] = 15 + line_dir[t == 5]
    lab[t == 6] = 19 + line_dir[t == 6]
    return lab


@pooled_feature("obif_pdf", group="generic", family="texture",
                size=lambda c: 23 * len(c.obif_scales),
                note="Ink is bright, so ink strokes are 'light lines'.")
def obif_pdf(ctx):
    """oBIF histogram: each pixel near the ink is labelled flat / slope /
    dark-light blob / dark-light line / saddle (+ orientation) from Gaussian
    derivative filters; one 23-bin histogram per scale."""
    reg = ndi.binary_dilation(ctx.mask_pad, iterations=2)
    out = []
    for s in ctx.cfg.obif_scales:
        lab = obif_labels(ctx.gray_pad, s, ctx.cfg.obif_epsilon)
        out.append(np.bincount(lab[reg], minlength=23).astype(np.float64))
    return np.concatenate(out)


@debug_view("obif_pdf", legend="colour = oBIF type at the first scale: flat, slope, blob, "
                               "dark line, light line (= ink), saddle")
def _dbg_obif(ctx, ax, values):
    lab = obif_labels(ctx.gray_pad, ctx.cfg.obif_scales[0], ctx.cfg.obif_epsilon)
    t = np.select([lab == 0, lab <= 8, lab <= 10, lab <= 14, lab <= 18], [0, 1, 2, 3, 4], 5)
    ax.imshow(t, cmap="tab10", vmin=0, vmax=9, interpolation="nearest")


@debug_view("gabor_energy")
def _dbg_gabor(ctx, ax, values):
    ax.imshow(ctx.gray_pad, cmap="gray")
    ax.set_xlabel(" ".join(f"{k[6:]}={v:.2f}" for k, v in values.items()), fontsize=5)
