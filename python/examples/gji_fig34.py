"""Reproduce GJI 2023 (Olugboji et al., ggad447) Figures 3, 4 and S7.

Every number below is sourced, and the source is named next to it:

* Earth model, amplitudes, q/tau, Gaussian pulse width, panel windows: the
  paper's ``Fig3_RadonForward.m`` (in ``matlab/figures``) and its helper
  ``get_q_m_t``; the q/tau are the package's :func:`crisprf.times.get_q_t`
  (Shi approximation, p 0..0.08) and match the MATLAB reference exactly.
* SRTIS / damped least-squares settings (mu 50, alpha 0.01, tstep 0.5,
  30 iterations, q +-3000 with 400 cells, 0-10 Hz): the GJI code
  (``sparse_inverse_radon_data.m``).  The paper states 30 iterations (Fig. 4
  caption, p. 753; text pp. 753 and 754) and the noise ratios
  (eta1, eta2, n_r) = (1, 0.5, 10%), but no alpha or mu; those are the code's
  values.  S7 keeps alpha 0.01; the noisy Fig. 4 uses alpha 0.10 fitted by
  a scan of 6 values and 10 noise seeds (``alpha_noisy``).
* Fig. 4 / S7 input: the adjoint Radon transform of the Fig. 3 Radon model
  (paper, Section 4: "The adjoint Radon transform of ms produces a synthetic
  Ps-RF data"), built on the get_q_t q/tau with the CREWES ``gauswvlet``
  (``Fig3_RadonForward.m`` lines 76-103: fbw 5, so sigma = 1/fbw = 0.2 s).
* Mask: the paper says the K-diagonal filter is predicted "through the
  reference earth model in Fig. 3(a)". The published line was measured on
  both pages: Fig. 4(f) from the PDF vectors (q = 17.6 t - 2.4, i.e.
  86/209/350 at 5/12/20 s) and S7(f) from the raster (89/208/341). They are
  the same line to within the +-5 q reading error and match the Fig. 3(a)
  model (62/194/345, RMS 15 q units), not the five-layer model
  (58/153/261, RMS 60). The mask model is therefore the Fig. 3(a) model,
  target 3 (MD), +-50.
* Noise model: GJI 2023 eq. for ``d*``, ``(eta1, eta2, n_r) = (1, 0.5, 10%)``
  via :func:`crisprf.synth.gji_noise`. The paper states no band; it is fitted
  to the published (a) panel: the noise autocorrelation period there is
  2.91 s and the 0.05-0.5 Hz band gives 3.16 s (the GJI default 0.02-0.3 Hz
  gives 3.52 s and 0.1-1 Hz 1.92 s). See ``PARAMS`` and the notebook.
* Colour range: the Radon panels (c) and (f) are scaled to their own
  peak/3 on a +-0.3-style bar, with the colour map sampled from the published
  S7 colour bar (``PAGE_BAR``, 65 numbers, top dark red = negative to bottom
  dark blue = positive).  The bar ticks are fractions of the peak, not
  absolute amplitudes.  The range factor 3 is fitted: it makes the area with
  |value| >= 0.2 match the page in S7(f).

The module only *uses* the package; the extra plotting (layered column,
Direct/Multiple background, inset colour bar, top axis, mask lines) lives here
so ``src/crisprf`` is untouched.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import detrend

from crisprf.mask import kdiag_mask
from crisprf.radon import _band_edges, least_squares, parabolic_kernel
from crisprf.sparse import srtis
from crisprf.synth import gji_noise
from crisprf.times import get_q_t

__all__ = [
    "FIG3_MODEL",
    "FIG3_AMP",
    "FIG4_MODEL",
    "PAPER_MASK_MODEL",
    "PARAMS",
    "fig3_data",
    "fig4_data",
    "plot_fig3",
    "plot_fig4",
]

# --- model and amplitudes -------------------------------------------------
# Fig3_RadonForward.m lines 44-55.
FIG3_MODEL = {
    "H": [24.0, 14.0, 82.0, 0.0],
    "Vp": [6.22, 6.54, 8.20, 8.20],
    "Vs": [3.57, 3.76, 4.60, 4.14],
}
FIG3_AMP = np.array(
    [[0.31, 0.50, -0.34], [1.0, 0.58, -0.19], [-0.58, 0.122, -0.122]]
)
FIG3_AMP = FIG3_AMP / np.abs(FIG3_AMP).max()

# Fig. 4 uses the same three-interface model.
FIG4_MODEL = FIG3_MODEL

# Mask reference model: the Fig. 3(a) model, target 3 (the MD interface).
# The published line was measured on both pages (Fig. 4f vectors: 86/209/350
# at 5/12/20 s; S7f raster: 89/208/341); this model's kdiag_mask gives
# 62/194/345. The five-layer GJI model gives 58/153/261, far off at 20 s.
PAPER_MASK_MODEL = {
    "H": [24.0, 14.0, 82.0, 0.0],
    "Vp": [6.22, 6.54, 8.20, 8.20],
    "Vs": [3.57, 3.76, 4.60, 4.14],
    "target": 3,
}

PARAMS = {
    "fig3": {
        "dt": 0.02,
        "nt": 2450,
        "np": 20,
        "p": (0.04, 0.08),
        "nq": 200,
        "qabs": 1000.0,
        "sigma": 0.22,  # fitted: base width of the published Moho pulse is 0.9 s
        "gain": 0.65,
        "clip": 1.6,
        "twin": (0.0, 25.0),
        "qwin": (-220.0, 250.0),
        "caxis": 0.1,
    },
    "fig4": {
        "dt": 0.02,
        "nt": 1250,
        "np": 60,
        "p": (0.080, 0.042),
        "dist": (30.0, 89.0),
        "nq": 400,
        "qabs": 3000.0,
        "qwin": (-400.0, 400.0),
        # The published Fig. 4 axis spans 0-20 s: its tick labels sit at
        # 0/5/10/15/20 s and the last one is misprinted "25"; the MD blob is
        # at 12.3 s. S7's axis is 0-20 s too.
        "twin": (0.0, 20.0),
        "sigma": 0.20,  # Fig3_RadonForward.m line 78: gauswvlet fbw 5 -> sigma 0.2 s
        "scale": 0.1,
        "noise_band": (0.05, 0.50),  # fitted to the page (a) noise
        "n_bad": 6,
        "bs2n": 0.5,
        "s2n": 1.0,  # paper: eta1 = 1
        # The noisy case uses the alpha fitted by the 6 x 10 scan
        # (0.1 keeps every published arrival and removes the page's absent
        # streak; 0.01 leaves a red streak).  S7 keeps the GJI code's 0.01.
        # Seed 10 is the median seed at
        # alpha 0.1 (Moho 73.5 vs median 71.6, MD 38.8 vs 32.7, outside 33.3
        # vs 37.6, MD/Moho -0.26 vs -0.25).
        "seed": 10,
        "mu": 50.0,
        "alpha": 0.01,
        "alpha_noisy": 0.10,
        "tstep": 0.5,
        "maxiter": 30,
        "fmin": 0.0,
        "fmax": 10.0,
        "mask_band": (-50.0, 50.0),
    },
    "figS7": {
        "twin": (0.0, 20.0),  # the published S7 page runs 0-20 s
    },
}


# --- Figure 3 -------------------------------------------------------------
# Published colour bar, sampled from the S7 page (rows 502-775, columns
# 430-440 of figS7-15_figcrop.png), 65 steps from the top (dark red) to the
# bottom (dark blue).  Stored as numbers so the figure does not depend on the
# page image.  Top = negative, bottom = positive, matching our m sign
# (positive = blue = direct conversion, the paper's Fig. 3b).
PAGE_BAR = [
    (117, 32, 28), (120, 33, 30), (125, 35, 32), (130, 37, 34), (134, 38, 35),
    (139, 39, 36), (143, 41, 38), (146, 42, 39), (151, 43, 40), (155, 44, 41),
    (160, 46, 42), (164, 47, 44), (170, 49, 45), (175, 59, 53), (181, 73, 69),
    (187, 85, 82), (192, 97, 94), (198, 114, 112), (202, 127, 125), (207, 140, 139),
    (212, 153, 152), (220, 172, 170), (224, 184, 183), (232, 200, 198), (238, 212, 211),
    (244, 230, 230), (250, 245, 245), (255, 255, 255), (255, 255, 255), (255, 255, 255),
    (255, 255, 255), (255, 255, 255), (255, 255, 255), (255, 255, 255), (255, 255, 255),
    (255, 255, 255), (255, 255, 255), (255, 255, 255), (247, 247, 251), (229, 230, 242),
    (211, 211, 232), (196, 195, 223), (185, 184, 217), (170, 169, 208), (152, 151, 198),
    (137, 136, 189), (124, 123, 181), (106, 107, 172), (93, 95, 166), (82, 85, 160),
    (74, 79, 156), (62, 70, 152), (57, 64, 149), (50, 59, 146), (47, 56, 144),
    (44, 52, 142), (44, 51, 140), (44, 49, 137), (44, 49, 134), (44, 47, 130),
    (44, 46, 128), (43, 46, 123), (42, 44, 119), (41, 42, 114), (40, 41, 112),
]
# Range: the bar spans +-1/3 of the panel peak (fitted).
RANGE_FRAC = 1.0 / 3.0
CBAR_TICKS = (-RANGE_FRAC, 0.0, RANGE_FRAC)
CBAR_LABELS = ("-0.33", "0", "+0.33")
CBAR_LABEL = "Radon amplitude / peak (range fitted)"


def page_cmap():
    from matplotlib.colors import ListedColormap

    return ListedColormap(np.asarray(PAGE_BAR, float) / 255.0, name="gji_page_bar")


def _gaussian_pulse(t, t0, sigma):
    return np.exp(-(((t - t0) / sigma) ** 2))


def fig3_data(cfg=None):
    """Synthetic Radon model and its two receiver-function panels (Fig. 3)."""
    cfg = PARAMS["fig3"] if cfg is None else cfg
    H, Vp, Vs = FIG3_MODEL["H"], FIG3_MODEL["Vp"], FIG3_MODEL["Vs"]
    q, tau = get_q_t(H, Vp, Vs)

    dt, nt = cfg["dt"], cfg["nt"]
    t = np.arange(nt) * dt
    p = np.linspace(*cfg["p"], cfg["np"])
    qs = np.linspace(-cfg["qabs"], cfg["qabs"], cfg["nq"])

    # Radon model: three Gaussian pulses per phase, three q rows each
    # (Fig3_RadonForward.m lines 63-87).
    M = np.zeros((cfg["nq"], nt))
    for i in range(3):
        for j in range(3):
            amp = FIG3_AMP[i, j]
            if amp == 0:
                continue
            w = abs(amp) * _gaussian_pulse(t, tau[i, j], cfg["sigma"])
            if amp < 0:
                w = -w
            idx = int(np.argmax(qs > q[i, j]))
            M[idx - 1 : idx + 2, :] = w
    M = M / np.abs(M).max()

    d = forward_radon_freq_local(M.T, dt, p, qs, cfg)
    Mf = np.array(M, copy=True)
    Mf[qs < 0, :] = 0.0
    d_filt = forward_radon_freq_local(Mf.T, dt, p, qs, cfg)

    return {
        "t": t,
        "p": p,
        "qs": qs,
        "q": q,
        "tau": tau,
        "M": M,
        "d": d.T,
        "d_filt": d_filt.T,
        "stack": d.mean(axis=1),
        "stack_filt": d_filt.mean(axis=1),
    }


def forward_radon_freq_local(m, dt, p, qs, cfg, mode="corrected"):
    """Band-limited forward Radon transform (GJI eqs. 5, 6b), thin wrapper."""
    from crisprf.radon import forward_radon_freq

    return forward_radon_freq(
        m, dt, p, qs, order=2, flow=0.0, fhigh=1.0 / (2.0 * dt), mode=mode
    )


# --- Figure 4 and S7 ------------------------------------------------------
def fig4_data(noisy=True, cfg=None):
    """Synthetic RF gather, damped-LS model, SRTIS model and filtered data."""
    cfg = PARAMS["fig4"] if cfg is None else cfg
    H, Vp, Vs = FIG4_MODEL["H"], FIG4_MODEL["Vp"], FIG4_MODEL["Vs"]
    dt, nt = cfg["dt"], cfg["nt"]
    t = np.arange(nt) * dt
    p = np.linspace(*cfg["p"], cfg["np"])
    dist = np.linspace(*cfg["dist"], cfg["np"])
    qs = np.linspace(-cfg["qabs"], cfg["qabs"], cfg["nq"])

    # Fig. 4/S7 input: adjoint Radon transform of the Fig. 3 Radon model
    # (paper Section 4), on the get_q_t q/tau and the gauswvlet pulse.
    q, tau = get_q_t(H, Vp, Vs)
    qg = np.linspace(-1000.0, 1000.0, 200)
    M = np.zeros((qg.size, nt))
    for i in range(3):
        for j in range(3):
            amp = FIG3_AMP[i, j]
            if amp == 0:
                continue
            w = amp * np.exp(-((t - tau[i, j]) ** 2) / (2.0 * cfg["sigma"] ** 2))
            idx = int(np.argmax(qg > q[i, j]))
            M[idx - 1:idx + 2, :] = w
    M = M / np.abs(M).max()
    tx = forward_radon_freq_local(M.T, dt, p, qg, cfg).T
    tx = cfg["scale"] * tx
    if noisy:
        rng = np.random.default_rng(cfg["seed"])
        tx = gji_noise(
            tx, dt, cfg["n_bad"], cfg["bs2n"], cfg["s2n"],
            band=cfg["noise_band"], rng=rng,
        )
    d = np.array([detrend(row) for row in tx])
    d = d - d.mean(axis=1, keepdims=True)
    d = d.T  # (nt, np)

    nfft = 2 * 2 ** int(np.ceil(np.log2(nt)))
    kernel = parabolic_kernel(p, qs, nfft, dt)
    ilow, ihigh = _band_edges(nfft, dt, cfg["fmin"], cfg["fmax"])
    _, m0 = least_squares(kernel, np.fft.fft(d, nfft, axis=0), nt, ilow, ihigh, mu=cfg["mu"])

    mask, qref = kdiag_mask(
        m0.T, t, qs, PAPER_MASK_MODEL["H"], PAPER_MASK_MODEL["Vp"],
        PAPER_MASK_MODEL["Vs"], PAPER_MASK_MODEL["target"], band=cfg["mask_band"],
    )
    R = srtis(
        d, dt, p, qs, mu=cfg["mu"],
        alpha=cfg["alpha_noisy"] if noisy else cfg["alpha"], tstep=cfg["tstep"],
        maxiter=cfg["maxiter"], Kmask=mask.T, fmin=cfg["fmin"], fmax=cfg["fmax"],
    )
    d_filt = R.dfilt if R.dfilt is not None else d

    return {
        "t": t,
        "p": p,
        "dist": dist,
        "qs": qs,
        "d": d.T,
        "tx": tx,
        "m0": m0,
        "m": R.mk1,
        "m_mask": R.mmask,
        "d_filt": d_filt.T,
        "mask": mask.T,
        "qref": qref,
        "stack": d.mean(axis=1),
        "stack_filt": d_filt.mean(axis=1),
    }


# --- plotting -------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


_POS = (0.10, 0.30, 0.85)
_NEG = (0.85, 0.15, 0.10)
_BOX = dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor="black", linewidth=0.6)


def _panel_letter(ax, letter):
    ax.text(0.985, 0.975, f"({letter})", transform=ax.transAxes, ha="right", va="top",
            fontsize=11, bbox=_BOX, zorder=10)


def _wiggle(ax, t, y, d, gain=1.0, clip=2.5, t_window=None):
    """Filled wiggle: positive blue up, negative red down (G0 polarity)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    d = np.asarray(d, float)
    order = np.argsort(y, kind="stable")
    y = y[order]
    d = d[order]
    keep = np.ones(t.size, bool) if t_window is None else (t >= t_window[0]) & (t <= t_window[1])
    tt, dd = t[keep], d[:, keep]
    dy = np.median(np.abs(np.diff(y))) if y.size > 1 else 0.01
    ref = np.percentile(np.abs(dd[np.isfinite(dd)]), 99.5) if dd.size else 1.0
    ref = ref or 1.0
    scale = gain * 2.0 * dy / ref
    lim = clip * dy
    for i, base in enumerate(y):
        v = np.clip(dd[i] * scale, -lim, lim)
        ax.fill_between(tt, base - np.maximum(v, 0), base, color=_POS, lw=0, rasterized=True)
        ax.fill_between(tt, base - np.minimum(v, 0), base, color=_NEG, lw=0, rasterized=True)
        ax.plot(tt, base - v, color="k", lw=0.25)
    ax.set_ylim(y.min() - 1.8 * dy, y.max() + 1.8 * dy)
    ax.invert_yaxis()
    if t_window is not None:
        ax.set_xlim(*t_window)


def _stack(ax, t, s, t_window):
    keep = (t >= t_window[0]) & (t <= t_window[1])
    tt, ss = t[keep], s[keep]
    ss = ss / np.max(np.abs(ss)) if np.max(np.abs(ss)) else ss
    ax.axhline(0, color="k", lw=0.6)
    ax.fill_between(tt, np.maximum(ss, 0), 0, color=_POS, lw=0, rasterized=True)
    ax.fill_between(tt, np.minimum(ss, 0), 0, color=_NEG, lw=0, rasterized=True)
    ax.plot(tt, ss, color="k", lw=0.6)
    ax.set_xlim(*t_window)
    ax.set_ylim(-1.05, 1.05)


def _radon(ax, tau, q, m, t_window, q_window):
    """Radon panel on the published colour bar, range = peak/3 (fitted).

    The peak is the largest |m| inside the displayed window; the bar saturates
    at peak/3 so the area with |m| >= (2/3)(peak/3) matches the page's
    area >= 0.2 on its +-0.3 bar.  Values are shown as m/peak, so the bar
    ticks are fractions of the peak, not absolute amplitudes.
    """
    tm = (tau >= t_window[0]) & (tau <= t_window[1])
    qm = (q >= q_window[0]) & (q <= q_window[1])
    peak = np.abs(m[np.ix_(tm, qm)]).max() or 1.0
    im = ax.pcolormesh(tau, q, (m / peak).T, shading="auto", cmap=page_cmap(),
                       vmin=-RANGE_FRAC, vmax=RANGE_FRAC, rasterized=True)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlim(*t_window)
    ax.set_ylim(*q_window)
    return im


def _radon_bar(fig, im, cax):
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks(CBAR_TICKS)
    cb.set_ticklabels(CBAR_LABELS)
    cb.ax.tick_params(labelsize=7)
    cb.set_label(CBAR_LABEL, fontsize=7, labelpad=4)
    return cb


def plot_fig3(data, path, pdf=None):
    plt = _plt()
    fig = plt.figure(figsize=(9.0, 9.9))
    t, p, qs = data["t"], data["p"], data["qs"]
    tw, qw = PARAMS["fig3"]["twin"], PARAMS["fig3"]["qwin"]
    gain, clip = PARAMS["fig3"]["gain"], PARAMS["fig3"]["clip"]

    # (a) layered column
    axa = fig.add_axes([0.045, 0.575, 0.10, 0.40])
    axa.set_xlim(0, 1)
    axa.set_ylim(160, 0)
    depths = [0, 24, 38, 120, 160]
    cols = [(0.95, 0.60, 0.10), (0.78, 0.64, 0.45), (0.38, 0.24, 0.12), (0.15, 0.18, 0.45)]
    for k in range(4):
        axa.add_patch(plt.Rectangle((0.1, depths[k]), 0.8, depths[k + 1] - depths[k],
                                    facecolor=cols[k], edgecolor="k", lw=0.8))
    for z, lab, dy in [(24, "ICB (24 km)", -0.20), (38, "Moho (38 km)", 0.20),
                       (120, "MD (120 km)", 0.0)]:
        axa.annotate(lab, xy=(0.9, z), xytext=(1.04, z + dy), va="center", fontsize=7,
                     arrowprops=dict(arrowstyle="->", lw=0.7))
    axa.set_xticks([])
    axa.set_yticks([])
    for s in axa.spines.values():
        s.set_visible(False)
    axa.text(0.5, 12, "Shallow\nCrust", ha="center", va="center", fontsize=8, color="w")
    axa.text(0.5, 31, "Bulk\nCrust", ha="center", va="center", fontsize=8, color="w")
    axa.text(0.5, 79, "Upper\nMantle", ha="center", va="center", fontsize=8, color="w")
    axa.text(0.5, 140, "Half\nSpace", ha="center", va="center", fontsize=8, color="w")
    axa.text(-0.30, 1.02, "(a)", transform=axa.transAxes, fontsize=11)

    # (b) Radon model with Direct / Multiple background
    axb = fig.add_axes([0.25, 0.595, 0.445, 0.39])
    axb.axhspan(0, qw[1], color=(0.80, 0.86, 0.95), zorder=0)
    axb.axhspan(qw[0], 0, color=(0.97, 0.88, 0.88), zorder=0)
    M = np.array(data["M"], copy=True)
    M[np.abs(M) < 0.05 * np.abs(M).max()] = np.nan
    axb.pcolormesh(t, qs, M, shading="auto", cmap="seismic_r",
                   vmin=-PARAMS["fig3"]["caxis"], vmax=PARAMS["fig3"]["caxis"], zorder=1)
    axb.axhline(0, color="k", lw=1.0)
    axb.set_xlim(0, 25)
    axb.set_ylim(*qw)
    axb.set_xlabel(r"Intercept Time, $\tau$ (s)", labelpad=6)
    axb.set_ylabel(r"Curvature, q [s/(s/km)$^2$]")
    axb.text(24.7, 22, "Direct", ha="right", fontsize=8)
    axb.text(24.7, -22, "Multiple", ha="right", fontsize=8)
    axb.text(0.015, 0.975, "(b)", transform=axb.transAxes, ha="left", va="top",
             fontsize=11, bbox=_BOX, zorder=10)
    axb.set_title(r"Radon Model $m_1$", fontsize=11)
    cax = axb.inset_axes([0.62, 0.60, 0.10, 0.30])
    import matplotlib.cm as cm
    sm = cm.ScalarMappable(cmap="seismic_r", norm=plt.Normalize(-0.1, 0.1))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Amplitude", fontsize=7)
    cb.set_ticks([-0.1, 0.0, 0.1])
    cb.ax.tick_params(labelsize=6)

    # (c),(d) wiggles
    for _key, dkey, x0, tag, ttl in [
        ("c", "d", 0.045, "c", r"$m \rightarrow d$ (Raw)"),
        ("d", "d_filt", 0.48, "d", r"$\hat{m} \rightarrow \hat{d}$ (Filtered)"),
    ]:
        ax = fig.add_axes([x0, 0.175, 0.39, 0.335])
        _wiggle(ax, t, p, data[dkey], gain=gain, clip=clip, t_window=tw)
        ax.set_xticklabels([])
        ax.set_ylabel("Slowness, p (s/km)")
        ax.set_title(ttl, fontsize=11, pad=6)
        _panel_letter(ax, tag)
        axs = fig.add_axes([x0, 0.09, 0.39, 0.06])
        _stack(axs, t, data["stack" if dkey == "d" else "stack_filt"], tw)
        axs.set_xlabel("Time, t (s)")
        axs.set_yticks([])

    fig.savefig(path, dpi=150, bbox_inches="tight")
    if pdf is not None:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_fig4(data, path, twin=None, pdf=None, figsize=(10.0, 8.6),
              ylabel_right=False):
    plt = _plt()
    fig = plt.figure(figsize=figsize)
    t, p, qs, dist = data["t"], data["p"], data["qs"], data["dist"]
    tw = PARAMS["fig4"]["twin"] if twin is None else twin
    qw = PARAMS["fig4"]["qwin"]

    # map distance ticks onto the p axis (dist 90 at top, as published)
    order_d = np.argsort(dist)
    dtick = np.arange(30, 91, 10)
    ptick = np.interp(dtick, dist[order_d], p[order_d])

    for x0, dkey, tag in [
        (0.045, "d", "a"),
        (0.53, "d_filt", "d"),
    ]:
        ax = fig.add_axes([x0, 0.615, 0.39, 0.355])
        _wiggle(ax, t, p, data[dkey], gain=1.0, clip=2.5, t_window=tw)
        ax.set_yticks(ptick)
        ax.set_yticklabels([f"{v:.0f}" for v in dtick])
        ax.xaxis.set_ticks_position("top")
        ax.xaxis.set_label_position("top")
        if dkey == "d":
            ax.set_xlabel("Time, t (s)", labelpad=2)
            ax.set_ylabel("Epicentral Distance (deg)")
        elif ylabel_right:
            ax.set_ylabel("Epicentral Distance (deg)")
        else:
            ax.set_yticklabels([])
        _panel_letter(ax, tag)
        ax.set_xticks(np.arange(0.0, tw[1] + 0.1, 5.0))
        axs = fig.add_axes([x0, 0.515, 0.39, 0.075])
        _stack(axs, t, data["stack" if dkey == "d" else "stack_filt"], tw)
        axs.set_yticks([])
        axs.set_xticks(np.arange(0.0, tw[1] + 0.1, 5.0))
        _panel_letter(axs, "b" if dkey == "d" else "e")

    # (c) damped least squares
    axc = fig.add_axes([0.045, 0.06, 0.39, 0.40])
    im = _radon(axc, t, qs, data["m0"], tw, qw)
    axc.set_xlabel(r"Intercept Time, $\tau$ (s)")
    axc.set_ylabel(r"Curvature, q [s/(s/km)$^2$]")
    axc.set_xticks(np.arange(0.0, tw[1] + 0.1, 5.0))
    _panel_letter(axc, "c")
    cax = fig.add_axes([0.468, 0.06, 0.012, 0.40])
    _radon_bar(fig, im, cax)

    # (f) sparse model with GJI mask lines
    axf = fig.add_axes([0.54, 0.06, 0.38, 0.40])
    imf = _radon(axf, t, qs, data["m"], tw, qw)
    qref = data["qref"]
    axf.plot(t, qref, "r-", lw=1.4)
    axf.plot(t, qref - 50, "r--", lw=1.2)
    axf.plot(t, qref + 50, "r--", lw=1.2)
    axf.set_xlabel(r"Intercept Time, $\tau$ (s)")
    axf.set_yticks([])
    axf.set_xticks(np.arange(0.0, tw[1] + 0.1, 5.0))
    _panel_letter(axf, "f")
    # (f) is scaled to its own peak/3, so it gets its own bar (the page's
    # single bar cannot describe two different peak-relative scales).
    caxf = fig.add_axes([0.928, 0.06, 0.012, 0.40])
    _radon_bar(fig, imf, caxf)

    fig.savefig(path, dpi=150, bbox_inches="tight")
    if pdf is not None:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    return path
