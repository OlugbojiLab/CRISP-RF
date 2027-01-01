"""Draw the two synthetic figures of the user guide: overview.pdf and penalty.pdf.

The gather is the noisy synthetic of Figure 4 of the method paper (notebook 00).
Run from anywhere, with the package installed:  python docs/guide/make_figures.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from crisprf import fista, forward_radon_freq, get_q_t, kdiag_mask
from crisprf.synth import gji_noise
from scipy.signal import detrend

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "python" / "examples"))
import gji_fig34 as paper

BLUE, RED = "#1b49c4", "#c8281e"
DT, NT = 0.02, 1250
plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
    }
)


def noisy_gather():
    """Return t, rayp, distance and the noisy gather (60 traces)."""
    t = np.arange(NT) * DT
    rayp = np.linspace(0.080, 0.042, 60)
    dist = np.linspace(30, 89, 60)
    grid = np.linspace(-1000, 1000, 200)
    q, tau = get_q_t(*(paper.FIG4_MODEL[k] for k in ("H", "Vp", "Vs")))[:2]
    model = np.zeros((grid.size, NT))
    for i, j in zip(*np.nonzero(paper.FIG3_AMP)):
        k = int(np.argmax(grid > q[i, j]))
        pulse = np.exp(-((t - tau[i, j]) ** 2) / (2 * 0.2**2))
        model[k - 1 : k + 2] = paper.FIG3_AMP[i, j] * pulse
    model /= np.abs(model).max()
    clean = (
        0.1
        * forward_radon_freq(model.T, DT, rayp, grid, order=2, flow=0.0, fhigh=25.0).T
    )
    d = gji_noise(
        clean, DT, 6, 0.5, 1.0, band=(0.05, 0.5), rng=np.random.default_rng(10)
    )
    return t, rayp, dist, np.array([detrend(row) for row in d])


def gather(ax, t, dist, d, unit, every=3):
    """Variable-area traces. One amplitude scale for the panel, clipped at 1.4 spacings."""
    gap = every * (dist[1] - dist[0])
    for x, y in zip(dist[::every], d[::every]):
        a = np.clip(y / unit * gap, -1.4 * gap, 1.4 * gap)
        ax.fill_between(t, x, x + np.maximum(a, 0), color=BLUE, lw=0)
        ax.fill_between(t, x, x + np.minimum(a, 0), color=RED, lw=0)
        ax.plot(t, x + a, color="k", lw=0.25)
    ax.set_xlim(0, 20)
    ax.set_ylim(25, 94)
    ax.set_yticks(range(30, 91, 20))
    ax.tick_params(labelbottom=False)


def stack(ax, t, s, unit):
    ax.fill_between(t, 0, np.maximum(s / unit, 0), color=BLUE, lw=0)
    ax.fill_between(t, 0, np.minimum(s / unit, 0), color=RED, lw=0)
    ax.plot(t, s / unit, color="k", lw=0.5)
    ax.set_xlim(0, 20)
    ax.set_ylim(-1.15, 1.25)
    ax.set_yticks([])
    ax.set_xlabel("Time after P (s)")


def radon(ax, t, qs, m, q_ref):
    ax.pcolormesh(
        t,
        qs,
        m.T / np.abs(m).max(),
        cmap=paper.page_cmap(),
        vmin=-1 / 3,
        vmax=1 / 3,
        shading="auto",
        rasterized=True,
    )
    for half in (-50, 50):
        ax.plot(t, q_ref + half, color="k", lw=0.8, ls="--")
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_xlim(0, 20)
    ax.set_ylim(-400, 400)
    ax.set_xlabel(r"Intercept time $\tau$ (s)")


def title(ax, text):
    ax.set_title(text, weight="bold", loc="left", fontsize=8.5)


def main():
    t, rayp, dist, d = noisy_gather()
    qs = np.linspace(-800, 800, 600)
    models = {
        lam: fista(d.T, DT, rayp, qs, 0, 10, lam=lam, mu=50, maxiter=30, seed=1)
        for lam in (0.1, 0.8, 15.0)
    }
    H, Vp, Vs = (paper.FIG4_MODEL[k] for k in ("H", "Vp", "Vs"))
    mask, q_ref = kdiag_mask(models[0.8].T, t, qs, H, Vp, Vs, 3, band=(-50.0, 50.0))
    filtered = forward_radon_freq(
        (models[0.8].T * mask).T, DT, rayp, qs, flow=0, fhigh=10
    ).T

    fig = plt.figure(figsize=(6.5, 3.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=[3.3, 1])
    moho = (t > 3.6) & (t < 5.6)
    for col, data, name in (
        (0, d, "(a) Input receiver functions"),
        (2, filtered, "(c) Filtered receiver functions"),
    ):
        ax, low = fig.add_subplot(grid[0, col]), fig.add_subplot(grid[1, col])
        unit = data.mean(axis=0)[moho].max()
        gather(ax, t, dist, data, unit)
        stack(low, t, data.mean(axis=0), unit)
        title(ax, name)
        low.text(5.3, 0.75, "Moho", fontsize=6.5)
        low.text(12.9, 0.25, "120 km", ha="center", fontsize=6.5)
        if col == 0:
            ax.set_ylabel("Epicentral distance (°)")
            low.set_ylabel("Stack")
    ax = fig.add_subplot(grid[:, 1])
    radon(ax, t, qs, models[0.8], q_ref)
    ax.set_ylabel(r"Curvature $q$ (s/(s/km)$^2$)")
    title(ax, "(b) Sparse Radon model")
    ax.text(1, 350, "direct Ps\npositive moveout", fontsize=6.5, va="top")
    ax.text(1, -350, "crustal multiples\nnegative moveout", fontsize=6.5)
    fig.savefig(HERE / "overview.pdf", dpi=300)

    fig, axes = plt.subplots(
        1, 3, figsize=(6.5, 2.2), constrained_layout=True, sharey=True
    )
    notes = {
        0.1: "noise retained",
        0.8: "Moho and 120 km retained",
        15.0: "120-km Ps lost",
    }
    for ax, (lam, m) in zip(axes, models.items()):
        radon(ax, t, qs, m, q_ref)
        title(ax, rf"$\lambda$ = {lam:g}")
        ax.text(
            19.6,
            -380,
            notes[lam],
            ha="right",
            fontsize=6.5,
            bbox={"fc": "w", "ec": "none", "pad": 1},
        )
    axes[0].set_ylabel(r"Curvature $q$ (s/(s/km)$^2$)")
    fig.savefig(HERE / "penalty.pdf", dpi=300)
    for name, m in models.items():
        print(f"lambda {name:g}: {100 * np.count_nonzero(m) / m.size:.2f}% nonzero")
    s = filtered.mean(axis=0)
    md = (t > 11) & (t < 14)
    print(
        f"filtered stack: Moho {t[moho][s[moho].argmax()]:.2f} s, "
        f"120 km {t[md][s[md].argmin()]:.2f} s, ratio {s[md].min() / s[moho].max():.2f}"
    )


if __name__ == "__main__":
    main()
