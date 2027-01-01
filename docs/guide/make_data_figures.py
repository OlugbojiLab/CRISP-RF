"""Draw the station figures of the user guide from the data in python/examples/data.

Writes ulm_input.pdf, ulm_radon.pdf, ulm_filtered.pdf and stations.pdf. The CN.ULM
settings are those of cn_ulm_config.yaml. AU.KMBL and MY.KOM follow notebooks 02 and 03.
"""

from pathlib import Path

import numpy as np
import scipy.io as sio
import yaml
from crisprf import fista, forward_radon_freq, get_q_t, kdiag_mask, mig_pws
from crisprf.sparse import starting_model
from crisprf.times import travel_times_appx
from make_figures import BLUE, RED, paper, plt, title
from scipy.signal import detrend

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1] / "python" / "examples"
GRID = -800 + (1600 / 599) * np.arange(600)
PHASES = ("Ps", "PpPs", "PpSs")
MODEL_GJI = ([31.0, 34.0, 0.0], [6.4, 8.1, 8.0], [3.85, 4.5, 4.3])


def gather(ax, t, y, d, unit, gain=3.0, clip=1.7):
    """Variable-area traces with one amplitude scale, clipped at ``clip`` spacings."""
    gap = np.median(np.abs(np.diff(y)))
    for y0, trace in zip(y, d):
        a = np.clip(gain * trace / unit, -clip, clip) * gap
        ax.fill_between(t, y0, y0 + np.maximum(a, 0), color=BLUE, lw=0, rasterized=True)
        ax.fill_between(t, y0, y0 + np.minimum(a, 0), color=RED, lw=0, rasterized=True)
        ax.plot(t, y0 + a, color="k", lw=0.2, rasterized=True)
    ax.set_ylim(y.min() - 2 * gap, y.max() + 2.5 * gap)


def stack(ax, t, s, unit, clip=1.15):
    a = s / unit
    ax.fill_between(t, 0, np.maximum(a, 0), color=BLUE, lw=0)
    ax.fill_between(t, 0, np.minimum(a, 0), color=RED, lw=0)
    ax.plot(t, a, color="k", lw=0.6)
    ax.set_ylim(-clip, clip)


def radon(ax, t, m, clip=0.33):
    image = ax.pcolormesh(
        t,
        GRID,
        m.T / np.abs(m).max(),
        cmap=paper.page_cmap(),
        vmin=-clip,
        vmax=clip,
        shading="auto",
        rasterized=True,
    )
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set_xlabel(r"Intercept time $\tau$ (s)")
    return image


def band(ax, t, q_ref, lo, hi):
    ax.plot(t, q_ref, color="k", lw=0.8)
    for off in (lo, hi):
        ax.plot(t, q_ref + off, color="k", lw=0.9, ls="--")


def phase_lines(ax, model, interface, p, y, t_max, names=True):
    """Predicted arrival times of Ps, PpPs and PpSs."""
    h, vp, vs = model
    for name, line in zip(PHASES, travel_times_appx(vp, vs, h, p, interface)):
        ax.plot(line, y, color="k", lw=1.1)
        if names and line.max() < t_max:
            ax.text(line[np.argmax(y)], y.max() + 3.2, name, ha="center", fontsize=8)


def cn_ulm():
    cfg = yaml.safe_load((EXAMPLES / "cn_ulm_config.yaml").read_text())
    par, crust = cfg["params"], cfg["crust"]
    z = np.load(EXAMPLES / "data" / "cn_ulm_binned_gather.npz")
    t, d, p, dist = z["t"], z["X"].astype(float), z["p"], z["edges"][:-1]
    crust = (crust["H"], crust["Vp"], crust["Vs"])
    ref = (par["H"], par["Vp"], par["Vs"])
    moho = d.mean(0)[(t > 3) & (t < 5.5)].max()

    fig, (ax, low) = plt.subplots(
        2,
        1,
        figsize=(6.5, 5.0),
        sharex=True,
        height_ratios=[4.6, 1],
        constrained_layout=True,
    )
    gather(ax, t, dist, d, moho, gain=2.0, clip=1.5)
    phase_lines(ax, crust, 1, p, dist, 25)
    ax.set_ylabel("Epicentral distance (°)")
    title(ax, "(a)")
    stack(low, t, d.mean(0), moho)
    low.set_ylim(-0.8, 1.3)
    low.set_ylabel("Stack / Moho Ps")
    low.set_xlim(1, 25)
    low.set_xlabel("Time after P (s)")
    for x, y, text in (
        (4.75, 0.6, "Moho Ps"),
        (14.0, 0.6, "PpPs"),
        (18.0, -0.68, "PpSs"),
    ):
        low.text(x, y, text, fontsize=8, ha="left" if text == "Moho Ps" else "center")
    low.annotate(
        "16 s",
        (16.3, -0.08),
        (16.0, 0.55),
        fontsize=8,
        ha="center",
        arrowprops={"arrowstyle": "-", "lw": 0.6},
    )
    title(low, "(b)")
    fig.savefig(HERE / "ulm_input.pdf", dpi=450)

    k = (t > 6.0125) & (t < 35.0375)
    tt, x, dt = t[k], d[:, k], t[1] - t[0]
    m0 = starting_model(x.T, dt, p, GRID, 0, 10, par["mu"])
    m = fista(x.T, dt, p, GRID, 0, 10, lam=par["lam"], mu=par["mu"], maxiter=30, seed=1)
    lo, hi = par["mask_band"]
    mask, q_ref = kdiag_mask(
        m.T,
        tt,
        GRID,
        *ref,
        par["target"],
        band=(lo, hi),
        time_range=(6, 35),
        amplitude="negative",
    )
    kept = m * mask.T
    q, tau = get_q_t(*crust)[:2]
    i, j = np.unravel_index(np.argmin(np.where((tt > 15)[:, None], kept, 0)), m.shape)
    fig, axes = plt.subplots(
        1, 2, figsize=(6.5, 3.5), sharey=True, constrained_layout=True
    )
    for ax, image, name in (
        (axes[0], m0, "(a) Damped least squares"),
        (axes[1], m, rf"(b) SRTFISTA, $\lambda$ = {par['lam']:.1f}"),
    ):
        im = radon(ax, tt, image)
        band(ax, tt, q_ref, lo, hi)
        ax.set(xlim=(6, 25), ylim=(-400, 600))
        title(ax, name)
        for c, color in ((1, BLUE), (2, RED)):
            ax.plot(tau[0, c], q[0, c], "s", mfc="w", mec=color, mew=1.4, ms=6)
        ax.plot(tt[i], GRID[j], "o", mfc="w", mec=RED, mew=1.4, ms=6)
    ax.text(tau[0, 1] - 0.5, q[0, 1] - 20, "PpPs", ha="right", va="top", fontsize=8)
    ax.text(tau[0, 2] + 0.6, q[0, 2] - 20, "PpSs", va="top", fontsize=8)
    ax.text(tt[i] - 0.6, GRID[j] + 20, "negative Ps", ha="right", fontsize=8)
    ax.text(
        24.6,
        np.interp(24.6, tt, q_ref) - 45,
        r"$q_{\mathrm{Ps}}(\tau)$",
        ha="right",
        va="top",
        fontsize=8,
    )
    axes[0].set_ylabel(r"Curvature $q$ (s/(s/km)$^2$)")
    fig.colorbar(im, ax=axes, shrink=0.75, pad=0.01, label="Amplitude / maximum")
    fig.savefig(HERE / "ulm_radon.pdf", dpi=450)

    out = forward_radon_freq(kept, dt, p, GRID, 2, 0, 10, mode=par["rebuild_mode"]).T
    s = out.mean(0)
    args = (p, *ref, par["target"])
    raw_pws = mig_pws(d, d, t, *args)[0]
    # Zeros before 6 s keep arrivals that the moveout correction shifts to earlier times.
    padded = np.zeros(d.shape)
    padded[:, k] = out
    pws = mig_pws(d, padded, t, *args)[0]
    fig, (ax, low) = plt.subplots(
        2,
        1,
        figsize=(6.5, 5.0),
        height_ratios=[3.2, 1.3],
        constrained_layout=True,
    )
    gather(ax, tt, dist, out, -s.min(), gain=1.3)
    phase_lines(ax, crust, 1, p, dist, 25)
    ax.texts[0].remove()
    ax.lines[-3].remove()
    ax.set(ylabel="Epicentral distance (°)", xlim=(1, 25), xlabel="Time after P (s)")
    title(ax, "(a)")
    near = (t > 2) & (t < 25)
    for time, trace, base, name in (
        (t, raw_pws / np.abs(raw_pws[near]).max(), 1.5, "Input"),
        (t, pws / np.abs(pws).max(), 0, "Filtered"),
    ):
        low.fill_between(time, base, base + np.maximum(trace, 0), color=BLUE, lw=0)
        low.fill_between(time, base, base + np.minimum(trace, 0), color=RED, lw=0)
        low.plot(time, base + trace, color="k", lw=0.6)
        low.text(24.8, base + 0.18, name, ha="right", fontsize=8)
    low.set(
        xlim=(1, 25),
        ylim=(-1.15, 2.7),
        yticks=[],
        xlabel=r"Intercept time $\tau$ (s)",
        ylabel="Normalized stack",
    )
    title(low, "(b)")
    fig.savefig(HERE / "ulm_filtered.pdf", dpi=450)
    print(f"CN.ULM phase-weighted trough {t[pws.argmin()]:.2f} s")
    print(
        f"CN.ULM trough {tt[s.argmin()]:.2f} s, {-100 * s.min() / moho:.1f}%, q {GRID[j]:.0f}"
    )


def station(path, lam, model, target, mask_args, start, remove_line):
    g = sio.loadmat(EXAMPLES / "data" / path)
    t, d, p = g["time"].ravel(), g["radRF"].astype(float).T, g["bin"][:, 1]
    k = t > start
    x = d[:, k]
    if remove_line:
        x = detrend(x)
        x -= x.mean(1, keepdims=True)
    dt = t[1] - t[0]
    m = fista(x.T, dt, p, GRID, 0, 10, lam=lam, mu=50, maxiter=30, seed=1)
    mask, q_ref = kdiag_mask(m.T, t[k], GRID, *model, target, **mask_args)
    out = forward_radon_freq(m * mask.T, dt, p, GRID, 2, 0, 10, mode="as_run").T
    return t, d, p, t[k], m, q_ref, out


def stations():
    cfg = yaml.safe_load((EXAMPLES / "cn_ulm_config.yaml").read_text())["params"]
    ref = (cfg["H"], cfg["Vp"], cfg["Vs"])
    wide = {"band": (-10, 300), "time_range": (6, 35), "amplitude": "negative"}
    cases = (
        (
            "AU.KMBL",
            "kmbl_gji_fig7_gather.mat",
            0.8,
            MODEL_GJI,
            2,
            {},
            0,
            True,
            (11, 14),
            (12.35, 158.0),
        ),
        (
            "MY.KOM",
            "kom_mosaic_gather.mat",
            0.9,
            ref,
            4,
            wide,
            6,
            False,
            (6, 9),
            (7.33, 0.0),
        ),
    )
    # The study inverts MY.KOM from 6 s. The model shown starts earlier to include the Moho Ps.
    shown = {"MY.KOM": 2}
    fig = plt.figure(figsize=(6.5, 5.6), constrained_layout=True)
    grid = fig.add_gridspec(4, 3, height_ratios=[3, 1, 3, 1])
    for row, (
        name,
        path,
        lam,
        model,
        target,
        args,
        start,
        line,
        win,
        published,
    ) in enumerate(cases):
        t, d, p, tt, m, q_ref, out = station(
            path, lam, model, target, args, start, line
        )
        y = np.arange(p.size, dtype=float)
        tau0, q0 = published
        # A published (tau, q) is compared with the migrated stack, a stack time with the mean.
        migrated = q0 > 0
        s_in = mig_pws(d, d, t, p)[0] if migrated else d.mean(0)
        s = mig_pws(d, out, tt, p)[0] if migrated else out.mean(0)
        w = (tt > win[0]) & (tt < win[1])
        print(f"{name} trough {tt[w][s[w].argmin()]:.3f} s, published {tau0} s")
        label = "abcdef"[3 * row : 3 * row + 3]
        for col, (time, data, line_stack, text) in enumerate(
            ((t, d, s_in, "input"), (tt, out, s, "filtered"))
        ):
            ax = fig.add_subplot(grid[2 * row, 2 * col])
            low = fig.add_subplot(grid[2 * row + 1, 2 * col], sharex=ax)
            near = (time > win[0]) & (time < win[1])
            unit = (
                -data.mean(0)[near].min()
                if col
                else data.mean(0)[(t > 2) & (t < 6.5)].max()
            )
            gather(ax, time, y, data, unit, gain=1.3 if col else 1.4, clip=1.4)
            ax.plot(tau0 + q0 * p**2, y, color="k", lw=0.9, ls=":")
            ticks = [v for v in (40, 50, 60, 70) if 1000 * p.min() < v < 1000 * p.max()]
            order = np.argsort(p)
            ax.set_yticks(np.interp(ticks, 1000 * p[order], y[order]), ticks)
            if p[-1] > p[0]:
                ax.invert_yaxis()
            ax.tick_params(labelbottom=False)
            stack(
                low,
                time,
                line_stack,
                -line_stack[near].min()
                if col
                else line_stack[(t > 2) & (t < 6.5)].max(),
                clip=1.5,
            )
            low.axvline(tau0, color="k", lw=0.9, ls=":")
            low.set(xlim=(1, 20), yticks=[], xlabel="Time after P (s)")
            title(ax, f"({label[2 * col]}) {name} {text}")
            if col == 0:
                ax.set_ylabel(r"$p$ (10$^{-3}$ s/km)")
                low.set_ylabel("Stack")
        ax = fig.add_subplot(grid[2 * row : 2 * row + 2, 1])
        if name in shown:
            tt, m, q_ref = (
                station(path, lam, model, target, args, shown[name], line)[i]
                for i in (3, 4, 5)
            )
            ax.axvline(start, color="0.3", lw=1, ls=":")
        radon(ax, tt, m)
        lo, hi = args.get("band", (-50, 50))
        band(ax, tt, q_ref, lo, hi)
        ax.set(xlim=(1, 20), ylim=(-400, 600))
        ax.set_ylabel(r"$q$ (s/(s/km)$^2$)", labelpad=0)
        if migrated:
            ax.plot(tau0, q0, "o", mfc="w", mec=RED, mew=1.4, ms=6)
        title(ax, f"({label[1]}) Radon model")
    fig.savefig(HERE / "stations.pdf", dpi=450)


if __name__ == "__main__":
    cn_ulm()
    stations()
