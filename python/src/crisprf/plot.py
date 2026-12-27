"""Plotting helpers for receiver functions and Radon images.

Matplotlib is an optional dependency (the ``plot`` extra); it is imported inside
the functions so that ``import crisprf`` stays free of it.

The three figures follow the look of the published CRISP-RF figures:

* :func:`wiggle_plot` draws a receiver-function gather, one trace per ray
  parameter, positive amplitudes filled blue and negative red, ray parameter
  increasing downward. Arrival times can be marked above the gather.
* :func:`radon_image` draws a Radon image on ``(tau, q)`` with a diverging
  colour map, the zero-curvature line, the mask band as an outline, and optional
  ``(tau, q)`` markers with their constant-``p**2`` streaks.
* :func:`stack_panel` draws a stack (or a panel of stacks) with the same
  blue/red fill and an optional published pick.

Units
-----
``t`` and ``tau`` in s, ``p`` in s/km, ``q`` in s/(s/km)^2, amplitudes
dimensionless. The Radon image is given as ``(nt, nq)`` (time by curvature), as
the solvers return it; the gather is ``(np, nt)``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["radon_image", "stack_panel", "wiggle_plot"]

_POS = (0.10, 0.30, 0.85)
_NEG = (0.85, 0.15, 0.10)


def _pyplot():
    import matplotlib.pyplot as plt

    return plt


def _as_axes(ax):
    if ax is None:
        return _pyplot().gca()
    return ax


def _window(t, t_window):
    if t_window is None:
        return np.ones(t.size, dtype=bool)
    lo, hi = t_window
    return (t >= lo) & (t <= hi)


def wiggle_plot(
    t,
    p,
    d,
    ax=None,
    t_window=None,
    gain=1.0,
    clip=2.5,
    pos_color=_POS,
    neg_color=_NEG,
    phase_times=None,
    phase_colors=None,
    xlabel="t (s)",
    ylabel="p (s/km)",
    title=None,
):
    """Wiggle plot of a receiver-function gather by ray parameter.

    Parameters
    ----------
    t : ndarray, shape (nt,)
        Time axis, s.
    p : ndarray, shape (np,)
        Ray parameters, s/km. The traces are sorted by increasing ``p`` and ``p``
        increases downward on the plot.
    d : ndarray, shape (np, nt)
        Receiver functions, one trace per ray parameter.
    ax : matplotlib axes, optional
        Axes to draw on; the current axes by default.
    t_window : (float, float), optional
        Time window to show, s. The whole trace by default.
    gain : float, optional
        Extra scale on the amplitudes, on top of the automatic gain.
    clip : float, optional
        Clip the scaled amplitude at ``+-clip`` trace spacings.
    pos_color, neg_color : tuple, optional
        Fill colours for positive and negative amplitudes.
    phase_times : sequence of ndarray, optional
        One array of arrival times per phase, in s; drawn as filled triangles
        above the gather.
    phase_colors : sequence, optional
        One matplotlib colour per entry of ``phase_times``.
    xlabel, ylabel, title : str, optional
        Axis labels and title.

    Returns
    -------
    ax : matplotlib axes
        The axes drawn on.
    """
    t = np.asarray(t, dtype=float)
    p = np.asarray(p, dtype=float)
    d = np.asarray(d, dtype=float)
    if d.shape != (p.size, t.size):
        raise ValueError(f"d has shape {d.shape}, expected (np, nt) = {(p.size, t.size)}")

    order = np.argsort(p, kind="stable")
    p = p[order]
    d = d[order]

    ax = _as_axes(ax)
    keep = _window(t, t_window)
    tt = t[keep]
    dd = d[:, keep]

    dp = np.median(np.abs(np.diff(p))) if p.size > 1 else 0.01
    finite = np.abs(dd[np.isfinite(dd)])
    ref = np.percentile(finite, 99.5) if finite.size else 0.0
    if ref == 0.0:
        ref = 1.0
    scale = gain * 2.0 * dp / ref
    limit = clip * dp

    for i, base in enumerate(p):
        y = np.clip(dd[i] * scale, -limit, limit)
        y = np.nan_to_num(y, nan=0.0)
        ax.fill_between(tt, base - np.maximum(y, 0.0), base, color=pos_color, linewidth=0)
        ax.fill_between(tt, base - np.minimum(y, 0.0), base, color=neg_color, linewidth=0)
        ax.plot(tt, base - y, color="k", linewidth=0.25)

    ax.set_ylim(p.min() - 2.0 * dp, p.max() + 2.0 * dp)
    ax.invert_yaxis()
    if t_window is not None:
        ax.set_xlim(t_window[0], t_window[1])
    if phase_times is not None:
        colors = phase_colors if phase_colors is not None else ["k"] * len(phase_times)
        for times, color in zip(phase_times, colors, strict=False):
            times = np.atleast_1d(np.asarray(times, dtype=float))
            ax.plot(times, np.full(times.size, p.min() - 1.6 * dp), "v", markersize=4,
                    markerfacecolor=color, markeredgecolor=color, linestyle="none")
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.tick_params(direction="out")
    return ax


def radon_image(
    tau,
    q,
    m,
    ax=None,
    t_window=None,
    q_window=None,
    clip=0.3,
    cmap="seismic_r",
    mask=None,
    band=None,
    markers=None,
    marker_shapes=None,
    marker_colors=None,
    p2=None,
    colorbar=False,
    xlabel=r"$\tau$ (s)",
    ylabel=r"q [s/(s/km)$^2$]",
    title=None,
):
    """Radon image on ``(tau, q)`` with the mask outline.

    Parameters
    ----------
    tau : ndarray, shape (nt,)
        Intercept times, s.
    q : ndarray, shape (nq,)
        Curvatures, s/(s/km)^2.
    m : ndarray, shape (nt, nq)
        Radon model.
    ax : matplotlib axes, optional
        Axes to draw on.
    t_window, q_window : (float, float), optional
        Axis windows.
    clip : float, optional
        Colour limits ``(-clip, clip)`` after normalising by the largest
        ``|m|`` inside the window.
    cmap : str, optional
        A diverging matplotlib colour map; ``"seismic_r"`` by default (red negative,
        blue positive, as in the GJI figures and the wiggle plots).
    mask : ndarray of bool, shape (nt, nq), optional
        Kept cells of the mask. Its boundary is outlined in green.
    band : dict, optional
        Precomputed band edges, ``{"t": ..., "lo": ..., "hi": ..., "tr": (t0, t1)}``,
        drawn as two green lines over ``tr``. Used when ``mask`` is not given.
    markers : ndarray, shape (n, 2), optional
        ``(tau, q)`` points to mark, e.g. model arrival times.
    marker_shapes, marker_colors : sequence, optional
        One matplotlib marker and edge colour per row of ``markers``.
    p2 : float, optional
        Mean ``p**2``; when given, a dashed streak
        ``q(t) = q0 - (t - tau0)/p2`` is drawn through each marker.
    colorbar : bool, optional
        Add a horizontal colour bar below the image.
    xlabel, ylabel, title : str, optional
        Axis labels and title.

    Returns
    -------
    ax : matplotlib axes
        The axes drawn on.
    """
    plt = _pyplot()
    tau = np.asarray(tau, dtype=float)
    q = np.asarray(q, dtype=float)
    m = np.asarray(m, dtype=float)
    if m.shape != (tau.size, q.size):
        raise ValueError(f"m has shape {m.shape}, expected (nt, nq) = {(tau.size, q.size)}")

    ax = _as_axes(ax)
    keep_t = _window(tau, t_window)
    sub = m[keep_t]
    peak = np.nanmax(np.abs(sub)) if sub.size else 0.0
    if peak == 0.0:
        peak = 1.0
    image = (m / peak).T

    mesh = ax.pcolormesh(tau, q, image, shading="auto", cmap=cmap, vmin=-clip, vmax=clip)
    ax.axhline(0.0, color="k", linewidth=0.6)
    if t_window is not None:
        ax.set_xlim(*t_window)
    if q_window is not None:
        ax.set_ylim(*q_window)
    if colorbar:
        plt.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.18, fraction=0.05)

    green = (0.0, 0.6, 0.0)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        ax.contour(tau, q, mask.T.astype(float), levels=[0.5], colors=[green], linewidths=0.9)
    elif band is not None:
        bt = np.asarray(band["t"], dtype=float)
        ok = _window(bt, band.get("tr"))
        ax.plot(bt[ok], np.asarray(band["lo"])[ok], color=green, linewidth=0.9)
        ax.plot(bt[ok], np.asarray(band["hi"])[ok], color=green, linewidth=0.9)

    if markers is not None:
        markers = np.atleast_2d(np.asarray(markers, dtype=float))
        shapes = marker_shapes if marker_shapes is not None else ["o"] * markers.shape[0]
        colors = marker_colors if marker_colors is not None else ["b"] * markers.shape[0]
        if p2 is not None and t_window is not None:
            tt = np.linspace(t_window[0], t_window[1], 50)
            for tau0, q0 in markers:
                ax.plot(tt, q0 - (tt - tau0) / p2, "k--", linewidth=0.4)
        for (tau0, q0), shape, color in zip(markers, shapes, colors, strict=False):
            ax.plot(tau0, q0, shape, markersize=5, markerfacecolor="w",
                    markeredgecolor=color, markeredgewidth=1.1, linestyle="none")

    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.tick_params(direction="out")
    return ax


def stack_panel(
    t,
    stack,
    ax=None,
    t_window=None,
    pick_time=None,
    normalize=True,
    pos_color=_POS,
    neg_color=_NEG,
    xlabel="Time after P, t (s)",
    ylabel="stack",
    title=None,
):
    """Stack panel with positive amplitudes blue and negative red.

    Parameters
    ----------
    t : ndarray, shape (nt,)
        Time axis, s.
    stack : ndarray, shape (nt,)
        Stack to draw.
    ax : matplotlib axes, optional
        Axes to draw on.
    t_window : (float, float), optional
        Time window to show, s.
    pick_time : float, optional
        Published pick, s; drawn as a dashed vertical line.
    normalize : bool, optional
        Divide by ``max|stack|`` and remove the mean before drawing, as the
        reference stack panels do.
    pos_color, neg_color : tuple, optional
        Fill colours.
    xlabel, ylabel, title : str, optional
        Axis labels and title.

    Returns
    -------
    ax : matplotlib axes
        The axes drawn on.
    """
    t = np.asarray(t, dtype=float)
    stack = np.asarray(stack, dtype=float).ravel()
    if stack.size != t.size:
        raise ValueError(f"stack has {stack.size} samples but t has {t.size}")

    ax = _as_axes(ax)
    keep = _window(t, t_window)
    tt = t[keep]
    s = stack[keep]
    if normalize:
        peak = np.max(np.abs(s)) if s.size else 0.0
        if peak > 0:
            s = s / peak
        s = s - np.mean(s)

    ax.axhline(0.0, color="k", linewidth=0.6)
    ax.fill_between(tt, np.maximum(s, 0.0), 0.0, color=pos_color, linewidth=0)
    ax.fill_between(tt, np.minimum(s, 0.0), 0.0, color=neg_color, linewidth=0)
    ax.plot(tt, s, color="k", linewidth=0.6)
    if pick_time is not None:
        ax.axvline(pick_time, color="k", linestyle="--", linewidth=1.5)
    if t_window is not None:
        ax.set_xlim(*t_window)
    if normalize:
        ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.tick_params(direction="out")
    return ax
