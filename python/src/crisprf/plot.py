"""Plotting helpers for receiver functions and Radon images.

Matplotlib is an optional dependency (the ``plot`` extra); it is imported inside
the functions so that ``import crisprf`` stays free of it.

The three figures follow the look of the published CRISP-RF figures:

* :func:`wiggle_plot` draws a receiver-function gather, one trace per ray
  parameter or per epicentral distance, positive amplitudes filled blue and
  negative red. Arrival times can be marked above the gather and predicted
  moveout curves can be drawn through it.
* :func:`gather_figure` draws the published gather panel: the gather, the
  predicted ``Ps``, ``PpPs`` and ``PpSs`` curves when a velocity model is
  given, and the stack below it.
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

from .times import travel_times_appx

__all__ = [
    "gather_figure",
    "radon_image",
    "stack_panel",
    "waveform_section",
    "wiggle_plot",
]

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
    scale="gather",
    phase_curves=None,
    distance=None,
):
    """Wiggle plot of a receiver-function gather.

    Parameters
    ----------
    t : ndarray, shape (nt,)
        Time axis, s.
    p : ndarray, shape (np,)
        Ray parameters, s/km. The traces are sorted by increasing ``p``, so the
        far distance (small ``p``) is at the top.
    d : ndarray, shape (np, nt)
        Receiver functions, one trace per ray parameter.
    ax : matplotlib axes, optional
        Axes to draw on; the current axes by default.
    t_window : (float, float), optional
        Time window to show, s. The whole trace by default.
    gain : float, optional
        Extra scale on the amplitudes.
    clip : float, optional
        Clip the plotted amplitude at ``+-clip`` trace spacings.
    pos_color, neg_color : tuple, optional
        Fill colours for positive and negative amplitudes.
    phase_times : sequence of ndarray, optional
        One array of arrival times per phase, in s; drawn as filled triangles
        above the gather.
    phase_colors : sequence, optional
        One matplotlib colour per entry of ``phase_times``.
    xlabel, ylabel, title : str, optional
        Axis labels and title.
    scale : {"gather", "trace"}, optional
        ``"gather"`` (default) uses one amplitude scale for the whole gather, as
        this function always did; weak traces then look small and a distant weak
        trace can disappear. ``"trace"`` divides every trace by its own largest
        absolute value in the window, removes its mean and plots it at
        ``gain`` trace spacings, as ``RFWigglePlot.m`` does.
    phase_curves : sequence of ndarray or ndarray, optional
        Predicted arrival times per trace, drawn as black lines through the
        gather. Either a sequence of arrays each of shape ``(np,)`` or a 2-D
        array of shape ``(np, nphase)``; the order must match ``p``. The
        curves are reordered with the traces.
    distance : ndarray, shape (np,), optional
        Epicentral distance per trace, degrees. When given, the vertical axis is
        labelled in degrees and the traces are spaced evenly with the far
        distance at the top. ``p`` is still used for the ordering.

    Returns
    -------
    ax : matplotlib axes
        The axes drawn on.
    """
    if scale not in ("gather", "trace"):
        raise ValueError(f"scale must be 'gather' or 'trace', got {scale!r}")
    t = np.asarray(t, dtype=float)
    p = np.asarray(p, dtype=float)
    d = np.asarray(d, dtype=float)
    if d.shape != (p.size, t.size):
        raise ValueError(f"d has shape {d.shape}, expected (np, nt) = {(p.size, t.size)}")

    order = np.argsort(p, kind="stable")
    p = p[order]
    d = d[order]

    if distance is not None:
        distance = np.asarray(distance, dtype=float).ravel()
        if distance.size != p.size:
            raise ValueError(f"distance has {distance.size} values for {p.size} traces")
        distance = distance[order]

    curves = None
    if phase_curves is not None:
        if isinstance(phase_curves, np.ndarray) and phase_curves.ndim == 2:
            if phase_curves.shape[0] != p.size:
                raise ValueError(
                    f"phase_curves has {phase_curves.shape[0]} rows for {p.size} traces"
                )
            curves = [phase_curves[:, j] for j in range(phase_curves.shape[1])]
        else:
            curves = [np.asarray(c, dtype=float).ravel() for c in phase_curves]
        for c in curves:
            if c.size != p.size:
                raise ValueError(f"a phase curve has {c.size} values for {p.size} traces")
        curves = [c[order] for c in curves]

    ax = _as_axes(ax)
    keep = _window(t, t_window)
    tt = t[keep]
    dd = d[:, keep]

    if distance is not None:
        bases = np.arange(p.size, dtype=float)
        dp = 1.0
    else:
        bases = p
        dp = np.median(np.abs(np.diff(p))) if p.size > 1 else 0.01

    if scale == "gather":
        finite = np.abs(dd[np.isfinite(dd)])
        ref = np.percentile(finite, 99.5) if finite.size else 0.0
        if ref == 0.0:
            ref = 1.0
        amp = np.clip(gain * 2.0 * dp / ref * dd, -clip * dp, clip * dp)
    else:
        amp = np.empty_like(dd)
        for i in range(dd.shape[0]):
            row = dd[i]
            peak = np.nanmax(np.abs(row)) if np.any(np.isfinite(row)) else 0.0
            if not np.isfinite(peak) or peak == 0.0:
                peak = 1.0
            rn = np.nan_to_num(row / peak, nan=0.0)
            rn = rn - np.mean(rn)
            amp[i] = np.clip(gain * dp * rn, -clip * dp, clip * dp)
    amp = np.nan_to_num(amp, nan=0.0)

    for base, y in zip(bases, amp, strict=True):
        ax.fill_between(tt, base - np.maximum(y, 0.0), base, color=pos_color, linewidth=0)
        ax.fill_between(tt, base - np.minimum(y, 0.0), base, color=neg_color, linewidth=0)
        ax.plot(tt, base - y, color="k", linewidth=0.25)

    if distance is not None:
        ax.set_ylim(-2.0 * dp, (p.size - 1) + 2.0 * dp)
        ax.invert_yaxis()
        step = max(1, int(round(p.size / 8.0)))
        idx = np.arange(0, p.size, step)
        ax.set_yticks(idx)
        ax.set_yticklabels([f"{distance[i]:.0f}" for i in idx])
        if ylabel == "p (s/km)":
            ylabel = "Epicentral distance (deg)"
        tri_y = -1.5 * dp
    else:
        ax.set_ylim(p.min() - 2.0 * dp, p.max() + 2.0 * dp)
        ax.invert_yaxis()
        tri_y = p.min() - 1.6 * dp

    if t_window is not None:
        ax.set_xlim(t_window[0], t_window[1])
    if curves is not None:
        for curve in curves:
            ax.plot(curve, bases, color="k", linewidth=1.3, zorder=5)
    if phase_times is not None:
        colors = phase_colors if phase_colors is not None else ["k"] * len(phase_times)
        for times, color in zip(phase_times, colors, strict=False):
            times = np.atleast_1d(np.asarray(times, dtype=float))
            ax.plot(times, np.full(times.size, tri_y), "v", markersize=4,
                    markerfacecolor=color, markeredgecolor=color, linestyle="none")
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.tick_params(direction="out")
    return ax


def gather_figure(
    t,
    p,
    d,
    model=None,
    distance=None,
    ax=None,
    t_window=None,
    scale="trace",
    gain=1.5,
    clip=2.5,
    phases=("Ps", "PpPs", "PpSs"),
    stack=None,
    stack_label="stack",
    pick_time=None,
    title=None,
    figsize=(6.5, 7.5),
    pos_color=_POS,
    neg_color=_NEG,
):
    """Published gather panel: receiver functions, predicted phases and stack.

    This is the layout of the GJI figures (for example Figure 6a-b): the gather
    with the far distance at the top, the predicted ``Ps``, ``PpPs`` and
    ``PpSs`` times drawn as black lines through it, and the stack below. The
    traces use ``scale="trace"`` by default, so every trace is divided by its
    own largest absolute value in the window, as ``RFWigglePlot.m`` does; say
    so when comparing with a panel that used one scale for the whole gather.

    Parameters
    ----------
    t : ndarray, shape (nt,)
        Time axis, s.
    p : ndarray, shape (np,)
        Ray parameters, s/km, one per trace.
    d : ndarray, shape (np, nt)
        Receiver functions, one trace per ray parameter.
    model : dict or sequence, optional
        Velocity model for :func:`crisprf.times.travel_times_appx`:
        ``{"H": ..., "Vp": ..., "Vs": ..., "target": ...}`` or
        ``(H, Vp, Vs[, target])``. When omitted, no predicted phases are drawn:
        there is no default earth model.
    distance : ndarray, shape (np,), optional
        Epicentral distance per trace, degrees. When given, the gather's
        vertical axis is labelled in degrees with the far distance at the top.
    ax : sequence of 2 axes, optional
        Gather and stack axes. A two-row figure is made when omitted.
    t_window : (float, float), optional
        Time window, s.
    scale : {"gather", "trace"}, optional
        Passed to :func:`wiggle_plot`; ``"trace"`` by default.
    gain, clip : float, optional
        Passed to :func:`wiggle_plot`. The default gain of 1.5 makes a trace
        peak cover about 1.5 trace spacings.
    phases : sequence of str, optional
        Which of ``"Ps"``, ``"PpPs"`` and ``"PpSs"`` to draw, in that order.
    stack : ndarray, shape (nt,), optional
        Stack to draw below. The mean of the (unscaled) input traces in the
        window is used when omitted, which is the traditional average stack of
        the published panels.
    stack_label : str, optional
        Vertical label of the stack panel.
    pick_time : float, optional
        Published pick, s; drawn as a dashed line on the stack.
    title : str, optional
        Figure title.
    figsize : tuple, optional
        Figure size, inches.
    pos_color, neg_color : tuple, optional
        Fill colours.

    Returns
    -------
    fig : matplotlib figure
        The figure.
    (ax_gather, ax_stack) : tuple of matplotlib axes
        The gather and stack axes.
    """
    plt = _pyplot()
    t = np.asarray(t, dtype=float)
    p = np.asarray(p, dtype=float)
    d = np.asarray(d, dtype=float)
    if d.shape != (p.size, t.size):
        raise ValueError(f"d has shape {d.shape}, expected (np, nt) = {(p.size, t.size)}")

    if model is None:
        phase_curves = None
    else:
        if isinstance(model, dict):
            H, Vp, Vs = model["H"], model["Vp"], model["Vs"]
            target = int(model.get("target", 2))
        else:
            H, Vp, Vs = model[0], model[1], model[2]
            target = int(model[3]) if len(model) > 3 else 2

        t_ps, t_pps, t_pss = travel_times_appx(Vp, Vs, H, p, target, option=1)
        times = {"Ps": t_ps, "PpPs": t_pps, "PpSs": t_pss}
        curves = []
        for name in phases:
            if name not in times:
                raise ValueError(f"unknown phase {name!r}; use Ps, PpPs or PpSs")
            curves.append(times[name])
        phase_curves = np.column_stack(curves) if curves else None

    if ax is None:
        fig, (ax_gather, ax_stack) = plt.subplots(
            2, 1, figsize=figsize, sharex=True,
            gridspec_kw={"height_ratios": [4.0, 1.0], "hspace": 0.08},
        )
    else:
        ax_gather, ax_stack = ax
        fig = ax_gather.get_figure()

    wiggle_plot(
        t, p, d, ax=ax_gather, t_window=t_window, gain=gain, clip=clip,
        pos_color=pos_color, neg_color=neg_color, scale=scale,
        phase_curves=phase_curves, distance=distance, xlabel="",
        ylabel="Epicentral distance (deg)" if distance is not None else "p (s/km)",
    )

    if stack is None:
        keep = _window(t, t_window)
        stack = np.nanmean(d[:, keep], axis=0)
        stack_t = t[keep]
    else:
        stack = np.asarray(stack, dtype=float).ravel()
        if stack.size != t.size:
            raise ValueError(f"stack has {stack.size} samples but t has {t.size}")
        stack_t = t
    stack_panel(
        stack_t, stack, ax=ax_stack, t_window=t_window, pick_time=pick_time,
        xlabel="Time, t (s)", ylabel=stack_label,
    )
    if title:
        fig.suptitle(title)
    return fig, (ax_gather, ax_stack)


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


def waveform_section(
    t,
    distance,
    traces,
    ptime=None,
    labels=("Z", "R", "T"),
    ax=None,
    gain=1.0,
    clip=1.0,
    t_window=None,
    title=None,
    xlabel="epicentral distance (deg)",
    ylabel="time (s)",
    figsize=(7.0, 6.0),
):
    """Three-component waveform section against distance, with the predicted P.

    Each event is one wiggle drawn at its epicentral distance; positive
    amplitudes fill blue and negative red, the same convention as
    :func:`wiggle_plot`. The P arrival is drawn as a short horizontal tick at
    each distance, at ``ptime`` seconds on the gather's own time axis (the time
    axis of :class:`crisprf.Gather`, which starts at zero).

    Parameters
    ----------
    t : ndarray, shape (nt,)
        Time axis, s.
    distance : ndarray, shape (nwaves,)
        Epicentral distance of each trace, degrees.
    traces : sequence of 3 ndarray
        Z, R and T, each ``(nt, nwaves)``. A dict with keys ``"Z"``, ``"R"`` and
        ``"T"`` is also accepted.
    ptime : float or ndarray, optional
        P arrival time in seconds on ``t``. A scalar is used for every trace; an
        array gives one value per trace. ``None`` leaves the P unmarked.
    labels : sequence of str
        Panel titles.
    ax : sequence of 3 axes, optional
        Axes to draw on. When omitted a figure with three stacked panels is
        made.
    gain : float
        Wiggle amplitude as a fraction of the distance spacing.
    clip : float
        Amplitudes are clipped at ``clip`` times the median absolute amplitude
        before plotting, so one noisy trace does not hide the rest.
    t_window : (float, float), optional
        Time limits.
    title : str, optional
        Figure title.

    Returns
    -------
    fig, axes
        The matplotlib figure and the three axes.
    """
    plt = _pyplot()
    if isinstance(traces, dict):
        traces = [traces[k] for k in ("Z", "R", "T")]
    t = np.asarray(t, dtype=float).ravel()
    distance = np.asarray(distance, dtype=float).ravel()
    arrays = [np.asarray(a, dtype=float) for a in traces]
    if len(arrays) != 3:
        raise ValueError("traces must hold three components (Z, R, T)")
    for a in arrays:
        if a.shape != (t.size, distance.size):
            raise ValueError(
                f"each component must be (nt, nwaves) = {(t.size, distance.size)}, got {a.shape}"
            )
    if ax is None:
        fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True, sharey=True)
    else:
        axes = list(ax)
        fig = axes[0].get_figure()
    if distance.size > 1:
        order = np.argsort(distance, kind="stable")
        spacing = float(np.median(np.diff(distance[order])))
    else:
        order = np.arange(distance.size)
        spacing = 1.0
    if spacing <= 0:
        spacing = 1.0
    win = _window(t, t_window)
    if ptime is not None:
        ptimes = np.broadcast_to(np.asarray(ptime, dtype=float), distance.shape)
    for panel, comp, label in zip(axes, arrays, labels, strict=False):
        for k in order:
            y = comp[:, k]
            scale = np.median(np.abs(y[win])) if np.any(win) else 0.0
            if scale <= 0:
                scale = np.max(np.abs(y[win])) if np.any(win) else 1.0
            if scale <= 0:
                continue
            w = np.clip(y / (scale * clip), -1.0, 1.0)
            x = distance[k] + gain * 0.5 * spacing * w
            panel.fill_betweenx(t, distance[k], x, where=w > 0, color=_POS, linewidth=0)
            panel.fill_betweenx(t, distance[k], x, where=w < 0, color=_NEG, linewidth=0)
            panel.plot(x, t, color="k", linewidth=0.4)
        if ptime is not None:
            for k in order:
                panel.plot(
                    [distance[k] - 0.15 * spacing, distance[k] + 0.15 * spacing],
                    [ptimes[k], ptimes[k]],
                    color="k",
                    linewidth=1.2,
                )
        panel.set_ylabel(ylabel)
        panel.set_title(label, fontsize=10)
        panel.tick_params(direction="out")
        if t_window is not None:
            panel.set_ylim(*t_window)
    axes[-1].set_xlabel(xlabel)
    if title:
        fig.suptitle(title)
    return fig, axes
