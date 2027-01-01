"""Diagonal curvature mask for the Radon image.

MATLAB reference: ``KdiagMask.m`` (GJI 7-argument form, band ``qps_q +- 50``) and
``KdiagMask2.m`` (the asymmetric mask of the Mosaic study, band
``qps_q - 10 .. qps_q + 300``, with an optional amplitude test and time
window). One Python function covers both: the GJI band is the default and the
Mosaic band is selected through :mod:`crisprf.presets`.

Physics
-------
A Ps conversion from an interface at depth ``z`` has a moveout curvature
``q`` that grows with ``z``. For a trial depth the reference conversion curve
``qps_q(t)`` is built by moving the deepest interface over 20-200 km with
:func:`crisprf.times.get_q_t` and interpolating ``q(target, Ps)`` onto the time
axis. The mask keeps a diagonal band around that curve and rejects the crustal
multiples, which sit at larger (more negative or more positive) curvature.

Units
-----
``q`` is in s/(s/km)^2 and ``t`` in s. ``Kmask`` has the MATLAB orientation
``(nq, nt)``; callers that expect ``(nt, nq)`` (the sparse solvers) transpose it.
"""

from __future__ import annotations

import numpy as np

from .times import get_q_t

__all__ = ["kdiag_mask"]


def _interp1_linear_extrap(x: np.ndarray, y: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """``interp1(x, y, xi, 'linear', 'extrap')`` for strictly increasing ``x``.

    Linear inside the sample range, and linear extrapolation from the first or
    last two samples outside it, matching MATLAB's ``'extrap'`` option.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xi = np.asarray(xi, dtype=float)
    out = np.interp(xi, x, y)
    lo = xi < x[0]
    hi = xi > x[-1]
    if np.any(lo):
        slope = (y[1] - y[0]) / (x[1] - x[0])
        out[lo] = y[0] + slope * (xi[lo] - x[0])
    if np.any(hi):
        slope = (y[-1] - y[-2]) / (x[-1] - x[-2])
        out[hi] = y[-1] + slope * (xi[hi] - x[-1])
    return out


def kdiag_mask(
    M: np.ndarray,
    taus: np.ndarray,
    qs: np.ndarray,
    H,
    Vp,
    Vs,
    target: int,
    band: tuple[float, float] = (-50.0, 50.0),
    time_range: tuple[float, float] | None = None,
    amplitude: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the diagonal curvature mask.

    Parameters
    ----------
    M : ndarray, shape (nq, nt)
        Radon model. Only its shape is used unless ``amplitude`` is given, which
        matches the MATLAB, where the GJI form uses ``M`` only for its size.
    taus : ndarray, shape (nt,)
        Intercept times, s.
    qs : ndarray, shape (nq,)
        Curvatures, s/(s/km)^2.
    H, Vp, Vs : sequence
        Reference velocity model, layer thickness (last entry 0) and velocities,
        km and km/s.
    target : int
        Interface index counting from the top, **1-based** as in the MATLAB. It
        must be the deepest interface of the model, ``len(H) - 1``, because the
        curve is made by moving that interface.
    band : (float, float), optional
        Offsets ``(lower, upper)`` added to the reference curve. Default
        ``(-50, 50)`` is the GJI mask; ``(-10, 300)`` is the Mosaic mask.
    time_range : (float, float) or None, optional
        Keep only cells with ``time_range[0] <= t <= time_range[1]``.
    amplitude : {"positive", "negative", "both", None}, optional
        ``"positive"`` keeps ``M > 0``, ``"negative"`` keeps ``M < 0``,
        ``"both"`` and ``None`` leave the mask amplitude-blind.

    Returns
    -------
    Kmask : ndarray of bool, shape (nq, nt)
        ``True`` where the cell is kept.
    qps_q : ndarray, shape (nt,)
        The reference conversion curve interpolated onto ``taus``.
    """
    if amplitude not in (None, "positive", "negative", "both"):
        raise ValueError(
            f"amplitude must be None, 'positive', 'negative' or 'both', not {amplitude!r}"
        )

    H = np.asarray(H, dtype=float).copy()
    Vp = np.asarray(Vp, dtype=float)
    Vs = np.asarray(Vs, dtype=float)
    taus = np.asarray(taus, dtype=float)
    qs = np.asarray(qs, dtype=float)
    M = np.asarray(M)

    if target != H.size - 1:
        raise ValueError(
            f"target must be the deepest interface, {H.size - 1} for this {H.size}-layer "
            f"model, not {target}: the mask curve is made by moving that interface, and "
            "with any other target the mask would keep the whole model"
        )

    nn = 100
    hbot = np.linspace(20.0, 200.0, nn)
    tps = np.empty(nn)
    qps = np.empty(nn)
    for k, depth in enumerate(hbot):
        H[-2] = depth
        q, tau = get_q_t(H, Vp, Vs)
        tps[k] = tau[target - 1, 0]
        qps[k] = q[target - 1, 0]

    qps_q = _interp1_linear_extrap(tps, qps, taus)

    nq, nt = M.shape
    Kmask = np.ones((nq, nt), dtype=bool)
    lower, upper = band
    for it in range(nt):
        q_lo = max(qps_q[it] + lower, 0.0)
        q_hi = qps_q[it] + upper
        Kmask[qs < q_lo, it] = False
        Kmask[qs > q_hi, it] = False

    if amplitude == "positive":
        Kmask &= M > 0
    elif amplitude == "negative":
        Kmask &= M < 0

    if time_range is not None:
        t0, t1 = time_range
        outside = (taus < t0) | (taus > t1)
        Kmask[:, outside] = False

    return Kmask, qps_q
