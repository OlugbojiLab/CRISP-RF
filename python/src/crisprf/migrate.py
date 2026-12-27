"""Moveout correction, stacking and phase-weighted stacking.

MATLAB references: ``migrateAndStackRF.m`` (lab code), ``migPWS.m`` (lab code)
and ``pws_stack.m`` (lab code). The moveout correction is a fractional time
shift. The third-party time-shift routine that the MATLAB calls is not opened;
the shift here is written from its documented behaviour: a phase ramp on a
zero-padded FFT, multiplied by a smooth high-cut taper just below Nyquist, with
the Nyquist bin forced real. The padding is chosen from the size of the shift so
that a shift later than the record fills with zeros instead of wrapping. This
reproduces the MATLAB golden to double precision (see ``test_migrate.py``).

Units
-----
``t`` in s, ``p`` in s/km, ``q`` in s/(s/km)^2; amplitudes dimensionless.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

from .times import get_q_t

__all__ = ["mig_pws", "migrate_and_stack_rf", "pws_stack"]

_GJI_MODEL = dict(H=[31.0, 34.0, 0.0], Vp=[6.4, 8.1, 8.0], Vs=[3.85, 4.5, 4.3], target=2)


def _stat_shift(x, t, shift: float):
    """Band-limited fractional time shift of a sampled trace.

    ``y(t) = x(t - shift)``, with ``shift`` positive for a later arrival. The
    trace is zero-padded to a power of two long enough to hold the whole shift,
    multiplied in the frequency domain by ``exp(-2*pi*i*f*shift)`` and by a
    smooth high-cut taper, then inverted; the part shifted past the end of the
    record stays zero.

    The high-cut is one up to ``ceil(f0/df)`` and
    ``0.01 + exp(-((f - f0)/w)**2)`` above it, with ``fN`` the Nyquist
    frequency, ``w = 0.1*fN`` and ``f0 = 0.9*fN - w*sqrt(3*ln(10)/20)``. It is
    slightly above one at the join, which is how the reference behaves; the
    taper keeps the phase ramp from ringing at Nyquist after a fractional shift.
    """
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    n = x.size
    dt = t[1] - t[0]

    need = n + abs(int(np.ceil(shift / dt))) + 1
    nfft = 1
    while nfft < need:
        nfft *= 2

    df = 1.0 / (nfft * dt)
    f_nyq = 0.5 / dt
    w = 0.1 * f_nyq
    f0 = 0.9 * f_nyq - w * np.sqrt(3.0 * np.log(10.0) / 20.0)
    k_cut = int(np.ceil(f0 / df))

    padded = np.zeros(nfft)
    padded[:n] = x
    f = np.fft.rfftfreq(nfft, dt)
    spec = np.fft.rfft(padded) * np.exp(-2j * np.pi * f * shift)

    high_cut = np.ones(f.size)
    high_cut[k_cut:] = 0.01 + np.exp(-(((f[k_cut:] - f0) / w) ** 2))
    spec = spec * high_cut
    spec[-1] = spec[-1].real

    return np.fft.irfft(spec, nfft)[:n]


def migrate_and_stack_rf(RF, tt, p, H, Vp, Vs, target: int):
    """Moveout-correct every trace to zero slowness, then stack.

    Each trace is shifted by ``-q * p**2``, where ``q`` is the ``Ps`` curvature
    of the target interface from :func:`crisprf.times.get_q_t`. The shifted
    traces are averaged and the stack is normalised by its maximum absolute
    value.

    Parameters
    ----------
    RF : ndarray, shape (np, nt)
        Receiver functions, one per ray parameter.
    tt : ndarray, shape (nt,)
        Time axis, s.
    p : ndarray, shape (np,)
        Ray parameters, s/km.
    H, Vp, Vs : sequence
        Reference model for the moveout, km and km/s.
    target : int
        Target interface, **1-based** as in the MATLAB.

    Returns
    -------
    stackRF : ndarray, shape (nt,)
        Normalised stack.
    RFout : ndarray, shape (np, nt)
        The shifted traces.
    """
    RF = np.array(RF, dtype=float, copy=True)
    p = np.atleast_1d(np.asarray(p, dtype=float))
    tt = np.atleast_1d(np.asarray(tt, dtype=float))
    if RF.shape[0] != p.size:
        raise ValueError(f"RF has {RF.shape[0]} traces but p has {p.size} values")

    q_all, _ = get_q_t(H, Vp, Vs)
    q = q_all[target - 1, 0]
    t_shift = q * p**2

    for i in range(RF.shape[0]):
        RF[i] = _stat_shift(RF[i], tt, -t_shift[i])

    stack = RF.mean(axis=0)
    peak = np.abs(stack).max()
    if peak > 0:
        stack = stack / peak
    return stack, RF


def pws_stack(RF1, RF2=None):
    """Phase-weighted stack (Schimmel & Paulssen 1997, their eq. 2).

    The coherency is computed from the instantaneous phase of ``RF1`` and used
    to weight ``RF2``; the weights are raised to the third power. When ``RF2`` is
    None the weights are applied to ``RF1`` itself.

    Parameters
    ----------
    RF1 : ndarray, shape (np, nt)
        Traces that carry the coherence information.
    RF2 : ndarray, shape (np, nt), optional
        Traces to weight and stack.

    Returns
    -------
    ndarray, shape (nt,)
        The phase-weighted stack, normalised by its maximum absolute value.
    """
    RF1 = np.atleast_2d(np.asarray(RF1, dtype=float))
    RF2 = RF1 if RF2 is None else np.atleast_2d(np.asarray(RF2, dtype=float))
    if RF1.shape != RF2.shape:
        raise ValueError(f"RF1 {RF1.shape} and RF2 {RF2.shape} must have the same shape")

    phase = np.angle(hilbert(RF1, axis=1))
    phase_wts = np.abs(np.mean(np.exp(1j * phase), axis=0)) ** 3
    stack = np.mean(RF2 * phase_wts, axis=0)
    peak = np.abs(stack).max()
    if peak > 0:
        stack = stack / peak
    return stack


def mig_pws(d, df, t, rayP, H=None, Vp=None, Vs=None, target: int | None = None):
    """Moveout-correct raw and filtered RFs, then phase-weighted stack.

    This is the GJI panel (e) procedure: both the raw RFs ``d`` and the filtered
    RFs ``df`` are corrected to zero slowness with
    :func:`migrate_and_stack_rf`, then :func:`pws_stack` weights the filtered
    stack by the phase coherence of the raw one. The output time axis is
    intercept time ``tau``.

    Parameters
    ----------
    d, df : ndarray, shape (np, nt)
        Raw and filtered receiver functions.
    t : ndarray, shape (nt,)
        Time axis, s.
    rayP : ndarray, shape (np,)
        Ray parameters, s/km.
    H, Vp, Vs : sequence, optional
        Reference model. Defaults to the GJI model used inside ``migPWS.m``
        (``H=[31 34 0]``, ``Vp=[6.4 8.1 8.0]``, ``Vs=[3.85 4.5 4.3]``).
    target : int, optional
        Target interface (1-based); default 2, as in the MATLAB.

    Returns
    -------
    pws : ndarray, shape (nt,)
        Phase-weighted stack.
    dm, fm : ndarray, shape (np, nt)
        The moveout-corrected raw and filtered traces.
    """
    H = _GJI_MODEL["H"] if H is None else H
    Vp = _GJI_MODEL["Vp"] if Vp is None else Vp
    Vs = _GJI_MODEL["Vs"] if Vs is None else Vs
    target = _GJI_MODEL["target"] if target is None else target

    _, dm = migrate_and_stack_rf(d, t, rayP, H, Vp, Vs, target)
    _, fm = migrate_and_stack_rf(df, t, rayP, H, Vp, Vs, target)
    return pws_stack(dm, fm), dm, fm
