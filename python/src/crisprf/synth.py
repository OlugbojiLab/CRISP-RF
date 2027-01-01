"""Synthetic Ps receiver functions, the GJI noise model and the Gaussian wavelet.

MATLAB references: ``synthRF.m``, ``gjiNoise.m`` and ``gauss.m``. ``gauss.m``
belongs to the CREWES toolbox, so it is written here from its published
definition (a Gaussian in frequency) and never opened.

Units
-----
``t`` in s, ``p`` in s/km, ``H`` in km, ``Vp``/``Vs`` in km/s, amplitudes
dimensionless. ``tx`` is ``(np, nt)``; ``T`` is ``(np, 3, nI)`` with phases
``[Ps, PpPs, PpSs]``.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

from .times import travel_times_appx

__all__ = ["gauss", "gji_noise", "synth_rf"]


def gauss(f, fnot: float, fwidth: float):
    """Gaussian band-pass weight, ``exp(-((f - fnot) / fwidth) ** 2)``.

    Parameters
    ----------
    f : array_like
        Frequency, Hz.
    fnot : float
        Centre frequency, Hz.
    fwidth : float
        Width, Hz.

    Returns
    -------
    ndarray
        The weight at each ``f``.
    """
    f = np.asarray(f, dtype=float)
    return np.exp(-(((f - fnot) / fwidth) ** 2))


def synth_rf(H, Vp, Vs, amp, rayP, t, sigma: float):
    """Build ray-theory Ps receiver functions with exact moveout.

    Each interface contributes three Gaussian pulses at the exact (Zhu &
    Kanamori 2000) arrival times of ``Ps``, ``PpPs`` and ``PpSs``. The exact
    moveout means the parabolic Radon basis is not the generating model, so the
    synthetic avoids an inverse crime.

    Parameters
    ----------
    H, Vp, Vs : sequence
        Layer thickness (last entry 0 for the half-space) in km and velocities
        in km/s.
    amp : array_like, shape (nI, 3)
        Amplitudes of ``[Ps, PpPs, PpSs]`` per interface, rows from the top.
        A zero amplitude skips that phase.
    rayP : array_like, shape (np,)
        Ray parameters, s/km.
    t : array_like, shape (nt,)
        Time axis, s.
    sigma : float
        Gaussian pulse half-width, s.

    Returns
    -------
    tx : ndarray, shape (np, nt)
        Synthetic receiver functions.
    T : ndarray, shape (np, 3, nI)
        Arrival times of the three phases at each ray parameter.
    """
    rayP = np.atleast_1d(np.asarray(rayP, dtype=float))
    t = np.atleast_1d(np.asarray(t, dtype=float))
    amp = np.atleast_2d(np.asarray(amp, dtype=float))

    nI = amp.shape[0]
    tx = np.zeros((rayP.size, t.size))
    T = np.zeros((rayP.size, 3, nI))
    for i in range(nI):
        t1, t2, t3 = travel_times_appx(Vp, Vs, H, rayP, i + 1, 2)
        T[:, :, i] = np.column_stack([t1, t2, t3])
        for j in range(3):
            if amp[i, j] == 0:
                continue
            tx = tx + amp[i, j] * np.exp(-(((t - T[:, j, i][:, None]) / sigma) ** 2))
    return tx, T


def _band_noise(sig, snr, b, a, rng):
    """Gaussian noise at rms ``rms(sig) / snr``, band-passed and rescaled.

    The noise is drawn, filtered zero-phase, then rescaled so its norm equals
    the unfiltered norm; the filter therefore sets the band, not the level.
    """
    n0 = rng.standard_normal(sig.size) * np.sqrt(np.mean(sig**2)) / snr
    padlen = 3 * (max(len(a), len(b)) - 1)
    n = filtfilt(b, a, n0, padlen=padlen)
    return n * (np.linalg.norm(n0) / np.linalg.norm(n))


def gji_noise(tx, dt: float, n_bad: int, bs2n: float, s2n: float, band=(0.02, 0.3), rng=None):
    """Add band-limited noise following the GJI 2023 noise model.

    Every trace gets Gaussian noise with rms ``rms(trace) / s2n``, band-passed
    over ``band`` with a zero-phase second-order Butterworth filter and rescaled
    to the unfiltered noise norm. Then ``n_bad`` traces, drawn at random with
    replacement as MATLAB ``randi`` does, receive a second addition at ``bs2n``.
    In the GJI equation ``(eta1, eta2, n_r) = (s2n, bs2n, n_bad / np)``.

    MATLAB's ``randn``/``randi`` stream is not reproducible in Python, so the
    test is a property test, not a numeric match against a golden (see the
    golden manifest).

    Parameters
    ----------
    tx : ndarray, shape (np, nt)
        Clean receiver functions.
    dt : float
        Sample interval, s.
    n_bad : int
        Number of traces that get the extra noise.
    bs2n, s2n : float
        Signal-to-noise ratios for the extra and the first noise.
    band : (float, float), optional
        Pass band in Hz; default ``(0.02, 0.3)`` is the GJI value.
    rng : numpy Generator or RandomState, optional
        Random source. Required for reproducible output; a fresh
        ``default_rng`` is used when omitted.

    Returns
    -------
    ndarray, shape (np, nt)
        The noisy traces.
    """
    tx = np.array(tx, dtype=float, copy=True)
    if tx.ndim != 2:
        raise ValueError("tx must be two-dimensional (np, nt)")
    if rng is None:
        rng = np.random.default_rng()

    fs = 1.0 / dt
    b, a = butter(2, np.asarray(band, dtype=float) / (fs / 2.0), btype="bandpass")

    np_ = tx.shape[0]
    if hasattr(rng, "integers"):
        bad = rng.integers(1, np_ + 1, n_bad)
    else:
        bad = rng.randint(1, np_ + 1, n_bad)

    x0 = tx.copy()
    for i in range(np_):
        tx[i] = tx[i] + _band_noise(x0[i], s2n, b, a, rng)
    for k in np.atleast_1d(bad) - 1:
        tx[k] = tx[k] + _band_noise(tx[k], bs2n, b, a, rng)
    return tx
