"""Multitaper P-to-s receiver-function deconvolution.

Python port of the lab's ``MTCRF`` family, written from the MATLAB reference
(``MTCRF.m``, ``MTCRF_se.m``, ``MTCRF_ET.m``, ``MTCRF_ET_se.m`` and the two
damped copies ``MTCRF_ET_damped.m`` / ``MTCRF_ET_se_damped.m``), the shared
``costaper.m`` and ``stackwithovlpRFs.m`` kernels, and the Slepian tapers of
``sleptap.m``. The tapers are written from ``scipy.signal.windows.dpss`` and
the Percival & Walden (1993) definition, not translated from jLab.

Methods
-------
``mtc``
    Standard moving-window multitaper correlation (Park & Levin 2000), the
    whole trace tapered with ``P=2.5``, ``K=2``. This is the published
    ``MTCRF.m`` script: single-trace spectra, distance-bin stack, cosine
    low-pass and inverse FFT.
``mtc_p4_k3``
    ``mtc`` with wider tapers, ``P=4`` and ``K=3``, as in a later lab copy of
    ``MTCRF.m``. Same arithmetic as ``mtc`` with a different spectral estimate.
    No published figure we have checked used it.
``etmt``
    Extended-time multitaper correlation (Helffrich 2006): the tapers slide
    over the trace in overlapping windows and the spectra are summed over
    windows. Taper window, overlap, ``P``, ``K`` and the cosine corner are
    arguments.
``etmt_damped``
    ``etmt`` with the noise power added to the denominator. ``nscale`` scales
    the noise power; the default ``None`` uses the length ratio (nonzero signal
    samples over nonzero noise samples, at least 1) per event.
``mtc_damped``
    The standard method with the damping of the lab's original C++ code
    (RFMigHarmonic, ``MTCDriver.cpp``): noise power summed over tapers, times
    the length ratio, added to the signal power. It does not depend on the
    units of the data. Use this one for new work; ``mtc`` reproduces
    published runs.
``mtc_se``, ``mtc_se_damped``, ``etmt_se``, ``etmt_se_damped``
    The single-event cores. They return the complex frequency-domain receiver
    functions ``HR`` and ``HT`` before any stacking or cosine taper, exactly
    as ``MTCRF_se`` and ``MTCRF_ET_se`` do.

Known faults, reproduced as they ran
------------------------------------
``mtc`` / ``mtc_p4_k3``
    The denominator is ``SZZ + So`` where ``SZZ`` is a power (a sum of
    ``|YZ|**2``) but ``So`` is the complex noise spectrum of the **last**
    taper, an amplitude. The receiver function therefore depends on the units
    of the input: scaling all traces by a constant changes the result. For
    data in counts (rms of thousands) the damping is close to zero; for data
    in m/s it dominates. :func:`deconvolve` warns when the vertical rms is
    below 1.0, the regime where this fault matters. The clean fix is the
    damped extended-time method, not a change to this one.
``etmt`` / ``etmt_se``
    The core accumulates ``So`` over windows and tapers and then resets it to
    zero before forming the denominator, so the published extended-time P-to-s
    method has **no** noise term. This is reference behaviour, not a bug to
    fix silently; :func:`deconvolve` reproduces it and ``etmt_damped`` is the
    damped alternative.
:func:`stack_overlapping_bins`
    Each bin is selected around ``binedge[i+1]`` but labelled ``binedge[i]``,
    so the label is the previous bin centre. Reproduced because every saved
    product was made this way.

Conventions
-----------
Arrays are MATLAB-oriented: ``r``, ``t``, ``z`` and ``n`` are ``(nt, nwaves)``;
a single event may be passed as ``(nt,)``. ``time`` is
``((0:nt-1) - floor(nt/2)) * dt``. Frequencies follow the MATLAB FFT order
``f = df * [0, ..., nt/2, -nt/2+1, ..., -1]`` with ``df = (1/(2 dt)) / (nt/2)``.
The number of samples must be even, as in the reference.

The extended-time windows start **one hop into the trace**: window ``j``
(1-based) starts at sample ``round(j * ntaper / ofac) - 1`` (0-based), with
``ofac = 1/(1-overlap)``, so the first window does not start at sample 0. This
is the reference loop, reproduced as it ran.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal.windows import dpss

__all__ = [
    "DeconResult",
    "cosine_lowpass",
    "deconvolve",
    "slepian_tapers",
    "stack_overlapping_bins",
]

_METHODS = (
    "mtc",
    "mtc_p4_k3",
    "etmt",
    "etmt_damped",
    "mtc_se",
    "etmt_se",
    "etmt_se_damped",
    "mtc_damped",
    "mtc_se_damped",
)
_STANDARD = ("mtc", "mtc_p4_k3", "mtc_se", "mtc_damped", "mtc_se_damped")
_EXTENDED = ("etmt", "etmt_damped", "etmt_se", "etmt_se_damped")
_DRIVERS = ("mtc", "mtc_p4_k3", "mtc_damped", "etmt", "etmt_damped")
_DAMPED = ("etmt_damped", "etmt_se_damped", "mtc_damped", "mtc_se_damped")

#: Slepian tapers above this length are interpolated from the 512-sample set.
_NMAX = 512

#: Vertical rms below which the standard ``mtc`` damping is not negligible.
_SMALL_RMS = 1.0


@dataclass(frozen=True)
class DeconResult:
    """Output of :func:`deconvolve`.

    Attributes
    ----------
    time : ndarray, shape (nt,)
        Time axis in seconds, ``((0:nt-1) - floor(nt/2)) * dt``.
    rad_rf, trans_rf : ndarray
        Radial and transverse receiver functions. For a stacked method they are
        time-domain ``(nt, nbins)``; for a single-event core they are complex
        frequency-domain ``(nt, nwaves)``.
    var_r, var_t : ndarray, shape (nt, nwaves)
        Single-trace variances, ``(1 - C**2) / ((K-1) C**2) * |H|**2``.
    bin : ndarray, shape (nbins, 2) or None
        Distance and ray-parameter centre of each stack bin, ``(deg, s/km)``.
        The lab ``_allComp`` header ``slow`` and the ``bin`` column of the
        saved ``_RF.mat`` products are both s/km, and the MATLAB script passes
        ``header.slow`` straight in as ``rayp``.
    domain : str
        ``"time"`` for a stacked result, ``"frequency"`` for a single-event core.
    nratio : ndarray, shape (nwaves,) or None
        Median ``S0 / SZZ`` over 0.1-1.5 Hz for ``etmt_damped``.
    s0, szz : ndarray or None
        The noise and signal power sums for the damped single-event core.
    nwin, ntaper : int or None
        Number of moving windows and taper length in samples for the extended
        time core.
    """

    time: np.ndarray
    rad_rf: np.ndarray
    trans_rf: np.ndarray
    var_r: np.ndarray
    var_t: np.ndarray
    bin: np.ndarray | None = None
    domain: str = "time"
    nratio: np.ndarray | None = None
    s0: np.ndarray | None = None
    szz: np.ndarray | None = None
    nwin: int | None = None
    ntaper: int | None = None


def _matlab_round(x: float) -> int:
    """MATLAB ``round``: half away from zero (inputs here are non-negative)."""
    return int(np.floor(float(x) + 0.5))


def _as_traces(a, name: str) -> np.ndarray:
    """Return ``a`` as a 2-D ``(nt, nwaves)`` float array."""
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D (nt, nwaves), got shape {a.shape}")
    return a


def _check_even(n: int) -> None:
    if n % 2:
        raise ValueError(
            f"the reference frequency grid assumes an even number of samples, got nt={n}"
        )


def slepian_tapers(m: int, nw: float = 2.5, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Discrete prolate spheroidal (Slepian) tapers, unit energy.

    Parameters
    ----------
    m : int
        Taper length in samples.
    nw : float, optional
        Time-bandwidth product ``P`` (``2.5`` in the published runs).
    k : int, optional
        Number of tapers (``2`` in the published runs).

    Returns
    -------
    psi : ndarray, shape (m, k)
        Tapers, each column of unit energy and with a positive sample at the
        reference index ``m//2 - 1``.
    lam : ndarray, shape (k,)
        Concentration eigenvalues.

    Notes
    -----
    For ``m <= 512`` the tapers solve the tridiagonal eigenproblem directly
    (Percival & Walden 1993). Above 512 the reference computes the 512-sample
    tapers once, cubic-spline interpolates each to length ``m`` and
    renormalises; that branch is reproduced here, including the sign
    convention (the middle sample of the 512-sample taper is made positive
    **before** interpolation, as in ``sleptap.m``).
    """
    m = int(m)
    k = int(k)
    if m < 1:
        raise ValueError(f"m must be positive, got {m}")
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")

    if m <= _NMAX:
        v, lam = dpss(m, nw, k, sym=True, norm=2, return_ratios=True)
        psi = np.ascontiguousarray(np.asarray(v, dtype=float).T)
        for j in range(psi.shape[1]):
            if psi[m // 2 - 1, j] < 0:
                psi[:, j] = -psi[:, j]
        return psi, np.asarray(lam, dtype=float).ravel()

    base, lam = dpss(_NMAX, nw, k, sym=True, norm=2, return_ratios=True)
    base = np.ascontiguousarray(np.asarray(base, dtype=float).T)
    for j in range(base.shape[1]):
        if base[_NMAX // 2 - 1, j] < 0:
            base[:, j] = -base[:, j]
    x = np.arange(_NMAX, dtype=float) / (_NMAX - 1.0)
    xnew = np.arange(m, dtype=float) / (m - 1.0)
    psi = np.empty((m, k), dtype=float)
    for j in range(k):
        psi[:, j] = CubicSpline(x, base[:, j])(xnew)
        psi[:, j] /= np.sqrt(np.sum(psi[:, j] ** 2))
    return psi, np.asarray(lam, dtype=float).ravel()


def _frequency_grid(n: int, dt: float) -> np.ndarray:
    """MATLAB FFT-order frequency axis, ``df = (1/(2 dt)) / (n/2)``."""
    _check_even(n)
    df = (1.0 / (2.0 * dt)) / (n / 2.0)
    half = n // 2
    return df * np.concatenate([np.arange(0, half + 1), np.arange(-half + 1, 0)])


def cosine_lowpass(data, fcut: float, dt: float):
    """Cosine-squared low-pass filter applied in the frequency domain.

    The filter is 1 at DC, ``cos(pi f / (2 fcut))**2`` up to
    ``round(fcut/df)`` and zero above, mirrored for negative frequencies in
    MATLAB FFT order. This is ``costaper.m``.

    Parameters
    ----------
    data : array_like
        Frequency-domain data, shape ``(n,)`` or ``(n, ...)``, in FFT order.
    fcut : float
        Corner frequency, Hz.
    dt : float
        Sample interval, s.

    Returns
    -------
    out : ndarray
        ``data * filter``, same shape as ``data``.
    filt : ndarray, shape (n,)
        The filter itself.
    """
    data = np.asarray(data)
    n = data.shape[0]
    if fcut <= 0:
        raise ValueError(f"fcut must be positive, got {fcut}")
    _check_even(n)
    df = (1.0 / (2.0 * dt)) / (n / 2.0)
    f = _frequency_grid(n, dt)
    fwin = min(_matlab_round(fcut / df), n)
    full = np.cos(np.pi * f / (2.0 * fcut)) ** 2
    filt = np.zeros(n, dtype=float)
    filt[:fwin] = full[:fwin]
    filt[n - fwin :] = full[:fwin][::-1]
    if data.ndim == 1:
        return data * filt, filt
    return data * filt.reshape((n,) + (1,) * (data.ndim - 1)), filt


def _interp1_linear(x, y, xi) -> np.ndarray:
    """MATLAB ``interp1(x, y, xi, 'linear', 'extrap')`` for sorted ``x``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xi = np.asarray(xi, dtype=float)
    if x.size == 1:
        return np.full(xi.shape, y[0])
    yi = np.interp(xi, x, y)
    left = xi < x[0]
    right = xi > x[-1]
    if np.any(left):
        slope = (y[1] - y[0]) / (x[1] - x[0])
        yi[left] = y[0] + slope * (xi[left] - x[0])
    if np.any(right):
        slope = (y[-1] - y[-2]) / (x[-1] - x[-2])
        yi[right] = y[-1] + slope * (xi[right] - x[-1])
    return yi


def _bin_centres(binedge, dist, rayp) -> np.ndarray:
    """``binvals = [binedge(1:nbins); interp1(dist, rayp, binedge(1:nbins))]'``."""
    binedge = np.asarray(binedge, dtype=float).ravel()
    xbin = binedge[:-1]
    xu, iu = np.unique(np.asarray(dist, dtype=float).ravel(), return_index=True)
    yu = np.asarray(rayp, dtype=float).ravel()[iu]
    return np.column_stack([xbin, _interp1_linear(xu, yu, xbin)])


def _nansum(a: np.ndarray, axis: int) -> np.ndarray:
    """``nansum`` over ``axis``: NaN entries (real or complex) count as zero."""
    mask = ~np.isnan(a)
    return np.sum(np.where(mask, a, 0), axis=axis)


def stack_overlapping_bins(r_rf, t_rf, var_r, var_t, binedge, deltabin, distvals):
    """Coherence-weighted stack of single-trace RFs into overlapping distance bins.

    This is ``stackwithovlpRFs.m``. Each bin ``i`` (0-based) selects the traces
    within ``binedge[i+1] +/- deltabin/2`` and labels the result with
    ``binedge[i]``, so the label is the **previous** bin centre; the off-by-one
    is reference behaviour and is reproduced.

    Parameters
    ----------
    r_rf, t_rf : ndarray, shape (nt, nwaves)
        Complex frequency-domain single-trace RFs.
    var_r, var_t : ndarray, shape (nt, nwaves)
        Single-trace variances; the weights are ``1 / var``.
    binedge : array_like
        Bin edges, degrees; ``nbins = len(binedge) - 1``.
    deltabin : float
        Full width of the selection window, degrees.
    distvals : ndarray, shape (nwaves,)
        Epicentral distance of each trace, degrees.

    Returns
    -------
    out_rad, out_trans : ndarray, shape (nt, nbins)
        Stacked complex frequency-domain RFs.
    """
    r_rf = np.asarray(r_rf)
    t_rf = np.asarray(t_rf)
    var_r = np.asarray(var_r, dtype=float)
    var_t = np.asarray(var_t, dtype=float)
    binedge = np.asarray(binedge, dtype=float).ravel()
    distvals = np.asarray(distvals, dtype=float).ravel()
    n, nwaves = r_rf.shape
    if var_r.shape != (n, nwaves) or var_t.shape != (n, nwaves) or t_rf.shape != (n, nwaves):
        raise ValueError("r_rf, t_rf, var_r and var_t must all have shape (nt, nwaves)")
    if distvals.size != nwaves:
        raise ValueError(f"distvals has {distvals.size} values but there are {nwaves} traces")
    if binedge.size < 2:
        raise ValueError("binedge needs at least two values")

    nbins = binedge.size - 1
    half = 0.5 * float(deltabin)
    out_rad = np.zeros((n, nbins), dtype=complex)
    out_trans = np.zeros((n, nbins), dtype=complex)
    with np.errstate(invalid="ignore", divide="ignore"):
        for ib in range(nbins):
            centre = binedge[ib + 1]
            sel = (distvals >= centre - half) & (distvals <= centre + half)
            if not np.any(sel):
                out_rad[:, ib] = np.nan
                out_trans[:, ib] = np.nan
                continue
            w_r = 1.0 / var_r[:, sel]
            out_rad[:, ib] = _nansum(r_rf[:, sel] * w_r, axis=1) / _nansum(w_r, axis=1)
            w_t = 1.0 / var_t[:, sel]
            out_trans[:, ib] = _nansum(t_rf[:, sel] * w_t, axis=1) / _nansum(w_t, axis=1)
    return out_rad, out_trans


def _multitaper_spectra(data: np.ndarray, tapers: np.ndarray, starts) -> np.ndarray:
    """Sum the tapered-window FFTs over windows for every taper and event.

    Parameters
    ----------
    data : ndarray, shape (nt, nwaves)
        Real traces.
    tapers : ndarray, shape (ntaper, k)
        Slepian tapers.
    starts : sequence of int
        0-based start index of each window. The window occupies
        ``starts[j] : starts[j] + ntaper``. For the standard method there is
        one window at 0.

    Returns
    -------
    ndarray, shape (nt, nwaves, k)
        ``Y[:, wave, k] = sum_j fft(data[:, wave] * w_jk)``.
    """
    n, nwaves = data.shape
    ntaper, k = tapers.shape
    out = np.zeros((n, nwaves, k), dtype=complex)
    buf = np.zeros((n, nwaves), dtype=float)
    for j in starts:
        j = int(j)
        if j < 0 or j + ntaper > n:
            raise ValueError(f"window start {j} with length {ntaper} does not fit in {n} samples")
        for kk in range(k):
            buf[:] = 0.0
            buf[j : j + ntaper] = data[j : j + ntaper] * tapers[:, kk][:, None]
            out[:, :, kk] += np.fft.fft(buf, axis=0)
    return out


def _cross_spectra(yz, yr, yt):
    """Multitaper cross-spectra summed over tapers (MATLAB order)."""
    szr = np.sum(np.conj(yz) * yr, axis=2)
    szt = np.sum(np.conj(yz) * yt, axis=2)
    szz = np.sum(np.conj(yz) * yz, axis=2).real
    srr = np.sum(np.conj(yr) * yr, axis=2).real
    stt = np.sum(np.conj(yt) * yt, axis=2).real
    return szr, szt, szz, srr, stt


def _rf_from_spectra(szr, szt, szz, srr, stt, k: int, noise):
    """Form ``H = SZR / (SZZ + noise)`` and the coherence variances."""
    den = szz + noise
    with np.errstate(invalid="ignore", divide="ignore"):
        hr = szr / den
        ht = szt / den
        cr = np.abs(szr) / (np.sqrt(szz) * np.sqrt(srr))
        ct = np.abs(szt) / (np.sqrt(szz) * np.sqrt(stt))
        var_r = ((1.0 - cr**2) / ((k - 1) * cr**2)) * np.abs(hr) ** 2
        var_t = ((1.0 - ct**2) / ((k - 1) * ct**2)) * np.abs(ht) ** 2
    return hr, ht, var_r, var_t


def _extended_windows(n: int, ntaper: int, overlap: float) -> tuple[list[int], int]:
    """Moving-window starts for the extended-time core.

    ``js = round(j * ntaper / ofac)`` (1-based), ``je = js + ntaper``; the loop
    stops at the first window that runs past the trace. Returns the 0-based
    starts and the reference loop count ``Nwin``.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    ofac = 1.0 / (1.0 - overlap)
    nwin = _matlab_round(ofac * n / ntaper)
    starts = []
    for j in range(1, nwin + 1):
        js = _matlab_round(j * ntaper / ofac)
        je = js + ntaper
        if je > n:
            break
        starts.append(js - 1)
    return starts, nwin


def _resolve_params(method: str, p, k):
    if p is None:
        p = 4.0 if method == "mtc_p4_k3" else 2.5
    if k is None:
        k = 3 if method == "mtc_p4_k3" else 2
    return float(p), int(k)


def _noise_ratio(z: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Per-event length ratio ``max(1, nonzero(signal) / nonzero(noise))``.

    A noise window shorter than the signal window underestimates the noise
    power, so the power is raised by the length ratio. A longer noise window
    is left unscaled. This is the rule of the lab's original C++ multitaper
    code (RFMigHarmonic, ``MTCDriver.cpp``, ``boostNoise``), with the ratio
    kept as a real number; the C++ divides two integers and drops the fraction.

    A zero noise trace gives a zero noise power whatever the scale, so its
    ratio is set to 1; this keeps the water level at zero instead of a NaN.
    """
    nz = np.count_nonzero(z, axis=0).astype(float)
    nn = np.count_nonzero(n, axis=0).astype(float)
    ratio = np.ones_like(nz)
    good = nn > 0
    ratio[good] = np.maximum(1.0, nz[good] / nn[good])
    return ratio


def _single_event(
    r,
    t,
    z,
    n,
    dt: float,
    method: str,
    p: float,
    k: int,
    window,
    overlap: float,
    nscale,
):
    """Run one deconvolution core over all events; return the raw spectra."""
    n_samples = r.shape[0]
    _check_even(n_samples)

    if method in _STANDARD:
        tapers, _ = slepian_tapers(n_samples, p, k)
        starts = [0]
        ntaper = n_samples
        nwin = 1
    else:
        if window is None:
            raise ValueError(f"method {method!r} needs a taper window length in seconds")
        ntaper = _matlab_round(window / dt)
        if ntaper < 2:
            raise ValueError(f"taper window {window} s is shorter than two samples at dt={dt}")
        tapers, _ = slepian_tapers(ntaper, p, k)
        starts, nwin = _extended_windows(n_samples, ntaper, overlap)

    yz = _multitaper_spectra(z, tapers, starts)
    yr = _multitaper_spectra(r, tapers, starts)
    yt = _multitaper_spectra(t, tapers, starts)

    s0 = None
    if method in _DAMPED:
        if n is None:
            raise ValueError(f"method {method!r} needs the noise trace n")
        yn = _multitaper_spectra(n, tapers, starts)
        power = np.sum(np.conj(yn) * yn, axis=2).real
        if nscale is None:
            nscale_use = _noise_ratio(z, n)
        else:
            nscale_use = np.asarray(nscale, dtype=float)
        s0 = nscale_use * power
        noise = s0
    elif method in ("mtc", "mtc_p4_k3", "mtc_se"):
        if n is None:
            noise = 0.0
        else:
            yn = _multitaper_spectra(n, tapers, starts)
            noise = yn[:, :, -1]
    else:
        noise = 0.0

    szr, szt, szz, srr, stt = _cross_spectra(yz, yr, yt)
    hr, ht, var_r, var_t = _rf_from_spectra(szr, szt, szz, srr, stt, k, noise)
    return hr, ht, var_r, var_t, szz, s0, nwin, ntaper


def deconvolve(
    r,
    t,
    z,
    n=None,
    dt: float | None = None,
    distance=None,
    slowness=None,
    *,
    method: str = "mtc",
    fcut: float = 1.5,
    p=None,
    k=None,
    window=None,
    overlap: float = 0.75,
    binedge=None,
    deltabin=None,
    dist=None,
    rayp=None,
    nscale=None,
) -> DeconResult:
    """Deconvolve a Ps receiver function, one method per call.

    Parameters
    ----------
    r, t, z : array_like, shape (nt, nwaves) or (nt,)
        Radial, transverse and vertical traces. ``z`` is the parent P. The
        layout is ``samples x events``, the layout of :class:`crisprf.Gather`.
    n : array_like, optional
        Pre-event noise trace. Used by ``mtc`` / ``mtc_p4_k3`` / ``mtc_se`` for
        the reference damping (if omitted, the noise term is zero) and required
        by the damped methods; ignored by ``etmt``.
    dt : float
        Sample interval, s. It may also be passed positionally after ``n``, so
        ``deconvolve(*gather.decon_inputs())`` works: ``decon_inputs`` returns
        ``(R, T, Z, N, dt, distance, slowness)`` in that order.
    method : str
        One of ``"mtc"``, ``"mtc_p4_k3"``, ``"mtc_damped"``, ``"etmt"``,
        ``"etmt_damped"``, ``"mtc_se"``, ``"mtc_se_damped"``, ``"etmt_se"``,
        ``"etmt_se_damped"``.
    fcut : float, optional
        Cosine low-pass corner, Hz, applied to the stacked RFs by the stacking
        methods. Ignored by the single-event cores, which return the raw
        complex spectrum.
    p, k : optional
        Time-bandwidth product and taper count. Defaults follow the reference:
        ``mtc``/``etmt`` 2.5 and 2, ``mtc_p4_k3`` 4 and 3.
    window : float, optional
        Extended-time taper window in seconds. Required by every ``etmt*``
        method.
    overlap : float, optional
        Extended-time window overlap fraction (default 0.75).
    binedge : array_like, optional
        Bin edges in degrees for the stacked methods. The number of bins is
        ``len(binedge) - 1`` and the selection centres are ``binedge[1:]``.
    deltabin : float, optional
        Full stacking-window width in degrees.
    dist : array_like, optional
        Epicentral distance per trace, degrees.
    rayp : array_like, optional
        Ray parameter per trace in **s/km**, used only for the ``bin`` output.
        This is the unit of the lab ``_allComp`` header ``slow`` (verified:
        CN.GGN ``slow`` is 0.050-0.065 and the saved ``_RF.mat`` ``bin`` second
        column carries the same values), and the MATLAB script passes
        ``header.slow`` unchanged. It is not s/deg.
    nscale : float, array_like or None, optional
        Noise-power scale for the damped methods. ``None`` (default) uses the
        length ratio ``max(1, nonzero(signal) / nonzero(noise))`` per event, as
        in the lab's original C++ multitaper code. Pass ``1.0`` for no scaling,
        the default of the MATLAB ``MTCRF_ET_damped``.

    Returns
    -------
    DeconResult
        See :class:`DeconResult`.

    Raises
    ------
    ValueError
        For an unknown method, mismatched shapes, an odd number of samples, a
        missing window or binning argument, or a missing noise trace.

    Warns
    -----
    RuntimeWarning
        ``mtc`` and ``mtc_p4_k3`` warn when the vertical rms is below 1.0, the
        regime where the unit-dependent damping of the standard core matters.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if dt is None:
        raise ValueError("dt is required")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if dist is None:
        dist = distance
    if rayp is None:
        rayp = slowness
    r = _as_traces(r, "r")
    t = _as_traces(t, "t")
    z = _as_traces(z, "z")
    if not (r.shape == t.shape == z.shape):
        raise ValueError(f"r {r.shape}, t {t.shape} and z {z.shape} must have the same shape")
    if n is not None:
        n = _as_traces(n, "n")
        if n.shape != z.shape:
            raise ValueError(f"n {n.shape} must have the same shape as z {z.shape}")

    p_use, k_use = _resolve_params(method, p, k)

    if method in ("mtc", "mtc_p4_k3", "mtc_se"):
        rms = float(np.sqrt(np.mean(z**2)))
        if rms < _SMALL_RMS:
            warnings.warn(
                "the standard mtc core adds a noise amplitude to a signal power, so its "
                f"damping depends on data units; vertical rms is {rms:.3g} (< {_SMALL_RMS}). "
                "Use method='etmt_damped' for physical units.",
                RuntimeWarning,
                stacklevel=2,
            )

    hr, ht, var_r, var_t, szz, s0, nwin, ntaper = _single_event(
        r, t, z, n, dt, method, p_use, k_use, window, overlap, nscale
    )
    n_samples = r.shape[0]
    time = ((np.arange(n_samples) - n_samples // 2) * dt).astype(float)

    if method not in _DRIVERS:
        return DeconResult(
            time=time,
            rad_rf=hr,
            trans_rf=ht,
            var_r=var_r,
            var_t=var_t,
            domain="frequency",
            s0=s0,
            szz=szz if s0 is not None else None,
            nwin=nwin,
            ntaper=ntaper,
        )

    if binedge is None or deltabin is None or dist is None:
        raise ValueError(f"method {method!r} needs binedge, deltabin and dist for stacking")
    if rayp is None:
        rayp = np.zeros_like(np.asarray(dist, dtype=float).ravel())

    stacked_r, stacked_t = stack_overlapping_bins(
        hr, ht, var_r, var_t, binedge, deltabin, dist
    )
    binvals = _bin_centres(binedge, dist, rayp)

    fmax = 1.0 / (2.0 * dt)
    scale = 2.0 * fmax / fcut
    rad = np.zeros_like(stacked_r, dtype=float)
    trans = np.zeros_like(stacked_t, dtype=float)
    for ib in range(stacked_r.shape[1]):
        filt_r, _ = cosine_lowpass(stacked_r[:, ib], fcut, dt)
        filt_t, _ = cosine_lowpass(stacked_t[:, ib], fcut, dt)
        rad[:, ib] = scale * np.fft.fftshift(np.real(np.fft.ifft(filt_r)))
        trans[:, ib] = scale * np.fft.fftshift(np.real(np.fft.ifft(filt_t)))

    nratio = None
    if method in _DAMPED and s0 is not None:
        f = _frequency_grid(n_samples, dt)
        band = (f >= 0.1) & (f <= 1.5)
        with np.errstate(invalid="ignore", divide="ignore"):
            nratio = np.median((s0[band] / szz[band]), axis=0)

    return DeconResult(
        time=time,
        rad_rf=rad,
        trans_rf=trans,
        var_r=var_r,
        var_t=var_t,
        bin=binvals,
        domain="time",
        nratio=nratio,
        nwin=nwin,
        ntaper=ntaper,
    )
