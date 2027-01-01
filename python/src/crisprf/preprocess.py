"""Waveform preprocessing: detrend, resample, filter, window and rotate.

Python port of the MATLAB preprocessing chain (``sac2matv3``, ``dataresample``,
``shftwndo``, ``rotateWaveforms``, ``psvrotate``, ``lqtrotate``). Every output
uses one layout, ``samples x events``: row ``j`` is sample ``j`` on the common
time axis ``Gather.time``, column ``k`` is event ``k``. This is the layout the
deconvolution takes (``crisprf.decon``) and the one ``shift_window`` and the
rotations already use.

The lab ``_allComp.mat`` files store ``events x samples`` (verified: the CN.GGN
gather is ``53 x 8192``). :func:`read_allcomp` and :func:`write_allcomp`
transpose at the file boundary so the files round-trip unchanged while the
public API stays ``samples x events``.

Conventions (from the MATLAB reference):

- Distances are epicentral degrees, slowness is s/km (``SAC USER0`` divided by
  the Earth radius in km per radian, 6371.0), back azimuth is degrees clockwise
  from north.
- ``Gather.time`` is the time axis of the saved window, starting at zero at the
  first kept sample. It is **not** the time after the event origin: in the
  reference processing the first sample is ``Ptime - include_noise`` seconds after the cut
  start, which is ``beforeP`` seconds before the P arrival (see
  :func:`shift_window`).
- A positive radial (``R``) amplitude is motion **away from** the source, that
  is along the back azimuth plus 180 degrees (the ``rotateWaveforms`` rotation
  angle). A positive transverse (``T``) amplitude is 90 degrees clockwise from
  it. A positive ``P`` in the P-SV rotation is motion in the incident P
  direction (Rondenay 2009, Eq. 3).

Everything is written from the published equations and the MATLAB reference
behaviour; no third-party restricted source was opened.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, ellip, ellipord, sosfiltfilt, zpk2sos
from scipy.signal import detrend as _scipy_detrend

__all__ = [
    "Gather",
    "detrend_traces",
    "resample",
    "resample_trace",
    "highpass",
    "snr",
    "shift_window",
    "rotate_zne_to_zrt",
    "rotate_psv",
    "rotate_lqt",
    "select",
    "read_allcomp",
    "write_allcomp",
    "read_sac",
    "gather_from_stream",
]

# MATLAB ``round`` rounds halves away from zero; numpy rounds halves to even.
def _matlab_round(x: float) -> int:
    return int(np.floor(float(x) + 0.5)) if x >= 0 else -int(np.floor(-float(x) + 0.5))


def _padpow2(x: np.ndarray, nmin: int = 1) -> np.ndarray:
    """Zero pad to the smallest power of two at least ``max(len(x), nmin)``."""
    n = int(np.size(x))
    nout = 1 << int(np.ceil(np.log2(max(n, int(nmin)))))
    out = np.zeros(nout, dtype=float)
    out[:n] = np.asarray(x, dtype=float).ravel()
    return out


@dataclass
class Gather:
    """One station's preprocessed three-component gather.

    Attributes
    ----------
    R, T, Z, N : ndarray, shape ``(nsamples, nevents)``
        Radial, transverse, vertical and noise traces, ``samples x events``.
        ``N`` holds the noise window taken from ``Z`` before the P arrival; it
        is padded to the same length as the signal arrays.
    dt : float
        Sample interval, s.
    distance : ndarray, shape ``(nevents,)``
        Epicentral distance, degrees.
    slowness : ndarray, shape ``(nevents,)``
        Horizontal slowness of the P arrival, s/km (the lab header ``slow``;
        the deconvolution takes the same unit).
    back_azimuth : ndarray, shape ``(nevents,)``
        Event back azimuth, degrees clockwise from north.
    time : ndarray, shape ``(nsamples,)``
        Time axis of the window, s, starting at zero.
    snr : ndarray or None
        Per-event signal-to-noise ratio when one is known.
    ptime : float
        Time in seconds from the cut start to the P arrival (``beforeP``).
    extra : dict
        Extra rotated components (``L``, ``Q``, ``P``, ``S``, ``H``), each
        ``(nsamples, nevents)``.
    """

    R: np.ndarray
    T: np.ndarray
    Z: np.ndarray
    N: np.ndarray
    dt: float
    distance: np.ndarray
    slowness: np.ndarray
    back_azimuth: np.ndarray
    time: np.ndarray
    snr: np.ndarray | None = None
    ptime: float = 120.0
    extra: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.R = np.asarray(self.R, dtype=float)
        self.T = np.asarray(self.T, dtype=float)
        self.Z = np.asarray(self.Z, dtype=float)
        self.N = np.asarray(self.N, dtype=float)
        n = self.R.shape[1]
        self.distance = np.asarray(self.distance, dtype=float).ravel()
        self.slowness = np.asarray(self.slowness, dtype=float).ravel()
        self.back_azimuth = np.asarray(self.back_azimuth, dtype=float).ravel()
        self.time = np.asarray(self.time, dtype=float).ravel()
        if self.R.ndim != 2:
            raise ValueError("R must be 2-D (samples x events)")
        for name in ("T", "Z", "N"):
            if getattr(self, name).shape != self.R.shape:
                raise ValueError(f"{name} shape {getattr(self, name).shape} != R {self.R.shape}")
        for name in ("distance", "slowness", "back_azimuth"):
            if getattr(self, name).size != n:
                raise ValueError(f"{name} has {getattr(self, name).size} values for {n} events")
        if self.time.size != self.R.shape[0]:
            raise ValueError("time axis length does not match samples")
        if self.snr is not None:
            self.snr = np.asarray(self.snr, dtype=float).ravel()

    @property
    def nevents(self) -> int:
        return int(self.R.shape[1])

    @property
    def nsamples(self) -> int:
        return int(self.R.shape[0])

    def decon_inputs(self):
        """Return ``(R, T, Z, N, dt, distance, slowness)`` for the deconvolution.

        The arrays are already ``(nt, nwaves)``, the layout
        :func:`crisprf.decon.deconvolve` takes.
        """
        return (self.R, self.T, self.Z, self.N, self.dt, self.distance, self.slowness)


# ---------------------------------------------------------------------------
# Detrend and resample
# ---------------------------------------------------------------------------
def detrend_traces(x: np.ndarray) -> np.ndarray:
    """Remove a best-fit line, then the mean, along the sample axis.

    Mirrors ``sac2matv3``: ``detrend`` (linear) then ``x - mean(x)``. A 1-D
    trace is detrended as a whole; a 2-D array is ``(samples, events)`` and each
    column (event) is detrended independently.
    """
    x = np.asarray(x, dtype=float)
    y = _scipy_detrend(x, axis=0, type="linear")
    return y - y.mean(axis=0, keepdims=True)


def _spline_resample(told: np.ndarray, yold: np.ndarray, tnew: np.ndarray) -> np.ndarray:
    """Cubic-spline resample with zeros outside the input support.

    Matches ``crisprf_resample.m`` (``interp1(..., 'spline')``), the copy the
    in-tree ``dataresample.m`` calls.
    """
    told = np.asarray(told, dtype=float)
    yold = np.asarray(yold, dtype=float)
    tnew = np.asarray(tnew, dtype=float)
    out = np.zeros(tnew.shape, dtype=float)
    inside = (tnew >= told[0]) & (tnew <= told[-1])
    if inside.any():
        cs = CubicSpline(told, yold, bc_type="not-a-knot", extrapolate=False)
        out[inside] = cs(tnew[inside])
    return out


def _bandlimited_resample(
    told: np.ndarray, yold: np.ndarray, tnew: np.ndarray, half_width: int = 4, sigma: float = 2.0
) -> np.ndarray:
    """Windowed-sinc (band-limited) resample.

    Eight input samples around each output time, a sinc kernel times a Gaussian
    window of width ``sigma`` samples, normalised to unit sum. This is the
    standard band-limited interpolator that the run's ``interpbl`` implements
    (a windowed sinc with 8 points and a Gaussian window). It matches a MATLAB
    ``interpbl`` golden to 0.3 percent rms, not to machine precision, because
    the reference's exact taper is not published.
    """
    told = np.asarray(told, dtype=float)
    yold = np.asarray(yold, dtype=float)
    tnew = np.asarray(tnew, dtype=float)
    dt = told[1] - told[0]
    x = (tnew - told[0]) / dt
    out = np.zeros(tnew.shape, dtype=float)
    nold = yold.size
    for i, xi in enumerate(x):
        n0 = int(np.floor(xi))
        ks = np.arange(n0 - (half_width - 1), n0 - (half_width - 1) + 2 * half_width)
        d = xi - ks
        h = np.sinc(d) * np.exp(-0.5 * (d / sigma) ** 2)
        s = h.sum()
        if s != 0:
            h = h / s
        ok = (ks >= 0) & (ks < nold)
        if ok.any():
            out[i] = float(np.sum(h[ok] * yold[ks[ok]]))
    return out


def resample_trace(
    told: np.ndarray, yold: np.ndarray, tnew: np.ndarray, method: str = "bandlimited"
) -> np.ndarray:
    """Resample one trace onto ``tnew``.

    Parameters
    ----------
    method : {'bandlimited', 'spline'}
        ``bandlimited`` is the run's interpolator (:func:`_bandlimited_resample`).
        ``spline`` reproduces the in-tree ``crisprf_resample.m``.
    """
    if method == "spline":
        return _spline_resample(told, yold, tnew)
    if method == "bandlimited":
        return _bandlimited_resample(told, yold, tnew)
    raise ValueError(f"unknown resample method {method!r}")


def resample(
    traces: np.ndarray,
    lentrace: np.ndarray,
    dt_old: float,
    dt_new: float,
    len_old: int,
    len_new: int,
    method: str = "bandlimited",
    tolerance: int = 10,
) -> np.ndarray:
    """Resample a ``(samples x events)`` block as ``dataresample.m`` does.

    Only traces whose length differs from ``len_new`` by more than
    ``tolerance`` samples are resampled, using the axes
    ``linspace(0, (n-1)*dt, n)``. The output has ``len_new`` rows.
    """
    traces = np.asarray(traces, dtype=float)
    # .mat files may hold unsigned lengths; the difference below needs a sign.
    lentrace = np.asarray(lentrace).ravel().astype(np.int64)
    ntraces = traces.shape[1]
    out = np.zeros((len_new, ntraces), dtype=float)
    out[: min(len_new, traces.shape[0])] = traces[: min(len_new, traces.shape[0])]
    tt_old = np.linspace(0.0, (len_old - 1) * dt_old, len_old)
    tt_new = np.linspace(0.0, (len_new - 1) * dt_new, len_new)
    for itr in range(ntraces):
        if abs(lentrace[itr] - len_new) > tolerance:
            out[:, itr] = resample_trace(tt_old, traces[:len_old, itr], tt_new, method)
    return out


# ---------------------------------------------------------------------------
# Filter, SNR and windows
# ---------------------------------------------------------------------------
def _highpass_sos(
    dt: float,
    corner: float,
    steepness: float = 0.85,
    passband_ripple: float = 0.1,
    stopband_attenuation: float = 60.0,
) -> np.ndarray:
    """Second-order sections of MATLAB ``highpass``'s default elliptic design.

    Exposed for the design test: the denominator rows are the poles MATLAB's
    ``designfilt('highpassiir', ..., 'DesignMethod', 'ellip')`` produces.
    """
    fs = 1.0 / dt
    wp = corner / (fs / 2.0)
    tw = -0.98 * steepness + 0.99
    ws = wp * (1.0 - tw)
    if not (0.0 < ws < wp < 1.0):
        raise ValueError(
            f"highpass corner {corner} Hz is outside (0, Nyquist) at dt={dt}: "
            f"normalized passband {wp:.4g}, stopband {ws:.4g}"
        )
    n, wn = ellipord(wp, ws, passband_ripple, stopband_attenuation)
    z, p, k = ellip(
        n, passband_ripple, stopband_attenuation, wn, btype="high", output="zpk"
    )
    return zpk2sos(z, p, k)


def highpass(
    x: np.ndarray,
    dt: float,
    corner: float = 0.03,
    design: str = "butterworth",
    order: int = 4,
    steepness: float = 0.85,
    passband_ripple: float = 0.1,
    stopband_attenuation: float = 60.0,
) -> np.ndarray:
    """Zero-phase high-pass, as ``shftwndo`` calls ``highpass``.

    Two designs are available.

    ``design="butterworth"`` (default)
        An order-4 Butterworth applied with ``sosfiltfilt``. It is not
        MATLAB's design, but it matches the lab products better: on the
        CN.GGN end-to-end gather the vertical correlation with the saved
        gather is 0.9976, against 0.957 with the elliptic design below,
        and the 4000-sample high-pass golden residual is 18 percent rms
        against 45 percent.

    ``design="matlab"``
        MATLAB's default design (R2022a, ``highpass.m``): a minimum-order
        **elliptic** IIR filter with a 0.1 dB passband ripple, 60 dB stopband,
        and steepness 0.85 (stopband edge ``0.843 * fpass``), applied with
        ``sosfiltfilt``. The poles match MATLAB's ``designfilt`` output, but
        MATLAB filters the *scaled* second-order sections with its own
        per-section ``filtfilt``; that scaling is internal to ``designfilt``
        and is not reproduced, so the waveform residual is larger than the
        Butterworth's. The design is kept for comparison and for a future
        exact port; see the Stage 2 merge report for the receiver-function
        effect.

    MATLAB's ``'auto'`` impulse response can pick a minimum-order FIR when the
    signal is long enough; at the corners used by this chain (0.03 Hz at 40 Hz
    sampling) the order required is far longer than the traces, so MATLAB also
    picks the IIR path.
    """
    x = np.asarray(x, dtype=float)
    if design == "butterworth":
        sos = butter(order, corner / (0.5 / dt), btype="high", output="sos")
        return sosfiltfilt(sos, x, axis=0)
    if design == "matlab":
        sos = _highpass_sos(
            dt, corner, steepness, passband_ripple, stopband_attenuation
        )
        n = 2 * sos.shape[0]
        return sosfiltfilt(sos, x, axis=0, padlen=max(1, 3 * n))
    raise ValueError(f"design must be 'butterworth' or 'matlab', got {design!r}")


def snr(trace: np.ndarray, ptime: float, dt: float, fband=None) -> float:
    """Signal-to-noise ratio of one trace, as the run's ``getsnr``.

    ``norm(signal) / norm(noise)`` with the signal over ``ptime`` to
    ``ptime + 20`` s and the noise over ``ptime - 25`` to ``ptime - 5`` s.
    ``fband`` is accepted and ignored: the run's ``getsnr`` takes three
    arguments and does not filter (the four-argument call in the in-tree
    ``sac2matv3.m`` cannot run against it).
    """
    trace = np.asarray(trace, dtype=float).ravel()
    sig = trace[_matlab_round(ptime / dt) - 1 : _matlab_round((ptime + 20) / dt)]
    noi = trace[_matlab_round((ptime - 25) / dt) - 1 : _matlab_round((ptime - 5) / dt)]
    denom = np.linalg.norm(noi)
    return float(np.linalg.norm(sig) / denom) if denom > 0 else np.nan


def shift_window(
    Z: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
    dt: float,
    nsewin: float,
    ptime: float,
    include_noise: float,
    timedur: float,
    timeshift: float = 0.0,
    filt: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut the noise and signal windows, as ``shftwndo`` does.

    Parameters use the MATLAB argument order ``(data, Dt, nsewin, Ptime,
    includeNoise, timedur, timeshft)``. The P time used for the cut is
    ``ptime - include_noise``; the noise window is ``nsewin`` seconds before
    it and the signal window is ``timedur`` seconds long. ``Z``, ``R`` and
    ``T`` are ``(samples x events)`` (MATLAB layout); the returned arrays are
    padded to the same power-of-two length.

    Returns ``(R, T, Z, N, time)`` with ``(samples x events)`` arrays.
    """
    Z = np.asarray(Z, dtype=float)
    R = np.asarray(R, dtype=float)
    T = np.asarray(T, dtype=float)
    nsamp, nwaves = Z.shape
    if filt:
        Z = highpass(Z, dt)
        R = highpass(R, dt)
        T = highpass(T, dt)
    p = ptime - include_noise
    win = timedur
    nb = _matlab_round((p - nsewin) / dt)
    ne = _matlab_round(p / dt) - 1
    pb = _matlab_round((p + timeshift) / dt)
    pe = _matlab_round((p + timeshift + win) / dt) - 1
    zb = _matlab_round(p / dt)
    ze = _matlab_round((p + win) / dt) - 1
    ndat = pe - pb + 1
    nnoi = ne - nb + 1
    if nb < 1 or ze > nsamp or pe > nsamp:
        raise ValueError("window runs past the trace; check ptime and timedur")
    lenpad = max(_padpow2(np.zeros(nnoi)).size, _padpow2(np.zeros(ndat)).size)
    out_R = np.zeros((lenpad, nwaves))
    out_T = np.zeros((lenpad, nwaves))
    out_Z = np.zeros((lenpad, nwaves))
    out_N = np.zeros((lenpad, nwaves))
    out_N[:nnoi] = Z[nb - 1 : ne]
    out_Z[:ndat] = Z[zb - 1 : ze]
    out_R[:ndat] = R[pb - 1 : pe]
    out_T[:ndat] = T[pb - 1 : pe]
    time = dt * np.arange(lenpad)
    return out_R, out_T, out_Z, out_N, time


# ---------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------
def rotate_zne_to_zrt(
    hor_n: np.ndarray, hor_e: np.ndarray, cmpaz: tuple[float, float], baz: float, tol: float = 5.0
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate N and E into radial and transverse, as ``rotateWaveforms``.

    ``cmpaz`` holds the azimuths of the N and E components (degrees clockwise
    from north). The rotation angle is ``baz + 180 - cmpaz_N``. Components that
    are not orthogonal and right-handed within ``tol`` degrees raise
    ``ValueError``.
    """
    hor_n = np.asarray(hor_n, dtype=float)
    hor_e = np.asarray(hor_e, dtype=float)
    c1, c2 = float(cmpaz[0]), float(cmpaz[1])
    if abs((c2 - c1) % 360.0 - 90.0) > tol:
        raise ValueError("horizontal components are not orthogonal and right-handed")
    k = np.deg2rad(np.mod(baz + 180.0 - c1, 360.0))
    c, s = np.cos(k), np.sin(k)
    hor_rad = c * hor_n + s * hor_e
    hor_trans = -s * hor_n + c * hor_e
    return hor_rad, hor_trans


def rotate_psv(
    Z: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
    rayp,
    pvel: float,
    svel: float,
    mode: str = "corrected",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate Z-R to P-SV at each event's slowness (Rondenay 2009, Eq. 3).

    ``Z``, ``R``, ``T`` are ``(samples x events)``; ``rayp`` is s/km.
    Returns ``(P, S, H)`` with ``H = T``.

    The Bostock-Rondenay matrix is ``P = -vpz Z + vpr R`` and
    ``S = -vsz Z + vsr R`` with
    ``vsr = (1 - 2 (svel rp)^2) / (2 svel qsvel)``, where ``qsvel`` is the
    vertical S slowness. The as-run ``psvrotate.m`` computes ``qsvel`` on its
    line 31 but divides ``vsr`` by ``qpvel`` on line 36, so at zero slowness
    ``S = R * pvel / (2 svel)`` (about 0.85 R) instead of ``R / 2``, the value
    that makes S and P share the same scale (``P = Z / 2`` at ``p = 0``).

    Parameters
    ----------
    mode : {'corrected', 'as_run'}
        ``corrected`` (default) uses ``qsvel`` in ``vsr``. ``as_run``
        reproduces the published ``psvrotate.m`` exactly, for figures that
        used it.
    """
    if mode not in ("corrected", "as_run"):
        raise ValueError(f"mode must be 'corrected' or 'as_run', got {mode!r}")
    Z = np.asarray(Z, dtype=float)
    R = np.asarray(R, dtype=float)
    T = np.asarray(T, dtype=float)
    rayp = np.asarray(rayp, dtype=float).ravel()
    nn, nwaves = Z.shape
    P = np.zeros((nn, nwaves))
    S = np.zeros((nn, nwaves))
    for i in range(nwaves):
        rp = rayp[i]
        qp = np.sqrt(1.0 / (pvel * pvel) - rp * rp)
        qs = np.sqrt(1.0 / (svel * svel) - rp * rp)
        vpz = -(1.0 - 2.0 * (svel * rp) ** 2) / (2.0 * pvel * qp)
        vsz = rp * svel
        vpr = rp * svel**2 / pvel
        q_vsr = qp if mode == "as_run" else qs
        vsr = (1.0 - 2.0 * (svel * rp) ** 2) / (2.0 * svel * q_vsr)
        new_p = -vpz * Z[:, i] + vpr * R[:, i]
        new_s = -vsz * Z[:, i] + vsr * R[:, i]
        P[:, i] = new_p
        S[:, i] = new_s
    return P, S, T.copy()


def rotate_lqt(
    Z: np.ndarray, R: np.ndarray, T: np.ndarray, rayp, pvel: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate Z-R to L-Q by the P incidence angle (``lqtrotate``).

    ``phi = asind(pvel * rayp)``; ``L = cos(phi) Z + sin(phi) R`` and
    ``Q = -sin(phi) Z + cos(phi) R``. Returns ``(L, Q, T)``.
    """
    Z = np.asarray(Z, dtype=float)
    R = np.asarray(R, dtype=float)
    T = np.asarray(T, dtype=float)
    rayp = np.asarray(rayp, dtype=float).ravel()
    nn, nwaves = Z.shape
    L = np.zeros((nn, nwaves))
    Q = np.zeros((nn, nwaves))
    for i in range(nwaves):
        phi = np.arcsin(np.clip(pvel * rayp[i], -1.0, 1.0))
        L[:, i] = np.cos(phi) * Z[:, i] + np.sin(phi) * R[:, i]
        Q[:, i] = -np.sin(phi) * Z[:, i] + np.cos(phi) * R[:, i]
    return L, Q, T.copy()


# ---------------------------------------------------------------------------
# Selection (dataselect)
# ---------------------------------------------------------------------------
def select(
    baz: np.ndarray,
    dist: np.ndarray,
    snr_values: np.ndarray,
    baz_range: tuple[float, float],
    dist_range: tuple[float, float],
    snr_range: tuple[float, float],
) -> np.ndarray:
    """Indices kept by ``dataselect``, sorted by increasing distance.

    The reference sorts by distance (its comment says "sort by slowness", but
    the code sorts ``headersF.dist``).
    """
    baz = np.asarray(baz, dtype=float).ravel()
    dist = np.asarray(dist, dtype=float).ravel()
    snr_values = np.asarray(snr_values, dtype=float).ravel()
    keep = (
        (baz >= baz_range[0])
        & (baz <= baz_range[1])
        & (dist >= dist_range[0])
        & (dist <= dist_range[1])
        & (snr_values >= snr_range[0])
        & (snr_values <= snr_range[1])
    )
    idx = np.flatnonzero(keep)
    return idx[np.argsort(dist[idx], kind="stable")]


# ---------------------------------------------------------------------------
# Lab _allComp.mat files (MATLAB v7.3 / HDF5)
# ---------------------------------------------------------------------------
def read_allcomp(path) -> Gather:
    """Read a lab ``<net>_<sta>_allComp.mat`` file into a :class:`Gather`.

    The file is MATLAB v7.3 (HDF5), so ``h5py`` is imported here and is only
    needed for this function. The file stores ``events x samples`` (verified on
    the CN.GGN gather, ``53 x 8192``); every array is transposed to the public
    ``samples x events`` layout.
    """
    import h5py

    with h5py.File(path, "r") as f:
        d = f["dataAllComp"]
        R = np.asarray(d["R"], dtype=float).T
        T = np.asarray(d["T"], dtype=float).T
        Z = np.asarray(d["Z"], dtype=float).T
        N = np.asarray(d["N"], dtype=float).T
        tt = np.asarray(d["tt"], dtype=float).ravel()
        h = d["header"]
        dist = np.asarray(h["dist"], dtype=float).ravel()
        slow = np.asarray(h["slow"], dtype=float).ravel()
        baz = np.asarray(h["baz"], dtype=float).ravel()
        snrs = np.asarray(h["snrs"], dtype=float).ravel() if "snrs" in h else None
        ptime = float(np.asarray(h["ptimes"], dtype=float).ravel()[0]) if "ptimes" in h else 120.0
        extra = {}
        for name in ("L", "Q", "P", "S", "H"):
            if name in d:
                extra[name] = np.asarray(d[name], dtype=float).T
    dt = float(tt[1] - tt[0]) if tt.size > 1 else 0.0
    return Gather(R, T, Z, N, dt, dist, slow, baz, tt, snr=snrs, ptime=ptime, extra=extra)


def write_allcomp(path, g: Gather) -> None:
    """Write a :class:`Gather` as a lab ``_allComp.mat`` file (MATLAB v7.3).

    Writes the same fields the reference saves: ``R, T, Z, N, tt`` and a
    ``header`` group with ``baz, dist, nrec, ptimes, slow, snrs``. The public
    arrays are ``samples x events``; they are transposed back to the file's
    ``events x samples`` layout. Extra rotated components in ``Gather.extra``
    are written beside them.
    """
    import h5py

    with h5py.File(path, "w") as f:
        d = f.create_group("dataAllComp")
        for name, arr in (("R", g.R), ("T", g.T), ("Z", g.Z), ("N", g.N)):
            d.create_dataset(name, data=np.asarray(arr, dtype=float).T)
        for name, arr in g.extra.items():
            d.create_dataset(name, data=np.asarray(arr, dtype=float).T)
        d.create_dataset("tt", data=np.asarray(g.time, dtype=float).reshape(1, -1))
        h = d.create_group("header")
        h.create_dataset("baz", data=np.asarray(g.back_azimuth, dtype=float).reshape(-1, 1))
        h.create_dataset("dist", data=np.asarray(g.distance, dtype=float).reshape(-1, 1))
        h.create_dataset("nrec", data=np.array([[float(g.nevents)]]))
        h.create_dataset("ptimes", data=np.full((g.nevents, 1), float(g.ptime)))
        h.create_dataset("slow", data=np.asarray(g.slowness, dtype=float).reshape(-1, 1))
        snrs = g.snr if g.snr is not None else np.full(g.nevents, np.nan)
        h.create_dataset("snrs", data=np.asarray(snrs, dtype=float).reshape(-1, 1))


# ---------------------------------------------------------------------------
# SAC files and an ObsPy Stream to one Gather (sac2matv3, loadsac3cRotSave)
# ---------------------------------------------------------------------------
def read_sac(path):
    """Read SAC data with ObsPy.

    ``path`` may be one SAC file or a folder of SAC files. A folder is read in
    sorted order and returned as one ObsPy ``Stream``; files that ObsPy cannot
    read are skipped with no error, because the folder may hold non-SAC files.
    The SAC headers (``delta``, ``npts``, ``gcarc``, ``baz``, ``user0``,
    ``t0``, ``cmpaz``) are kept on each trace.

    Raises
    ------
    ValueError
        If a folder holds no readable SAC file.
    """
    from pathlib import Path

    from obspy import Stream, read

    p = Path(path)
    if p.is_dir():
        st = Stream()
        for f in sorted(x for x in p.iterdir() if x.is_file()):
            try:
                st += read(str(f), format="SAC")
            except Exception:
                continue
        if not len(st):
            raise ValueError(f"no readable SAC files in {p}")
        return st
    return read(str(p), format="SAC")


def _sac_get(tr, name, default=None):
    """One SAC header value, or ``default`` when it is absent or undefined."""
    sac = getattr(tr.stats, "sac", None)
    if sac is None:
        return default
    try:
        value = sac[name]
    except (KeyError, AttributeError):
        return default
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


def _component(tr):
    """``"Z"``, ``"N"``, ``"E"`` or ``None`` from the channel code."""
    channel = str(getattr(tr.stats, "channel", "") or "")
    last = channel[-1:].upper()
    if last == "Z":
        return "Z"
    if last in ("N", "1"):
        return "N"
    if last in ("E", "2"):
        return "E"
    return None


def _reference_key(tr):
    """Key that groups the three components of one event.

    SAC reference time (``nzyear`` ... ``nzmsec``) is shared by the components
    of one event even when their cut start differs. When those headers are
    absent, the trace start time is used.
    """
    parts = [_sac_get(tr, n) for n in ("nzyear", "nzjday", "nzhour", "nzmin", "nzsec", "nzmsec")]
    if all(p is not None for p in parts):
        return ("sacref",) + tuple(parts)
    return ("start", str(tr.stats.starttime))


def _split_events(streams):
    """Split the input into one list of traces per event."""
    from obspy import Stream

    if isinstance(streams, Stream):
        groups = {}
        order = []
        for tr in streams:
            key = _reference_key(tr)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(tr)
        return [groups[k] for k in order]
    events = []
    for item in streams:
        if isinstance(item, Stream):
            events.append(list(item))
        else:
            events.append(list(item))
    return events


_EDGE_S = 1.0          # seconds of a P window that a component may miss at its ends
_AZIMUTH_TOL = 5.0     # degrees, as in rotateWaveforms.m


def _read_at(tr, offset: float, i0: int, i1: int, dt: float, method: str):
    """Samples of ``tr`` at times ``i0*dt ... (i1-1)*dt``, or ``None``.

    ``offset`` is the start of ``tr`` on that time axis, s. Samples on the same
    grid are copied as they are; others are interpolated. Up to ``_EDGE_S`` s
    missing at an end is filled with the end value.
    """
    y = np.asarray(tr.data, dtype=float)
    delta = float(tr.stats.delta)
    first, last = offset / dt, (offset + (y.size - 1) * delta) / dt      # in output samples
    if first - i0 > _EDGE_S / dt or (i1 - 1) - last > _EDGE_S / dt:
        return None
    k = np.arange(i0, i1)
    shift = round(first)
    if abs(delta - dt) * y.size < 0.01 * dt and abs(first - shift) < 0.01:
        return y[np.clip(k - shift, 0, y.size - 1)]
    told = np.arange(y.size) * delta
    return resample_trace(told, y, np.clip(k * dt - offset, 0.0, told[-1]), method=method)


def _event_label(traces):
    for tr in traces:
        name = getattr(tr.stats, "sac", None)
        if name is not None:
            try:
                label = str(name["kevnm"]).strip()
            except (KeyError, AttributeError):
                label = ""
            if label:
                return label
    try:
        return str(traces[0].stats.starttime)
    except Exception:
        return "unknown event"


def gather_from_stream(
    streams,
    *,
    before_p: float = 120.0,
    after_p: float = 300.0,
    include_noise: float = 10.0,
    nsewin: float = 60.0,
    timedur: float = 150.0,
    timeshift: float = 0.0,
    filt: bool = True,
    rotation: str = "zrt",
    baz_range: tuple[float, float] = (0.0, 360.0),
    dist_range: tuple[float, float] = (30.0, 90.0),
    snr_range: tuple[float, float] = (2.0, 100.0),
    pvel: float = 7.5,
    svel: float | None = None,
    detrend: bool = True,
    resample_method: str = "spline",
):
    """Turn SAC traces or an ObsPy ``Stream`` into one :class:`Gather`.

    The input is one ``Stream`` or a list of ``Stream``/trace lists, one per
    event. A flat ``Stream`` is grouped by its SAC reference time, so the three
    components of one event stay together. Each event is processed as
    ``sac2matv3`` and ``loadsac3cRotSave`` do:

    1. the Z and the two horizontal components are required; channels ``N``/``E``
       and ``1``/``2`` are both accepted, and the component azimuths come from
       ``CMPAZ``. Without it, ``N``/``E`` are taken as 0 and 90 degrees and
       ``1``/``2`` are rejected, because their azimuth can be anything;
    2. gaps (a component split into two traces) and NaNs are rejected. All
       events are brought to one sample interval, the finest in the input, with
       the spline method of ``crisprf_resample.m``. The three components are
       read at the same absolute times, whatever their start times. A component
       that misses more than one second of the P window rejects the event;
    3. each trace is detrended (linear trend and mean);
    4. the horizontal pair is rotated to R and T with its azimuths and the
       event back azimuth. A left-handed pair is exchanged first, and a pair
       that is not 90 degrees apart, within 5 degrees, is rejected;
    5. the P time comes from the SAC ``T0`` header (seconds after the cut
       start); the window ``[P - before_p, P + after_p]`` is cut, the SNR of Z
       and R is computed as ``sac2matv3`` does, and ``shift_window`` cuts the
       noise and signal windows and applies the 0.03 Hz high-pass;
    6. events outside the back-azimuth, distance or SNR ranges are rejected,
       and the rest are sorted by distance.

    No event is dropped silently: every event not in the returned gather is in
    the rejected table with its reason.

    Parameters
    ----------
    streams : ObsPy Stream, list of Stream, or path
        A folder or SAC file path is read with :func:`read_sac`.
    before_p, after_p : float
        Seconds kept before and after the P arrival.
    include_noise, nsewin, timedur, timeshift, filt : float, bool
        Passed to :func:`shift_window`.
    rotation : {'zrt', 'lqt', 'psv', 'both', 'none'}
        Extra rotations stored in ``Gather.extra``.
    baz_range, dist_range, snr_range : tuple
        QC ranges, the ``bazrnge``, ``distrnge`` and ``snrrnge`` of
        ``a0_setupparameters.m``.
    pvel, svel : float
        Velocities for the LQT and P-SV rotations; ``svel`` defaults to
        ``pvel / 1.7`` as in ``a0``.

    Returns
    -------
    Gather
        The kept events, sorted by distance.
    list of dict
        One row per rejected event: ``{"event": label, "reason": text}``.
    """
    from pathlib import Path

    if isinstance(streams, (str, Path)):
        streams = read_sac(streams)
    events = _split_events(streams)
    if svel is None:
        svel = pvel / 1.7

    kept = {"R": [], "T": [], "Z": [], "N": [], "L": [], "Q": [], "P": [], "S": [], "H": []}
    dist, slow, baz, snrs, labels = [], [], [], [], []
    rejected = []
    complete = []

    for traces in events:
        label = _event_label(traces)
        by_comp = {}
        duplicate = False
        for tr in traces:
            comp = _component(tr)
            if comp is None:
                continue
            if comp in by_comp:
                duplicate = True
            else:
                by_comp[comp] = tr
        missing = [c for c in ("Z", "N", "E") if c not in by_comp]
        if missing:
            rejected.append({"event": label, "reason": "missing component " + ",".join(missing)})
            continue
        if duplicate:
            rejected.append({"event": label, "reason": "duplicate component (gap or split trace)"})
            continue
        if min(float(tr.stats.delta) for tr in by_comp.values()) <= 0:
            rejected.append({"event": label, "reason": "non-positive sample interval"})
            continue

        complete.append((label, by_comp["Z"], by_comp["N"], by_comp["E"]))

    # One sample interval for the whole gather: the finest one. No trace is
    # ever brought to a coarser interval, so nothing can alias.
    dt = min((float(tr.stats.delta) for _, *trio in complete for tr in trio), default=0.0)

    for label, ztr, ntr, etr in complete:
        if not all(np.all(np.isfinite(tr.data)) for tr in (ztr, ntr, etr)):
            rejected.append({"event": label, "reason": "NaN or infinite sample"})
            continue

        # The window is set on the Z trace, then every component is read at the
        # same absolute times.
        ptime_hdr = _sac_get(ztr, "t0")
        ptime = ptime_hdr if ptime_hdr is not None and ptime_hdr > 0 else before_p
        i0 = int(_matlab_round((ptime - before_p) / dt))
        i1 = int(_matlab_round((ptime + after_p) / dt))
        span = ztr.stats.npts * float(ztr.stats.delta)
        if i0 < 0 or i1 * dt > span + _EDGE_S or i1 <= i0:
            rejected.append(
                {"event": label, "reason": f"P window {ptime:.1f}s not inside a {span:.1f}s trace"}
            )
            continue
        start = ztr.stats.starttime
        cut = [_read_at(tr, float(tr.stats.starttime - start), i0, i1, dt, resample_method)
               for tr in (ztr, ntr, etr)]
        short = [c for c, x in zip(("Z", "N", "E"), cut, strict=True) if x is None]
        if short:
            rejected.append({"event": label, "reason": "component " + ",".join(short)
                             + " does not cover the P window"})
            continue
        z, n, e = cut

        if detrend:
            z = detrend_traces(z)
            n = detrend_traces(n)
            e = detrend_traces(e)

        azimuths = []
        for tr, nominal in ((ntr, 0.0), (etr, 90.0)):
            numbered = str(tr.stats.channel)[-1:] in ("1", "2")
            azimuths.append(_sac_get(tr, "cmpaz", None if numbered else nominal))
        if None in azimuths:
            rejected.append({"event": label, "reason": "channels 1 and 2 without the sensor "
                             "azimuth (CMPAZ)"})
            continue
        cmpaz_n, cmpaz_e = azimuths
        turn = (cmpaz_e - cmpaz_n) % 360.0
        if abs(turn - 270.0) <= _AZIMUTH_TOL:          # left-handed pair: E is the first
            n, e = e, n
            cmpaz_n, cmpaz_e = cmpaz_e, cmpaz_n
        elif abs(turn - 90.0) > _AZIMUTH_TOL:
            rejected.append({"event": label, "reason": f"horizontal azimuths {cmpaz_n:.1f} and "
                             f"{cmpaz_e:.1f} are not 90 degrees apart"})
            continue
        baz_ev = _sac_get(ztr, "baz")
        if baz_ev is None:
            rejected.append({"event": label, "reason": "no BAZ header"})
            continue
        dist_ev = _sac_get(ztr, "gcarc")
        if dist_ev is None:
            rejected.append({"event": label, "reason": "no GCARC header"})
            continue
        slow_ev = _sac_get(ztr, "user0")
        if slow_ev is None:
            rejected.append({"event": label, "reason": "no USER0 (slowness) header"})
            continue
        slow_ev = slow_ev / 6371.0

        r, t = rotate_zne_to_zrt(n, e, (cmpaz_n, cmpaz_e), baz_ev)
        snr_ev = min(snr(z, before_p, dt), snr(r, before_p, dt))

        try:
            rw, tw, zw, nw, _ = shift_window(
                z.reshape(-1, 1), r.reshape(-1, 1), t.reshape(-1, 1), dt,
                nsewin=nsewin, ptime=before_p, include_noise=include_noise,
                timedur=timedur, timeshift=timeshift, filt=filt,
            )
        except ValueError as exc:
            rejected.append({"event": label, "reason": f"window: {exc}"})
            continue

        kept["R"].append(rw[:, 0])
        kept["T"].append(tw[:, 0])
        kept["Z"].append(zw[:, 0])
        kept["N"].append(nw[:, 0])
        if rotation in ("lqt", "both"):
            L, Q, _ = rotate_lqt(zw, rw, tw, np.array([slow_ev]), pvel)
            kept["L"].append(L[:, 0])
            kept["Q"].append(Q[:, 0])
        if rotation in ("psv", "both"):
            P, S, H = rotate_psv(zw, rw, tw, np.array([slow_ev]), pvel, svel)
            kept["P"].append(P[:, 0])
            kept["S"].append(S[:, 0])
            kept["H"].append(H[:, 0])
        dist.append(dist_ev)
        slow.append(slow_ev)
        baz.append(baz_ev)
        snrs.append(snr_ev)
        labels.append(label)

    if not kept["R"]:
        return (
            Gather(
                np.zeros((1, 0)), np.zeros((1, 0)), np.zeros((1, 0)), np.zeros((1, 0)),
                0.0, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(1), ptime=before_p,
            ),
            rejected,
        )

    R = np.column_stack(kept["R"])
    T = np.column_stack(kept["T"])
    Z = np.column_stack(kept["Z"])
    N = np.column_stack(kept["N"])
    dist = np.asarray(dist, dtype=float)
    slow = np.asarray(slow, dtype=float)
    baz = np.asarray(baz, dtype=float)
    snrs = np.asarray(snrs, dtype=float)

    idx = select(baz, dist, snrs, baz_range, dist_range, snr_range)
    keep_set = set(idx.tolist())
    for j in range(dist.size):
        if j not in keep_set:
            reasons = []
            if not baz_range[0] <= baz[j] <= baz_range[1]:
                reasons.append(f"baz {baz[j]:.1f} outside {baz_range}")
            if not dist_range[0] <= dist[j] <= dist_range[1]:
                reasons.append(f"distance {dist[j]:.2f} outside {dist_range}")
            if not snr_range[0] <= snrs[j] <= snr_range[1]:
                reasons.append(f"SNR {snrs[j]:.2f} outside {snr_range}")
            rejected.append({"event": labels[j], "reason": "; ".join(reasons)})

    extra = {}
    for name in ("L", "Q", "P", "S", "H"):
        if kept[name]:
            extra[name] = np.column_stack(kept[name])[:, idx]
    time = dt * np.arange(R.shape[0])
    gather = Gather(
        R[:, idx], T[:, idx], Z[:, idx], N[:, idx], dt, dist[idx], slow[idx],
        baz[idx], time, snr=snrs[idx], ptime=before_p, extra=extra,
    )
    return gather, rejected
