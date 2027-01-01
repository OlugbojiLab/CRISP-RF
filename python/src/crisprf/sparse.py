"""Sparse Radon solvers written from GJI 2023 Text S1.

Three solvers and their helpers:

``srtis`` / ``srtis_trace``
    Sparse Radon transform by iterative shrinkage-thresholding (SRTIS), started
    from a damped least-squares model. The traced variant records the
    per-iteration diagnostics used by the explainer.
``fista`` / ``fista_trace``
    SRTFISTA, the accelerated proximal-gradient solver of Text S1, started from
    a stored random vector. The traced variant records residuals, objective and
    support.
``pick_trough_by_penalty`` (also ``lambda_scan``)
    The post-processing of the Mosaic study, which masks a model, rebuilds the receiver
    functions and measures the trough nearest a published pick.

The operator names follow :mod:`crisprf.radon`: the forward transform is
``F^{-1} L F`` and the normal operator is ``F^{-1} L^H L F``.

Array orientation is the MATLAB reference's: data ``d`` is ``(nt, np)`` and a
model is ``(nt, nq)``. The mask passed to SRTIS is ``(nt, nq)`` (the mask
module returns ``(nq, nt)``; transpose it).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mask import kdiag_mask
from .radon import ParabolicKernel, _damped_solve, adjoint, forward_radon_freq

__all__ = [
    "FistaTrace",
    "LambdaScanResult",
    "SrtisResult",
    "SrtisTrace",
    "fista",
    "fista_trace",
    "lambda_scan",
    "pick_trough_by_penalty",
    "shrink_tdsrt",
    "shrink_tdsrt_mask",
    "srtfista",
    "srtis",
    "srtis_trace",
    "starting_model",
]

_ASRUN_H = (2.8, 14.83, 13.18, 120.0, 0.0)
_ASRUN_VP = (5.0, 6.10, 6.50, 6.90, 8.15)
_ASRUN_VS = (2.85, 3.53, 3.71, 3.93, 4.52)


def _nfft_for(nt: int) -> int:
    """Padded length ``2 * 2**ceil(log2(nt))`` used by every solver.

    The solvers keep this padding, which their goldens and the iterative
    updates depend on: it sets the frequency grid on which the model is
    solved. The corrected forward pads to ``4 * 2**ceil(log2(nt))`` instead,
    to match SeismicLab's ``forward_radon_freq``; the two lengths only set how
    finely the same band is sampled, so a model solved here is rebuilt by
    :func:`~crisprf.radon.forward_radon_freq` on its own grid.
    """
    return 2 * 2 ** int(np.ceil(np.log2(max(nt, 2))))


def _band_edges(nfft: int, dt: float, flow: float, fhigh: float) -> tuple[int, int]:
    ilow = max(int(np.floor(flow * dt * nfft)) + 1, 2)
    ihigh = min(int(np.floor(fhigh * dt * nfft)) + 1, nfft // 2 + 1)
    return ilow, ihigh


def starting_model(
    d,
    dt: float,
    rayP,
    q,
    flow: float = 0.0,
    fhigh: float = 10.0,
    mu: float = 50.0,
    order: int = 2,
) -> np.ndarray:
    """Damped least-squares model the solvers start from, ``(nt, nq)``.

    This is the same solve as the start of :func:`fista` and :func:`srtis`:
    the same padding, frequency band and damping, so the result equals
    ``fista_trace(...).m0``. An amplitude-sensitive mask (``amplitude``
    ``"positive"`` or ``"negative"`` in :func:`crisprf.mask.kdiag_mask`) needs
    this model, because the sign test is applied to the model the inversion
    starts from, not to an array of zeros.
    """
    d = np.asarray(d, dtype=float)
    nt, np_ = d.shape
    q = np.asarray(q, dtype=float).ravel()
    nq = q.size
    rayP = np.asarray(rayP, dtype=float).ravel()
    nfft = _nfft_for(nt)
    kernel = ParabolicKernel(rayP, q, nfft, dt, order)
    D = np.fft.fft(d, nfft, axis=0)
    ilow, ihigh = _band_edges(nfft, dt, flow, fhigh)
    M0 = np.zeros((nfft, nq), dtype=complex)
    for k in range(ilow - 1, ihigh):
        L = kernel[k]
        x = _damped_solve(L, np.conj(D[k, :]), mu)
        M0[k] = np.conj(x)
        M0[nfft - k] = x
    M0[nfft // 2] = 0.0
    return np.fft.ifft(M0, axis=0)[:nt].real


@dataclass(frozen=True)
class SrtisResult:
    """Output of :func:`srtis`, mirroring the MATLAB ``R`` struct."""

    m0: np.ndarray
    mk1: np.ndarray
    dfilt: np.ndarray | None = None
    mmask: np.ndarray | None = None


@dataclass(frozen=True)
class SrtisTrace:
    """Per-iteration diagnostics recorded by :func:`srtis_trace`."""

    res: np.ndarray
    l1: np.ndarray
    nnz: np.ndarray
    thr: np.ndarray
    mk: dict[int, np.ndarray] = field(default_factory=dict)
    keep: tuple[int, ...] = ()
    res0: float = float("nan")
    l10: float = float("nan")
    nnz0: float = float("nan")
    dpred0: np.ndarray | None = None
    dpred: np.ndarray | None = None


@dataclass(frozen=True)
class FistaTrace:
    """Per-iteration diagnostics recorded by :func:`fista_trace`."""

    m0: np.ndarray
    lip: float
    step: float
    thr: float
    res: np.ndarray
    obj: np.ndarray
    nnz: np.ndarray
    l1: np.ndarray
    edge: np.ndarray
    res0: float
    mk: dict[int, np.ndarray] = field(default_factory=dict)
    keep: tuple[int, ...] = ()
    dpred0: np.ndarray | None = None
    dpred: np.ndarray | None = None


@dataclass(frozen=True)
class LambdaScanResult:
    """Output of :func:`pick_trough_by_penalty`, mirroring the MATLAB ``S`` struct."""

    t: np.ndarray
    lambdas: np.ndarray
    stack: np.ndarray
    a: np.ndarray
    tk: np.ndarray
    dom: np.ndarray
    nnz: np.ndarray
    amax: np.ndarray


def _soft_threshold(z: np.ndarray, threshold: float) -> np.ndarray:
    """Entrywise soft threshold ``sign(z) * max(|z| - threshold, 0)``."""
    return np.sign(z) * np.maximum(np.abs(z) - threshold, 0.0)


def _shrink(mkm1, dmkm1, kstep, ktot, alpha, stepsz, nfft, mask=None):
    """SRTIS shrinkage step, written from Text S1 and the reference arithmetic.

    The threshold is ``alpha (K - k) / K`` times a single scalar
    ``max|z| / max(z)``. The reference divides by the *signed* maximum, so the
    scalar can be negative; reproducing that is deliberate (golden
    ``shrink_tdsrt.mat``).
    """
    mup = mkm1 + (2.0 * stepsz) * dmkm1
    polar = np.sign(mup)
    magnitude = np.abs(mup)
    m1 = np.max(magnitude)
    m2 = np.max(mup)
    scale = alpha * ((ktot - kstep) / ktot)
    mtil = np.ones_like(mup) * (m1 / m2)
    talp = magnitude - scale * mtil
    talp[talp < 0.0] = 0.0
    mk = talp * polar
    if mask is not None:
        mk = mk * mask
    return np.fft.fft(mk, nfft, axis=0), mk


def shrink_tdsrt(mkm1, dmkm1, kstep, ktot, alpha, stepsz, nfft):
    """Unmasked SRTIS shrink; returns ``(Mk, mk)`` (frequency and time model)."""
    return _shrink(mkm1, dmkm1, kstep, ktot, alpha, stepsz, nfft)


def shrink_tdsrt_mask(mkm1, dmkm1, kstep, ktot, alpha, stepsz, nfft, mask):
    """Masked SRTIS shrink; the mask is applied to the time-domain model."""
    return _shrink(mkm1, dmkm1, kstep, ktot, alpha, stepsz, nfft, mask)


def _srtis_core(d, dt, rayP, qs, fmin, fmax, mu, alpha, tstep, maxiter, Kmask, order, keep, trace):
    d = np.asarray(d, dtype=float)
    nt, np_ = d.shape
    qs = np.asarray(qs, dtype=float).ravel()
    nq = qs.size
    rayP = np.asarray(rayP, dtype=float).ravel()
    nfft = _nfft_for(nt)
    kernel = ParabolicKernel(rayP, qs, nfft, dt, order)
    D = np.fft.fft(d, nfft, axis=0)
    ilow, ihigh = _band_edges(nfft, dt, fmin, fmax)
    eye_data = np.eye(np_)

    M0 = np.zeros((nfft, nq), dtype=complex)
    for k in range(ilow - 1, ihigh):
        L = np.conj(kernel[k])
        x = L.conj().T @ np.linalg.solve(L @ L.conj().T + mu * eye_data, D[k, :])
        M0[k] = x
        M0[nfft - k] = np.conj(x)
    M0[nfft // 2] = 0.0
    m0 = np.fft.ifft(M0, axis=0)[:nt].real

    def fwd(M):
        Dout = np.zeros((nfft, np_), dtype=complex)
        for k in range(ilow - 1, ihigh):
            y = np.conj(kernel[k]) @ M[k]
            Dout[k] = y
            Dout[nfft - k] = np.conj(y)
        Dout[nfft // 2] = 0.0
        return Dout, np.fft.ifft(Dout, axis=0)[:nt].real

    if trace:
        nd = np.linalg.norm(d.ravel())
        _, d0 = fwd(M0)
        res = np.full(maxiter, np.nan)
        l1 = np.full(maxiter, np.nan)
        nnz = np.full(maxiter, np.nan)
        thr = np.full(maxiter, np.nan)
        mk_store: dict[int, np.ndarray] = {}
        res0 = np.linalg.norm(d.ravel() - d0.ravel()) / nd
        l10 = float(np.sum(np.abs(m0)))
        nnz0 = float(np.count_nonzero(m0) / m0.size)

    if maxiter == 0:
        result = SrtisResult(m0=m0, mk1=m0, dfilt=None, mmask=None)
        if trace:
            return result, SrtisTrace(
                res=np.zeros(0), l1=np.zeros(0), nnz=np.zeros(0), thr=np.zeros(0),
                mk={}, keep=tuple(keep), res0=res0, l10=l10, nnz0=nnz0,
                dpred0=d0, dpred=d0,
            )
        return result

    Mkm1 = M0
    mkm1 = m0
    Dmkm1 = np.abs(M0)
    mk1 = m0
    dfilt = None
    mmask = None
    for kstep in range(1, maxiter + 1):
        if kstep == maxiter:
            Mk1, mmask = shrink_tdsrt_mask(
                mkm1, Dmkm1, kstep, maxiter, alpha, tstep, nfft, Kmask
            )
            _, dfilt = fwd(Mk1)
            break
        DD = D - fwd(Mkm1)[0]
        Mres = np.zeros((nfft, nq), dtype=complex)
        for k in range(ilow - 1, ihigh):
            L = np.conj(kernel[k])
            x = L.conj().T @ np.linalg.solve(L @ L.conj().T + eye_data, DD[k, :])
            Mres[k] = x
            Mres[nfft - k] = np.conj(x)
        Mres[nfft // 2] = 0.0
        Dmkm1 = np.fft.ifft(Mres, axis=0)[:nt].real
        if trace:
            mup = mkm1 + (2.0 * tstep) * Dmkm1
            thr[kstep - 1] = (
                alpha * ((maxiter - kstep) / maxiter) * np.max(np.abs(mup)) / np.max(mup)
            )
        Mk1, mk1 = shrink_tdsrt(mkm1, Dmkm1, kstep, maxiter, alpha, tstep, nfft)
        Mkm1 = Mk1
        mkm1 = mk1
        if trace:
            _, dk = fwd(Mk1)
            res[kstep - 1] = np.linalg.norm(d.ravel() - dk.ravel()) / nd
            l1[kstep - 1] = np.sum(np.abs(mk1))
            nnz[kstep - 1] = np.count_nonzero(mk1) / mk1.size
            if kstep in keep:
                mk_store[kstep] = mk1.copy()

    result = SrtisResult(m0=m0, mk1=mk1, dfilt=dfilt, mmask=mmask)
    if trace:
        _, dpred = fwd(np.fft.fft(mk1, nfft, axis=0))
        return result, SrtisTrace(
            res=res, l1=l1, nnz=nnz, thr=thr, mk=mk_store, keep=tuple(keep),
            res0=res0, l10=l10, nnz0=nnz0, dpred0=d0, dpred=dpred,
        )
    return result


def srtis(
    d,
    dt: float,
    rayP,
    qs,
    *,
    fmin: float = 0.0,
    fmax: float = 10.0,
    mu: float = 50.0,
    alpha: float = 0.01,
    tstep: float = 0.5,
    maxiter: int = 30,
    Kmask=None,
    order: int = 2,
) -> SrtisResult:
    """SRTIS: sparse Radon transform by iterative shrinkage-thresholding.

    Parameters
    ----------
    d : ndarray, shape (nt, np)
        Receiver functions, one trace per ray parameter.
    dt : float
        Sample interval, s.
    rayP : array_like, shape (np,)
        Ray parameters, s/km.
    qs : array_like, shape (nq,)
        Curvatures, s/(s/km)^2.
    fmin, fmax : float
        Band edges, Hz.
    mu : float
        Damping of the starting least-squares model.
    alpha : float
        Initial threshold fraction; falls linearly to zero.
    tstep : float
        Step size ``t``; the update uses ``2 t``.
    maxiter : int
        Number of iterations. The last one applies the mask and returns the
        filtered data instead of a new model.
    Kmask : ndarray of bool, shape (nt, nq), optional
        Mask applied on the last iteration. Defaults to all ones.
    order : int
        ``2`` for parabolic, ``1`` for linear moveout.

    Returns
    -------
    SrtisResult
        ``m0`` (starting model), ``mk1`` (model after the last unmasked step),
        ``dfilt`` (rebuilt data from the masked model) and ``mmask``.

    Notes
    -----
    The shrinkage threshold is an absolute amplitude: it scales
    ``max|z| / max(z)`` by ``alpha (K - k) / K`` but does not normalise the
    input, so the model and the result depend on the amplitude of ``d``. No
    automatic scaling is applied. Feed receiver functions in the units you
    intend to interpret. On the AU.KMBL gather in the repository examples,
    with the GJI mask and the defaults above, multiplying the input by 1, 2,
    5 and 10 moves the nonzero share of the masked model from 0.31 to 0.56,
    0.76 and 0.85.
    """
    nt, nq = np.shape(d)[0], np.asarray(qs).size
    if Kmask is None:
        Kmask = np.ones((nt, nq), dtype=bool)
    return _srtis_core(
        d, dt, rayP, qs, fmin, fmax, mu, alpha, tstep, maxiter, Kmask, order, (), False
    )


def srtis_trace(
    d,
    dt: float,
    rayP,
    qs,
    *,
    fmin: float = 0.0,
    fmax: float = 10.0,
    mu: float = 50.0,
    alpha: float = 0.01,
    tstep: float = 0.5,
    maxiter: int = 30,
    Kmask=None,
    keep=(),
    order: int = 2,
):
    """Instrumented :func:`srtis`; returns ``(SrtisResult, SrtisTrace)``.

    ``keep`` lists the 1-based iterations whose models are stored. As in the
    reference, ``res[maxiter]`` stays NaN because the last step is the masked
    shrink and breaks before recording.
    """
    nt, nq = np.shape(d)[0], np.asarray(qs).size
    if Kmask is None:
        Kmask = np.ones((nt, nq), dtype=bool)
    return _srtis_core(
        d, dt, rayP, qs, fmin, fmax, mu, alpha, tstep, maxiter, Kmask, order,
        tuple(int(k) for k in keep), True,
    )


def _lam_from_frac_value(lam_frac, peak, d):
    """Validate ``lam_frac`` and return ``lam_frac * peak``.

    ``peak`` is ``max|A^T d|`` on the solver's own data, grid, band and FFT
    length. Raises when ``lam_frac`` is not finite or not positive, and when
    the data has no energy for the penalty to scale.
    """
    try:
        f = float(lam_frac)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"lam_frac must be a number, got {lam_frac!r}") from exc
    if not np.isfinite(f) or f <= 0.0:
        raise ValueError(f"lam_frac must be finite and > 0, got {lam_frac!r}")
    if peak == 0.0:
        if not np.any(np.asarray(d)):
            raise ValueError("lam_frac needs data, but d is all zero")
        raise ValueError(
            "lam_frac gives lam = 0: d has no energy in the solver band, so "
            "max|A^T d| is zero"
        )
    return f * peak


def _lam_from_frac(d, dt, rayP, q, flow=0.0, fhigh=10.0, *, lam_frac, order=2,
                   pieces=None):
    """``lam = lam_frac * max|A^T d|`` on the solver's own operator.

    ``A^T d`` is the time-domain adjoint (:func:`crisprf.radon.adjoint`) of the
    data ``d`` on exactly the grid, band and padded FFT length that
    :func:`fista` uses, so the returned penalty is the one a fixed ``lam``
    would have to be for the same relative weight.

    ``pieces`` lets :func:`_fista_core` reuse the kernel, spectrum and band
    edges it has already built instead of computing them a second time.
    """
    d = np.asarray(d, dtype=float)
    if d.ndim != 2:
        raise ValueError("d must be 2-D (nt, nwaves)")
    nt = d.shape[0]
    if pieces is None:
        nfft = _nfft_for(nt)
        kernel = ParabolicKernel(rayP, q, nfft, dt, order)
        D = np.fft.fft(d, nfft, axis=0)
        ilow, ihigh = _band_edges(nfft, dt, flow, fhigh)
    else:
        kernel, D, ilow, ihigh = pieces
    _, atd = adjoint(kernel, D, nt, ilow, ihigh)
    return _lam_from_frac_value(lam_frac, float(np.max(np.abs(atd))), d)


def _fista_core(
    d, dt, rayP, q, flow, fhigh, lam, mu, maxiter, order, keep, seed, b0, trace,
    lam_frac=None,
):
    d = np.asarray(d, dtype=float)
    nt, np_ = d.shape
    q = np.asarray(q, dtype=float).ravel()
    nq = q.size
    rayP = np.asarray(rayP, dtype=float).ravel()
    nfft = _nfft_for(nt)
    kernel = ParabolicKernel(rayP, q, nfft, dt, order)
    D = np.fft.fft(d, nfft, axis=0)
    ilow, ihigh = _band_edges(nfft, dt, flow, fhigh)

    M0 = np.zeros((nfft, nq), dtype=complex)
    for k in range(ilow - 1, ihigh):
        L = kernel[k]
        y = np.conj(D[k, :])
        x = _damped_solve(L, y, mu)
        M0[k] = np.conj(x)
        M0[nfft - k] = x
    M0[nfft // 2] = 0.0
    m0 = np.fft.ifft(M0, axis=0)[:nt].real

    def fwd(M):
        Dout = np.zeros((nfft, np_), dtype=complex)
        for k in range(ilow - 1, ihigh):
            y = np.conj(kernel[k]) @ M[k]
            Dout[k] = y
            Dout[nfft - k] = np.conj(y)
        Dout[nfft // 2] = 0.0
        return Dout, np.fft.ifft(Dout, axis=0)[:nt].real

    def adj(DD):
        M = np.zeros((nfft, nq), dtype=complex)
        for k in range(ilow - 1, ihigh):
            x = kernel[k].T @ DD[k]
            M[k] = x
            M[nfft - k] = np.conj(x)
        M[nfft // 2] = 0.0
        return M, np.fft.ifft(M, axis=0)[:nt].real

    if lam_frac is not None:
        lam = _lam_from_frac(
            d, dt, rayP, q, flow, fhigh, lam_frac=lam_frac, order=order,
            pieces=(kernel, D, ilow, ihigh),
        )

    if b0 is None:
        if seed is None:
            raise ValueError("fista needs either b0 or seed for the power iteration start")
        b0 = np.random.RandomState(int(seed)).random_sample(nt * nq).reshape((nt, nq), order="F")
    b0 = np.asarray(b0, dtype=float)
    if b0.shape != (nt, nq):
        raise ValueError(f"b0 must have shape {(nt, nq)}, not {b0.shape}")

    b = b0.copy()
    B = np.fft.fft(np.real(b), nfft, axis=0)
    for _ in range(2):
        B1, _ = fwd(B)
        _, b1 = adj(B1)
        b = b1 / np.sqrt(np.sum(b1**2))
        B = np.fft.fft(np.real(b), nfft, axis=0)
    Bt, _ = fwd(B)
    _, bt = adj(Bt)
    lip = float(np.sum(b * bt) / np.sum(b * b))
    step = 0.9 / lip

    m = m0.copy()
    s = m.copy()
    momentum = 1.0
    nd = np.linalg.norm(d.ravel())
    edge = np.abs(q) >= 0.9 * np.max(np.abs(q))
    if trace:
        res = np.full(maxiter, np.nan)
        obj = np.full(maxiter, np.nan)
        nnz = np.full(maxiter, np.nan)
        l1 = np.full(maxiter, np.nan)
        edge_energy = np.full(maxiter, np.nan)
        mk_store: dict[int, np.ndarray] = {}
        _, dpred0 = fwd(np.fft.fft(m0, nfft, axis=0))
        res0 = np.linalg.norm(d.ravel() - dpred0.ravel()) / nd
    for kstep in range(1, maxiter + 1):
        temp, _ = fwd(np.fft.fft(np.real(s), nfft, axis=0))
        _, temp = adj(temp - D)
        z = s - step * temp
        m_prev = m
        m = _soft_threshold(z, step * lam)
        q_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum**2))
        s = m + (momentum - 1.0) / q_new * (m - m_prev)
        momentum = q_new
        if trace:
            _, dk = fwd(np.fft.fft(m, nfft, axis=0))
            res[kstep - 1] = np.linalg.norm(d.ravel() - dk.ravel()) / nd
            l1[kstep - 1] = np.sum(np.abs(m))
            obj[kstep - 1] = 0.5 * np.linalg.norm(d.ravel() - dk.ravel()) ** 2 + lam * l1[kstep - 1]
            nnz[kstep - 1] = np.count_nonzero(m) / m.size
            energy = max(np.sum(m**2), np.finfo(float).eps)
            edge_energy[kstep - 1] = np.sum(m[:, edge] ** 2) / energy
            if kstep in keep:
                mk_store[kstep] = m.copy()
            if kstep == maxiter:
                dpred = dk

    if not trace:
        return m
    return m, FistaTrace(
        m0=m0, lip=lip, step=step, thr=step * lam, res=res, obj=obj, nnz=nnz,
        l1=l1, edge=edge_energy, res0=res0, mk=mk_store, keep=tuple(keep),
        dpred0=dpred0, dpred=dpred,
    )


def fista(
    d,
    dt: float,
    rayP,
    q,
    flow: float = 0.0,
    fhigh: float = 10.0,
    lam: float | None = None,
    mu: float = 50.0,
    maxiter: int = 30,
    *,
    order: int = 2,
    seed: int | None = None,
    b0=None,
    lam_frac: float | None = None,
):
    """SRTFISTA: accelerated sparse Radon inversion (GJI 2023 Text S1).

    Starts from the damped least-squares model, estimates the Lipschitz
    constant by three power iterations from ``b0`` (or from ``rand(nt, nq)``
    after ``rng(seed)``), then runs ``maxiter`` FISTA steps with step
    ``0.9 / L``. Returns the time-domain model ``(nt, nq)``.

    The starting model equals :func:`crisprf.radon.least_squares` with the same
    ``mu`` and band.

    Notes
    -----
    The soft threshold is ``step * lam``, an absolute amplitude: the model and
    the result depend on the amplitude of ``d``, and no automatic scaling is
    applied. On the AU.KMBL gather in the repository examples, with the
    defaults above (``lam=0.8``), multiplying the input by 1, 2, 5 and 10
    moves the nonzero share of the model from 0.05 to 0.12, 0.28 and 0.42;
    feed receiver functions in the units you intend to interpret.

    ``lam`` defaults to 0.8 when it is omitted (``None``). Give ``lam_frac``
    instead to set the penalty as a fraction of the data:
    ``lam = lam_frac * max|A^T d|``, with ``A^T d`` the time-domain adjoint on
    this call's own grid, band and FFT length. The model then scales with the
    data. ``lam`` and ``lam_frac`` together are an error.
    """
    if lam is None and lam_frac is None:
        lam = 0.8
    elif lam is not None and lam_frac is not None:
        raise ValueError(
            f"give either lam or lam_frac, not both (lam={lam!r}, "
            f"lam_frac={lam_frac!r})"
        )
    return _fista_core(
        d, dt, rayP, q, flow, fhigh, lam, mu, maxiter, order, (), seed, b0,
        False, lam_frac=lam_frac,
    )


srtfista = fista


def fista_trace(
    d,
    dt: float,
    rayP,
    q,
    flow: float = 0.0,
    fhigh: float = 10.0,
    lam: float | None = None,
    mu: float = 50.0,
    maxiter: int = 30,
    *,
    keep=(),
    order: int = 2,
    seed: int | None = None,
    b0=None,
    lam_frac: float | None = None,
):
    """Instrumented :func:`fista`; returns ``(m, FistaTrace)``.

    ``lam`` and ``lam_frac`` behave as in :func:`fista`.
    """
    if lam is None and lam_frac is None:
        lam = 0.8
    elif lam is not None and lam_frac is not None:
        raise ValueError(
            f"give either lam or lam_frac, not both (lam={lam!r}, "
            f"lam_frac={lam_frac!r})"
        )
    return _fista_core(
        d, dt, rayP, q, flow, fhigh, lam, mu, maxiter, order,
        tuple(int(k) for k in keep), seed, b0, True, lam_frac=lam_frac,
    )


def pick_trough_by_penalty(
    models,
    dt: float,
    rayP,
    t0: float,
    t_pub: float,
    win: float,
    *,
    qs=None,
    lambdas=None,
    H=_ASRUN_H,
    Vp=_ASRUN_VP,
    Vs=_ASRUN_VS,
    target: int = 4,
    band: tuple[float, float] = (-10.0, 300.0),
    time_range: tuple[float, float] = (6.0, 35.0),
    amplitude: str = "negative",
    order: int = 2,
    flow: float = 0.0,
    fhigh: float = 10.0,
    mode: str = "corrected",
) -> LambdaScanResult:
    """Follow one arrival over a list of penalties.

    For every model the mask of the Mosaic study (``KdiagMask2``, target 4, its
    fixed reference model, ``q - 10 .. q + 300``, negative amplitudes, ``tau`` 6-35 s)
    is applied, the receiver functions are rebuilt with
    :func:`~crisprf.radon.forward_radon_freq`, and the mean stack is normalised
    by its maximum absolute value. The trough nearest ``t_pub`` within ``win``
    is returned, together with
    whether it is the dominant negative arrival.

    Parameters
    ----------
    models : sequence of ndarray
        Radon models, each ``(nt, nq)``.
    dt, t0 : float
        Sample interval and start of the model's time axis, s. ``t0`` is an
        argument because stations differ (the MATLAB fixes 6.025 s).
    rayP : array_like
        Ray parameters of the data, s/km.
    t_pub : float
        Published pick to compare against, s.
    win : float
        Half-width of the search window, s.
    qs : array_like, optional
        Curvature axis. If omitted, the 600-point grid of the Mosaic study
        ``-800 + (1600/599) * arange(600)`` is used and the model must have 600
        columns.
    lambdas : array_like, optional
        Lambda value per model, stored in the result.
    mode : {"corrected", "as_run"}, optional
        Forward used to rebuild the traces. ``"as_run"`` reproduces the
        Mosaic study.
    """
    models = [np.asarray(m, dtype=float) for m in models]
    if not models:
        raise ValueError("pick_trough_by_penalty needs at least one model")
    nt, nq = models[0].shape
    if qs is None:
        if nq != 600:
            raise ValueError("qs is required unless the model has 600 curvature columns")
        qs = -800.0 + (1600.0 / 599.0) * np.arange(600)
    qs = np.asarray(qs, dtype=float).ravel()
    if qs.size != nq:
        raise ValueError(f"qs has {qs.size} values but the model has {nq} columns")
    if lambdas is None:
        lambdas = np.full(len(models), np.nan)
    lambdas = np.asarray(lambdas, dtype=float).ravel()

    t = t0 + np.arange(nt) * dt
    nl = len(models)
    stack = np.full((nl, nt), np.nan)
    a = np.full(nl, np.nan)
    tk = np.full(nl, np.nan)
    dom = np.zeros(nl, dtype=bool)
    nnz = np.zeros(nl)
    amax = np.full(nl, np.nan)
    rayP = np.asarray(rayP, dtype=float).ravel()

    for j, m in enumerate(models):
        if m.shape != (nt, nq):
            raise ValueError(f"model {j} has shape {m.shape}, expected {(nt, nq)}")
        nnz[j] = np.count_nonzero(m)
        Kmask, _ = kdiag_mask(
            m.T, t, qs, H, Vp, Vs, target,
            band=band, time_range=time_range, amplitude=amplitude,
        )
        d = forward_radon_freq(
            (m.T * Kmask).T, dt, rayP, qs, order, flow, fhigh, mode=mode
        )
        s = d.mean(axis=1)
        peak = np.max(np.abs(s))
        if peak == 0.0:
            continue
        amax[j] = peak
        s = s / peak
        stack[j] = s
        inside = np.abs(t - t_pub) <= win
        iw = np.flatnonzero(inside)
        jmin = iw[np.argmin(s[iw])]
        a[j] = s[jmin]
        tk[j] = t[jmin]
        dom[j] = abs(t[np.argmin(s)] - t_pub) <= win
    a[a > 0] = 0.0
    return LambdaScanResult(
        t=t, lambdas=lambdas, stack=stack, a=a, tk=tk, dom=dom, nnz=nnz, amax=amax
    )


#: Older name of :func:`pick_trough_by_penalty`.
lambda_scan = pick_trough_by_penalty
