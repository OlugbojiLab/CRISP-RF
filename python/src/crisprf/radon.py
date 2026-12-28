"""Parabolic Radon operators written from the GJI 2023 equations.

The three operators are named separately because the paper overloads ``A``:

``forward``
    The forward transform ``D(omega, p) = sum_q exp(-i omega q p^2) M(omega, q)``
    (GJI 2023 eqs. 5 and 6b), applied per frequency and mirrored to a Hermitian
    spectrum before a real inverse FFT.
``adjoint``
    The matched adjoint (the delay-sum of eq. 3 in the frequency domain). It is
    the transpose of the forward kernel, so ``<forward(m), d> = <m, adjoint(d)>``
    for real ``m`` and ``d``.
``normal``
    The normal operator ``A^H A`` that SRTIS applies to the model update
    (GJI 2023 Text S1).

A fourth function, :func:`least_squares`, applies the damped least-squares
inverse of eq. 7, and :func:`forward_radon_freq` is the time-domain forward used
to rebuild receiver functions from a Radon model.

Conventions
-----------
``p`` is the ray parameter in s/km, ``q`` the curvature in s/(s/km)^2 and
``omega = 2 pi f`` with ``f = k / (nfft dt)``. The kernel stored by the MATLAB
reference is ``exp(+i omega q p^2)``; the effective forward is its conjugate,
``exp(-i omega q p^2)``, which places an arrival at ``t = tau + q p^2``.

Frequency-bin arguments ``ilow`` and ``ihigh`` are **1-based** and inclusive,
matching the MATLAB reference, so a golden case is called with the same numbers
(``ilow=2, ihigh=64``). The Nyquist row is zeroed and the DC row is left zero
because ``ilow >= 2`` in every reference call.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "ParabolicKernel",
    "adjoint",
    "forward",
    "forward_radon_freq",
    "forward_radon_freq_umd",
    "least_squares",
    "normal",
    "parabolic_kernel",
]


class ParabolicKernel:
    """Row-addressable kernel ``exp(+i omega q p**order)``.

    Rows are built on first use, so frequencies outside the analysis band cost
    nothing. ``kernel[k]`` returns the ``(np, nq)`` row for the 0-based
    frequency index ``k``. Built rows are kept (read-only) up to ``cache_mb``
    megabytes, which makes the iterative solvers much faster; rows beyond the
    limit are rebuilt on every use. ``cache_mb=0`` turns the cache off.
    """

    def __init__(self, p, q, nfft: int, dt: float, order: int = 2, cache_mb: float = 1024.0):
        self.p = np.asarray(p, dtype=float).ravel()
        self.q = np.asarray(q, dtype=float).ravel()
        self.nfft = int(nfft)
        self.dt = float(dt)
        self.order = int(order)
        self._phase = np.outer(self.p**self.order, self.q)
        row_bytes = max(16 * self._phase.size, 1)
        self._max_rows = int(cache_mb * 1e6 // row_bytes)
        self._rows: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return self.nfft

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.nfft, self.p.size, self.q.size)

    def __getitem__(self, k: int) -> np.ndarray:
        k = int(k)
        row = self._rows.get(k)
        if row is None:
            omega = 2.0 * np.pi * k / (self.nfft * self.dt)
            row = np.exp(1j * omega * self._phase)
            if len(self._rows) < self._max_rows:
                row.flags.writeable = False
                self._rows[k] = row
        return row

    def materialize(self) -> np.ndarray:
        """Return the full ``(nfft, np, nq)`` array (small cases only)."""
        return np.stack([self[k] for k in range(self.nfft)], axis=0)


def parabolic_kernel(p, q, nfft: int, dt: float, order: int = 2) -> ParabolicKernel:
    """Build the row-addressable parabolic Radon kernel.

    Parameters
    ----------
    p : array_like
        Ray parameters, s/km.
    q : array_like
        Curvatures, s/(s/km)^2.
    nfft : int
        Number of frequency samples (the padded trace length).
    dt : float
        Sample interval, s.
    order : int, optional
        ``2`` for the parabolic transform, ``1`` for the linear one.
    """
    return ParabolicKernel(p, q, nfft, dt, order)


def _row(kernel, k: int) -> np.ndarray:
    """Return frequency row ``k`` (0-based) of an array or kernel object."""
    return np.asarray(kernel[k])


def _damped_solve(A: np.ndarray, y: np.ndarray, mu: float) -> np.ndarray:
    """Solve ``(A^H A + mu I) x = A^H y``.

    With fewer traces than curvatures and ``mu > 0`` the identity
    ``x = A^H (A A^H + mu I)^{-1} y`` gives the same answer from a much smaller
    system.
    """
    Ah = A.conj().T
    if mu > 0 and A.shape[0] < A.shape[1]:
        return Ah @ np.linalg.solve(A @ Ah + mu * np.eye(A.shape[0]), y)
    return np.linalg.solve(Ah @ A + mu * np.eye(A.shape[1]), Ah @ y)


def _nfft(kernel) -> int:
    """Number of frequency rows of an array or kernel object."""
    return len(kernel)


def _band_edges(nfft: int, dt: float, flow: float, fhigh: float | None) -> tuple[int, int]:
    """1-based inclusive band edges, exactly as the MATLAB reference computes them."""
    ilow = max(int(np.floor(flow * dt * nfft)) + 1, 2)
    if fhigh is None:
        ihigh = nfft // 2 + 1
    else:
        ihigh = min(int(np.floor(fhigh * dt * nfft)) + 1, nfft // 2 + 1)
    return ilow, ihigh


def forward(kernel, M, nt: int, ilow: int = 2, ihigh: int | None = None):
    """Forward Radon transform of a frequency-domain model.

    ``D_k(p) = sum_q exp(-i omega_k q p**2) M_k(q)`` for ``ilow <= k <= ihigh``
    (1-based), with the Hermitian mirror at ``nfft + 2 - k`` and the Nyquist row
    zeroed. The time-domain output is ``real(ifft(D))[:nt]``.

    Parameters
    ----------
    kernel : ndarray or ParabolicKernel
        Kernel rows indexed by 0-based frequency.
    M : ndarray, shape (nfft, nq)
        Frequency-domain model, one row per frequency.
    nt : int
        Number of time samples to keep.
    ilow, ihigh : int
        1-based inclusive band edges. ``ihigh=None`` keeps the whole band up to
        Nyquist.

    Returns
    -------
    D : ndarray, shape (nfft, np)
        Hermitian frequency-domain data.
    d : ndarray, shape (nt, np)
        Time-domain data.
    """
    nfft = _nfft(kernel)
    np_ = _row(kernel, 0).shape[0]
    if ihigh is None:
        ihigh = nfft // 2 + 1
    D = np.zeros((nfft, np_), dtype=complex)
    for k in range(ilow - 1, ihigh):
        y = np.conj(_row(kernel, k)) @ M[k]
        D[k] = y
        D[nfft - k] = np.conj(y)
    D[nfft // 2] = 0.0
    d = np.fft.ifft(D, axis=0)[:nt].real
    return D, d


def adjoint(kernel, D, nt: int, ilow: int = 2, ihigh: int | None = None):
    """Adjoint of :func:`forward` (the frequency-domain delay-sum).

    ``M_k(q) = sum_p exp(+i omega_k q p**2) D_k(p)`` for ``ilow <= k <= ihigh``
    (1-based), mirrored and inverse transformed to time.

    Returns
    -------
    M : ndarray, shape (nfft, nq)
        Frequency-domain model.
    m : ndarray, shape (nt, nq)
        Time-domain model.
    """
    nfft = _nfft(kernel)
    nq = _row(kernel, 0).shape[1]
    if ihigh is None:
        ihigh = nfft // 2 + 1
    M = np.zeros((nfft, nq), dtype=complex)
    for k in range(ilow - 1, ihigh):
        x = _row(kernel, k).T @ D[k]
        M[k] = x
        M[nfft - k] = np.conj(x)
    M[nfft // 2] = 0.0
    m = np.fft.ifft(M, axis=0)[:nt].real
    return M, m


def normal(kernel, m, nt: int, ilow: int = 2, ihigh: int | None = None):
    """Normal operator ``A^H A`` applied to a time-domain model.

    This is the operator in the SRTIS update (GJI 2023 Text S1), with
    ``A = F^{-1} L F``. It is computed as ``adjoint(forward(F m))`` so the two
    operators stay a matched pair.

    Returns
    -------
    M : ndarray, shape (nfft, nq)
        Frequency-domain result.
    m_out : ndarray, shape (nt, nq)
        Time-domain result.
    """
    nfft = _nfft(kernel)
    D, _ = forward(kernel, np.fft.fft(m, nfft, axis=0), nt, ilow, ihigh)
    return adjoint(kernel, D, nt, ilow, ihigh)


def least_squares(
    kernel,
    D,
    nt: int,
    ilow: int = 2,
    ihigh: int | None = None,
    mu: float = 1.0,
    normal_inverse=None,
):
    """Damped least-squares Radon inverse (GJI 2023 eq. 7).

    Solves ``min_m ||A m - D||^2 + mu ||m||^2`` per frequency with
    ``A = conj(kernel)``. When ``normal_inverse`` is given it must hold
    ``(A^H A + mu I)^{-1}`` for every frequency and is used instead of the
    per-frequency solve (the golden case stores this matrix).

    Returns
    -------
    M : ndarray, shape (nfft, nq)
        Frequency-domain model.
    m : ndarray, shape (nt, nq)
        Time-domain model.
    """
    nfft = _nfft(kernel)
    nq = _row(kernel, 0).shape[1]
    if ihigh is None:
        ihigh = nfft // 2 + 1
    M = np.zeros((nfft, nq), dtype=complex)
    for k in range(ilow - 1, ihigh):
        A = np.conj(_row(kernel, k))
        if normal_inverse is None:
            x = _damped_solve(A, D[k], mu)
        else:
            x = np.asarray(normal_inverse[k]) @ (A.conj().T @ D[k])
        M[k] = x
        M[nfft - k] = np.conj(x)
    M[nfft // 2] = 0.0
    m = np.fft.ifft(M, axis=0)[:nt].real
    return M, m


def forward_radon_freq(
    m,
    dt: float,
    p,
    q,
    order: int = 2,
    flow: float = 0.0,
    fhigh: float | None = None,
    mode: str = "corrected",
):
    """Time-domain forward Radon transform used to rebuild receiver functions.

    Written from GJI 2023 eqs. 5 and 6b: transform the model, apply
    ``exp(-i omega q p**order)`` on ``flow <= f <= fhigh``, mirror the spectrum
    and inverse transform.

    ``"corrected"`` (the default) follows SeismicLab's current
    ``forward_radon_freq`` (M.D. Sacchi, MIT licence): the model is padded to
    ``nfft = 4 * 2**ceil(log2(nt))``, the positive rows are filled on the band,
    and a separate loop mirrors rows ``nfft/2+2 .. nfft`` from rows
    ``nfft/2 .. 2``. No row is written past ``nfft``. SeismicLab normalises its
    offsets by their maximum before squaring; here ``p`` is a ray parameter in
    s/km and is used unscaled, so the same kernel is obtained by passing
    ``q * max(abs(p))**2`` as SeismicLab's ray-parameter argument.

    ``"as_run"`` keeps the older padding, ``2 * 2**ceil(log2(nt))``, and an
    indexing slip in the inverse FFT of the original MATLAB routine. When the
    band starts at 0 Hz, the mirror of the zero-frequency row is written one
    row past the padded length and the inverse FFT runs on ``L + 1`` points.
    The effect on the rebuilt traces grows with time into the trace. Use this
    mode only to reproduce results made with the old routine and a lower band
    edge of 0 Hz. Above 0 Hz the slip is absent, so the modes then differ only
    by the padding: at ``flow=1`` on the stored 70-km case the lower band edge
    lands on 0.94 Hz against 0.98 Hz and the traces differ by 13% of the peak.

    ``fhigh`` at or above Nyquist: the band stops at the Nyquist row and that
    row is filled, which is what SeismicLab does for an edge between Nyquist
    and ``1/dt``. SeismicLab does not clamp the edge itself: there the row is
    complex, so its inverse FFT returns a complex trace whose imaginary part
    reaches 2.3e-5 of the peak on the stored 70-km case, and an edge at or
    above ``1/dt`` indexes past the frequency array and errors.

    Parameters
    ----------
    m : ndarray, shape (nt, nq)
        Time-domain Radon model.
    dt : float
        Sample interval, s.
    p : array_like
        Ray parameters, s/km.
    q : array_like
        Curvatures, s/(s/km)^2.
    order : int, optional
        ``2`` for parabolic moveout, ``1`` for linear.
    flow, fhigh : float
        Band edges, Hz. ``fhigh=None`` keeps up to Nyquist.
    mode : {"corrected", "as_run"}
        See above.

    Returns
    -------
    d : ndarray, shape (nt, np)
        Rebuilt receiver functions.
    """
    if mode not in ("corrected", "as_run"):
        raise ValueError(f"mode must be 'corrected' or 'as_run', not {mode!r}")
    m = np.asarray(m, dtype=float)
    nt, _ = m.shape
    p = np.asarray(p, dtype=float).ravel()
    q = np.asarray(q, dtype=float).ravel()
    if mode == "corrected":
        nfft = 4 * 2 ** int(np.ceil(np.log2(nt)))
    else:
        nfft = 2 * 2 ** int(np.ceil(np.log2(max(nt, 2))))
    M = np.fft.fft(m, n=nfft, axis=0)
    if1 = max(int(np.floor(flow * nfft * dt)), 0) + 1
    if fhigh is None:
        if2 = nfft // 2 + 1
    else:
        if2 = min(int(np.floor(fhigh * nfft * dt)) + 1, nfft // 2 + 1)
    D = np.zeros((nfft, p.size), dtype=complex)
    if mode == "corrected":
        phase = np.outer(p**order, q)
        for k in range(if1 - 1, if2):
            omega = 2.0 * np.pi * k / (nfft * dt)
            D[k] = np.exp(-1j * omega * phase) @ M[k]
        for k in range(nfft // 2 + 1, nfft):
            D[k] = np.conj(D[nfft - k])
        return np.fft.ifft(D, axis=0)[:nt].real
    k0 = if1 - 1
    k1 = if2 - 1
    extra = 1 if k0 == 0 else 0
    n = nfft + extra
    D = np.zeros((n, p.size), dtype=complex)
    phase = np.outer(p**order, q)
    for k in range(k0, k1 + 1):
        omega = 2.0 * np.pi * k / (nfft * dt)
        D[k] = np.exp(-1j * omega * phase) @ M[k]
        mirror = nfft - k
        if mirror < n:
            D[mirror] = np.conj(D[k])
    D[nfft // 2] = 0.0
    return np.fft.ifft(D, axis=0)[:nt].real


forward_radon_freq_umd = forward_radon_freq
"""Old UMD name for :func:`forward_radon_freq`; pass ``mode="as_run"`` for the
behaviour of the original ``forward_radon_freq_umd``."""
