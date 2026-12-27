"""Golden tests for the Radon operators.

Tolerances come from ``golden_manifest.csv``: the linear operators are checked
at ``rtol=1e-10`` (FFT ordering only), the damped least-squares inverse at
``rtol=1e-8`` (SVD differences), and the time-domain forward at ``rtol=1e-10``.
"""

import numpy as np
from conftest import load

from crisprf import (
    ParabolicKernel,
    adjoint,
    forward,
    forward_radon_freq,
    least_squares,
    normal,
    parabolic_kernel,
)


def relmax(a, b):
    """Relative max difference that keeps complex arrays complex."""
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def test_kernel_matches_the_stored_reference_kernel():
    g = load("radon3d_forward.mat")
    nfft = g["LLL"].shape[0]
    kernel = parabolic_kernel(g["p"].ravel(), g["q"].ravel(), nfft, float(g["dt"].item()))
    assert kernel.shape == g["LLL"].shape
    stored = np.stack([kernel[k] for k in range(nfft)], axis=0)
    assert relmax(stored, g["LLL"]) < 1e-12


def test_forward_matches_golden():
    g = load("radon3d_forward.mat")
    D, d = forward(
        g["LLL"], g["M"], int(g["nt"].ravel()[0]),
        int(g["ilow"].ravel()[0]), int(g["ihigh"].ravel()[0]),
    )
    assert relmax(D, g["Dout"]) < 1e-10
    assert relmax(d, g["dout"]) < 1e-10


def test_adjoint_matches_golden():
    g = load("radon3d_forward_adjoint.mat")
    M, m = adjoint(
        g["LLL"], g["DD"], int(g["nt"].ravel()[0]),
        int(g["ilow"].ravel()[0]), int(g["ihigh"].ravel()[0]),
    )
    assert relmax(M, g["M"]) < 1e-10
    assert relmax(m, g["m"]) < 1e-10


def test_least_squares_matches_golden():
    g = load("radon3d_pinv.mat")
    nt = int(g["nt"].ravel()[0])
    ilow = int(g["ilow"].ravel()[0])
    ihigh = int(g["ihigh"].ravel()[0])
    M, m = least_squares(g["LLL"], g["DD"], nt, ilow, ihigh, mu=1.0)
    assert relmax(M, g["M"]) < 1e-8
    assert relmax(m, g["m"]) < 1e-8
    M2, m2 = least_squares(
        g["LLL"], g["DD"], nt, ilow, ihigh, mu=1.0,
        normal_inverse=np.conj(g["LLLINV"]),
    )
    assert relmax(M2, g["M"]) < 1e-12
    assert relmax(m2, g["m"]) < 1e-12


def test_forward_and_adjoint_are_a_matched_pair():
    g = load("radon3d_forward.mat")
    kernel = g["LLL"]
    nt = int(g["nt"].ravel()[0])
    ilow = int(g["ilow"].ravel()[0])
    ihigh = int(g["ihigh"].ravel()[0])
    rng = np.random.RandomState(7)
    m = rng.randn(nt, g["LLL"].shape[2])
    d = rng.randn(nt, g["LLL"].shape[1])
    _, Am = forward(kernel, np.fft.fft(m, g["LLL"].shape[0], axis=0), nt, ilow, ihigh)
    _, Ahd = adjoint(kernel, np.fft.fft(d, g["LLL"].shape[0], axis=0), nt, ilow, ihigh)
    lhs = np.sum(Am * d)
    rhs = np.sum(m * Ahd)
    assert abs(lhs / rhs - 1.0) < 1e-10


def test_normal_is_adjoint_of_forward():
    g = load("radon3d_forward.mat")
    kernel = g["LLL"]
    nt = int(g["nt"].ravel()[0])
    ilow = int(g["ilow"].ravel()[0])
    ihigh = int(g["ihigh"].ravel()[0])
    rng = np.random.RandomState(3)
    m = rng.randn(nt, g["LLL"].shape[2])
    M, m_out = normal(kernel, m, nt, ilow, ihigh)
    D, d = forward(kernel, np.fft.fft(m, g["LLL"].shape[0], axis=0), nt, ilow, ihigh)
    M2, m2 = adjoint(kernel, D, nt, ilow, ihigh)
    assert np.allclose(M, M2)
    assert np.allclose(m_out, m2)
    assert d.shape == (nt, g["LLL"].shape[1])


def test_forward_radon_freq_as_run_matches_golden():
    g = load("synth70_forward_radon_freq_umd.mat")
    d = forward_radon_freq(
        g["m"], float(g["dt"].item()), g["p"].ravel(), g["q"].ravel(),
        int(g["N"].ravel()[0]), float(g["flow"].ravel()[0]),
        float(g["fhigh"].ravel()[0]), mode="as_run",
    )
    assert relmax(d, g["d"]) < 1e-10


def test_forward_radon_freq_corrected_has_no_extra_row():
    g = load("synth70_forward_radon_freq_umd.mat")
    args = (g["m"], float(g["dt"].item()), g["p"].ravel(), g["q"].ravel(),
            int(g["N"].ravel()[0]), float(g["flow"].ravel()[0]),
            float(g["fhigh"].ravel()[0]))
    as_run = forward_radon_freq(*args, mode="as_run")
    corrected = forward_radon_freq(*args, mode="corrected")
    assert not np.allclose(as_run, corrected)
    assert relmax(as_run, g["d"]) < 1e-10


def test_forward_radon_freq_high_band_is_mode_independent():
    g = load("synth70_forward_radon_freq_umd.mat")
    args = (g["m"], float(g["dt"].item()), g["p"].ravel(), g["q"].ravel(),
            int(g["N"].ravel()[0]), 1.0, 10.0)
    assert np.allclose(
        forward_radon_freq(*args, mode="as_run"),
        forward_radon_freq(*args, mode="corrected"),
    )


def test_kernel_cache_does_not_change_rows():
    p, q = np.linspace(0.04, 0.08, 5), np.linspace(-800, 800, 7)
    on = parabolic_kernel(p, q, 64, 0.1)
    off = ParabolicKernel(p, q, 64, 0.1, cache_mb=0)
    for k in (0, 3, 3, 32):
        np.testing.assert_array_equal(on[k], off[k])
    assert on[3] is on[3]
    assert off[3] is not off[3]
