"""Golden tests for ``gauss``, ``synthRF`` and property tests for ``gjiNoise``.

Tolerances (golden manifest): ``gauss`` at ``rtol=1e-14`` (single exp);
``synthRF`` at ``rtol=1e-12, atol=1e-14`` on ``tx`` and ``T``. ``gjiNoise``
cannot be matched numerically because MATLAB's ``randn``/``randi`` stream is not
reproducible in Python, so it is tested on the properties the manifest defines.
"""

import numpy as np
from conftest import load, relmax

from crisprf import gauss, gji_noise, synth_rf

RTOL = 1e-12
ATOL = 1e-14


def test_gauss_golden():
    g = load("gauss.mat")
    f = g["f"].ravel()
    for k, (fnot, fwidth) in enumerate(zip(g["fnot"].ravel(), g["fwidth"].ravel(), strict=True)):
        expected = np.asarray(g["g"][0, k], dtype=float).ravel()
        np.testing.assert_allclose(gauss(f, fnot, fwidth), expected, rtol=1e-14)


def _check_synth(name):
    g = load(name)
    tx, T = synth_rf(g["H"].ravel(), g["Vp"].ravel(), g["Vs"].ravel(), g["amp"],
                     g["rayP"].ravel(), g["t"].ravel(), float(g["sigma"].ravel()[0]))
    scale = float(g["scale"].ravel()[0])
    np.testing.assert_allclose(scale * tx, g["tx"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(np.squeeze(T), np.squeeze(g["T"]), rtol=RTOL, atol=ATOL)


def test_synth_rf_70km_golden():
    _check_synth("synth70_synthRF.mat")


def test_synth_rf_null_golden():
    _check_synth("null_synthRF.mat")


def test_gji_noise_properties():
    g = load("synth70_gjiNoise.mat")
    tx_in = g["tx_in"]
    dt = float(g["dt"].ravel()[0])
    n_bad = int(g["nBad"].ravel()[0])
    bs2n = float(g["bs2n"].ravel()[0])
    s2n = float(g["s2n"].ravel()[0])

    tx_out = gji_noise(tx_in, dt, n_bad, bs2n, s2n, band=g["band"].ravel(),
                       rng=np.random.default_rng(7))

    added = tx_out - tx_in
    ratios = np.sqrt(np.mean(added**2, axis=1)) / np.sqrt(np.mean(tx_in**2, axis=1))
    bad = np.where(ratios > 1.5)[0]
    assert bad.size == n_bad
    good = np.setdiff1d(np.arange(tx_in.shape[0]), bad)
    # The noise is scaled by the theoretical rms of the draw, so the sample rms
    # varies by O(1/sqrt(n)) = 1.8 % for 1601 samples; 0.06 covers 3 sigma.
    assert np.max(np.abs(ratios[good] - 1.0 / s2n)) < 0.06

    frac = _in_band_fraction(added[good[0]], dt)
    assert frac > 0.90


def test_gji_noise_golden_levels():
    """The stored golden output has the same rms structure the model defines."""
    g = load("synth70_gjiNoise.mat")
    tx_in, tx_out = g["tx_in"], g["tx_out"]
    s2n = float(g["s2n"].ravel()[0])
    added = tx_out - tx_in
    ratios = np.sqrt(np.mean(added**2, axis=1)) / np.sqrt(np.mean(tx_in**2, axis=1))
    base = 1.0 / s2n
    n_bad = int(g["nBad"].ravel()[0])
    bad = np.where(ratios > 1.5)[0]
    assert bad.size == n_bad
    good = np.setdiff1d(np.arange(tx_in.shape[0]), bad)
    assert np.max(np.abs(ratios[good] - base)) < 0.06
    assert _in_band_fraction(added[0], float(g["dt"].ravel()[0])) > 0.90


def _in_band_fraction(trace, dt, band=(0.01, 0.5)):
    spec = np.abs(np.fft.rfft(trace - trace.mean())) ** 2
    f = np.fft.rfftfreq(trace.size, dt)
    return float(spec[(f >= band[0]) & (f <= band[1])].sum() / spec.sum())


def test_relmax_helper_is_sane():
    assert relmax(np.ones(3), np.ones(3)) == 0.0
