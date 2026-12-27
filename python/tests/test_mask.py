"""Golden tests for the diagonal curvature mask.

Tolerances (golden manifest): the mask is a set of integer comparisons, so
``Kmask`` must match exactly (logical equality); the interpolated centre
``qps_q`` is checked at ``rtol=1e-10``.
"""

import numpy as np
from conftest import load

from crisprf import kdiag_mask


def test_kdiag_mask_gji_golden():
    g = load("kmbl_KdiagMask_gji.mat")
    Kmask, qps_q = kdiag_mask(
        g["M"], g["taus"].ravel(), g["qs"].ravel(), g["H"].ravel(), g["Vp"].ravel(),
        g["Vs"].ravel(), int(g["target"].ravel()[0]),
    )
    assert Kmask.shape == g["Kmask"].shape
    assert np.array_equal(Kmask, g["Kmask"].astype(bool))
    np.testing.assert_allclose(qps_q, g["qps_q"].ravel(), rtol=1e-10)


def test_kdiag_mask_default_band_is_gji():
    g = load("kmbl_KdiagMask_gji.mat")
    args = (g["M"], g["taus"].ravel(), g["qs"].ravel(), g["H"].ravel(),
            g["Vp"].ravel(), g["Vs"].ravel(), int(g["target"].ravel()[0]))
    default, _ = kdiag_mask(*args)
    explicit, _ = kdiag_mask(*args, band=(-50.0, 50.0))
    assert np.array_equal(default, explicit)


def _mask2(name, amplitude):
    g = load(name)
    Kmask, qps_q = kdiag_mask(
        g["M"], g["taus"].ravel(), g["qs"].ravel(), g["H"].ravel(), g["Vp"].ravel(),
        g["Vs"].ravel(), int(g["target"].ravel()[0]),
        band=(-10.0, 300.0), time_range=tuple(g["time_range"].ravel()), amplitude=amplitude,
    )
    return g, Kmask, qps_q


def test_kdiag_mask2_both_golden():
    g, Kmask, qps_q = _mask2("synth70_KdiagMask2_both.mat", "both")
    assert np.array_equal(Kmask, g["Kmask"].astype(bool))
    np.testing.assert_allclose(qps_q, g["qps_q"].ravel(), rtol=1e-10)


def test_kdiag_mask2_negative_golden():
    g, Kmask, qps_q = _mask2("synth70_KdiagMask2_negative.mat", "negative")
    assert np.array_equal(Kmask, g["Kmask"].astype(bool))
    np.testing.assert_allclose(qps_q, g["qps_q"].ravel(), rtol=1e-10)


def test_band_and_amplitude_are_not_swapped():
    """The GJI band and the Mosaic band must give different masks."""
    g = load("kmbl_KdiagMask_gji.mat")
    args = (g["M"], g["taus"].ravel(), g["qs"].ravel(), g["H"].ravel(),
            g["Vp"].ravel(), g["Vs"].ravel(), int(g["target"].ravel()[0]))
    gji, _ = kdiag_mask(*args)
    mosaic, _ = kdiag_mask(*args, band=(-10.0, 300.0))
    assert gji.sum() < mosaic.sum()
