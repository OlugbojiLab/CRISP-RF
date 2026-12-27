"""Tests for the moveout correction and the phase-weighted stack.

Two goldens are used (golden manifest, ``rtol=1e-6``):

* ``kmbl_migrateAndStackRF.mat`` exercises the whole chain, including the
  fractional time shift that the MATLAB performs with the CREWES ``stat.m``.
  That file is third-party and is not opened, so the shift here is the standard
  band-limited phase ramp. It does **not** reproduce ``stat`` to 1e-6: the test
  below is marked xfail and prints the error it reaches.
* ``kmbl_migPWS.mat`` stores the MATLAB-shifted traces ``dm``/``fm`` alongside
  ``pws``. ``pws_stack`` on those stored traces is a same-input comparison and
  passes at 1e-6, which isolates the stacking code from the shift.
"""

import numpy as np
import pytest
from conftest import load, relmax

from crisprf import mig_pws, migrate_and_stack_rf, pws_stack
from crisprf.migrate import _stat_shift

RTOL = 1e-6


def test_stat_shift_integer_is_exact():
    t = np.arange(0.0, 10.0, 0.025)
    x = np.exp(-(((t - 5.0) / 0.4) ** 2))
    y = _stat_shift(x, t, -0.5)  # 20 samples earlier
    np.testing.assert_allclose(y[:-20], x[20:], rtol=0, atol=1e-14)


def test_stat_shift_gaussian_known_answer():
    t = np.arange(0.0, 20.0, 0.025)
    tau = 0.555
    x = np.exp(-(((t - 10.0) / 0.4) ** 2))
    y = _stat_shift(x, t, tau)
    expected = np.exp(-(((t - tau - 10.0) / 0.4) ** 2))
    # Zero fill past the record only affects the last tau seconds; compare inside.
    assert np.max(np.abs(y[:-40] - expected[:-40])) < 1e-10


def test_migrate_stack_is_normalised():
    g = load("kmbl_migrateAndStackRF.mat")
    stack, _ = migrate_and_stack_rf(g["RF"], g["tt"].ravel(), g["p"].ravel(),
                                    g["H"].ravel(), g["Vp"].ravel(), g["Vs"].ravel(),
                                    int(g["target"].ravel()[0]))
    assert abs(np.abs(stack).max() - 1.0) < 1e-12


@pytest.mark.xfail(
    strict=True,
    reason="CREWES stat.m is not opened; the band-limited shift reaches ~2e-3 "
    "relative on the golden, not 1e-6 (see P01.result.md)",
)
def test_migrate_golden():
    g = load("kmbl_migrateAndStackRF.mat")
    stack, RFout = migrate_and_stack_rf(
        g["RF"], g["tt"].ravel(), g["p"].ravel(), g["H"].ravel(),
        g["Vp"].ravel(), g["Vs"].ravel(), int(g["target"].ravel()[0]),
    )
    err_stack = relmax(stack, g["stackRF"].ravel())
    err_rf = relmax(RFout, g["RFout"])
    assert max(err_stack, err_rf) <= RTOL, f"stack relmax={err_stack:.3e}, RF relmax={err_rf:.3e}"


def test_pws_stack_on_stored_shifted_traces():
    g = load("kmbl_migPWS.mat")
    pws = pws_stack(g["dm"], g["fm"])
    np.testing.assert_allclose(pws, g["pws"].ravel(), rtol=RTOL)


@pytest.mark.xfail(
    strict=True,
    reason="migPWS includes the same CREWES stat shift; see test_migrate_golden",
)
def test_mig_pws_golden():
    g = load("kmbl_migPWS.mat")
    pws, dm, fm = mig_pws(g["d"], g["df"], g["t"].ravel(), g["rayP"].ravel())
    assert relmax(pws, g["pws"].ravel()) <= RTOL, f"pws relmax={relmax(pws, g['pws'].ravel()):.3e}"
