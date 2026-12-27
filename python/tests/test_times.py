"""Golden tests for travel times, moveout and depth conversion.

Tolerances (golden manifest): ``travelTimesAppx`` at ``rtol=1e-12, atol=1e-14``
(closed-form cumsum); ``get_q_t`` at ``rtol=1e-8`` on ``q`` (a degree-2 polyfit,
where MATLAB and numpy differ in conditioning) and ``rtol=1e-10`` on ``tau``
(an exact travel time); the inline time-to-depth at ``rtol=1e-12``.

``calculateArrivalTimes`` has no MATLAB golden here (the Java TauP package is not
on the MATLAB classpath), so it is tested against the published ak135 travel-time
tables of Kennett, Engdahl & Buland (1995). The table rows used below come from
the ak135 P and S shallow tables that ship with the TauP reference test suite
(``ak135_P_shallow.txt``, ``ak135_S_shallow.txt``; retrieved 2026-12-27), whose
own comparison tolerance is 0.07 s.
"""

import numpy as np
import pytest
from conftest import load

from crisprf import (
    calculate_arrival_times,
    depth_conversion,
    get_q_t,
    rayp_to_epi_dist,
    travel_times_appx,
)

AK135_TOL = 0.07


def test_travel_times_appx_golden():
    g = load("travelTimesAppx.mat")
    Vp, Vs, H = g["Vp"].ravel(), g["Vs"].ravel(), g["H"].ravel()
    rayP = g["rayP"].ravel()
    for k in range(g["Hi"].size):
        hi = int(g["Hi"].ravel()[k])
        option = int(g["option"].ravel()[k])
        got = travel_times_appx(Vp, Vs, H, rayP, hi, option)
        for j, key in enumerate(("tPs", "tPps", "tPss")):
            expected = np.asarray(g[key][0, k], dtype=float).ravel()
            np.testing.assert_allclose(got[j], expected, rtol=1e-12, atol=1e-14)


def test_get_q_t_golden():
    g = load("get_q_t.mat")
    for tag in ("1", "2"):
        q, tau = get_q_t(g["H" + tag].ravel(), g["Vp" + tag].ravel(), g["Vs" + tag].ravel())
        np.testing.assert_allclose(q, g["q" + tag], rtol=1e-8)
        np.testing.assert_allclose(tau, g["tau" + tag], rtol=1e-10)


def test_depth_conversion_golden():
    g = load("synth70_depth_conversion.mat")
    # <p^2> over the 60-trace gather, not the two end points, is what the golden used.
    ray_p = np.linspace(0.080, 0.042, 60)
    conv = depth_conversion(ray_p, float(g["Hcrust"].ravel()[0]), g["Vp"].ravel(),
                            g["Vs"].ravel())
    np.testing.assert_allclose(conv.p2, float(g["p2"].ravel()[0]), rtol=1e-12)
    np.testing.assert_allclose(conv.t_moho, float(g["tM"].ravel()[0]), rtol=1e-12)
    np.testing.assert_allclose(conv.rate, float(g["rate"].ravel()[0]), rtol=1e-12)
    np.testing.assert_allclose(conv.time(g["zk"].ravel()), g["tz"].ravel(), rtol=1e-12)
    np.testing.assert_allclose(conv.depth(g["tt"].ravel()), g["zt"].ravel(), rtol=1e-12)


def test_rayp_to_epi_dist_round_trip():
    epi = np.array([30.0, 40.0, 50.0, 60.0, 70.0])
    rayp = np.array([0.080, 0.072, 0.064, 0.056, 0.048])
    table = np.column_stack([epi, rayp])

    got_epi, got_rayp = rayp_to_epi_dist(47.0, True, table)
    assert got_epi[0] == 47.0
    assert got_rayp[0] == 0.064

    got_epi2, got_rayp2 = rayp_to_epi_dist(0.057, False, table)
    assert got_rayp2[0] == 0.057
    assert got_epi2[0] == 60.0


def test_rayp_to_epi_dist_drops_duplicates_like_unique():
    table = np.array([[40.0, 0.072], [40.0, 0.070], [50.0, 0.064]])
    _, rayp = rayp_to_epi_dist(40.0, True, table)
    assert rayp[0] == 0.072


def _require_taup():
    try:
        from obspy.taup import TauPyModel  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"obspy.taup unavailable: {exc}")


def test_calculate_arrival_times_ak135_published():
    _require_taup()
    # Kennett et al. (1995) ak135, source depth 0 km: P at 15/35/60 deg.
    t = calculate_arrival_times(["P"], [15.0, 35.0, 60.0], 0.0, "ak135", relative=False)
    expected = np.array([213.23, 414.06, 608.34])
    assert np.max(np.abs(t[:, 0] - expected)) < AK135_TOL


def test_calculate_arrival_times_reference_phase_is_zero():
    _require_taup()
    t = calculate_arrival_times(["P", "S"], [35.0], 0.0, "ak135")
    assert t[0, 0] == 0.0
    # ak135 S at 35 deg, depth 0 km: 12:26.97.
    assert abs(t[0, 1] - (746.97 - 414.06)) < 2 * AK135_TOL


def test_calculate_arrival_times_missing_phase_raises():
    _require_taup()
    with pytest.raises(ValueError):
        calculate_arrival_times(["P"], [150.0], 0.0, "prem")
