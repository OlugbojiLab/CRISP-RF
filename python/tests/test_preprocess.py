"""Golden tests for the Stage 2 waveform chain.

Every golden in ``tests/data/wave_*.mat`` was made with the MATLAB R2022a
reference on the inputs stored beside the outputs. Tolerances:

- rotations, windows, detrend, SNR: ``rtol 1e-10`` (the arithmetic is the same;
  observed 0 to 6e-16);
- resampling: the in-tree spline to ``rtol 1e-10`` (observed 4e-14); the
  band-limited interpolator is compared with the run's ``interpbl`` and its
  error is reported (0.8 percent max, 0.3 percent rms), so it is bounded at
  2 percent rather than driven to zero;
- the high-pass filter is MATLAB's default ``highpass`` design, which is not a
  standard family; it is bounded and its error reported, not fitted.
"""

import os

import numpy as np
import pytest
from conftest import load

from crisprf import preprocess as pp


def _relmax(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def test_dataselect_golden():
    g = load("wave_dataselect.mat")
    h = g["ds_head"][0, 0]
    idx = pp.select(
        h["baz"].ravel(),
        h["dist"].ravel(),
        h["snr"].ravel(),
        tuple(g["bazrnge"].ravel()),
        tuple(g["distrnge"].ravel()),
        tuple(g["snrrnge"].ravel()),
    )
    got_dist = h["dist"].ravel()[idx]
    np.testing.assert_allclose(got_dist, g["ds_headO"][0, 0]["dist"].ravel(), rtol=1e-12)
    for name in ("ZZ", "RR", "TT"):
        np.testing.assert_allclose(
            g["ds_data"][0, 0][name][:, idx], g["ds_dataO"][0, 0][name], rtol=1e-12
        )


def test_detrend_golden():
    g = load("wave_detrend.mat")
    y = pp.detrend_traces(g["dt_x"].ravel())
    np.testing.assert_allclose(y, g["dt_y"].ravel(), rtol=1e-10, atol=1e-12)


def test_getsnr_golden():
    g = load("wave_getsnr.mat")
    got = pp.snr(
        g["sn_trace"].ravel(), float(g["sn_ptime"].ravel()[0]), float(g["sn_srate"].ravel()[0])
    )
    np.testing.assert_allclose(got, float(g["sn_snr"].ravel()[0]), rtol=1e-10)


def test_dataresample_spline_golden():
    g = load("wave_dataresample.mat")
    out = pp.resample(
        g["rs_data"][0, 0]["ZZ"],
        g["rs_head"][0, 0]["lentrace"].ravel(),
        float(g["sr_old"].ravel()[0]),
        float(g["sr_new"].ravel()[0]),
        int(g["len_old"].ravel()[0]),
        int(g["len_new"].ravel()[0]),
        method="spline",
    )
    np.testing.assert_allclose(out, g["rs_dataO"][0, 0]["ZZ"], rtol=1e-10, atol=1e-12)


def test_resample_unsigned_lengths():
    """A trace within the tolerance stays as it is, also for unsigned lengths."""
    x = np.random.default_rng(0).standard_normal((100, 1))
    for dtype in (np.uint8, np.uint16, np.int64):
        out = pp.resample(x, np.array([98], dtype=dtype), 0.1, 0.1, 98, 100)
        np.testing.assert_array_equal(out, x)


def test_bandlimited_against_interpbl():
    """The run's resampler is band limited; report the error, do not fit it."""
    g = load("wave_interpbl.mat")
    out = pp.resample_trace(
        g["tt_old"].ravel(), g["ib_yold"].ravel(), g["tt_new"].ravel(), "bandlimited"
    )
    ref = g["ib_ynew"].ravel()
    err = np.sqrt(np.mean((out - ref) ** 2)) / np.sqrt(np.mean(ref**2))
    assert err < 0.02, f"band-limited vs interpbl rms {err:.4f}"


def test_shftwndo_window_golden():
    """Windows and padding, with the filter removed: exact."""
    gi = load("wave_shftwndo_inputs.mat")
    g = load("wave_shftwndo_nofilt.mat")
    d = gi["sh_data"][0, 0]
    R, T, Z, N, tt = pp.shift_window(
        d["ZZ"],
        d["RR"],
        d["TT"],
        float(gi["dt"].ravel()[0]),
        float(gi["nsewin"].ravel()[0]),
        float(gi["Ptime"].ravel()[0]),
        float(gi["includeNoise"].ravel()[0]),
        float(gi["timedur"].ravel()[0]),
        float(gi["timeshft"].ravel()[0]),
        filt=False,
    )
    for name, got, ref in (("R", R, "Rnf"), ("T", T, "Tnf"), ("Z", Z, "Znf"), ("N", N, "Nnf")):
        np.testing.assert_allclose(got, g[ref], rtol=1e-10, atol=1e-12, err_msg=name)
    np.testing.assert_allclose(tt, g["ttnf"].ravel(), rtol=1e-12)


def test_shftwndo_full_chain():
    """Full chain including MATLAB's highpass: bounded and reported."""
    gi = load("wave_shftwndo_inputs.mat")
    g = load("wave_shftwndo.mat")
    d = gi["sh_data"][0, 0]
    R, T, Z, N, tt = pp.shift_window(
        d["ZZ"],
        d["RR"],
        d["TT"],
        float(gi["dt"].ravel()[0]),
        float(gi["nsewin"].ravel()[0]),
        float(gi["Ptime"].ravel()[0]),
        float(gi["includeNoise"].ravel()[0]),
        float(gi["timedur"].ravel()[0]),
        float(gi["timeshft"].ravel()[0]),
        filt=True,
    )
    for got, ref in ((R, "R"), (T, "T"), (Z, "Z"), (N, "N")):
        assert np.corrcoef(got.ravel(), g[ref].ravel())[0, 1] > 0.95
        assert _relmax(got, g[ref]) < 0.35


def test_rotate_zne_golden():
    g = load("wave_rotate.mat")
    R, T = pp.rotate_zne_to_zrt(
        g["rw_N"], g["rw_E"], tuple(g["rw_cmpaz"].ravel()), float(g["rw_baz"].ravel()[0])
    )
    np.testing.assert_allclose(R, g["rw_R"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(T, g["rw_T"], rtol=1e-10, atol=1e-12)


def test_rotate_psv_golden():
    g = load("wave_psv.mat")
    P, S, H = pp.rotate_psv(
        g["pr_Z"],
        g["pr_R"],
        g["pr_T"],
        g["pr_rayp"].ravel(),
        float(g["pr_pvel"].ravel()[0]),
        float(g["pr_svel"].ravel()[0]),
        mode="as_run",
    )
    np.testing.assert_allclose(P, g["pr_P"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(S, g["pr_S"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(H, g["pr_H"], rtol=1e-10, atol=1e-12)


def test_rotate_lqt_golden():
    g = load("wave_lqt.mat")
    L, Q, T = pp.rotate_lqt(
        g["pr_Z"], g["pr_R"], g["pr_T"], g["pr_rayp"].ravel(), float(g["pr_pvel"].ravel()[0])
    )
    np.testing.assert_allclose(L, g["pr_L"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(Q, g["pr_Q"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(T, g["pr_T"], rtol=1e-10, atol=1e-12)


def test_highpass_design_matches_matlab():
    """The elliptic design (poles) matches MATLAB's ``highpass`` filter.

    MATLAB's ``highpass`` is a minimum-order elliptic IIR filter: passband
    ripple 0.1 dB, stopband 60 dB, steepness 0.85. The golden holds MATLAB's
    ``digitalFilter`` SOS matrix; the denominator rows (poles) must match. The
    section order differs, so the rows are sorted by their ``a1`` coefficient.
    """
    g = load("wave_highpass_sos.mat")
    fs = float(g["fs"].ravel()[0])
    fc = float(g["fc"].ravel()[0])
    sos = pp._highpass_sos(1.0 / fs, fc)
    ref = np.atleast_2d(g["sos"])
    a_mine = sos[np.argsort(sos[:, 4]), 3:6]
    a_ref = ref[np.argsort(ref[:, 4]), 3:6]
    np.testing.assert_allclose(a_mine, a_ref, rtol=1e-9, atol=1e-12)
    assert sos.shape[0] == ref.shape[0] == 4  # order 8


def test_highpass_golden_bounded():
    """MATLAB's highpass is not matched exactly; report the residual.

    The default is the order-4 Butterworth, the best of the standard families
    on this trace (18 percent rms). MATLAB's own design is elliptic (see the
    design test); its Python implementation is worse on the waveform (45
    percent) because MATLAB's per-section ``filtfilt`` scaling is internal to
    ``designfilt``. The effect on the receiver function is in the merge report.
    """
    g = load("wave_highpass.mat")
    fs = float(g["hp_fs"].ravel()[0])
    fc = float(g["hp_fc"].ravel()[0])
    y = pp.highpass(g["hp_x"].ravel(), 1.0 / fs, fc)
    ref = g["hp_y"].ravel()
    rms = np.sqrt(np.mean((y - ref) ** 2)) / np.sqrt(np.mean(ref**2))
    assert rms < 0.25, f"highpass rms {rms:.3f}"
    y_ell = pp.highpass(g["hp_x"].ravel(), 1.0 / fs, fc, design="matlab")
    assert not np.allclose(y, y_ell)
    with pytest.raises(ValueError, match="design"):
        pp.highpass(g["hp_x"].ravel(), 1.0 / fs, fc, design="nope")


def test_rotation_synthetic_known_azimuth():
    """A horizontal pulse along the back azimuth lands on R, not T."""
    n = 200
    baz = 37.0
    pulse = np.zeros(n)
    pulse[100] = 1.0
    # SAC back azimuth runs from the event to the station; radial is its
    # opposite (baz + 180), the reference's rotation angle.
    radial = baz + 180.0
    hor_n = pulse * np.cos(np.deg2rad(radial))
    hor_e = pulse * np.sin(np.deg2rad(radial))
    R, T = pp.rotate_zne_to_zrt(hor_n, hor_e, (0.0, 90.0), baz)
    assert R[100] == pytest.approx(1.0, abs=1e-12)
    assert abs(T[100]) < 1e-12
    # a pulse 90 degrees clockwise from radial lands on T
    hor_n = pulse * np.cos(np.deg2rad(radial + 90.0))
    hor_e = pulse * np.sin(np.deg2rad(radial + 90.0))
    R, T = pp.rotate_zne_to_zrt(hor_n, hor_e, (0.0, 90.0), baz)
    assert abs(R[100]) < 1e-12
    assert T[100] == pytest.approx(1.0, abs=1e-12)


def test_rotation_synthetic_incidence():
    """Known answers at the two ends of the slowness range.

    LQT is a rotation by the P incidence angle, so a P polarization
    (Z, R) = (cos i, sin i) with sin i = pvel * rayp lands entirely on L.
    PSV is Bostock and Rondenay's matrix, not a rotation; at zero slowness the
    corrected form gives P = Z/2 and S = R/2, so S equals R on the common
    scale. The as-run form divides ``vsr`` by ``qpvel`` and gives
    S = R * pvel / (2 svel) instead; that mode is tested separately.
    """
    pvel, svel = 7.5, 7.5 / 1.7
    rayp = 0.07
    phi = np.arcsin(pvel * rayp)
    z = np.cos(phi) * np.ones((10, 1))
    r = np.sin(phi) * np.ones((10, 1))
    t = np.zeros((10, 1))
    L, Q, _ = pp.rotate_lqt(z, r, t, [rayp], pvel)
    np.testing.assert_allclose(L, 1.0, atol=1e-12)
    np.testing.assert_allclose(Q, 0.0, atol=1e-12)
    P, S, H = pp.rotate_psv(z, r, t, [0.0], pvel, svel)
    np.testing.assert_allclose(P, z / 2.0, atol=1e-12)
    np.testing.assert_allclose(S, r / 2.0, atol=1e-12)
    np.testing.assert_allclose(H, t, atol=0)
    P_old, S_old, _ = pp.rotate_psv(z, r, t, [0.0], pvel, svel, mode="as_run")
    np.testing.assert_allclose(P_old, z / 2.0, atol=1e-12)
    np.testing.assert_allclose(S_old, r * pvel / (2.0 * svel), atol=1e-12)


def test_rotate_psv_modes_differ_only_in_the_s_coefficient():
    """``as_run`` and ``corrected`` share P and H and differ in S at p > 0."""
    pvel, svel = 7.5, 7.5 / 1.7
    rng = np.random.default_rng(7)
    z = rng.standard_normal((64, 2))
    r = rng.standard_normal((64, 2))
    t = rng.standard_normal((64, 2))
    rayp = [0.0, 0.06]
    P_c, S_c, H_c = pp.rotate_psv(z, r, t, rayp, pvel, svel)
    P_a, S_a, H_a = pp.rotate_psv(z, r, t, rayp, pvel, svel, mode="as_run")
    np.testing.assert_array_equal(P_c, P_a)
    np.testing.assert_array_equal(H_c, H_a)
    # At p = 0 the two differ: corrected S = R/2, as-run S = R pvel/(2 svel).
    np.testing.assert_allclose(S_c[:, 0], 0.5 * r[:, 0], atol=1e-12)
    np.testing.assert_allclose(S_a[:, 0], pvel / (2.0 * svel) * r[:, 0], atol=1e-12)
    assert not np.allclose(S_c[:, 1], S_a[:, 1])
    assert np.all(np.isfinite(S_c)) and np.all(np.isfinite(S_a))
    with pytest.raises(ValueError, match="mode"):
        pp.rotate_psv(z, r, t, rayp, pvel, svel, mode="bad")


def test_radial_positive_points_away_from_the_source():
    """A source due east with ground motion due east gives R = -1, T = 0.

    ``rotateWaveforms`` rotates by ``baz + 180 - cmpaz``, so radial is the
    direction away from the source. A wave from a source due east (baz = 90)
    moves the ground west; motion east is toward the source and must be
    negative on R. T (90 degrees clockwise from R, i.e. north) is zero.
    """
    n = 100
    pulse = np.zeros(n)
    pulse[50] = 1.0  # ground motion along +E (east)
    hor_n = np.zeros(n)
    hor_e = pulse.copy()
    R, T = pp.rotate_zne_to_zrt(hor_n, hor_e, (0.0, 90.0), 90.0)
    assert R[50] == pytest.approx(-1.0, abs=1e-12)
    assert abs(T[50]) < 1e-12
    # The opposite motion (away from the source, west) is positive on R.
    R2, T2 = pp.rotate_zne_to_zrt(-hor_n, -hor_e, (0.0, 90.0), 90.0)
    assert R2[50] == pytest.approx(1.0, abs=1e-12)
    assert abs(T2[50]) < 1e-12


def test_gather_decon_inputs_handover():
    """``Gather.decon_inputs()`` feeds ``deconvolve`` without a transpose.

    Both sides use ``samples x events``. A shape mismatch here is the layout
    layout fault: with ``events x samples`` the call either errors or mixes
    the axes when the two sizes happen to agree.
    """
    from crisprf import decon

    n_s, n_ev = 64, 4
    rng = np.random.default_rng(11)
    g = pp.Gather(
        R=rng.standard_normal((n_s, n_ev)),
        T=rng.standard_normal((n_s, n_ev)),
        Z=rng.standard_normal((n_s, n_ev)),
        N=np.zeros((n_s, n_ev)),
        dt=0.025,
        distance=np.array([40.0, 45.0, 50.0, 55.0]),
        slowness=np.array([0.070, 0.068, 0.066, 0.064]),
        back_azimuth=np.zeros(n_ev),
        time=0.025 * np.arange(n_s),
    )
    assert g.R.shape == (n_s, n_ev)
    assert g.nevents == n_ev and g.nsamples == n_s
    R, T, Z, N, dt, dist, slow = g.decon_inputs()
    assert R.shape == T.shape == Z.shape == N.shape == (n_s, n_ev)
    res = decon.deconvolve(
        *g.decon_inputs(),
        method="etmt",
        window=0.5,
        binedge=np.array([40.0, 50.0, 60.0]),
        deltabin=20.0,
    )
    assert res.rad_rf.shape[0] == n_s
    assert res.rad_rf.shape[1] == 2  # len(binedge) - 1
    assert np.all(np.isfinite(res.bin))


def test_allcomp_roundtrip(tmp_path):
    """Write and read the lab layout; fields and shapes survive."""
    n_ev, n_s = 3, 64
    rng = np.random.default_rng(3)
    g = pp.Gather(
        R=rng.standard_normal((n_s, n_ev)),
        T=rng.standard_normal((n_s, n_ev)),
        Z=rng.standard_normal((n_s, n_ev)),
        N=rng.standard_normal((n_s, n_ev)),
        dt=0.025,
        distance=np.array([30.0, 45.0, 60.0]),
        slowness=np.array([0.08, 0.07, 0.06]),
        back_azimuth=np.array([10.0, 90.0, 200.0]),
        time=0.025 * np.arange(n_s),
        snr=np.array([3.0, 5.0, 7.0]),
        ptime=120.0,
        extra={"L": rng.standard_normal((n_s, n_ev))},
    )
    path = tmp_path / "XX_TEST_allComp.mat"
    pp.write_allcomp(path, g)
    h = pp.read_allcomp(path)
    np.testing.assert_allclose(h.R, g.R, rtol=0, atol=0)
    np.testing.assert_allclose(h.N, g.N, rtol=0, atol=0)
    np.testing.assert_allclose(h.time, g.time, rtol=0, atol=0)
    np.testing.assert_allclose(h.distance, g.distance, rtol=0, atol=0)
    np.testing.assert_allclose(h.slowness, g.slowness, rtol=0, atol=0)
    np.testing.assert_allclose(h.back_azimuth, g.back_azimuth, rtol=0, atol=0)
    np.testing.assert_allclose(h.snr, g.snr, rtol=0, atol=0)
    np.testing.assert_allclose(h.extra["L"], g.extra["L"], rtol=0, atol=0)
    assert h.dt == pytest.approx(0.025)
    assert h.nevents == n_ev and h.nsamples == n_s


def test_getsnr_real_gather_selection():
    """Real gather (AU.ARPS): MATLAB's SNR and the events it selects."""
    g = load("wave_snr_real.mat")
    seg = np.atleast_2d(g["seg"])
    snrs = np.array([pp.snr(row, 113.0, 0.025) for row in seg])
    np.testing.assert_allclose(snrs, g["snrs"].ravel(), rtol=1e-10)
    keep = pp.select(
        np.full(snrs.size, 180.0),
        np.full(snrs.size, 60.0),
        snrs,
        (0.0, 360.0),
        (30.0, 90.0),
        (2.0, 100.0),
    )
    ref = np.flatnonzero(g["snrs"].ravel() >= 2.0)
    assert set(keep.tolist()) == set(ref.tolist())


REAL_ALLCOMP = os.environ.get("CRISPRF_ALLCOMP", "")


@pytest.mark.skipif(not REAL_ALLCOMP, reason="set CRISPRF_ALLCOMP to a lab _allComp.mat file")
def test_read_real_allcomp(tmp_path):
    """Read a real lab gather, write it, read it back unchanged."""
    g = pp.read_allcomp(REAL_ALLCOMP)
    assert g.nevents > 0 and g.nsamples > 0
    assert g.dt > 0
    path = tmp_path / "roundtrip_allComp.mat"
    pp.write_allcomp(path, g)
    h = pp.read_allcomp(path)
    for name in ("R", "T", "Z", "N"):
        np.testing.assert_array_equal(getattr(h, name), getattr(g, name))
    np.testing.assert_array_equal(h.time, g.time)
    np.testing.assert_array_equal(h.distance, g.distance)
    np.testing.assert_array_equal(h.slowness, g.slowness)
    np.testing.assert_array_equal(h.back_azimuth, g.back_azimuth)


# ---------------------------------------------------------------------------
# SAC files and ObsPy Streams (sac2matv3, loadsac3cRotSave)
# ---------------------------------------------------------------------------
from obspy import Stream, Trace, UTCDateTime  # noqa: E402
from obspy.core.util.attribdict import AttribDict  # noqa: E402


def _demo_data():
    import numpy as np
    from conftest import EXAMPLES

    return np.load(EXAMPLES / "waveforms_demo.npz")


def _demo_streams():
    d = _demo_data()
    streams = []
    for k in range(d["z"].shape[0]):
        traces = []
        for comp, key in (("Z", "z"), ("N", "n"), ("E", "e")):
            tr = Trace(data=d[key][k].copy())
            tr.stats.network = "CN"
            tr.stats.station = "GGN"
            tr.stats.location = "00"
            tr.stats.channel = f"BH{comp}"
            tr.stats.starttime = UTCDateTime("2020-01-01T00:00:00") + 3600 * k
            tr.stats.delta = float(d["dt"])
            tr.stats.sac = AttribDict()
            tr.stats.sac.t0 = 120.0
            tr.stats.sac.gcarc = float(d["dist"][k])
            tr.stats.sac.baz = float(d["baz"][k])
            tr.stats.sac.user0 = float(d["slow"][k]) * 6371.0
            tr.stats.sac.cmpaz = float(d["cmpaz"][k][0 if comp == "N" else 1])
            traces.append(tr)
        streams.append(Stream(traces))
    return d, streams


def _notebook06_arrays(d):
    import numpy as np

    dt = float(d["dt"])
    R, T, Z, N = [], [], [], []
    for k in range(d["z"].shape[0]):
        z = pp.detrend_traces(d["z"][k])
        n = pp.detrend_traces(d["n"][k])
        e = pp.detrend_traces(d["e"][k])
        r, t = pp.rotate_zne_to_zrt(n, e, tuple(d["cmpaz"][k]), float(d["baz"][k]))
        r, t, zz, nn, tt = pp.shift_window(
            z.reshape(-1, 1), r.reshape(-1, 1), t.reshape(-1, 1), dt,
            nsewin=60.0, ptime=120.0, include_noise=10.0, timedur=150.0,
            timeshift=0.0, filt=True,
        )
        R.append(r[:, 0])
        T.append(t[:, 0])
        Z.append(zz[:, 0])
        N.append(nn[:, 0])
    return (
        np.column_stack(R), np.column_stack(T), np.column_stack(Z),
        np.column_stack(N), tt,
    )


def test_read_sac_roundtrip(tmp_path):
    _, streams = _demo_streams()
    for tr in streams[0]:
        tr.write(str(tmp_path / f"{tr.stats.channel}.SAC"), format="SAC")
    st = pp.read_sac(tmp_path)
    assert len(st) == 3
    by_comp = {tr.stats.channel[-1]: tr for tr in st}
    original = {tr.stats.channel[-1]: tr for tr in streams[0]}
    for comp in ("Z", "N", "E"):
        np.testing.assert_allclose(by_comp[comp].data, original[comp].data, rtol=0, atol=0)
        assert by_comp[comp].stats.sac.gcarc == pytest.approx(
            original[comp].stats.sac.gcarc, rel=1e-6
        )
        assert by_comp[comp].stats.sac.baz == pytest.approx(
            original[comp].stats.sac.baz, rel=1e-6
        )
        assert by_comp[comp].stats.sac.t0 == pytest.approx(120.0, rel=1e-6)


def test_gather_from_stream_matches_notebook06():
    d, streams = _demo_streams()
    gather, rejected = pp.gather_from_stream(
        streams,
        before_p=120.0, after_p=150.0, include_noise=10.0, nsewin=60.0,
        timedur=150.0, filt=True, rotation="zrt",
        dist_range=(30.0, 90.0), snr_range=(0.0, 1.0e9),
    )
    assert rejected == []
    R, T, Z, N, tt = _notebook06_arrays(d)
    np.testing.assert_allclose(gather.R, R, rtol=0, atol=0)
    np.testing.assert_allclose(gather.T, T, rtol=0, atol=0)
    np.testing.assert_allclose(gather.Z, Z, rtol=0, atol=0)
    np.testing.assert_allclose(gather.N, N, rtol=0, atol=0)
    np.testing.assert_allclose(gather.time, tt, rtol=0, atol=0)
    np.testing.assert_allclose(gather.distance, d["dist"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(gather.slowness, d["slow"], rtol=1e-12, atol=0)


def test_gather_from_stream_groups_a_flat_stream_by_reference_time():
    _, streams = _demo_streams()
    flat = Stream()
    for tr in streams[0]:
        flat += tr
    gather, rejected = pp.gather_from_stream(
        flat, before_p=120.0, after_p=150.0, include_noise=10.0, nsewin=60.0,
        timedur=150.0, dist_range=(30.0, 90.0), snr_range=(0.0, 1.0e9),
    )
    assert rejected == []
    assert gather.nevents == 1


def test_gather_from_stream_unequal_rates():
    import numpy as np

    start = UTCDateTime("2020-01-01T00:00:00")
    wave = np.sin(np.arange(10800) * 0.02)
    z = Trace(data=wave[::2].copy())
    z.stats.channel = "BHZ"
    z.stats.starttime = start
    z.stats.delta = 0.05
    n = Trace(data=wave.copy())
    n.stats.channel = "BHN"
    n.stats.starttime = start
    n.stats.delta = 0.025
    e = Trace(data=wave.copy())
    e.stats.channel = "BHE"
    e.stats.starttime = start
    e.stats.delta = 0.025
    for tr in (z, n, e):
        tr.stats.sac = AttribDict()
        tr.stats.sac.t0 = 120.0
        tr.stats.sac.gcarc = 60.0
        tr.stats.sac.baz = 90.0
        tr.stats.sac.user0 = 0.06 * 6371.0
        tr.stats.sac.cmpaz = 0.0 if tr.stats.channel.endswith("N") else 90.0
    gather, rejected = pp.gather_from_stream(
        Stream([z, n, e]), before_p=120.0, after_p=150.0, include_noise=10.0,
        nsewin=60.0, timedur=150.0, dist_range=(30.0, 90.0), snr_range=(0.0, 1.0e9),
    )
    assert rejected == []
    assert gather.dt == pytest.approx(0.025)
    # shift_window pads the 150 s signal window (6000 samples) to 8192.
    assert gather.nsamples == 8192


def test_gather_from_stream_rejects_missing_gap_and_nan():
    import numpy as np

    _, streams = _demo_streams()
    base = streams[0]
    z, n, e = list(base)
    cases = [
        ([z, n], "missing component E"),
        ([z, z.copy(), n, e], "duplicate component"),
    ]
    bad = z.copy()
    data = np.array(bad.data, dtype=float)
    data[10] = np.nan
    bad.data = data
    cases.append(([bad, n, e], "NaN"))
    for traces, reason in cases:
        gather, rejected = pp.gather_from_stream(
            [Stream(traces)], before_p=120.0, after_p=150.0, include_noise=10.0,
            nsewin=60.0, timedur=150.0, dist_range=(30.0, 90.0), snr_range=(0.0, 1.0e9),
        )
        assert gather.nevents == 0
        assert len(rejected) == 1 and reason in rejected[0]["reason"]


def test_gather_from_stream_rejects_out_of_range_distance():
    _, streams = _demo_streams()
    for tr in streams[0]:
        tr.stats.sac.gcarc = 120.0
    gather, rejected = pp.gather_from_stream(
        [streams[0]], before_p=120.0, after_p=150.0, include_noise=10.0,
        nsewin=60.0, timedur=150.0, dist_range=(30.0, 90.0), snr_range=(0.0, 1.0e9),
    )
    assert gather.nevents == 0
    assert len(rejected) == 1 and "distance" in rejected[0]["reason"]
