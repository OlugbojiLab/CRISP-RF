"""Tests for the chain: defaults, the KMBL filter, notebook 06 and the CLI run."""

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio
from conftest import EXAMPLES, relmax

from crisprf import (
    DEFAULTS,
    deconvolve,
    filter_rf,
    kdiag_mask,
    make_bins,
    mig_pws,
    migrate_and_stack_rf,
    preprocess_events,
    receiver_functions,
    run,
    slowness_at_edges,
    srtis_trace,
)
from crisprf.preprocess import detrend_traces, rotate_zne_to_zrt, shift_window

QS_GJI = np.linspace(-3000.0, 3000.0, 400)
H_GJI = [31.0, 34.0, 0.0]
VP_GJI = [6.4, 8.1, 8.0]
VS_GJI = [3.85, 4.5, 4.3]


def test_defaults_match_a0():
    assert DEFAULTS["before_p"] == 120.0
    assert DEFAULTS["after_p"] == 300.0
    assert DEFAULTS["baz_range"] == (0.0, 360.0)
    assert DEFAULTS["dist_range"] == (30.0, 90.0)
    assert DEFAULTS["snr_range"] == (2.0, 100.0)
    assert DEFAULTS["nsewin"] == 90.0
    assert DEFAULTS["timedur"] == 120.0
    assert DEFAULTS["pvel"] == 7.5
    assert DEFAULTS["svel"] == pytest.approx(7.5 / 1.7)
    assert DEFAULTS["fcut"] == 1.5
    assert (DEFAULTS["binmin"], DEFAULTS["binmax"]) == (30.0, 80.0)
    assert (DEFAULTS["bindelta"], DEFAULTS["binwidth"]) == (1.0, 5.0)
    assert (DEFAULTS["taper_nw"], DEFAULTS["taper_k"]) == (2.5, 2)
    assert (DEFAULTS["qmin"], DEFAULTS["qmax"], DEFAULTS["nq"]) == (-3000.0, 3000.0, 400)
    assert (DEFAULTS["fmin"], DEFAULTS["fmax"]) == (0.0, 10.0)
    assert (DEFAULTS["mu"], DEFAULTS["alpha"]) == (50.0, 0.01)
    assert (DEFAULTS["tstep"], DEFAULTS["maxiter"]) == (0.5, 30)
    assert DEFAULTS["H"] == (31.0, 34.0, 0.0)
    assert DEFAULTS["Vp"] == (6.4, 8.1, 8.0)
    assert DEFAULTS["Vs"] == (3.85, 4.5, 4.3)
    assert DEFAULTS["target"] == 2
    assert DEFAULTS["twin"] == (0.0, 20.0)


def test_filter_rf_kmbl_matches_notebook02():
    g = sio.loadmat(EXAMPLES / "kmbl_gji_fig7_gather.mat")
    t = g["time"].ravel()
    d = g["radRF"].astype(float).T
    ray_p = g["bin"][:, 1]
    dt = t[1] - t[0]
    for i in range(d.shape[0]):
        d[i] = detrend_traces(d[i].reshape(-1, 1))[:, 0]

    K, _ = kdiag_mask(np.zeros((QS_GJI.size, t.size)), t, QS_GJI,
                      H_GJI, VP_GJI, VS_GJI, 2)
    R, _trace = srtis_trace(d.T, dt, ray_p, QS_GJI, fmin=0, fmax=10, mu=50,
                            alpha=0.01, tstep=0.5, maxiter=30, Kmask=K.T)

    got = filter_rf(
        g["radRF"].astype(float).T, t, ray_p,
        model={"H": H_GJI, "Vp": VP_GJI, "Vs": VS_GJI, "target": 2},
        solver="srtis", qs=QS_GJI, fmin=0, fmax=10, mu=50, alpha=0.01,
        tstep=0.5, maxiter=30, mask_band=(-50.0, 50.0), t_window=None,
    )
    assert relmax(got.model, R.mk1) < 1e-12
    assert relmax(got.m0, R.m0) < 1e-12
    assert relmax(got.masked_model, R.mk1 * K.T) < 1e-12
    assert relmax(got.rebuilt, R.dfilt.T) < 1e-12
    raw_stack, _ = migrate_and_stack_rf(d, t, ray_p, H_GJI, VP_GJI, VS_GJI, 2)
    assert relmax(got.stack, raw_stack) < 1e-12
    pws, _, _ = mig_pws(d, R.dfilt.T, t, ray_p, H_GJI, VP_GJI, VS_GJI, 2)
    assert relmax(got.pws, pws) < 1e-12


def _demo_streams():
    from obspy import Stream, Trace, UTCDateTime
    from obspy.core.util.attribdict import AttribDict

    d = np.load(EXAMPLES / "waveforms_demo.npz")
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


def test_preprocess_events_matches_notebook06():
    d, streams = _demo_streams()
    gather, rejected = preprocess_events(
        streams, before_p=120.0, after_p=150.0, include_noise=10.0,
        nsewin=60.0, timedur=150.0, snr_range=(0.0, 1.0e9),
    )
    assert rejected == []
    dt = float(d["dt"])
    R, T, Z, N = [], [], [], []
    for k in range(d["z"].shape[0]):
        z = detrend_traces(d["z"][k])
        n = detrend_traces(d["n"][k])
        e = detrend_traces(d["e"][k])
        r, t = rotate_zne_to_zrt(n, e, tuple(d["cmpaz"][k]), float(d["baz"][k]))
        r, t, zz, nn, _ = shift_window(
            z.reshape(-1, 1), r.reshape(-1, 1), t.reshape(-1, 1), dt,
            nsewin=60.0, ptime=120.0, include_noise=10.0, timedur=150.0,
            timeshift=0.0, filt=True,
        )
        R.append(r[:, 0])
        T.append(t[:, 0])
        Z.append(zz[:, 0])
        N.append(nn[:, 0])
    np.testing.assert_array_equal(gather.R, np.column_stack(R))
    np.testing.assert_array_equal(gather.T, np.column_stack(T))
    np.testing.assert_array_equal(gather.Z, np.column_stack(Z))
    np.testing.assert_array_equal(gather.N, np.column_stack(N))


def test_receiver_functions_matches_notebook06():
    d, streams = _demo_streams()
    gather, _ = preprocess_events(
        streams, before_p=120.0, after_p=150.0, include_noise=10.0,
        nsewin=60.0, timedur=150.0, snr_range=(0.0, 1.0e9),
    )
    table = make_bins(gather.distance, gather.slowness, 30.0, 90.0, 1.0, 8.0)
    expected = deconvolve(
        *gather.decon_inputs(), method="etmt", window=10.0, overlap=0.75,
        fcut=1.5, binedge=table.distance_edges, deltabin=8.0,
    )
    got = receiver_functions(
        gather, method="etmt", fcut=1.5, window=10.0, overlap=0.75,
        p=2.5, k=2, binmin=30.0, binmax=90.0, bindelta=1.0, binwidth=8.0,
    )
    # Both calls run the same chain. On Apple chips with NumPy 1.26 the two
    # runs differ by rounding (7e-16), so the limit is 1e-12 of the largest
    # value. NaNs must be in the same places.
    for name in ("rad_rf", "trans_rf", "var_r", "var_t"):
        want = getattr(expected, name)
        np.testing.assert_allclose(
            getattr(got, name), want,
            rtol=0, atol=1e-12 * np.nanmax(np.abs(want)), err_msg=name,
        )
    np.testing.assert_array_equal(got.time, expected.time)
    np.testing.assert_array_equal(got.bin[:, 0], expected.bin[:, 0])
    # decon_inputs passes the slowness positionally, so notebook 06 also fills
    # the bin slowness column; the two must be identical.
    np.testing.assert_array_equal(got.bin[:, 1], expected.bin[:, 1])
    np.testing.assert_allclose(
        got.bin[:, 1],
        slowness_at_edges(gather.distance, gather.slowness, table.distance_edges),
        rtol=1e-12,
    )


def test_receiver_functions_etmt_needs_a_window():
    _, streams = _demo_streams()
    gather, _ = preprocess_events(
        streams, before_p=120.0, after_p=150.0, include_noise=10.0,
        nsewin=60.0, timedur=150.0, snr_range=(0.0, 1.0e9),
    )
    with pytest.raises(ValueError, match="window"):
        receiver_functions(gather, method="etmt", fcut=1.5)


def test_run_from_config_repository_data(tmp_path):
    cfg = {
        "name": "kmbl",
        "output_dir": str(tmp_path),
        "source": {"rf_file": str(EXAMPLES / "kmbl_gji_fig7_gather.mat")},
        "params": {"filter_twin": None},
    }
    result = run(cfg)
    from pathlib import Path

    for path in (result.rf_path, result.filtered_path, result.params_path):
        assert Path(path).is_file()
    for path in result.figures.values():
        assert Path(path).is_file()
    assert set(result.figures) == {"rf", "radon", "stack"}
    record = json.loads(open(result.params_path, encoding="utf-8").read())
    assert record["filter"]["solver"] == "srtis"
    assert record["filter"]["mask_band"] == [-50.0, 50.0]
    assert record["rejected"] == []
    assert record["figure"]["crust"] is None, "no default earth model for the figure"
    assert result.decon is not None and result.decon.rad_rf.shape == (1001, 80)


def test_run_with_crust_draws_and_records_the_predicted_lines(tmp_path):
    cfg = {
        "name": "crust",
        "output_dir": str(tmp_path),
        "source": {"rf_file": str(EXAMPLES / "kmbl_gji_fig7_gather.mat")},
        "params": {"filter_twin": None},
        "crust": {"H": [31.0, 34.0, 0.0], "Vp": [6.4, 8.1, 8.0],
                  "Vs": [3.85, 4.5, 4.3]},
    }
    result = run(cfg)
    record = json.loads(open(result.params_path, encoding="utf-8").read())
    assert record["figure"]["crust"]["H"] == [31.0, 34.0, 0.0]
    assert record["figure"]["crust"]["target"] == 1, "the Moho is the default target"
    assert Path(result.figures["rf"]).is_file()


def test_run_preset_leaves_a_choice_open(tmp_path):
    cfg = {
        "name": "open",
        "output_dir": str(tmp_path),
        "preset": "jgr2024",
        "source": {"rf_file": str(EXAMPLES / "kmbl_gji_fig7_gather.mat")},
        "params": {"filter_twin": None, "lam": 0.8},
    }
    with pytest.raises(ValueError, match="leaves model open"):
        run(cfg)


def test_preset_supplies_solver_and_mask(tmp_path):
    """The GJI preset records both, so no explicit value is needed."""
    cfg = {
        "name": "gji",
        "output_dir": str(tmp_path),
        "preset": "gji2023",
        "source": {"rf_file": str(EXAMPLES / "kmbl_gji_fig7_gather.mat")},
        "params": {"filter_twin": None},
    }
    result = run(cfg)
    assert result.filtered.params["solver"] == "srtis"
    assert result.filtered.params["mask_band"] == [-50.0, 50.0]


def test_run_saves_radon_and_pws_matches_notebook02(tmp_path):
    """The run keeps the Radon products, and the SRTIS PWS trough is 12.550 s.

    Notebook 02 (``02_srtis_step_by_step_KMBL.ipynb``) finds the migrated PWS
    trough of the SRTIS result at 12.550 s in the 11-14 s window; its own
    tolerance is one sample, 0.025 s.
    """
    from pathlib import Path

    cfg = {
        "name": "kmbl",
        "output_dir": str(tmp_path),
        "source": {"rf_file": str(EXAMPLES / "kmbl_gji_fig7_gather.mat")},
        "params": {"filter_twin": None},
    }
    result = run(cfg)
    assert result.radon_path and Path(result.radon_path).is_file()
    z = np.load(result.radon_path)
    for key in ("model", "m0", "mask", "tau", "q", "stack", "filtered_stack", "pws"):
        assert key in z, f"{key} missing from {result.radon_path}"
    tau, q, pws = z["tau"], z["q"], z["pws"]
    assert z["model"].shape == (tau.size, q.size)
    assert z["mask"].shape == (q.size, tau.size)
    assert z["stack"].shape == tau.shape
    assert z["filtered_stack"].shape == tau.shape
    assert pws.shape == tau.shape
    win = (tau > 11.0) & (tau < 14.0)
    trough = float(tau[win][np.argmin(pws[win])])
    assert abs(trough - 12.550) <= 0.025


KMBL_RF = EXAMPLES / "kmbl_gji_fig7_gather.mat"
CN_ULM_RF = EXAMPLES / "cn_ulm_RF.mat"
CN_ULM_MODEL = {
    "H": [2.8, 14.83, 13.18, 120.0, 0.0],
    "Vp": [5.0, 6.10, 6.50, 6.90, 8.15],
    "Vs": [2.85, 3.53, 3.71, 3.93, 4.52],
    "target": 4,
}
CN_ULM_GUIDE = {
    "solver": "srtfista", "lam": 1.0,
    "mask_band": [-10.0, 300.0], "mask_time_range": [6.0, 35.0],
    "mask_amplitude": "negative",
    "qmin": -800.0, "qmax": 800.0, "nq": 600,
    "filter_twin": [6.0, 35.0], "detrend": False, "seed": 1,
    "rebuild_mode": "as_run", "mu": 50.0, "fmin": 0.0, "fmax": 10.0,
    "maxiter": 30, "order": 2, **CN_ULM_MODEL,
}


def test_run_unknown_param_key_fails(tmp_path):
    cfg = {
        "name": "bogus",
        "output_dir": str(tmp_path),
        "source": {"rf_file": str(KMBL_RF)},
        "params": {"filter_twin": None, "not_a_key": 1},
    }
    with pytest.raises(ValueError, match="not_a_key"):
        run(cfg)


def test_run_incomplete_model_fails(tmp_path):
    for params, match in (
        ({"H": [20.0, 0.0]}, "together"),
        ({"H": [20.0, 0.0], "Vp": [6.0, 8.0]}, "together"),
        ({"H": [20.0, 0.0], "Vp": [6.0, 8.0], "Vs": [3.5]}, "same length"),
        ({"H": [20.0, 0.0], "Vp": [6.0, 8.0], "Vs": [3.5, 4.4], "target": 3},
         "target"),
    ):
        cfg = {
            "name": "bad",
            "output_dir": str(tmp_path),
            "source": {"rf_file": str(KMBL_RF)},
            "params": {"filter_twin": None, **params},
        }
        with pytest.raises(ValueError, match=match):
            run(cfg)


def test_run_params_model_reaches_the_mask(tmp_path):
    model = {"H": [20.0, 0.0], "Vp": [6.0, 8.0], "Vs": [3.5, 4.4], "target": 1}
    cfg = {
        "name": "model",
        "output_dir": str(tmp_path),
        "source": {"rf_file": str(KMBL_RF)},
        "params": {"filter_twin": None, **model},
    }
    result = run(cfg)
    record = json.loads(open(result.params_path, encoding="utf-8").read())
    assert record["filter"]["model"] == model
    assert record["defaults"]["H"] == model["H"]
    assert record["defaults"]["target"] == 1

    g = sio.loadmat(KMBL_RF)
    t = g["time"].ravel()
    qs = np.linspace(DEFAULTS["qmin"], DEFAULTS["qmax"], DEFAULTS["nq"])
    custom, _ = kdiag_mask(np.zeros((qs.size, t.size)), t, qs,
                           model["H"], model["Vp"], model["Vs"], model["target"])
    default, _ = kdiag_mask(np.zeros((qs.size, t.size)), t, qs,
                            list(DEFAULTS["H"]), list(DEFAULTS["Vp"]),
                            list(DEFAULTS["Vs"]), DEFAULTS["target"])
    assert not np.array_equal(custom, default)
    np.testing.assert_array_equal(result.filtered.mask, custom)
    assert not np.array_equal(result.filtered.mask, default)


def test_run_params_detrend_and_seed_reach_the_filter(tmp_path):
    def once(name, detrend, seed):
        cfg = {
            "name": name,
            "output_dir": str(tmp_path),
            "source": {"rf_file": str(KMBL_RF)},
            "params": {"filter_twin": None, "solver": "srtfista", "lam": 0.8,
                       "detrend": detrend, "seed": seed},
        }
        return run(cfg)

    a = once("detrended", True, 7)
    b = once("raw", False, 7)
    record = json.loads(open(a.params_path, encoding="utf-8").read())
    assert record["filter"]["detrend"] is True
    assert record["filter"]["seed"] == 7
    assert not np.array_equal(a.filtered.model, b.filtered.model), \
        "detrend must change the model"

    cfg = {
        "name": "noseed",
        "output_dir": str(tmp_path),
        "source": {"rf_file": str(KMBL_RF)},
        "params": {"filter_twin": None, "solver": "srtfista", "lam": 0.8},
    }
    with pytest.raises(ValueError, match="seed"):
        run(cfg)


def test_run_preprocess_params_reach_gather_from_stream(tmp_path, monkeypatch):
    from crisprf import pipeline as P

    seen = {}

    class _Stop(Exception):
        pass

    def fake_gather(streams, **kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(P, "read_sac", lambda path: ["dummy"])
    monkeypatch.setattr(P, "gather_from_stream", fake_gather)
    given = {
        "before_p": 100.0, "after_p": 250.0, "include_noise": 8.0,
        "nsewin": 80.0, "timedur": 110.0, "timeshift": 0.5,
        "baz_range": [10.0, 350.0], "dist_range": [35.0, 85.0],
        "snr_range": [3.0, 90.0], "pvel": 6.9, "svel": 4.0,
    }
    cfg = {"source": {"sac_dir": "unused"}, "params": given}
    with pytest.raises(_Stop):
        P.run(cfg)
    for key, value in given.items():
        assert seen[key] == value, key


def test_run_figure_params_reach_the_plots(tmp_path, monkeypatch):
    import crisprf.plot as plot

    seen = {}
    for name in ("gather_figure", "radon_image", "stack_panel"):
        original = getattr(plot, name)

        def wrap(*args, _name=name, _original=original, **kwargs):
            seen[_name] = kwargs
            return _original(*args, **kwargs)

        monkeypatch.setattr(plot, name, wrap)
    cfg = {
        "name": "fig",
        "output_dir": str(tmp_path),
        "source": {"rf_file": str(KMBL_RF)},
        "params": {"filter_twin": None, "twin": [2.0, 18.0],
                   "qwin": [-300.0, 300.0]},
    }
    run(cfg)
    assert tuple(seen["gather_figure"]["t_window"]) == (2.0, 18.0)
    assert tuple(seen["radon_image"]["q_window"]) == (-300.0, 300.0)
    assert tuple(seen["stack_panel"]["t_window"]) == (2.0, 18.0)


def test_cn_ulm_guide_config_known_answer(tmp_path):
    """The Section 6.1 config reproduces notebook 08: 16.27 s, 3.9 per cent.

    The percentage is measured as the notebook measures it, against the
    largest stack amplitude in 3-6 s of the input receiver functions.
    """
    cfg = {
        "name": "cn_ulm",
        "output_dir": str(tmp_path),
        "source": {"rf_file": str(CN_ULM_RF)},
        "params": dict(CN_ULM_GUIDE),
    }
    result = run(cfg)
    record = json.loads(open(result.params_path, encoding="utf-8").read())
    assert record["filter"]["model"] == CN_ULM_MODEL
    assert int(np.load(result.radon_path)["mask"].sum()) == 3773

    rf = sio.loadmat(CN_ULM_RF)
    t_in = rf["time"].ravel()
    moho = rf["radRF"].astype(float).mean(1)[(t_in > 3.0) & (t_in < 6.0)].max()
    out = sio.loadmat(result.filtered_path)
    t = out["time"].ravel()
    stack = out["radRF"].astype(float).mean(1)
    j = int(stack.argmin())
    assert abs(t[j] - 16.27) <= 0.05, f"trough at {t[j]:.2f} s"
    assert abs(-100.0 * stack[j] / moho - 3.9) <= 0.2, \
        f"trough is {-100.0 * stack[j] / moho:.2f} per cent of the Moho"


def test_cn_ulm_guide_config_file_matches():
    """The YAML shipped with the examples is the config the test runs."""
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((EXAMPLES.parent / "cn_ulm_config.yaml").read_text(encoding="utf-8"))
    assert cfg["source"]["rf_file"] == "data/cn_ulm_RF.mat"
    assert cfg["params"] == CN_ULM_GUIDE
    assert cfg["crust"] == {"H": [35.0, 0.0], "Vp": [6.5, 8.15],
                            "Vs": [3.71, 4.52], "target": 1}


def test_run_decon_params_reach_receiver_functions(tmp_path, monkeypatch):
    from crisprf import pipeline as P

    seen = {}

    class _Stop(Exception):
        pass

    def fake_receiver_functions(gather, **kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(P, "read_allcomp", lambda path: object())
    monkeypatch.setattr(P, "receiver_functions", fake_receiver_functions)
    given = {
        "decon": "etmt", "decon_window": 10.0, "fcut": 1.2,
        "overlap": 0.5, "taper_nw": 3.5, "taper_k": 3,
        "binmin": 32.0, "binmax": 78.0, "bindelta": 2.0, "binwidth": 7.0,
    }
    cfg = {"source": {"gather_file": "unused"}, "params": given}
    with pytest.raises(_Stop):
        P.run(cfg)
    assert seen["method"] == "etmt"
    assert seen["fcut"] == 1.2
    assert seen["window"] == 10.0
    assert seen["overlap"] == 0.5
    assert seen["p"] == 3.5
    assert seen["k"] == 3
    assert (seen["binmin"], seen["binmax"], seen["bindelta"], seen["binwidth"]) == \
        (32.0, 78.0, 2.0, 7.0)


def test_run_filter_params_reach_filter_rf(tmp_path, monkeypatch):
    from crisprf import pipeline as P

    seen = {}

    class _Stop(Exception):
        pass

    def fake_filter_rf(*args, **kw):
        seen.update(kw)
        seen["args"] = args
        raise _Stop

    monkeypatch.setattr(P, "filter_rf", fake_filter_rf)
    given = {
        "solver": "srtfista", "lam": 1.0,
        "qmin": -900.0, "qmax": 900.0, "nq": 500,
        "fmin": 0.1, "fmax": 9.0, "mu": 40.0, "alpha": 0.02,
        "tstep": 0.4, "maxiter": 25, "order": 3,
        "mask_band": [-20.0, 250.0], "mask_amplitude": "negative",
        "mask_time_range": [5.0, 30.0], "rebuild_mode": "corrected",
        "filter_twin": [1.0, 25.0], "detrend": False, "seed": 3,
    }
    cfg = {
        "name": "filter",
        "output_dir": str(tmp_path),
        "source": {"rf_file": str(KMBL_RF)},
        "params": given,
    }
    with pytest.raises(_Stop):
        P.run(cfg)
    assert seen["model"] == {"H": [31.0, 34.0, 0.0], "Vp": [6.4, 8.1, 8.0],
                             "Vs": [3.85, 4.5, 4.3], "target": 2}
    for key, value in given.items():
        if key == "filter_twin":
            assert seen["t_window"] == value
        else:
            assert seen[key] == value, key


# --- lam_frac: the penalty as a fraction of the data -----------------

def _assert_same(got, want):
    """Equal to rounding: two runs may differ in the last bits on some machines."""
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10 * np.max(np.abs(want)))


def _cn_ulm_kwargs():
    p = dict(CN_ULM_GUIDE)
    return dict(
        solver=p["solver"], lam=p["lam"], qmin=p["qmin"], qmax=p["qmax"],
        nq=p["nq"], fmin=p["fmin"], fmax=p["fmax"], mu=p["mu"],
        maxiter=p["maxiter"], mask_band=tuple(p["mask_band"]),
        mask_amplitude=p["mask_amplitude"],
        mask_time_range=tuple(p["mask_time_range"]), order=p["order"],
        rebuild_mode=p["rebuild_mode"], t_window=tuple(p["filter_twin"]),
        detrend=p["detrend"], seed=p["seed"],
    )


def _cn_ulm_gather():
    rf = sio.loadmat(CN_ULM_RF)
    return rf["time"].ravel(), rf["radRF"].astype(float).T, rf["bin"][:, 1]


def _cn_ulm_filter(**overrides):
    t, d, rayp = _cn_ulm_gather()
    kw = _cn_ulm_kwargs()
    kw.update(overrides)
    return filter_rf(d, t, rayp, model=CN_ULM_MODEL, **kw)


def _peak_atd(d, dt, rayP, q, flow, fhigh, order=2):
    from crisprf.radon import adjoint, parabolic_kernel
    from crisprf.sparse import _band_edges, _nfft_for

    d = np.asarray(d, dtype=float)
    nt = d.shape[0]
    nfft = _nfft_for(nt)
    kernel = parabolic_kernel(rayP, q, nfft, dt, order)
    D = np.fft.fft(d, nfft, axis=0)
    ilow, ihigh = _band_edges(nfft, dt, flow, fhigh)
    return float(np.max(np.abs(adjoint(kernel, D, nt, ilow, ihigh)[1])))


def _cn_ulm_peak(d=None):
    from crisprf.pipeline import _cut

    t, rad, rayp = _cn_ulm_gather()
    idx = _cut(t, (6.0, 35.0))
    dc = rad if d is None else d
    qs = np.linspace(-800.0, 800.0, 600)
    return _peak_atd(dc[:, idx].T, float(t[idx][1] - t[idx][0]), rayp, qs,
                     0.0, 10.0, 2)


def test_cn_ulm_lam_frac_gives_the_documented_trough_and_replays_by_lam():
    """0.8 on the CN.ULM gather is lam_frac 0.21479; the recorded lam replays it."""
    peak = _cn_ulm_peak()
    frac = 0.8 / peak
    assert frac == pytest.approx(0.2147914814, rel=1e-8)

    r = _cn_ulm_filter(lam=None, lam_frac=frac)
    assert r.params["lam"] == pytest.approx(0.8, rel=1e-14)
    assert r.params["lam_frac"] == frac
    j = int(np.argmin(r.rebuilt.mean(axis=0)))
    assert abs(r.t[j] - 16.27) <= 0.05, f"trough at {r.t[j]:.3f} s"

    again = _cn_ulm_filter(lam=r.params["lam"])
    _assert_same(again.model, r.model)
    _assert_same(again.filtered_stack, r.filtered_stack)

    t, d, rayp = _cn_ulm_gather()
    scaled = d / np.max(np.abs(d))
    kw = _cn_ulm_kwargs()
    kw.update(lam=None, lam_frac=frac)
    rs = filter_rf(scaled, t, rayp, model=CN_ULM_MODEL, **kw)
    js = int(np.argmin(rs.rebuilt.mean(axis=0)))
    assert abs(rs.t[js] - r.t[j]) < 1e-9, (rs.t[js], r.t[j])


def test_filter_rf_lam_frac_overrides_a_preset_lam():
    from dataclasses import replace

    from crisprf.presets import get_preset

    preset = replace(get_preset("jgr2024"), lam=1.0)
    g = sio.loadmat(KMBL_RF)
    t = g["time"].ravel()
    d = g["radRF"].astype(float).T
    rayp = g["bin"][:, 1]
    qs = np.linspace(-800.0, 800.0, 200)
    kw = dict(
        model={"H": [31.0, 34.0, 0.0], "Vp": [6.4, 8.1, 8.0],
               "Vs": [3.85, 4.5, 4.3], "target": 2},
        preset=preset, qs=qs, mask_band=(-10.0, 300.0),
        mask_amplitude="negative", mask_time_range=(6.0, 35.0),
        t_window=None, detrend=False, rebuild_mode="corrected", seed=1,
    )
    frac = 0.05
    r = filter_rf(d, t, rayp, lam_frac=frac, **kw)
    peak = _peak_atd(d.T, float(t[1] - t[0]), rayp, qs, 0.0, 10.0, 2)
    assert r.params["lam"] == pytest.approx(frac * peak, rel=1e-14)
    assert r.params["lam"] != 1.0
    assert r.params["lam_frac"] == frac
    assert r.params["preset"] == "jgr2024"


def test_filter_rf_lam_frac_refusals():
    g = sio.loadmat(KMBL_RF)
    t = g["time"].ravel()
    d = g["radRF"].astype(float).T
    rayp = g["bin"][:, 1]
    common = dict(model={"H": [31.0, 34.0, 0.0], "Vp": [6.4, 8.1, 8.0],
                         "Vs": [3.85, 4.5, 4.3], "target": 2},
                  solver="srtis", t_window=None)
    with pytest.raises(ValueError, match="lam_frac applies to SRTFISTA only"):
        filter_rf(d, t, rayp, lam_frac=0.05, **common)
    with pytest.raises(ValueError, match=r"lam=.*lam_frac"):
        filter_rf(d, t, rayp, lam=0.8, lam_frac=0.05,
                  **dict(common, solver="srtfista", seed=1))


def test_run_lam_frac_works_reports_and_replays(tmp_path):
    both = {
        "name": "both",
        "output_dir": str(tmp_path / "both"),
        "source": {"rf_file": str(KMBL_RF)},
        "params": {"filter_twin": None, "solver": "srtfista", "lam": 0.8,
                   "lam_frac": 0.05, "seed": 1},
    }
    with pytest.raises(ValueError, match=r"lam=.*lam_frac"):
        run(both)

    base = {
        "source": {"rf_file": str(KMBL_RF)},
        "params": {"filter_twin": None, "solver": "srtfista",
                   "lam_frac": 0.05, "seed": 1},
    }
    r1 = run(dict(base, name="frac", output_dir=str(tmp_path / "a")))
    rec1 = json.loads(open(r1.params_path, encoding="utf-8").read())
    lam = rec1["filter"]["lam"]
    assert rec1["filter"]["lam_frac"] == 0.05
    assert lam > 0.0

    cfg2 = dict(base, name="lam", output_dir=str(tmp_path / "b"),
                params={"filter_twin": None, "solver": "srtfista",
                        "lam": lam, "seed": 1})
    r2 = run(cfg2)
    rec2 = json.loads(open(r2.params_path, encoding="utf-8").read())
    assert rec2["filter"]["lam"] == lam
    assert rec2["filter"]["lam_frac"] is None
    z1 = np.load(r1.radon_path)
    z2 = np.load(r2.radon_path)
    _assert_same(z1["model"], z2["model"])
    _assert_same(z1["filtered_stack"], z2["filtered_stack"])
