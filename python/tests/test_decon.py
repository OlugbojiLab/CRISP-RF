"""Golden tests for :mod:`crisprf.decon`.

Every case is a same-input comparison against a MATLAB R2022a output stored in
``tests/data``: the ``.mat`` file holds the exact inputs and outputs of one
reference call. The relative tolerance is ``1e-6`` (the frozen tolerance);
complex arrays are compared as complex and the variances are checked too.

The goldens are compressed MATLAB v7 files. Driver inputs that several methods
share are stored once (``decon_shared_inputs.mat`` for the TA_034A set,
``decon_damped_inputs.mat`` for the 1U_JGPD set); each method file holds its
parameters and outputs. An HDF5 fallback stays for an older v7.3 file.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

from crisprf import decon

try:
    import h5py
except ImportError:  # pragma: no cover - only an older v7.3 golden needs it
    h5py = None

DATA = Path(__file__).resolve().parent / "data"
RTOL = 1e-6


def _hdf5_value(dset):
    """Convert one HDF5 dataset to the MATLAB-oriented NumPy value."""
    a = dset[()]
    if a.dtype.names and set(a.dtype.names) >= {"real", "imag"}:
        a = a["real"] + 1j * a["imag"]
    elif a.dtype == np.uint16:
        return "".join(chr(int(c)) for c in a.ravel())
    else:
        a = np.asarray(a)
    return a.T if a.ndim == 2 else a


def _hdf5_group(group):
    out = {}
    for key in group:
        if key == "#refs#":
            continue
        obj = group[key]
        out[key] = _hdf5_group(obj) if isinstance(obj, h5py.Group) else _hdf5_value(obj)
    return out


def _convert(x):
    if hasattr(x, "_fieldnames"):
        return {f: _convert(getattr(x, f)) for f in x._fieldnames}
    return x


def load(name: str) -> dict:
    """Load a golden, converting MATLAB structs to nested dicts."""
    path = DATA / name
    try:
        raw = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    except NotImplementedError:
        if h5py is None:
            raise
        with h5py.File(path, "r") as h:
            return _hdf5_group(h)
    return {k: _convert(v) for k, v in raw.items() if not k.startswith("__")}


def relmax(got, want) -> float:
    """Relative max difference, ``max|got-want| / max|want|``, flattened."""
    got = np.asarray(got).ravel()
    want = np.asarray(want).ravel()
    return float(np.max(np.abs(got - want)) / np.max(np.abs(want)))


def scalar(x) -> float:
    return float(np.ravel(x)[0])


def assert_errors(errors: dict, name: str) -> None:
    """Every field within ``RTOL``; the message lists all the errors obtained."""
    bad = {k: v for k, v in errors.items() if not (np.isfinite(v) and v < RTOL)}
    assert not bad, f"{name}: errors over {RTOL:g}: {errors}"


def driver_inputs(name: str) -> dict:
    """Shared input set for a driver golden (stored once, not per method)."""
    shared = "decon_damped_inputs.mat" if "damped" in name else "decon_shared_inputs.mat"
    return load(shared)["inputs"]


def run_driver(name: str, method: str, nscale: str = "stored"):
    """Run one driver golden and return ``(errors, result)``."""
    g = load(name)
    inp, out, par = driver_inputs(name), g["outputs"], g["params"]
    dt = scalar(inp["Dt"])
    bp = np.ravel(inp["binparams"]).astype(float)
    binedge = np.arange(bp[0], bp[1] + 0.5 * bp[2], bp[2])
    kwargs = dict(
        dt=dt,
        method=method,
        binedge=binedge,
        deltabin=float(bp[3]),
        dist=np.ravel(inp["dist"]),
        rayp=np.ravel(inp["rayp"]),
    )
    if "taperWin" in par:
        kwargs["window"] = scalar(par["taperWin"])
        kwargs["overlap"] = scalar(par["olap"])
    if "Fcut" in par:
        kwargs["fcut"] = scalar(par["Fcut"])
    if method in ("etmt_damped", "etmt_se_damped"):
        kwargs["nscale"] = None if nscale == "ratio" else scalar(par["nscale"])

    res = decon.deconvolve(inp["R"], inp["T"], inp["Z"], inp["N"], **kwargs)
    errors = {}
    for key, got in (
        ("time", res.time),
        ("bin", res.bin),
        ("radRF", res.rad_rf),
        ("transRF", res.trans_rf),
        ("varR", res.var_r),
        ("varT", res.var_t),
    ):
        if key in out:
            errors[key] = relmax(got, out[key])
    if "nratio_per_wave" in out:
        errors["nratio"] = relmax(res.nratio, out["nratio_per_wave"])
    return errors, res


def run_single_event(name: str, method: str, nscale: str = "stored"):
    """Run one single-event core golden and return ``(errors, result)``."""
    g = load(name)
    inp, out = g["inputs"], g["outputs"]
    kwargs = dict(dt=scalar(inp["Dt"]), method=method)
    if "taperWin" in inp:
        kwargs["window"] = scalar(inp["taperWin"])
        kwargs["overlap"] = scalar(inp["olap"])
    if method in ("etmt_damped", "etmt_se_damped"):
        kwargs["nscale"] = None if nscale == "ratio" else scalar(inp["nscale"])

    res = decon.deconvolve(inp["R"], inp["T"], inp["Z"], inp["N"], **kwargs)
    assert np.iscomplexobj(res.rad_rf), "the single-event core returns a complex spectrum"
    assert np.iscomplexobj(res.trans_rf)
    errors = {}
    for key, got in (
        ("time", res.time),
        ("radRF", res.rad_rf),
        ("transRF", res.trans_rf),
        ("varR", res.var_r),
        ("varT", res.var_t),
        ("SZZ", res.szz),
        ("S0", res.s0),
    ):
        if key in out and got is not None:
            errors[key] = relmax(got, out[key])
    return errors, res


def test_slepian_tapers_both_branches():
    g = load("decon_sleptap.mat")
    out = g["outputs"]
    for m in (400, 800):
        psi, lam = decon.slepian_tapers(m, 2.5, 2)
        assert psi.shape == (m, 2)
        assert relmax(psi, out[f"PSI{m}"]) < RTOL
        assert relmax(lam, out[f"lambda{m}"]) < RTOL


def test_cosine_lowpass():
    g = load("decon_costaper.mat")
    inp, out = g["inputs"], g["outputs"]
    dt = scalar(inp["Dt"])
    for fcut, tag in ((1.5, "15"), (1.0, "10")):
        filtered, filt = decon.cosine_lowpass(inp["HRin"], fcut, dt)
        assert relmax(filtered, out[f"out{tag}"]) < RTOL
        assert relmax(filt, out[f"Filter{tag}"]) < RTOL


def test_stack_overlapping_bins():
    g = load("decon_stack_real.mat")
    inp, out = g["inputs"], g["outputs"]
    sp = inp["sparams"]
    rad, trans = decon.stack_overlapping_bins(
        inp["rRF"],
        inp["tRF"],
        inp["varR"],
        inp["varT"],
        np.ravel(sp["binedge"]),
        scalar(sp["deltabin"]),
        np.ravel(sp["distvals"]),
    )
    assert np.iscomplexobj(rad)
    assert relmax(rad, out["outRad"]) < RTOL
    assert relmax(trans, out["outTrans"]) < RTOL


def test_rayp_units_are_s_per_km():
    """The lab files and ``deconvolve`` use s/km, not s/deg.

    The saved gather header ``slow`` is 0.050-0.065 s/km and the saved
    ``_RF.mat`` ``bin`` second column carries the same values, so the MATLAB
    driver passes s/km straight in. s/deg would be 6371*pi/180 = 111.19 times
    larger; the bin column scales linearly with the argument, so the factor is
    an exact test of which unit is in use.
    """
    inp = driver_inputs("decon_etmt10_real.mat")
    par = load("decon_etmt10_real.mat")["params"]
    rayp = np.ravel(inp["rayp"]).astype(float)
    assert 0.02 < np.median(rayp) < 0.15, "the stored rayp is s/km"
    _, res_km = run_driver("decon_etmt10_real.mat", "etmt", "stored")
    assert 0.02 < np.median(res_km.bin[:, 1]) < 0.2
    bp = np.ravel(inp["binparams"]).astype(float)
    binedge = np.arange(bp[0], bp[1] + 0.5 * bp[2], bp[2])
    kwargs = dict(
        dt=scalar(inp["Dt"]),
        method="etmt",
        window=scalar(par["taperWin"]),
        overlap=scalar(par["olap"]),
        binedge=binedge,
        deltabin=float(bp[3]),
        dist=np.ravel(inp["dist"]),
    )
    res_deg = decon.deconvolve(inp["R"], inp["T"], inp["Z"], inp["N"], rayp=rayp * 111.19, **kwargs)
    np.testing.assert_allclose(res_deg.bin[:, 1], res_km.bin[:, 1] * 111.19, rtol=1e-12)


@pytest.mark.parametrize(
    "name,method,nscale",
    [
        ("decon_mtc_real.mat", "mtc", "stored"),
        ("decon_mtc_p4_k3_real.mat", "mtc_p4_k3", "stored"),
        ("decon_etmt10_real.mat", "etmt", "stored"),
        ("decon_etmt20_real.mat", "etmt", "stored"),
        ("decon_etmt20_fc15_real.mat", "etmt", "stored"),
        ("decon_etmt_damped_real.mat", "etmt_damped", "stored"),
        ("decon_etmt_damped_ratio_real.mat", "etmt_damped", "ratio"),
    ],
)
def test_driver_goldens(name, method, nscale):
    errors, _ = run_driver(name, method, nscale)
    assert_errors(errors, name)


@pytest.mark.parametrize(
    "name,method",
    [
        ("decon_mtc_se_real.mat", "mtc_se"),
        ("decon_etmt_se_real.mat", "etmt_se"),
        ("decon_etmt_se_damped_real.mat", "etmt_se_damped"),
    ],
)
def test_single_event_goldens(name, method):
    errors, res = run_single_event(name, method)
    assert_errors(errors, name)
    if method == "etmt_se_damped":
        golden = load(name)["outputs"]
        assert res.nwin == int(scalar(golden["Nwin"]))
        assert res.ntaper == int(scalar(golden["Ntaper"]))


def test_damped_ratio_matches_the_stored_scalar():
    """``nscale=None`` computes the length ratio; the stored scalar agrees."""
    _, ratio = run_driver("decon_etmt_damped_ratio_real.mat", "etmt_damped", "ratio")
    _, stored = run_driver("decon_etmt_damped_ratio_real.mat", "etmt_damped", "stored")
    assert relmax(ratio.rad_rf, stored.rad_rf) < 1e-12


def test_scale_invariance_and_mtc_unit_dependence():
    """A constant scale leaves etmt and etmt_damped unchanged and changes mtc."""
    inp = driver_inputs("decon_etmt_damped_real.mat")
    dt = scalar(inp["Dt"])
    bp = np.ravel(inp["binparams"]).astype(float)
    binedge = np.arange(bp[0], bp[1] + 0.5 * bp[2], bp[2])
    common = dict(
        dt=dt,
        binedge=binedge,
        deltabin=float(bp[3]),
        dist=np.ravel(inp["dist"]),
        rayp=np.ravel(inp["rayp"]),
    )

    def run(method, scale, **kwargs):
        return decon.deconvolve(
            inp["R"] * scale,
            inp["T"] * scale,
            inp["Z"] * scale,
            inp["N"] * scale,
            method=method,
            **common,
            **kwargs,
        )

    for method, kwargs in (
        ("etmt", dict(window=10.0)),
        ("etmt_damped", dict(window=10.0, nscale=None)),
    ):
        base = run(method, 1.0, **kwargs)
        for scale in (1e-6, 1e3):
            scaled = run(method, scale, **kwargs)
            assert relmax(scaled.rad_rf, base.rad_rf) < 1e-10, (method, scale)

    base_mtc = run("mtc", 1.0)
    with pytest.warns(RuntimeWarning, match="units"):
        small = run("mtc", 1e-6)
    large = run("mtc", 1e3)
    assert relmax(small.rad_rf, base_mtc.rad_rf) > 0.1, "mtc must change at small rms"
    assert relmax(large.rad_rf, base_mtc.rad_rf) > 1e-6, "mtc is not scale invariant"

    # The single-event standard core keeps the same unit-dependent damping.
    g = load("decon_etmt_se_damped_real.mat")
    inp = g["inputs"]
    dt = scalar(inp["Dt"])

    def run_se(scale):
        return decon.deconvolve(
            inp["R"] * scale, inp["T"] * scale, inp["Z"] * scale, inp["N"] * scale,
            dt=dt, method="mtc_se",
        )

    base_se = run_se(1.0)
    with pytest.warns(RuntimeWarning, match="units"):
        small_se = run_se(1e-6)
    assert relmax(small_se.rad_rf, base_se.rad_rf) > 0.1, "mtc_se must change at small rms"


def _peak(res, target: float) -> tuple[float, float]:
    """Peak time and signed amplitude of the bin nearest ``target`` degrees."""
    centres = res.bin[:, 0]
    ib = int(np.argmin(np.abs(centres - target)))
    col = res.rad_rf[:, ib]
    if not np.all(np.isfinite(col)):
        good = np.where(np.all(np.isfinite(res.rad_rf), axis=0))[0]
        ib = int(good[np.argmin(np.abs(centres[good] - target))])
        col = res.rad_rf[:, ib]
    ip = int(np.argmax(np.abs(col)))
    return float(res.time[ip]), float(np.real(col[ip]))


def _peak_frequency(res, fcut: float, dt: float) -> tuple[float, float]:
    """Peak time and signed amplitude of a single-event frequency-domain RF."""
    filtered, _ = decon.cosine_lowpass(res.rad_rf[:, 0], fcut, dt)
    trace = np.fft.fftshift(np.real(np.fft.ifft(filtered)))
    ip = int(np.argmax(np.abs(trace)))
    return float(res.time[ip]), float(trace[ip])


def test_synthetic_known_ps_every_method():
    """A Ps at +5.00 s is recovered to one sample by every method."""
    g = load("decon_synth_validation.mat")
    syn = g["syn"]
    dt = 0.025
    bp = np.ravel(syn["binparams"]).astype(float)
    binedge = np.arange(bp[0], bp[1] + 0.5 * bp[2], bp[2])
    common = dict(
        dt=dt,
        binedge=binedge,
        deltabin=float(bp[3]),
        dist=np.ravel(syn["dist"]),
        rayp=np.ravel(syn["rayp"]),
    )
    drivers = (
        ("mtc", {}, 1.5),
        ("mtc_p4_k3", {}, 1.5),
        ("etmt", dict(window=10.0), 1.5),
        ("etmt", dict(window=20.0, fcut=1.0), 1.0),
        ("etmt", dict(window=20.0, fcut=1.5), 1.5),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for method, kwargs, _ in drivers:
            res = decon.deconvolve(
                syn["R"], syn["T"], syn["Z"], syn["N"], method=method, **common, **kwargs
            )
            peak, value = _peak(res, 45.0)
            assert abs(peak - 5.0) <= dt, (method, kwargs, peak)
            assert value > 0, f"{method} {kwargs}: Ps polarity is positive, got {value}"

        for method, kwargs, fcut in (
            ("mtc_se", {}, 1.5),
            ("etmt_se", dict(window=10.0), 1.5),
        ):
            res = decon.deconvolve(
                syn["R"], syn["T"], syn["Z"], syn["N"], method=method, dt=dt, **kwargs
            )
            peak, value = _peak_frequency(res, fcut, dt)
            assert abs(peak - 5.0) <= dt, (method, kwargs, peak)
            assert value > 0, f"{method} {kwargs}: Ps polarity is positive, got {value}"


def test_argument_validation():
    r = np.ones((10, 1))
    with pytest.raises(ValueError, match="method"):
        decon.deconvolve(r, r, r, dt=0.025, method="not-a-method")
    with pytest.raises(ValueError, match="even"):
        decon.deconvolve(np.ones((9, 1)), np.ones((9, 1)), np.ones((9, 1)), dt=0.025)
    with pytest.raises(ValueError, match="window"):
        decon.deconvolve(r, r, r, dt=0.025, method="etmt")
    with pytest.raises(ValueError, match="binedge"):
        decon.deconvolve(r, r, r, dt=0.025, method="mtc")


def test_default_noise_scale_is_the_length_ratio():
    rng = np.random.default_rng(3)
    nt = 1024
    z = rng.standard_normal((nt, 2))
    r = 0.4 * z
    noise = np.zeros((nt, 2))
    noise[:256, 0] = rng.standard_normal(256)  # four times shorter than the signal
    noise[:, 1] = rng.standard_normal(nt)
    z[512:, 1] = 0.0  # noise longer than the signal: scale stays 1
    kw = dict(dt=0.05, method="etmt_se_damped", window=10.0)
    default = decon.deconvolve(r, r, z, noise, **kw)
    explicit = decon.deconvolve(r, r, z, noise, nscale=np.array([4.0, 1.0]), **kw)
    unscaled = decon.deconvolve(r, r, z, noise, nscale=1.0, **kw)
    np.testing.assert_allclose(default.s0, explicit.s0, rtol=1e-12)
    np.testing.assert_allclose(default.s0[:, 0], 4.0 * unscaled.s0[:, 0], rtol=1e-12)
    np.testing.assert_allclose(default.s0[:, 1], unscaled.s0[:, 1], rtol=1e-12)


def test_mtc_damped_matches_the_original_formula():
    """Direct evaluation of the MTCDriver.cpp equations, one event at a time."""
    rng = np.random.default_rng(5)
    nt = 1024
    z = rng.standard_normal((nt, 3))
    r = 0.4 * z + 0.2 * np.roll(z, 100, axis=0) + 0.1 * rng.standard_normal((nt, 3))
    noise = np.zeros((nt, 3))
    noise[:512] = 0.3 * rng.standard_normal((512, 3))
    res = decon.deconvolve(r, r, z, noise, dt=0.05, method="mtc_se_damped")
    psi, _ = decon.slepian_tapers(nt, 2.5, 2)
    for i in range(3):
        yz, yr, yn = (np.fft.fft(psi * a[:, i][:, None], axis=0) for a in (z, r, noise))
        power = 2.0 * np.sum(np.abs(yn) ** 2, axis=1)
        want = np.sum(np.conj(yz) * yr, axis=1) / (np.sum(np.abs(yz) ** 2, axis=1) + power)
        np.testing.assert_allclose(res.rad_rf[:, i], want, rtol=1e-9)
    for scale in (1e-6, 1e3):
        scaled = decon.deconvolve(
            scale * r, scale * r, scale * z, scale * noise, dt=0.05, method="mtc_se_damped"
        )
        np.testing.assert_allclose(scaled.rad_rf, res.rad_rf, rtol=1e-9)
