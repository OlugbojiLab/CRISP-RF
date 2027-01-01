"""Golden tests for the sparse solvers and the lambda scan.

Tolerances come from ``golden_manifest.csv``: ``m0`` at ``rtol=1e-10``, the
iterated models at relative L2 ``1e-6``, the SRTIS diagnostics at ``1e-6`` on
iterations 1..29, and the FISTA Lipschitz/step/threshold at ``1e-8``.
"""

import numpy as np
from conftest import load, relmax

from crisprf import (
    fista,
    fista_trace,
    pick_trough_by_penalty,
    shrink_tdsrt,
    shrink_tdsrt_mask,
    srtis,
    srtis_trace,
)


def _rel_l2(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _params(g):
    P = g["P"][0, 0]
    return {
        "qs": P["qs"].ravel(),
        "fmin": float(P["fmin"].ravel()[0]),
        "fmax": float(P["fmax"].ravel()[0]),
        "mu": float(P["mu"].ravel()[0]),
        "alpha": float(P["alpha"].ravel()[0]),
        "tstep": float(P["tstep"].ravel()[0]),
        "maxiter": int(P["maxiter"].ravel()[0]),
    }


def test_shrink_tdsrt_golden():
    g = load("shrink_tdsrt.mat")
    Mk, mk = shrink_tdsrt(
        g["mkm1"], g["dmkm1"], int(g["kstep"].ravel()[0]), int(g["Ktot"].ravel()[0]),
        float(g["alpha"].ravel()[0]), float(g["stepsz"].ravel()[0]),
        int(g["nfft"].ravel()[0]),
    )
    assert relmax(Mk, g["Mk"]) < 1e-12
    assert relmax(mk, g["mk"]) < 1e-12
    assert np.array_equal(mk != 0, g["mk"] != 0)


def test_shrink_tdsrt_mask_golden():
    g = load("shrink_tdsrt_mask.mat")
    Mk, mk = shrink_tdsrt_mask(
        g["mkm1"], g["dmkm1"], int(g["kstep"].ravel()[0]), int(g["Ktot"].ravel()[0]),
        float(g["alpha"].ravel()[0]), float(g["stepsz"].ravel()[0]),
        int(g["nfft"].ravel()[0]), g["mask"].astype(bool),
    )
    assert relmax(Mk, g["Mk"]) < 1e-12
    assert relmax(mk, g["mk"]) < 1e-12
    assert np.array_equal(mk != 0, g["mk"] != 0)


def test_srtis_trace_synth70_golden():
    g = load("synth70_srtisTrace.mat")
    P = _params(g)
    R, T = srtis_trace(
        g["d"], float(g["dt"].item()), g["rayP"].ravel(), P.pop("qs").ravel(),
        Kmask=g["Kmask"].astype(bool), keep=g["keep"].ravel().tolist(), **P,
    )
    G = g["T"][0, 0]
    assert relmax(R.m0, g["m0"]) < 1e-10
    assert _rel_l2(R.mk1, g["mk1"]) < 1e-6
    assert _rel_l2(R.dfilt, g["dfilt"]) < 1e-6
    assert _rel_l2(R.mmask, g["mmask"]) < 1e-6
    assert abs(T.res0 - float(G["res0"].ravel()[0])) < 1e-9
    assert abs(T.l10 - float(G["l10"].ravel()[0])) < 1e-9
    assert abs(T.nnz0 - float(G["nnz0"].ravel()[0])) < 1e-12
    for name, key in (("res", "res"), ("l1", "l1"), ("nnz", "nnz"), ("thr", "thr")):
        got = getattr(T, name)
        want = G[key].ravel()
        assert np.array_equal(np.isnan(got), np.isnan(want))
        mask = ~np.isnan(want)
        assert np.max(np.abs(got[mask] - want[mask])) / np.max(np.abs(want[mask])) < 1e-6
    assert np.all(T.mk[1] == 0)
    assert relmax(T.mk[29], G["mk"].ravel()[1]) < 1e-6
    assert relmax(T.dpred0, G["dpred0"]) < 1e-6
    assert relmax(T.dpred, G["dpred"]) < 1e-6


def test_srtis_kmbl_golden():
    g = load("kmbl_srtis.mat")
    P = _params(g)
    R = srtis(
        g["d"], float(g["dt"].item()), g["rayP"].ravel(), P.pop("qs").ravel(),
        Kmask=g["Kmask"].astype(bool), **P,
    )
    assert relmax(R.m0, g["m0"]) < 1e-10
    assert _rel_l2(R.mk1, g["mk1"]) < 1e-6
    assert _rel_l2(R.dfilt, g["dfilt"]) < 1e-6
    assert _rel_l2(R.mmask, g["mmask"]) < 1e-6


def test_fista_trace_synth70_golden():
    g = load("synth70_fistaTrace_lam08.mat")
    m, T = fista_trace(
        g["d"], float(g["dt"].item()), g["rayP"].ravel(), g["q"].ravel(),
        float(g["flow"].ravel()[0]), float(g["fhigh"].ravel()[0]),
        float(g["lam"].ravel()[0]), float(g["mu"].ravel()[0]),
        int(g["maxiter"].ravel()[0]), keep=g["keep"].ravel().tolist(), b0=g["b0"],
    )
    G = g["T"][0, 0]
    assert relmax(m, g["m"]) < 1e-6
    assert relmax(T.m0, G["m0"]) < 1e-10
    assert abs(T.lip / float(G["Lip"].ravel()[0]) - 1.0) < 1e-8
    assert abs(T.step / float(G["step"].ravel()[0]) - 1.0) < 1e-8
    assert abs(T.thr / float(G["thr"].ravel()[0]) - 1.0) < 1e-8
    assert abs(T.res0 - float(G["res0"].ravel()[0])) < 1e-9
    fields = (("res", "res"), ("obj", "obj"), ("nnz", "nnz"), ("l1", "l1"), ("edge", "edge"))
    for name, key in fields:
        got = getattr(T, name)
        want = G[key].ravel()
        assert np.max(np.abs(got - want)) / np.max(np.abs(want)) < 1e-6
    for j, step in enumerate(g["keep"].ravel()):
        assert relmax(T.mk[int(step)], G["mk"].ravel()[j]) < 1e-6
    assert relmax(T.dpred0, G["dpred0"]) < 1e-6
    assert relmax(T.dpred, G["dpred"]) < 1e-6


def test_fista_lambda_14_golden():
    g = load("synth70_sparse_inverse_radon_fista_lam14.mat")
    m = fista(
        g["d"], float(g["dt"].item()), g["rayP"].ravel(), g["q"].ravel(),
        float(g["flow"].ravel()[0]), float(g["fhigh"].ravel()[0]),
        float(g["lam"].ravel()[0]), float(g["mu"].ravel()[0]),
        int(g["maxiter"].ravel()[0]), b0=g["b0"],
    )
    assert relmax(m, g["m"]) < 1e-6


def test_fista_seeded_start_reproduces_the_stored_vector():
    g = load("synth70_fistaTrace_lam08.mat")
    m, _ = fista_trace(
        g["d"], float(g["dt"].item()), g["rayP"].ravel(), g["q"].ravel(),
        0.0, 10.0, float(g["lam"].ravel()[0]), float(g["mu"].ravel()[0]),
        int(g["maxiter"].ravel()[0]), seed=int(g["seed"].ravel()[0]),
    )
    assert relmax(m, g["m"]) < 1e-6


def test_pick_trough_by_penalty_golden():
    g = load("synth70_pick_trough_by_penalty.mat")
    S = g["S"][0, 0]
    model = g["results"][0, 2]
    out = pick_trough_by_penalty(
        [model], float(g["dt"].item()), g["rayP"].ravel(), 6.025,
        float(g["tPub"].ravel()[0]), float(g["win"].ravel()[0]),
        qs=g["qs"].ravel(), lambdas=[float(g["results"][0, 0].item())],
        mode="as_run",
    )
    assert relmax(out.stack[0], S["stack"].ravel()) < 1e-8
    assert abs(out.a[0] / float(S["a"].ravel()[0]) - 1.0) < 1e-8
    assert out.tk[0] == float(S["tk"].ravel()[0])
    assert bool(out.dom[0]) == bool(S["dom"].ravel()[0])
    assert out.nnz[0] == float(S["nnz"].ravel()[0])
    assert abs(out.amax[0] / float(S["amax"].ravel()[0]) - 1.0) < 1e-8


def test_pick_trough_by_penalty_t0_is_an_argument():
    g = load("synth70_pick_trough_by_penalty.mat")
    model = g["results"][0, 2]
    args = ([model], float(g["dt"].item()), g["rayP"].ravel())
    a = pick_trough_by_penalty(*args, 6.025, 7.8, 0.5, qs=g["qs"].ravel())
    b = pick_trough_by_penalty(*args, 6.050, 7.8, 0.5, qs=g["qs"].ravel())
    assert not np.allclose(a.stack[0], b.stack[0])


def test_synth70_filtered_stack_trough_golden():
    """The stack a user reads: the MATLAB filtered gather gives 7.35 s.

    This uses the golden ``dfilt`` (the solver's own output), so it tests the
    migration and stacking, not the solver. It passes on every supported
    NumPy; NumPy 2.1.3 on Python 3.14 predates that support, reuses large
    arrays taken as temporaries, and gives wrong results, which is why
    ``pyproject.toml`` requires NumPy 2.3.2 there.
    """
    from crisprf import migrate_and_stack_rf

    g = load("synth70_srtisTrace.mat")
    t = g["t"].ravel()
    stack, _ = migrate_and_stack_rf(
        g["dfilt"].T, t, g["rayP"].ravel(),
        [20.0, 50.0, 0.0], [6.3, 8.1, 7.9], [3.6, 4.5, 4.275], 2,
    )
    win = (t > 7.0) & (t < 9.0)
    trough = float(t[win][np.argmin(stack[win])])
    assert abs(trough - 7.35) <= 0.05


def test_synth70_pws_trough_golden():
    """The final panel a user reads: the PWS trough is 7.375 s.

    Uses the golden ``d`` and ``dfilt``, so it tests the migration and the
    phase-weighted stack, not the solver. The test passes on every supported
    NumPy; NumPy 2.1.3 on Python 3.14 is not supported (see
    ``pyproject.toml``).
    """
    from crisprf import mig_pws

    g = load("synth70_srtisTrace.mat")
    t = g["t"].ravel()
    pws, _, _ = mig_pws(
        g["d"].T, g["dfilt"].T, t, g["rayP"].ravel(),
        [20.0, 50.0, 0.0], [6.3, 8.1, 7.9], [3.6, 4.5, 4.275], 2,
    )
    win = (t > 7.0) & (t < 9.0)
    trough = float(t[win][np.argmin(pws[win])])
    assert abs(trough - 7.375) <= 0.05


def test_starting_model_matches_fista_trace_m0():
    """The mask's starting model is the one the solvers start from."""
    from crisprf.sparse import starting_model

    rng = np.random.default_rng(0)
    d = rng.standard_normal((120, 12))
    dt = 0.025
    p = np.linspace(0.04, 0.08, 12)
    qs = np.linspace(-800.0, 800.0, 80)
    m = starting_model(d, dt, p, qs, 0.0, 10.0, 50.0, 2)
    _, trace = fista_trace(d, dt, p, qs, 0.0, 10.0, 0.8, 50.0, 10, seed=1)
    assert relmax(m, trace.m0) < 1e-12


# --- lam_frac: the penalty as a fraction of the data -----------------

def _synth70_case():
    g = load("synth70_fistaTrace_lam08.mat")
    return g, (float(g["dt"].item()), g["rayP"].ravel(), g["q"].ravel(),
               float(g["flow"].ravel()[0]), float(g["fhigh"].ravel()[0]),
               float(g["mu"].ravel()[0]), int(g["maxiter"].ravel()[0]))


def _peak_atd(d, dt, rayP, q, flow, fhigh, order=2):
    """max|A^T d| from the public operators, on the solver's own grid."""
    from crisprf.radon import adjoint, parabolic_kernel
    from crisprf.sparse import _band_edges, _nfft_for

    d = np.asarray(d, dtype=float)
    nt = d.shape[0]
    nfft = _nfft_for(nt)
    kernel = parabolic_kernel(rayP, q, nfft, dt, order)
    D = np.fft.fft(d, nfft, axis=0)
    ilow, ihigh = _band_edges(nfft, dt, flow, fhigh)
    return float(np.max(np.abs(adjoint(kernel, D, nt, ilow, ihigh)[1])))


def test_fista_omitted_lam_is_08_and_positional_lam_works():
    g, (dt, rayP, q, flow, fhigh, mu, maxiter) = _synth70_case()
    default = fista(g["d"], dt, rayP, q, flow, fhigh, mu=mu, maxiter=maxiter, seed=1)
    explicit = fista(g["d"], dt, rayP, q, flow, fhigh, 0.8, mu, maxiter, seed=1)
    assert relmax(default, explicit) < 1e-10


def test_fista_lam_frac_equals_lam_frac_times_peak():
    """``lam_frac=f`` equals ``lam=f*max|A^T d|``."""
    g, (dt, rayP, q, flow, fhigh, mu, maxiter) = _synth70_case()
    frac = 0.05
    peak = _peak_atd(g["d"], dt, rayP, q, flow, fhigh)
    m_frac = fista(g["d"], dt, rayP, q, flow, fhigh, mu=mu, maxiter=maxiter,
                   seed=1, lam_frac=frac)
    m_lam = fista(g["d"], dt, rayP, q, flow, fhigh, frac * peak, mu, maxiter,
                  seed=1)
    assert relmax(m_frac, m_lam) < 1e-10


def test_fista_lam_frac_scales_the_model_and_fixed_lam_does_not():
    g, (dt, rayP, q, flow, fhigh, mu, maxiter) = _synth70_case()
    d = g["d"]
    frac = 0.05
    base = fista(d, dt, rayP, q, flow, fhigh, mu=mu, maxiter=maxiter,
                 seed=1, lam_frac=frac)
    for scale in (0.1, 10.0):
        got = fista(scale * d, dt, rayP, q, flow, fhigh, mu=mu, maxiter=maxiter,
                    seed=1, lam_frac=frac)
        assert relmax(got, scale * base) < 1e-10, scale
        # A cell exactly at the threshold may flip with rounding.
        assert np.mean((got != 0) != (base != 0)) < 1e-4, scale

    fixed = fista(d, dt, rayP, q, flow, fhigh, 0.8, mu, maxiter, seed=1)
    scaled = fista(0.1 * d, dt, rayP, q, flow, fhigh, 0.8, mu, maxiter, seed=1)
    assert relmax(scaled, 0.1 * fixed) > 1e-3, "a fixed lam must not scale"
    assert np.count_nonzero(scaled) != np.count_nonzero(fixed)


def test_fista_lam_frac_errors():
    import pytest

    g, (dt, rayP, q, flow, fhigh, mu, maxiter) = _synth70_case()
    d = g["d"]
    with pytest.raises(ValueError, match=r"lam=.*lam_frac"):
        fista(d, dt, rayP, q, flow, fhigh, 0.8, mu, maxiter, seed=1, lam_frac=0.05)
    for bad in (0.0, -0.1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite and > 0"):
            fista(d, dt, rayP, q, flow, fhigh, mu=mu, maxiter=maxiter, seed=1,
                  lam_frac=bad)
    with pytest.raises(ValueError, match="all zero"):
        fista(np.zeros_like(d), dt, rayP, q, flow, fhigh, mu=mu, maxiter=maxiter,
              seed=1, lam_frac=0.05)


def test_fista_trace_lam_frac_matches_fista():
    g, (dt, rayP, q, flow, fhigh, mu, maxiter) = _synth70_case()
    frac = 0.05
    m = fista(g["d"], dt, rayP, q, flow, fhigh, mu=mu, maxiter=maxiter,
              seed=1, lam_frac=frac)
    mt, _ = fista_trace(g["d"], dt, rayP, q, flow, fhigh, mu=mu,
                        maxiter=maxiter, seed=1, lam_frac=frac)
    assert relmax(m, mt) < 1e-10
